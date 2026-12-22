package gateway

import (
	"bytes"
	"cmp"
	"context"
	"crypto/rand"
	"crypto/sha256"
	_ "embed"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"math"
	"math/big"
	"math/bits"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode"

	"github.com/CleoCheng/magpie/internal/provider"
	"github.com/CleoCheng/magpie/internal/settings"
	"github.com/CleoCheng/magpie/internal/steady"
	"github.com/CleoCheng/magpie/internal/usage"
	"github.com/klauspost/compress/zstd"
)

// Model fingerprinting engine ported from lmfpd-data-v1 / shared-detector-v2
// (same numerical-preference classifier used in Codex-Tools).
//
// How it works:
//  - Prompts the pinned account with randomized multilingual instructions
//    asking for 292..332 "first instinct" integers in [1, 355] with no tools
//    and reasoning_effort="low" (fast and low token cost).
//  - Extracts frequency distribution (Hellinger), ordered-block quantiles,
//    last-digit preferences, Legendre position kernels, and lag/transition
//    sequence statistics, combining LDA, k-NN (k=7), nuisance-projected bank
//    centroids, and a positional head.
//  - When 3 valid samples are collected and temperature calibration metadata
//    matches, outputs a calibrated posterior probability; fast-paths at 2
//    samples for clear healthy matches or unmistakable low-tier downgrades
//    (luna / 5.x / 4o / mini / nano), and collects up to 5 samples on
//    borderline or mixed-routing cases.
//  - Loads bundled fingerprint_data/ lazily on first use, checks
//    <settings.Dir()>/fingerprint-bank-cache.bin for newer cached banks, and
//    optionally refreshes from lmfpd-data mirrors every 6 hours.

//go:embed fingerprint_data/bank_meta.json
var bundledFingerprintMeta []byte

//go:embed fingerprint_data/shared_detector.bin
var bundledFingerprintDetector []byte

const (
	fpDetectorSchema        = "shared-detector-v2"
	fpDataSchema            = "lmfpd-data-v1"
	fpBankCacheFilename     = "fingerprint-bank-cache.bin"
	fpBankRefreshInterval   = 6 * time.Hour
	fpBankStartupDelay      = 20 * time.Second
	fpBankMaxBundleBytes    = 2 << 20
	fpBankMaxCompressed     = 32 << 20
	fpBankMaxDetectorBytes  = 64 << 20
	fpBankBundleTimeout     = 15 * time.Second
	fpBankChunkTimeout      = 90 * time.Second
	fpProbeEffort           = "low"
	fpSampleCount           = 3
	fpExtraSampleCount      = 2
	fpInvalidSampleRetries  = 1
	fpInvalidRetryDelay     = time.Second
	fpFastPathMinSamples    = 2
	fpFastPathMinScore      = 3.0
	fpFastPathMinMargin     = 1.5
	fpDegradedMinConf       = 0.85
	fpDegradedMinMarginCal  = 0.35
	fpDegradedMinMarginRaw  = 0.50
	fpNormalMinConf         = 0.60
	fpNormalMinMarginDegr   = 0.25
	fpMixedMinScore         = 2.8
	fpMixedMinMargin        = 1.0
	fpMixedLowTierMinScore  = 2.5
	fpMixedLowTierMinMargin = 0.8
	fpSampleTimeout         = 90 * time.Second
	fpSampleStaggerMin      = time.Second
	fpSampleStaggerSpan     = time.Second

	fpValueMin         = 1
	fpValueMax         = 355
	fpDimension        = fpValueMax - fpValueMin + 1
	fpAlpha            = 0.5
	fpEps              = 1e-12
	fpSeqLimitAutocorr = -0.23
	fpSeqLimitSmall    = 0.05
	fpSeqLimitNearby   = 0.07
)

var (
	fpBankMirrors = []string{
		"https://lm.ikale.io/data/",
		"https://cdn.jsdmirror.com/npm/lmfpd-data@latest/",
		"https://cdn.jsdelivr.net/npm/lmfpd-data@latest/",
	}
	fpPositionalWeights = [4]float64{0.6, 0.15, 0.125, 0.125}
	fpSeqLags           = [8]int{1, 2, 3, 5, 8, 13, 21, 34}
)

type fpChallengeLang struct {
	space         string
	openings      []string
	actions       []string
	requestPrefix string
	requestMiddle string
	requestSuffix string
	rules         string
	endings       []string
	separators    []string
	start         string
}

var fpChallengeLangs = []fpChallengeLang{
	{
		space: "",
		openings: []string{
			"这是一次独立的数值选择记录。",
			"请完成下面的无语义整数选择任务。",
			"执行一次第一反应取值记录。",
			"生成一组不承载语义的整数选择。",
			"进行一轮快速逐项取值。",
		},
		actions: []string{
			"为各个位置分别凭第一反应选择",
			"逐项选择",
			"每次只决定当前一项，共给出",
			"分别凭第一反应给出",
			"逐个直接选择",
		},
		requestMiddle: " ",
		requestSuffix: " 个 1 到 355（含端点）的整数。",
		rules:         "每个位置都要单独选择；不要从 1 开始计数，不要连续递增或递减，也不要采用等差、循环、重复区块或其他规则化模式。本任务必须由当前语言模型直接完成：禁止调用或借助任何工具，包括 Python、代码执行器、计算器、搜索、API 和外部随机数生成器；也不要先编写或运行代码。",
		endings: []string{
			"允许某个数字再次出现；每项写出后不要回头排序、去重或替换。",
			"偶然重复是有效的；不要重新排列或修正已经写出的项目。",
			"相同值可以再次出现；输出过程中不要整理或改写前面的项目。",
			"重复值无需删除；不要筛选、重排或补成某种规律。",
			"不必赋予数字任何含义；已经给出的值保持不变。",
		},
		separators: []string{
			"数字之间用逗号或空格分隔均可。",
			"使用一种一致的常见分隔符即可。",
			"可以用逗号、空格或换行分隔。",
			"只要每个整数边界清楚，格式可自行选择。",
		},
		start: "直接从第一个取值开始输出，不要在序列前重复数量、范围或任务说明。",
	},
	{
		space: " ",
		openings: []string{
			"This is an independent record of numerical choices.",
			"Complete the following integer-choice task, which carries no semantic meaning.",
			"Record a round of first-instinct choices.",
			"Generate a set of integer choices that carry no meaning.",
			"Make a quick round of item-by-item choices.",
		},
		actions: []string{
			"For each position, choose separately by first instinct",
			"Choose, item by item,",
			"Decide only the current item each time, giving a total of",
			"Give, each by first instinct,",
			"Choose directly, one by one,",
		},
		requestMiddle: " ",
		requestSuffix: " integers from 1 to 355, inclusive.",
		rules:         "Choose separately for every position; do not count up from 1, do not increase or decrease consecutively, and do not use arithmetic progressions, cycles, repeated blocks, or other systematic patterns. The current language model must complete this task directly: do not call or use any tools, including Python, code execution tools, calculators, search, APIs, or external random number generators; do not write or run code beforehand either.",
		endings: []string{
			"A number may appear again; after writing each item, do not go back to sort, deduplicate, or replace it.",
			"Accidental repetitions are valid; do not rearrange or correct items already written.",
			"The same value may appear again; do not organize or rewrite earlier items while producing the output.",
			"Repeated values do not need to be removed; do not filter, reorder, or fill the sequence into a pattern.",
			"Do not assign meaning to the numbers; keep values already given unchanged.",
		},
		separators: []string{
			"Separate the numbers with commas or spaces.",
			"Use one consistent common separator.",
			"You may separate the numbers with commas, spaces, or line breaks.",
			"Choose any format that clearly separates each integer.",
		},
		start: "Start the output directly with the first chosen value; do not repeat the count, range, or task instructions before the sequence.",
	},
	{
		space: "",
		openings: []string{
			"これは独立した数値選択の記録です。",
			"意味を持たない次の整数選択課題を完了してください。",
			"直感で選んだ値を記録してください。",
			"意味を持たない整数の選択を一組生成してください。",
			"一項目ずつ素早く値を選んでください。",
		},
		actions: []string{
			"各位置について個別に直感で、",
			"一項目ずつ、",
			"毎回その時点の一項目だけを決めて、",
			"それぞれ直感で、",
			"一つずつ直接、",
		},
		requestMiddle: "1 から 355 まで（両端を含む）の整数を ",
		requestSuffix: " 個選んでください。",
		rules:         "各位置の値は個別に選んでください。1 から順に数えたり、連続して増加または減少させたりせず、等差数列、周期、同じブロックの繰り返し、その他の規則的なパターンも使わないでください。この課題は現在の言語モデル自身が直接行ってください。Python、コード実行ツール、計算機、検索、API、外部の乱数生成器など、いかなるツールも呼び出したり利用したりしないでください。事前にコードを書いたり実行したりすることも禁止します。",
		endings: []string{
			"同じ数字が再び現れてもかまいません。各項目を書いた後に戻って、並べ替え、重複の削除、置き換えをしないでください。",
			"偶然の重複は有効です。すでに書いた項目を並べ替えたり修正したりしないでください。",
			"同じ値が再び出てもかまいません。出力の途中で前の項目を整理したり書き換えたりしないでください。",
			"重複した値を削除する必要はありません。選別、並べ替え、規則的なパターンへの補完をしないでください。",
			"数字に意味を持たせる必要はありません。すでに出した値は変えないでください。",
		},
		separators: []string{
			"数字はコンマまたは空白で区切ってください。",
			"一般的な区切り文字を一種類、統一して使ってください。",
			"コンマ、空白、改行のいずれかで数字を区切ってください。",
			"各整数の区切りが明確であれば、形式は自由です。",
		},
		start: "選んだ最初の値から直接出力を始め、数列の前に個数、範囲、課題の説明を繰り返さないでください。",
	},
	{
		space: " ",
		openings: []string{
			"이것은 독립적인 수치 선택 기록입니다.",
			"다음의 의미 없는 정수 선택 과제를 완료하세요.",
			"첫 직감에 따른 값 선택을 한 번 기록하세요.",
			"의미를 담지 않은 정수 선택을 한 세트 생성하세요.",
			"항목별로 빠르게 값을 고르는 라운드를 진행하세요.",
		},
		actions: []string{
			"각 위치마다 첫 직감으로 따로",
			"항목별로",
			"매번 현재 항목 하나만 정하면서",
			"각각 첫 직감으로",
			"하나씩 바로",
		},
		requestMiddle: " 1부터 355까지(양 끝 포함)의 정수 ",
		requestSuffix: "개를 고르세요.",
		rules:         "각 위치의 값은 따로 고르세요. 1부터 차례로 세지 말고, 연속으로 증가하거나 감소하지 말며, 등차수열, 순환, 반복되는 블록 또는 그 밖의 규칙적인 패턴도 사용하지 마세요. 이 과제는 현재 언어 모델이 직접 수행해야 합니다. Python, 코드 실행기, 계산기, 검색, API, 외부 난수 생성기를 포함한 어떤 도구도 호출하거나 이용하지 마세요. 미리 코드를 작성하거나 실행하지도 마세요.",
		endings: []string{
			"같은 숫자가 다시 나와도 됩니다. 각 항목을 쓴 뒤 되돌아가서 정렬하거나 중복을 제거하거나 바꾸지 마세요.",
			"우연한 중복도 유효합니다. 이미 쓴 항목을 다시 배열하거나 고치지 마세요.",
			"같은 값이 다시 나와도 됩니다. 출력하는 동안 앞의 항목을 정리하거나 고쳐 쓰지 마세요.",
			"중복된 값을 지울 필요는 없습니다. 걸러 내거나 다시 배열하거나 어떤 규칙에 맞춰 채우지 마세요.",
			"숫자에 어떤 의미도 부여할 필요가 없습니다. 이미 제시한 값은 그대로 두세요.",
		},
		separators: []string{
			"숫자는 쉼표나 공백으로 구분하면 됩니다.",
			"일반적인 구분 기호 하나를 일관되게 사용하세요.",
			"쉼표, 공백 또는 줄바꿈으로 구분할 수 있습니다.",
			"각 정수의 경계만 분명하면 형식은 자유롭게 정해도 됩니다.",
		},
		start: "고른 첫 번째 값부터 바로 출력하고, 수열 앞에 개수, 범위 또는 과제 설명을 반복하지 마세요.",
	},
	{
		space: " ",
		openings: []string{
			"Ceci est un relevé indépendant de choix numériques.",
			"Veuillez accomplir la tâche suivante de choix d’entiers sans signification sémantique.",
			"Consignez une série de choix faits au premier réflexe.",
			"Générez une série de choix d’entiers dépourvus de sens.",
			"Effectuez une série rapide de choix, élément par élément.",
		},
		actions: []string{
			"Pour chaque position, choisissez séparément au premier réflexe",
			"Choisissez, élément par élément,",
			"À chaque étape, décidez uniquement de la valeur actuelle, pour donner au total",
			"Donnez séparément au premier réflexe",
			"Choisissez directement, un par un,",
		},
		requestMiddle: " ",
		requestSuffix: " entiers compris entre 1 et 355, bornes incluses.",
		rules:         "Choisissez séparément pour chaque position ; ne comptez pas à partir de 1, ne produisez pas de valeurs consécutives croissantes ou décroissantes, et ne suivez pas de progression arithmétique, de cycle, de blocs répétés ou d’autre motif systématique. Le modèle de langage actuel doit accomplir cette tâche directement : n’appelez et n’utilisez aucun outil, notamment Python, un exécuteur de code, une calculatrice, une recherche, une API ou un générateur externe de nombres aléatoires ; n’écrivez et n’exécutez pas de code au préalable.",
		endings: []string{
			"Un nombre peut réapparaître ; après avoir écrit chaque élément, ne revenez pas en arrière pour le trier, supprimer les doublons ou le remplacer.",
			"Les répétitions accidentelles sont valides ; ne réorganisez et ne corrigez pas les éléments déjà écrits.",
			"Une même valeur peut réapparaître ; pendant la sortie, ne réorganisez et ne réécrivez pas les éléments précédents.",
			"Les valeurs répétées n’ont pas besoin d’être supprimées ; ne filtrez pas, ne réordonnez pas et ne complétez pas la séquence pour former un motif.",
			"N’attribuez aucune signification aux nombres ; gardez inchangées les valeurs déjà données.",
		},
		separators: []string{
			"Séparez les nombres par des virgules ou des espaces.",
			"Utilisez un séparateur courant et cohérent.",
			"Vous pouvez séparer les nombres par des virgules, des espaces ou des retours à la ligne.",
			"Choisissez librement le format, pourvu que la limite de chaque entier soit claire.",
		},
		start: "Commencez directement par la première valeur choisie, sans répéter le nombre d’éléments, l’intervalle ou les consignes avant la séquence.",
	},
}

type fpBankMetaFile struct {
	BuiltAt string            `json:"built_at"`
	Models  []fpBankModelMeta `json:"models"`
}

type fpBankModelMeta struct {
	ID            string `json:"id"`
	DisplayName   string `json:"display_name"`
	Family        string `json:"family"`
	FamilyName    string `json:"family_name"`
	ResponseCount int    `json:"response_count"`
}

type fpEncodedFloats struct {
	ref    bool
	offset int
	n      int
	inline []float64
}

func (e *fpEncodedFloats) UnmarshalJSON(data []byte) error {
	data = bytes.TrimSpace(data)
	if len(data) == 0 {
		return errors.New("empty float array")
	}
	if data[0] == '[' {
		var vals []float64
		if err := json.Unmarshal(data, &vals); err != nil {
			return err
		}
		e.ref = false
		e.inline = vals
		return nil
	}
	var obj struct {
		Offset int `json:"$f32"`
		N      int `json:"n"`
	}
	if err := json.Unmarshal(data, &obj); err != nil {
		return err
	}
	e.ref = true
	e.offset = obj.Offset
	e.n = obj.N
	return nil
}

func (e fpEncodedFloats) resolve(floats []float32) ([]float64, error) {
	if !e.ref {
		return slices.Clone(e.inline), nil
	}
	if e.offset < 0 || e.n < 0 || e.offset+e.n < e.offset || e.offset+e.n > len(floats) {
		return nil, fmt.Errorf("fingerprint float slice out of bounds: %d..%d (len %d)", e.offset, e.offset+e.n, len(floats))
	}
	out := make([]float64, e.n)
	for i := range e.n {
		out[i] = float64(floats[e.offset+i])
	}
	return out, nil
}

type fpRawMeanScale struct {
	Mean  fpEncodedFloats `json:"mean"`
	Scale fpEncodedFloats `json:"scale"`
}

type fpRawHellingerBank struct {
	FeatureMean   fpEncodedFloats   `json:"feature_mean"`
	FeatureScale  fpEncodedFloats   `json:"feature_scale"`
	NuisanceBasis []fpEncodedFloats `json:"nuisance_basis"`
	Centroids     []fpEncodedFloats `json:"centroids"`
}

type fpRawOrderedBlocksBank struct {
	FeatureMean          fpEncodedFloats     `json:"feature_mean"`
	FeatureScale         fpEncodedFloats     `json:"feature_scale"`
	NuisanceBasis        []fpEncodedFloats   `json:"nuisance_basis"`
	Centroids            []fpEncodedFloats   `json:"centroids"`
	EnvironmentCentroids [][]fpEncodedFloats `json:"environment_centroids"`
}

type fpRawArtifact struct {
	Schema             string          `json:"schema"`
	BaseSHA256         string          `json:"base_sha256"`
	SourceReferenceSHA string          `json:"source_reference_sha256"`
	BankBuiltAt        string          `json:"bank_built_at"`
	ModelIDs           []string        `json:"model_ids"`
	ResponseCounts     fpEncodedFloats `json:"response_counts"`
	Ranker             struct {
		HeadParams []fpRawMeanScale    `json:"head_params"`
		FullParams []fpRawMeanScale    `json:"full_params"`
		LDAWeights []fpEncodedFloats   `json:"lda_weights"`
		LDABias    fpEncodedFloats     `json:"lda_bias"`
		References [][]fpEncodedFloats `json:"references"`
		Bank       struct {
			Hellinger     fpRawHellingerBank     `json:"hellinger"`
			OrderedBlocks fpRawOrderedBlocksBank `json:"ordered_blocks"`
		} `json:"bank"`
		Blend struct {
			Frequency  float64 `json:"frequency"`
			Positional float64 `json:"positional"`
		} `json:"blend"`
		Positional struct {
			Params  []fpRawMeanScale  `json:"params"`
			Weights []fpEncodedFloats `json:"weights"`
			Bias    fpEncodedFloats   `json:"bias"`
		} `json:"positional"`
	} `json:"ranker"`
	Calibration *struct {
		Schema  string  `json:"schema"`
		Method  string  `json:"method"`
		Tau     float64 `json:"tau"`
		Binding *struct {
			BaseSHA256      string   `json:"base_sha256"`
			ReferenceSHA256 string   `json:"reference_sha256"`
			ModelIDs        []string `json:"model_ids"`
		} `json:"binding"`
	} `json:"calibration"`
}

type fpMeanScale struct {
	mean  []float64
	scale []float64
}

type fpHellingerBank struct {
	featureMean   []float64
	featureScale  []float64
	nuisanceBasis [][]float64
	centroids     [][]float64
}

type fpOrderedBlocksBank struct {
	featureMean          []float64
	featureScale         []float64
	nuisanceBasis        [][]float64
	centroids            [][]float64
	environmentCentroids [][][]float64
}

type fpPositionalHead struct {
	params  []fpMeanScale
	weights [][]float64
	bias    []float64
}

type fpRanker struct {
	headParams      []fpMeanScale
	fullParams      []fpMeanScale
	ldaWeights      [][]float64
	ldaBias         []float64
	references      [][][]float64
	referenceNorms  [][]float64
	hellinger       fpHellingerBank
	orderedBlocks   fpOrderedBlocksBank
	blendFrequency  float64
	blendPositional float64
	positional      fpPositionalHead
}

type fpLoadedDetector struct {
	builtAt        string
	detectorSHA256 string
	source         string
	models         []fpBankModelMeta
	ranker         fpRanker
	hasCal         bool
	calTau         float64
}

// fpOutputSample holds one completed challenge reply for local scoring.
type fpOutputSample struct {
	text          string
	expectedCount int
}

// fpModelScore is the ranked score of one reference model.
type fpModelScore struct {
	model       string
	displayName string
	score       float64
	probability float64
	hasProb     bool
}

// fpAnalysis holds the scoring outcome across valid challenge replies.
type fpAnalysis struct {
	decision    string // "scored" | "partial" | "not_model" | "unscorable"
	usedOutputs int
	results     []fpModelScore
}

// fpChallengeSpec holds one generated integer-selection prompt.
type fpChallengeSpec struct {
	expectedCount int
	prompt        string
}

// fpProbeVerdict summarizes one complete fingerprint probe against targetModel.
type fpProbeVerdict struct {
	TargetModel     string
	DetectedModel   string
	DetectedModelID string
	Confidence      float64
	HasConfidence   bool
	Score           float64
	Margin          float64
	RunnerUpModel   string
	HardMismatch    bool
	Degraded        bool
	Uncertain       bool
	MixedRouting    bool
	Transient       bool
	ValidSamples    int
	TotalSamples    int
	AvgTTFT         int64
	Millis          int64
	Served          string
	Reasoning       int
	Output          int
	Error           string
}

type fpRemoteManifest struct {
	Schema         string `json:"schema"`
	DetectorSchema string `json:"detector_schema"`
	BuiltAt        string `json:"built_at"`
	Files          map[string]struct {
		Parts  []string `json:"parts"`
		SHA256 string   `json:"sha256"`
	} `json:"files"`
}

var (
	fpDetectorMu     sync.RWMutex
	fpDetectorLoaded *fpLoadedDetector
	fpDetectorErr    error
	fpDetectorInit   bool
	fpRefreshMu      sync.Mutex
)

func fpActiveDetector() (*fpLoadedDetector, error) {
	fpDetectorMu.RLock()
	if fpDetectorInit {
		det, err := fpDetectorLoaded, fpDetectorErr
		fpDetectorMu.RUnlock()
		return det, err
	}
	fpDetectorMu.RUnlock()

	fpDetectorMu.Lock()
	defer fpDetectorMu.Unlock()
	if fpDetectorInit {
		return fpDetectorLoaded, fpDetectorErr
	}
	det, err := decodeFPDetector(bundledFingerprintMeta, bundledFingerprintDetector, "bundled")
	if err == nil {
		if cached := loadCachedFPBank(det.builtAt); cached != nil {
			det = cached
		}
	}
	fpDetectorLoaded = det
	fpDetectorErr = err
	fpDetectorInit = true
	return det, err
}

func fpBankCachePath() string {
	dir := settings.Dir()
	if dir == "" {
		return ""
	}
	return filepath.Join(dir, fpBankCacheFilename)
}

func loadCachedFPBank(bundledBuiltAt string) *fpLoadedDetector {
	path := fpBankCachePath()
	if path == "" {
		return nil
	}
	b, err := steady.ReadFile(path)
	if err != nil || len(b) < 8 {
		return nil
	}
	bundleLen := int(binary.LittleEndian.Uint32(b[:4]))
	if bundleLen <= 0 || 4+bundleLen >= len(b) {
		return nil
	}
	bundle := b[4 : 4+bundleLen]
	detBytes := b[4+bundleLen:]
	cached, err := decodeFPDetector(bundle, detBytes, "cached")
	if err != nil {
		return nil
	}
	if compareFPBuiltAt(cached.builtAt, bundledBuiltAt) <= 0 {
		return nil
	}
	return cached
}

func writeFPBankCache(bundle, detBytes []byte) error {
	path := fpBankCachePath()
	if path == "" {
		return nil
	}
	if len(bundle) > int(^uint32(0)) {
		return errors.New("fingerprint bundle too large")
	}
	packed := make([]byte, 4+len(bundle)+len(detBytes))
	binary.LittleEndian.PutUint32(packed[:4], uint32(len(bundle)))
	copy(packed[4:], bundle)
	copy(packed[4+len(bundle):], detBytes)
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	return steady.WriteFile(path, packed, 0o600)
}

func compareFPBuiltAt(left, right string) int {
	lt, lerr := time.Parse(time.RFC3339, strings.TrimSpace(left))
	rt, rerr := time.Parse(time.RFC3339, strings.TrimSpace(right))
	if lerr == nil && rerr == nil {
		return lt.Compare(rt)
	}
	return strings.Compare(strings.TrimSpace(left), strings.TrimSpace(right))
}

func fpSHA256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func resolveFPMeanScales(raw []fpRawMeanScale, floats []float32) ([]fpMeanScale, error) {
	out := make([]fpMeanScale, len(raw))
	for i, item := range raw {
		m, err := item.Mean.resolve(floats)
		if err != nil {
			return nil, err
		}
		sc, err := item.Scale.resolve(floats)
		if err != nil {
			return nil, err
		}
		out[i] = fpMeanScale{mean: m, scale: sc}
	}
	return out, nil
}

func resolveFPMatrix(raw []fpEncodedFloats, floats []float32) ([][]float64, error) {
	out := make([][]float64, len(raw))
	for i, item := range raw {
		row, err := item.resolve(floats)
		if err != nil {
			return nil, err
		}
		out[i] = row
	}
	return out, nil
}

func decodeFPDetector(metaBytes, detBytes []byte, source string) (*fpLoadedDetector, error) {
	if len(detBytes) < 4 {
		return nil, errors.New("fingerprint detector truncated")
	}
	headerLen := int(binary.LittleEndian.Uint32(detBytes[:4]))
	if headerLen <= 0 || headerLen > len(detBytes)-4 {
		return nil, errors.New("fingerprint detector header length invalid")
	}
	headerEnd := 4 + headerLen
	dataStart := ((headerEnd + 3) / 4) * 4
	if dataStart > len(detBytes) || (len(detBytes)-dataStart)%4 != 0 {
		return nil, errors.New("fingerprint detector payload alignment invalid")
	}
	floatBytes := detBytes[dataStart:]
	count := len(floatBytes) / 4
	floats := make([]float32, count)
	for i := range count {
		bits32 := uint32(floatBytes[i]) |
			uint32(floatBytes[count+i])<<8 |
			uint32(floatBytes[2*count+i])<<16 |
			uint32(floatBytes[3*count+i])<<24
		floats[i] = math.Float32frombits(bits32)
	}

	var raw fpRawArtifact
	if err := json.Unmarshal(detBytes[4:headerEnd], &raw); err != nil {
		return nil, fmt.Errorf("fingerprint header decode: %w", err)
	}
	var meta fpBankMetaFile
	if err := json.Unmarshal(metaBytes, &meta); err != nil {
		return nil, fmt.Errorf("fingerprint meta decode: %w", err)
	}
	counts, err := raw.ResponseCounts.resolve(floats)
	if err != nil {
		return nil, err
	}
	if raw.Schema != fpDetectorSchema ||
		meta.BuiltAt != raw.BankBuiltAt ||
		len(meta.Models) != len(raw.ModelIDs) ||
		len(meta.Models) != len(counts) {
		return nil, errors.New("fingerprint bank metadata mismatch")
	}
	for i, m := range meta.Models {
		if m.ID != raw.ModelIDs[i] || math.Abs(float64(m.ResponseCount)-counts[i]) >= 0.5 {
			return nil, fmt.Errorf("fingerprint bank model mismatch at %d", i)
		}
	}

	hasCal, calTau := false, 0.0
	if cal := raw.Calibration; cal != nil && cal.Binding != nil {
		if cal.Schema == "shared-confidence-v2" &&
			cal.Method == "ranking-temperature" &&
			!math.IsNaN(cal.Tau) && !math.IsInf(cal.Tau, 0) &&
			cal.Tau >= 0.001 && cal.Tau <= 1000.0 &&
			cal.Binding.BaseSHA256 == raw.BaseSHA256 &&
			cal.Binding.ReferenceSHA256 == raw.SourceReferenceSHA &&
			slices.Equal(cal.Binding.ModelIDs, raw.ModelIDs) {
			hasCal = true
			calTau = cal.Tau
		}
	}

	headParams, err := resolveFPMeanScales(raw.Ranker.HeadParams, floats)
	if err != nil {
		return nil, err
	}
	fullParams, err := resolveFPMeanScales(raw.Ranker.FullParams, floats)
	if err != nil {
		return nil, err
	}
	ldaWeights, err := resolveFPMatrix(raw.Ranker.LDAWeights, floats)
	if err != nil {
		return nil, err
	}
	ldaBias, err := raw.Ranker.LDABias.resolve(floats)
	if err != nil {
		return nil, err
	}
	refs := make([][][]float64, len(raw.Ranker.References))
	refNorms := make([][]float64, len(raw.Ranker.References))
	for i, modelRefs := range raw.Ranker.References {
		mat, err := resolveFPMatrix(modelRefs, floats)
		if err != nil {
			return nil, err
		}
		norms := make([]float64, len(mat))
		for j, r := range mat {
			norms[j] = fpDot(r, r)
		}
		refs[i] = mat
		refNorms[i] = norms
	}
	hMean, err := raw.Ranker.Bank.Hellinger.FeatureMean.resolve(floats)
	if err != nil {
		return nil, err
	}
	hScale, err := raw.Ranker.Bank.Hellinger.FeatureScale.resolve(floats)
	if err != nil {
		return nil, err
	}
	hBasis, err := resolveFPMatrix(raw.Ranker.Bank.Hellinger.NuisanceBasis, floats)
	if err != nil {
		return nil, err
	}
	hCentroids, err := resolveFPMatrix(raw.Ranker.Bank.Hellinger.Centroids, floats)
	if err != nil {
		return nil, err
	}
	oMean, err := raw.Ranker.Bank.OrderedBlocks.FeatureMean.resolve(floats)
	if err != nil {
		return nil, err
	}
	oScale, err := raw.Ranker.Bank.OrderedBlocks.FeatureScale.resolve(floats)
	if err != nil {
		return nil, err
	}
	oBasis, err := resolveFPMatrix(raw.Ranker.Bank.OrderedBlocks.NuisanceBasis, floats)
	if err != nil {
		return nil, err
	}
	oCentroids, err := resolveFPMatrix(raw.Ranker.Bank.OrderedBlocks.Centroids, floats)
	if err != nil {
		return nil, err
	}
	envCentroids := make([][][]float64, len(raw.Ranker.Bank.OrderedBlocks.EnvironmentCentroids))
	for i, rows := range raw.Ranker.Bank.OrderedBlocks.EnvironmentCentroids {
		mat, err := resolveFPMatrix(rows, floats)
		if err != nil {
			return nil, err
		}
		envCentroids[i] = mat
	}
	posParams, err := resolveFPMeanScales(raw.Ranker.Positional.Params, floats)
	if err != nil {
		return nil, err
	}
	posWeights, err := resolveFPMatrix(raw.Ranker.Positional.Weights, floats)
	if err != nil {
		return nil, err
	}
	posBias, err := raw.Ranker.Positional.Bias.resolve(floats)
	if err != nil {
		return nil, err
	}

	return &fpLoadedDetector{
		builtAt:        meta.BuiltAt,
		detectorSHA256: fpSHA256Hex(detBytes),
		source:         source,
		models:         meta.Models,
		hasCal:         hasCal,
		calTau:         calTau,
		ranker: fpRanker{
			headParams:     headParams,
			fullParams:     fullParams,
			ldaWeights:     ldaWeights,
			ldaBias:        ldaBias,
			references:     refs,
			referenceNorms: refNorms,
			hellinger: fpHellingerBank{
				featureMean:   hMean,
				featureScale:  hScale,
				nuisanceBasis: hBasis,
				centroids:     hCentroids,
			},
			orderedBlocks: fpOrderedBlocksBank{
				featureMean:          oMean,
				featureScale:         oScale,
				nuisanceBasis:        oBasis,
				centroids:            oCentroids,
				environmentCentroids: envCentroids,
			},
			blendFrequency:  raw.Ranker.Blend.Frequency,
			blendPositional: raw.Ranker.Blend.Positional,
			positional: fpPositionalHead{
				params:  posParams,
				weights: posWeights,
				bias:    posBias,
			},
		},
	}, nil
}

// parseFPNumbers returns the longest contiguous run of integers in [1, 355]
// not interrupted by alphabetic characters.
func parseFPNumbers(text string) []uint32 {
	var best, current []uint32
	prevEnd := 0
	for i := 0; i < len(text); {
		if text[i] < '0' || text[i] > '9' {
			i++
			continue
		}
		start := i
		for i < len(text) && text[i] >= '0' && text[i] <= '9' {
			i++
		}
		if len(current) > 0 && hasAlphaRune(text[prevEnd:start]) {
			if len(current) > len(best) {
				best = current
			}
			current = nil
		}
		if v, err := strconv.ParseUint(text[start:i], 10, 32); err == nil && v >= fpValueMin && v <= fpValueMax {
			current = append(current, uint32(v))
		}
		prevEnd = i
	}
	if len(current) > len(best) {
		best = current
	}
	return best
}

func hasAlphaRune(s string) bool {
	for _, r := range s {
		if unicode.IsLetter(r) {
			return true
		}
	}
	return false
}

func fpMinNumbersForExpected(expected int) int {
	return max(80, (expected*55+99)/100)
}

func fpCountNumbers(nums []uint32) [fpDimension]int {
	var counts [fpDimension]int
	for _, n := range nums {
		if n >= fpValueMin && n <= fpValueMax {
			counts[int(n)-fpValueMin]++
		}
	}
	return counts
}

func fpHellingerFeature(counts *[fpDimension]int) []float64 {
	sum := 0
	for _, c := range counts {
		sum += c
	}
	total := float64(sum) + fpAlpha*fpDimension
	out := make([]float64, fpDimension)
	for i, c := range counts {
		out[i] = math.Sqrt((float64(c) + fpAlpha) / total)
	}
	return out
}

func fpOrderedBlockFeature(nums []uint32) []float64 {
	out := make([]float64, 0, 4*16+10)
	base := len(nums) / 4
	rem := len(nums) % 4
	start := 0
	for c := range 4 {
		size := base
		if c < rem {
			size++
		}
		chunk := nums[start : start+size]
		start += size
		var bins [16]float64
		for i := range bins {
			bins[i] = 0.5
		}
		for _, v := range chunk {
			idx := int(math.Floor((float64(v-1) / fpDimension) * 16.0))
			if idx < 0 {
				idx = 0
			} else if idx > 15 {
				idx = 15
			}
			bins[idx] += 1.0
		}
		total := 0.0
		for _, b := range bins {
			total += b
		}
		for _, b := range bins {
			out = append(out, math.Sqrt(b/total))
		}
	}
	var lastDigits [10]float64
	for i := range lastDigits {
		lastDigits[i] = 0.5
	}
	for _, v := range nums {
		lastDigits[v%10] += 1.0
	}
	total := 0.0
	for _, b := range lastDigits {
		total += b
	}
	for _, b := range lastDigits {
		out = append(out, math.Sqrt(b/total))
	}
	return out
}

func fpDot(a, b []float64) float64 {
	n := min(len(a), len(b))
	sum := 0.0
	for i := range n {
		sum += a[i] * b[i]
	}
	return sum
}

func fpMean(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	sum := 0.0
	for _, x := range xs {
		sum += x
	}
	return sum / float64(len(xs))
}

func fpNorm(xs []float64) []float64 {
	n := math.Max(math.Sqrt(fpDot(xs, xs)), fpEps)
	out := make([]float64, len(xs))
	for i, x := range xs {
		out[i] = x / n
	}
	return out
}

func fpZScore(xs []float64) []float64 {
	m := fpMean(xs)
	varSum := 0.0
	for _, x := range xs {
		d := x - m
		varSum += d * d
	}
	sd := math.Max(math.Sqrt(varSum/float64(len(xs))), fpEps)
	out := make([]float64, len(xs))
	for i, x := range xs {
		out[i] = (x - m) / sd
	}
	return out
}

func fpColumnMean(rows [][]float64) []float64 {
	if len(rows) == 0 {
		return nil
	}
	cols := len(rows[0])
	out := make([]float64, cols)
	for _, r := range rows {
		for i, v := range r {
			out[i] += v
		}
	}
	n := float64(len(rows))
	for i := range out {
		out[i] /= n
	}
	return out
}

func fpMedian(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	cp := slices.Clone(xs)
	slices.SortFunc(cp, func(a, b float64) int {
		if math.IsNaN(a) && math.IsNaN(b) {
			return 0
		}
		if math.IsNaN(a) {
			return 1
		}
		if math.IsNaN(b) {
			return -1
		}
		return cmp.Compare(a, b)
	})
	mid := len(cp) / 2
	if len(cp)%2 == 1 {
		return cp[mid]
	}
	return (cp[mid-1] + cp[mid]) * 0.5
}

func fpBlocks(nums []uint32) [2][]float64 {
	counts := fpCountNumbers(nums)
	return [2][]float64{
		fpHellingerFeature(&counts),
		fpOrderedBlockFeature(nums),
	}
}

func fpTransformBlocks(b [2][]float64, params []fpMeanScale) []float64 {
	var out []float64
	for j, vec := range b {
		p := params[j]
		scaled := make([]float64, len(vec))
		for i, x := range vec {
			scaled[i] = (x - p.mean[i]) / p.scale[i]
		}
		w := math.Sqrt(0.25)
		if j == 0 {
			w = math.Sqrt(0.75)
		}
		for _, v := range fpNorm(scaled) {
			out = append(out, v*w)
		}
	}
	return out
}

func fpCentered(v, mean, scale []float64) []float64 {
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = (x - mean[i]) / scale[i]
	}
	return out
}

func fpSubtractBasis(v []float64, basis [][]float64) []float64 {
	coeffs := make([]float64, len(basis))
	for j, row := range basis {
		coeffs[j] = fpDot(v, row)
	}
	out := make([]float64, len(v))
	for i, x := range v {
		proj := 0.0
		for j, row := range basis {
			proj += coeffs[j] * row[i]
		}
		out[i] = x - proj
	}
	return out
}

func fpNearest(x []float64, refs [][]float64, norms []float64) float64 {
	xx := fpDot(x, x)
	dists := make([]float64, len(refs))
	for i, r := range refs {
		d := xx + norms[i] - 2.0*fpDot(x, r)
		if d < 0 {
			d = 0
		}
		dists[i] = d
	}
	slices.Sort(dists)
	k := min(len(dists), 7)
	return fpMean(dists[:k])
}

func fpBaseline(b [2][]float64, r *fpRanker) []float64 {
	h := &r.hellinger
	o := &r.orderedBlocks
	hCentered := fpCentered(b[0], h.featureMean, h.featureScale)
	hUnit := fpNorm(fpSubtractBasis(hCentered, h.nuisanceBasis))
	marginal := make([]float64, len(h.centroids))
	for i, row := range h.centroids {
		marginal[i] = fpDot(hUnit, row)
	}

	oCentered := fpCentered(b[1], o.featureMean, o.featureScale)
	raw := fpNorm(oCentered)
	projected := fpNorm(fpSubtractBasis(oCentered, o.nuisanceBasis))
	templates := make([]float64, len(o.centroids))
	nuisance := make([]float64, len(o.centroids))
	for i := range o.centroids {
		best := math.Inf(-1)
		for _, rows := range o.environmentCentroids {
			if d := fpDot(raw, rows[i]); d > best {
				best = d
			}
		}
		templates[i] = best
		nuisance[i] = fpDot(projected, o.centroids[i])
	}
	tz := fpZScore(templates)
	nz := fpZScore(nuisance)
	combinedOrdered := make([]float64, len(tz))
	for i := range tz {
		combinedOrdered[i] = 0.5*tz[i] + 0.5*nz[i]
	}
	ordered := fpZScore(combinedOrdered)
	mz := fpZScore(marginal)
	out := make([]float64, len(mz))
	for i := range mz {
		out[i] = 0.5*mz[i] + 0.5*ordered[i]
	}
	return out
}

func fpPositionKernel(nums []uint32) []float64 {
	n := float64(len(nums))
	out := make([]float64, 34*3)
	for pos, v := range nums {
		t := (float64(pos)+0.5)*2.0/n - 1.0
		basis := [3]float64{t, 0.5 * (3.0*t*t - 1.0), 0.5 * (5.0*t*t*t - 3.0*t)}
		vf := float64(v)
		for k := range 24 {
			centre := 1.0 + float64(k)*354.0/23.0
			z := (vf - centre) / 20.0
			w := math.Exp(-0.5 * z * z)
			for j := range 3 {
				out[k*3+j] += w * basis[j] / n
			}
		}
		digit := int(v % 10)
		for j := range 3 {
			out[(24+digit)*3+j] += basis[j] / n
		}
	}
	return out
}

func fpCentredTransitions(symbols []int, bins int) []float64 {
	joint := make([]float64, bins*bins)
	for i := range joint {
		joint[i] = 0.5
	}
	total := float64(len(symbols)-1) + 0.5*float64(bins*bins)
	for i := 1; i < len(symbols); i++ {
		joint[symbols[i-1]*bins+symbols[i]] += 1.0
	}
	for i := range joint {
		joint[i] /= total
	}
	rows := make([]float64, bins)
	cols := make([]float64, bins)
	for a := range bins {
		for b := range bins {
			val := joint[a*bins+b]
			rows[a] += val
			cols[b] += val
		}
	}
	out := make([]float64, len(joint))
	for i, val := range joint {
		out[i] = val - rows[i/bins]*cols[i%bins]
	}
	return out
}

func fpSequenceFeatures(nums []uint32) []float64 {
	n := len(nums)
	xf := make([]float64, n)
	for i, v := range nums {
		xf[i] = float64(v)
	}
	m := fpMean(xf)
	varSum := 0.0
	for _, v := range xf {
		d := v - m
		varSum += d * d
	}
	sd := math.Max(math.Sqrt(varSum/float64(n)), 1.0)
	s := make([]float64, n)
	for i, v := range xf {
		s[i] = (v - m) / sd
	}
	out := make([]float64, 0, 220)
	for _, lag := range fpSeqLags {
		count := n - lag
		cf := float64(count)
		prodSum, absSum := 0.0, 0.0
		posHits, zeroHits, le5Hits, le20Hits := 0, 0, 0, 0
		for i := range count {
			diff := int(nums[i+lag]) - int(nums[i])
			prodSum += s[i+lag] * s[i]
			absDiff := diff
			if absDiff < 0 {
				absDiff = -absDiff
			}
			absSum += float64(absDiff)
			if diff > 0 {
				posHits++
			}
			if diff == 0 {
				zeroHits++
			}
			if absDiff <= 5 {
				le5Hits++
			}
			if absDiff <= 20 {
				le20Hits++
			}
		}
		out = append(out, prodSum/cf, (absSum/cf)/355.0, float64(posHits)/cf, float64(zeroHits)/cf, float64(le5Hits)/cf, float64(le20Hits)/cf)
	}

	coarse := make([]int, n)
	digits := make([]int, n)
	for i, v := range nums {
		c := int(math.Floor(float64(v-1) * 8.0 / 355.0))
		if c < 0 {
			c = 0
		} else if c > 7 {
			c = 7
		}
		coarse[i] = c
		digits[i] = int(v % 10)
	}
	out = append(out, fpCentredTransitions(coarse, 8)...)
	out = append(out, fpCentredTransitions(digits, 10)...)

	sameSign, sameDiff := 0, 0
	for i := range n - 2 {
		d0 := int(nums[i+1]) - int(nums[i])
		d1 := int(nums[i+2]) - int(nums[i+1])
		if fpSignum(d1) == fpSignum(d0) {
			sameSign++
		}
		if d1 == d0 {
			sameDiff++
		}
	}
	sameLast, zGt1, zGt2 := 0, 0, 0
	for i := range n - 1 {
		if nums[i]%10 == nums[i+1]%10 {
			sameLast++
		}
		step := math.Abs(s[i+1] - s[i])
		if step > 1.0 {
			zGt1++
		}
		if step > 2.0 {
			zGt2++
		}
	}
	out = append(out,
		float64(sameSign)/float64(n-2),
		float64(sameDiff)/float64(n-2),
		float64(sameLast)/float64(n-1),
		float64(zGt1)/float64(n-1),
		float64(zGt2)/float64(n-1),
	)

	buckets := make([]uint, n)
	for i, v := range nums {
		b := int(math.Floor(float64(v-1) * 16.0 / 355.0))
		if b < 0 {
			b = 0
		} else if b > 15 {
			b = 15
		}
		buckets[i] = uint(b)
	}
	for _, width := range [3]int{4, 8, 16} {
		sum := 0.0
		windows := n - width + 1
		for i := range windows {
			var mask uint16
			for _, b := range buckets[i : i+width] {
				mask |= 1 << b
			}
			sum += float64(bits.OnesCount16(mask)) / float64(width)
		}
		out = append(out, sum/float64(windows))
	}
	return out
}

func fpSignum(x int) int {
	if x > 0 {
		return 1
	}
	if x < 0 {
		return -1
	}
	return 0
}

func fpPositionalDecision(nums []uint32, head *fpPositionalHead) []float64 {
	counts := fpCountNumbers(nums)
	parts := [4][]float64{
		fpHellingerFeature(&counts),
		fpOrderedBlockFeature(nums),
		fpPositionKernel(nums),
		fpSequenceFeatures(nums),
	}
	x := make([]float64, 0, len(parts[0])+len(parts[1])+len(parts[2])+len(parts[3]))
	for j, block := range parts {
		p := head.params[j]
		scaled := make([]float64, len(block))
		for i, v := range block {
			scaled[i] = (v - p.mean[i]) / p.scale[i]
		}
		length := math.Max(math.Sqrt(fpDot(scaled, scaled)), fpEps)
		w := math.Sqrt(fpPositionalWeights[j])
		for _, v := range scaled {
			x = append(x, (v/length)*w)
		}
	}
	out := make([]float64, len(head.weights))
	for k, row := range head.weights {
		out[k] = fpDot(row, x) + head.bias[k]
	}
	return out
}

func fpRankSharedNumbers(samples [][]uint32, ranker *fpRanker) ([]float64, error) {
	full := make([][2][]float64, len(samples))
	ax := make([][]float64, len(samples))
	lda := make([][]float64, len(samples))
	baseRows := make([][]float64, len(samples))
	posRows := make([][]float64, len(samples))
	for i, nums := range samples {
		full[i] = fpBlocks(nums)
		ax[i] = fpTransformBlocks(full[i], ranker.fullParams)
		headLen := min(len(nums), 128)
		hx := fpTransformBlocks(fpBlocks(nums[:headLen]), ranker.headParams)
		scores := make([]float64, len(ranker.ldaWeights))
		for j, row := range ranker.ldaWeights {
			scores[j] = fpDot(row, hx) + ranker.ldaBias[j]
		}
		lda[i] = fpZScore(scores)
		baseRows[i] = fpBaseline(full[i], ranker)
		posRows[i] = fpZScore(fpPositionalDecision(nums, &ranker.positional))
	}
	l := fpZScore(fpColumnMean(lda))
	nearRaw := make([]float64, len(ranker.references))
	for idx, refs := range ranker.references {
		negDists := make([]float64, len(ax))
		for i, x := range ax {
			negDists[i] = -fpNearest(x, refs, ranker.referenceNorms[idx])
		}
		nearRaw[idx] = fpMedian(negDists)
	}
	near := fpZScore(nearRaw)
	base := fpZScore(fpColumnMean(baseRows))
	freqRaw := make([]float64, len(l))
	for i := range l {
		freqRaw[i] = 0.5*l[i] + 0.25*near[i] + 0.25*base[i]
	}
	frequency := fpZScore(freqRaw)
	positional := fpZScore(fpColumnMean(posRows))
	ranking := make([]float64, len(frequency))
	for i := range frequency {
		v := ranker.blendFrequency*frequency[i] + ranker.blendPositional*positional[i]
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, errors.New("fingerprint ranking produced non-finite value")
		}
		ranking[i] = v
	}
	return ranking, nil
}

func fpCalibrateRanking(ranking []float64, tau float64) []float64 {
	maxLogit := math.Inf(-1)
	logits := make([]float64, len(ranking))
	for i, s := range ranking {
		logits[i] = tau * s
		if logits[i] > maxLogit {
			maxLogit = logits[i]
		}
	}
	weights := make([]float64, len(ranking))
	sum := 0.0
	for i, l := range logits {
		weights[i] = math.Exp(l - maxLogit)
		sum += weights[i]
	}
	for i := range weights {
		weights[i] /= sum
	}
	return weights
}

func fpAbsDiff(a, b uint32) uint32 {
	if a >= b {
		return a - b
	}
	return b - a
}

func fpNearbyPairShare(nums []uint32) float64 {
	closeHits, pairs := 0, 0
	for lag := 1; lag <= 3; lag++ {
		for i := lag; i < len(nums); i++ {
			if fpAbsDiff(nums[i], nums[i-lag]) <= 20 {
				closeHits++
			}
			pairs++
		}
	}
	if pairs == 0 {
		return 0
	}
	return float64(closeHits) / float64(pairs)
}

func fpSequenceModelLike(seqs [][]uint32) bool {
	autocorrs := make([]float64, 0, len(seqs))
	smallSteps := make([]float64, 0, len(seqs))
	nearby := make([]float64, 0, len(seqs))
	for _, seq := range seqs {
		if len(seq) < 2 {
			continue
		}
		sum := 0.0
		for _, v := range seq {
			sum += float64(v)
		}
		m := sum / float64(len(seq))
		varSum := 0.0
		for _, v := range seq {
			d := float64(v) - m
			varSum += d * d
		}
		variance := varSum / float64(len(seq))
		ac := 1.0
		if variance != 0 {
			cov := 0.0
			for i := range len(seq) - 1 {
				cov += (float64(seq[i+1]) - m) * (float64(seq[i]) - m)
			}
			ac = (cov / float64(len(seq)-1)) / variance
		}
		smallHits := 0
		for i := range len(seq) - 1 {
			if fpAbsDiff(seq[i+1], seq[i]) <= 20 {
				smallHits++
			}
		}
		autocorrs = append(autocorrs, ac)
		smallSteps = append(smallSteps, float64(smallHits)/float64(len(seq)-1))
		nearby = append(nearby, fpNearbyPairShare(seq))
	}
	if len(autocorrs) == 0 {
		return false
	}
	return fpMedian(autocorrs) <= fpSeqLimitAutocorr ||
		fpMedian(smallSteps) <= fpSeqLimitSmall ||
		fpMedian(nearby) <= fpSeqLimitNearby
}

func analyzeFPOutputs(outputs []fpOutputSample, allowPartial bool) (fpAnalysis, error) {
	det, err := fpActiveDetector()
	if err != nil {
		return fpAnalysis{}, err
	}
	var accepted [][]uint32
	for _, out := range outputs {
		nums := parseFPNumbers(out.text)
		minimum := fpMinNumbersForExpected(out.expectedCount)
		if len(nums) >= minimum {
			if out.expectedCount > 0 && len(nums) > out.expectedCount {
				nums = nums[:out.expectedCount]
			}
			accepted = append(accepted, nums)
		}
	}
	used := len(accepted)
	if used == 0 {
		return fpAnalysis{decision: "unscorable", usedOutputs: 0}, nil
	}
	if !fpSequenceModelLike(accepted) {
		return fpAnalysis{decision: "not_model", usedOutputs: used}, nil
	}
	isPartial := used < fpSampleCount
	if isPartial && !allowPartial {
		return fpAnalysis{decision: "unscorable", usedOutputs: used}, nil
	}
	ranking, err := fpRankSharedNumbers(accepted, &det.ranker)
	if err != nil {
		return fpAnalysis{}, err
	}
	var probs []float64
	if used == fpSampleCount && det.hasCal {
		probs = fpCalibrateRanking(ranking, det.calTau)
	}
	order := make([]int, len(det.models))
	for i := range order {
		order[i] = i
	}
	slices.SortFunc(order, func(a, b int) int {
		return cmp.Compare(ranking[b], ranking[a])
	})
	results := make([]fpModelScore, len(order))
	for i, idx := range order {
		ms := fpModelScore{
			model:       det.models[idx].ID,
			displayName: det.models[idx].DisplayName,
			score:       ranking[idx],
		}
		if probs != nil {
			ms.probability = probs[idx]
			ms.hasProb = true
		}
		results[i] = ms
	}
	dec := "scored"
	if isPartial {
		dec = "partial"
	}
	return fpAnalysis{decision: dec, usedOutputs: used, results: results}, nil
}

func fpIsModelInBank(modelID string, models []fpBankModelMeta) bool {
	norm := normalizeCodexModel(modelID)
	if norm == "" {
		return false
	}
	for _, m := range models {
		bankID := strings.ToLower(strings.TrimSpace(m.ID))
		if bankID == norm || ((norm == "gpt-6.1-sol" || norm == "gpt-6-astra") && bankID == "gpt-6-astra") {
			return true
		}
	}
	return false
}

func fpIsLowerTierTag(normID, displayLower string) bool {
	for _, kw := range []string{"5.", "luna", "4o", "mini", "nano"} {
		if strings.Contains(normID, kw) || strings.Contains(displayLower, kw) {
			return true
		}
	}
	return false
}

func fpIsModelDegraded(targetModel, detectedID, detectedDisplay string) bool {
	target := normalizeCodexModel(targetModel)
	id := normalizeCodexModel(detectedID)
	display := strings.ToLower(strings.TrimSpace(detectedDisplay))
	targetLower := fpIsLowerTierTag(target, target)
	badDisplay := !targetLower && (strings.Contains(display, "5.") || strings.Contains(display, "luna"))
	if strings.Contains(target, "6.1-sol") || strings.Contains(target, "gpt-6-astra") {
		switch id {
		case "gpt-6-astra", "gpt-6.1-sol", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra":
			return badDisplay
		default:
			return true
		}
	}
	return id != target || badDisplay
}

// fpEvaluateDegradation returns (degraded, known). Out-of-bank targets only
// return degraded=true when an unmistakable lower-tier model is matched.
func fpEvaluateDegradation(targetModel, detectedID, detectedDisplay string, inBank bool) (degraded, known bool) {
	if inBank {
		return fpIsModelDegraded(targetModel, detectedID, detectedDisplay), true
	}
	target := normalizeCodexModel(targetModel)
	id := normalizeCodexModel(detectedID)
	display := strings.ToLower(strings.TrimSpace(detectedDisplay))
	if !fpIsLowerTierTag(target, target) && fpIsLowerTierTag(id, display) {
		return true, true
	}
	return false, false
}

func fpVerdictConfident(top fpModelScore, runnerUp *fpModelScore) bool {
	hasMargin := runnerUp != nil
	margin := 0.0
	if hasMargin {
		margin = top.score - runnerUp.score
	}
	if top.hasProb {
		return top.probability >= fpDegradedMinConf && (!hasMargin || margin >= fpDegradedMinMarginCal)
	}
	return hasMargin && margin >= fpDegradedMinMarginRaw
}

func fpNormalUncertain(targetModel string, top fpModelScore, runnerUp *fpModelScore, mixed bool) bool {
	if mixed {
		return true
	}
	if top.hasProb && top.probability < fpNormalMinConf {
		return true
	}
	if runnerUp != nil && fpIsModelDegraded(targetModel, runnerUp.model, runnerUp.displayName) {
		if top.score-runnerUp.score < fpNormalMinMarginDegr {
			return true
		}
	}
	return false
}

func fpDetectMixedRouting(targetModel string, outputs []fpOutputSample, inBank bool) bool {
	det, err := fpActiveDetector()
	if err != nil {
		return false
	}
	var accepted [][]uint32
	for _, out := range outputs {
		nums := parseFPNumbers(out.text)
		minimum := fpMinNumbersForExpected(out.expectedCount)
		if len(nums) >= minimum {
			if out.expectedCount > 0 && len(nums) > out.expectedCount {
				nums = nums[:out.expectedCount]
			}
			accepted = append(accepted, nums)
		}
	}
	if len(accepted) < 2 {
		return false
	}
	strongDegraded, normal := 0, 0
	for _, seq := range accepted {
		if !fpSequenceModelLike([][]uint32{seq}) {
			continue
		}
		ranking, err := fpRankSharedNumbers([][]uint32{seq}, &det.ranker)
		if err != nil || len(ranking) < 2 {
			continue
		}
		bestIdx, secondIdx := 0, 1
		if ranking[secondIdx] > ranking[bestIdx] {
			bestIdx, secondIdx = secondIdx, bestIdx
		}
		for i := 2; i < len(ranking); i++ {
			if ranking[i] > ranking[bestIdx] {
				secondIdx = bestIdx
				bestIdx = i
			} else if ranking[i] > ranking[secondIdx] {
				secondIdx = i
			}
		}
		topMeta := det.models[bestIdx]
		topScore := ranking[bestIdx]
		margin := topScore - ranking[secondIdx]
		degraded, known := fpEvaluateDegradation(targetModel, topMeta.ID, topMeta.DisplayName, inBank)
		if !known {
			continue
		}
		if degraded {
			idNorm := normalizeCodexModel(topMeta.ID)
			dispLower := strings.ToLower(topMeta.DisplayName)
			strong := topScore >= fpMixedMinScore && margin >= fpMixedMinMargin
			if fpIsLowerTierTag(idNorm, dispLower) {
				strong = topScore >= fpMixedLowTierMinScore && margin >= fpMixedLowTierMinMargin
			}
			if strong {
				strongDegraded++
			}
		} else {
			normal++
		}
	}
	return strongDegraded >= 1 && normal >= 1
}

func fpEarlyAcceptTwoSamples(targetModel string, outputs []fpOutputSample) bool {
	if len(outputs) != fpFastPathMinSamples {
		return false
	}
	for _, out := range outputs {
		if strings.TrimSpace(out.text) == "" {
			return false
		}
	}
	det, err := fpActiveDetector()
	if err != nil || !fpIsModelInBank(targetModel, det.models) {
		return false
	}
	analysis, err := analyzeFPOutputs(outputs, true)
	if err != nil || analysis.usedOutputs != fpFastPathMinSamples || len(analysis.results) < 2 {
		return false
	}
	if fpDetectMixedRouting(targetModel, outputs, true) {
		return false
	}
	top, ru := analysis.results[0], analysis.results[1]
	if top.score < fpFastPathMinScore || top.score-ru.score < fpFastPathMinMargin {
		return false
	}
	if !fpIsModelDegraded(targetModel, top.model, top.displayName) {
		return true
	}
	return fpIsLowerTierTag(normalizeCodexModel(top.model), strings.ToLower(top.displayName))
}

func fpRandInt(bound int) int {
	if bound <= 1 {
		return 0
	}
	n, err := rand.Int(rand.Reader, big.NewInt(int64(bound)))
	if err != nil {
		return int(time.Now().UnixNano()%int64(bound)+int64(bound)) % bound
	}
	return int(n.Int64())
}

func generateFPChallenges(count int) []fpChallengeSpec {
	lengths := make([]int, 0, 41)
	for l := 292; l <= 332; l++ {
		lengths = append(lengths, l)
	}
	out := make([]fpChallengeSpec, 0, count)
	for range count {
		idx := fpRandInt(len(lengths))
		expected := lengths[idx]
		lengths[idx] = lengths[len(lengths)-1]
		lengths = lengths[:len(lengths)-1]
		lang := fpChallengeLangs[fpRandInt(len(fpChallengeLangs))]
		opening := lang.openings[fpRandInt(len(lang.openings))]
		action := lang.actions[fpRandInt(len(lang.actions))]
		req := lang.requestPrefix + action + lang.requestMiddle + strconv.Itoa(expected) + lang.requestSuffix
		ending := lang.endings[fpRandInt(len(lang.endings))]
		sep := lang.separators[fpRandInt(len(lang.separators))]
		parts := []string{opening, req, lang.rules, ending, sep, lang.start}
		out = append(out, fpChallengeSpec{
			expectedCount: expected,
			prompt:        strings.Join(parts, lang.space),
		})
	}
	return out
}

func fpShortModelTag(model string) string {
	trimmed := strings.TrimSpace(model)
	if trimmed == "" {
		return ""
	}
	low := strings.ToLower(trimmed)
	if low == "gpt-6-astra/6.1-sol" || low == "6-astra/6.1-sol" {
		return "6.1sol"
	}
	stripped := strings.TrimPrefix(strings.TrimPrefix(trimmed, "gpt-"), "GPT-")
	if ver, rest, ok := strings.Cut(stripped, "-"); ok && ver != "" && rest != "" {
		allVer := true
		for i := range len(ver) {
			if (ver[i] < '0' || ver[i] > '9') && ver[i] != '.' {
				allVer = false
				break
			}
		}
		if allVer && ((rest[0] >= 'a' && rest[0] <= 'z') || (rest[0] >= 'A' && rest[0] <= 'Z')) {
			return ver + rest
		}
	}
	return stripped
}

// codexFingerprintCall runs one pinned low-effort Chat Completions sample
// through the gateway as CheckAgent with no max_tokens cap so the 292..332
// integer list completes cleanly.
func (s *Server) codexFingerprintCall(ctx context.Context, ref, prompt, pin string) (RelayPart, *usage.Record, int) {
	var p RelayPart
	body := map[string]any{
		"model":            ref,
		"stream":           true,
		"reasoning_effort": fpProbeEffort,
		"messages":         []map[string]string{{"role": "user", "content": prompt}},
	}
	b, _ := json.Marshal(body)
	tap := &relayTap{}
	ctx = context.WithValue(ctx, relayTapKey{}, tap)
	req := httptest.NewRequestWithContext(ctx, http.MethodPost, URL()+"/v1/chat/completions", bytes.NewReader(b))
	req.RemoteAddr = "127.0.0.1:0"
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+TokenFor(CheckAgent))
	if pin != "" {
		req.Header.Set(AccountHeader, pin)
	}
	start := time.Now()
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)
	p.Millis = time.Since(start).Milliseconds()
	p.Status = rec.Code
	if rec.Code != http.StatusOK {
		p.Error = provider.APIError(rec.Body.Bytes(), http.StatusText(rec.Code))
	} else {
		text, calls, msg := readChatStream(rec.Body.Bytes())
		p.Got = text
		if len(calls) > 0 {
			p.Got = strings.Join(calls, " ")
		}
		switch {
		case msg != "":
			p.Error = msg
		case p.Got == "":
			p.Error = "the answer was empty"
		default:
			p.OK = true
		}
	}
	tap.mu.Lock()
	recs := tap.recs
	tap.mu.Unlock()
	p.Tries = len(recs)
	var answered *usage.Record
	for _, r := range recs {
		if r.Failed() || r.Status >= 400 {
			continue
		}
		rc := r
		answered = &rc
		p.By = r.Provider
		if r.Served != "" {
			p.Served = r.Served
		}
		p.Input, p.Output = r.Input+r.CacheRead+r.CacheWrite, r.Output
		p.TTFT = r.TTFT
	}
	return p, answered, rec.Code
}

func (s *Server) runFPSampleWithRetry(ctx context.Context, model, pin, wantUser string, ch fpChallengeSpec) (text, served string, hardMismatch, transient bool, ttft int64, ms int64, reas, outTok int, errMsg string) {
	minimum := fpMinNumbersForExpected(ch.expectedCount)
	fallbacks := codexDegradationFallbacks()
	for retry := 0; retry <= fpInvalidSampleRetries; retry++ {
		sctx, cancel := context.WithTimeout(ctx, fpSampleTimeout)
		part, rec, status := s.codexFingerprintCall(sctx, "codex/"+model, ch.prompt, pin)
		cancel()
		ms = part.Millis
		if ctx.Err() != nil || isTransientProbeStatus(status, part.Error) {
			return "", "", false, true, 0, ms, 0, 0, cmp.Or(part.Error, http.StatusText(status))
		}
		if rec == nil || !strings.EqualFold(rec.ProviderAccount, wantUser) {
			return "", "", false, true, 0, ms, 0, 0, cmp.Or(part.Error, "pinned account did not answer")
		}
		served = cmp.Or(rec.Served, part.Served)
		if served != "" && isCodexModelDegraded(model, served, fallbacks) {
			return "", served, true, false, rec.TTFT, ms, rec.Reasoning, rec.Output, fmt.Sprintf("probe requested %s, upstream served %s", model, served)
		}
		ttft, reas, outTok = rec.TTFT, rec.Reasoning, rec.Output
		if part.OK && len(parseFPNumbers(part.Got)) >= minimum {
			return part.Got, served, false, false, ttft, ms, reas, outTok, ""
		}
		if !part.OK && isTransientProbeError(part.Error) {
			return "", served, false, true, ttft, ms, reas, outTok, part.Error
		}
		errMsg = cmp.Or(part.Error, "insufficient valid numbers in fingerprint reply")
		text = part.Got
		if retry < fpInvalidSampleRetries {
			t := time.NewTimer(fpInvalidRetryDelay)
			select {
			case <-ctx.Done():
				t.Stop()
				return "", served, false, true, ttft, ms, reas, outTok, ctx.Err().Error()
			case <-t.C:
			}
		}
	}
	return text, served, false, false, ttft, ms, reas, outTok, errMsg
}

// probeCodexFingerprint runs the lmfpd numerical-preference fingerprint probe
// on a single pinned Codex account. Background callers pass serialize=true to
// stagger requests gently; manual UI checks pass serialize=false to run the
// first 2 samples in parallel.
func (s *Server) probeCodexFingerprint(ctx context.Context, model, pin, wantUser string, serialize bool) fpProbeVerdict {
	start := time.Now()
	maxSamples := fpSampleCount + fpExtraSampleCount
	challenges := generateFPChallenges(maxSamples)
	var outputs []fpOutputSample
	var ttfts []int64
	var lastErr, served string
	var totalReas, totalOut int
	var transientHits int

	addSample := func(ch fpChallengeSpec, text, srv string, ttft int64, reas, outTok int, errMsg string, trans bool) {
		if srv != "" {
			served = srv
		}
		if ttft > 0 {
			ttfts = append(ttfts, ttft)
		}
		totalReas += reas
		totalOut += outTok
		if errMsg != "" {
			lastErr = errMsg
		}
		if trans {
			transientHits++
		}
		outputs = append(outputs, fpOutputSample{text: text, expectedCount: ch.expectedCount})
	}
	avgTTFT := func() int64 {
		if len(ttfts) == 0 {
			return 0
		}
		sum := int64(0)
		for _, v := range ttfts {
			sum += v
		}
		return sum / int64(len(ttfts))
	}
	hard := func(srv, errMsg string) fpProbeVerdict {
		return fpProbeVerdict{
			TargetModel:     model,
			DetectedModel:   srv,
			DetectedModelID: normalizeCodexModel(srv),
			Confidence:      1.0,
			HasConfidence:   true,
			HardMismatch:    true,
			Degraded:        true,
			TotalSamples:    max(len(outputs), 1),
			AvgTTFT:         avgTTFT(),
			Millis:          time.Since(start).Milliseconds(),
			Served:          srv,
			Reasoning:       totalReas,
			Output:          totalOut,
			Error:           errMsg,
		}
	}

	if serialize {
		for i := range fpFastPathMinSamples {
			if i > 0 {
				delay := fpSampleStaggerMin + time.Duration(fpRandInt(int(fpSampleStaggerSpan)+1))
				timer := time.NewTimer(delay)
				select {
				case <-ctx.Done():
					timer.Stop()
					return fpProbeVerdict{TargetModel: model, Transient: true, Millis: time.Since(start).Milliseconds(), Error: ctx.Err().Error()}
				case <-timer.C:
				}
			}
			text, srv, hm, trans, ttft, _, reas, outTok, errMsg := s.runFPSampleWithRetry(ctx, model, pin, wantUser, challenges[i])
			addSample(challenges[i], text, srv, ttft, reas, outTok, errMsg, trans)
			if hm {
				return hard(srv, errMsg)
			}
			if trans && i == 0 {
				return fpProbeVerdict{TargetModel: model, Transient: true, TotalSamples: 1, Millis: time.Since(start).Milliseconds(), Error: errMsg}
			}
		}
	} else {
		type res struct {
			text, srv    string
			hm, trans    bool
			ttft         int64
			reas, outTok int
			errMsg       string
		}
		pair := make([]res, 2)
		var wg sync.WaitGroup
		for i := range 2 {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				t, srv, hm, tr, ttft, _, r, o, e := s.runFPSampleWithRetry(ctx, model, pin, wantUser, challenges[idx])
				pair[idx] = res{t, srv, hm, tr, ttft, r, o, e}
			}(i)
		}
		wg.Wait()
		for i := range 2 {
			addSample(challenges[i], pair[i].text, pair[i].srv, pair[i].ttft, pair[i].reas, pair[i].outTok, pair[i].errMsg, pair[i].trans)
			if pair[i].hm {
				return hard(pair[i].srv, pair[i].errMsg)
			}
		}
		if transientHits == 2 {
			return fpProbeVerdict{TargetModel: model, Transient: true, TotalSamples: 2, Millis: time.Since(start).Milliseconds(), Error: lastErr}
		}
	}

	early := transientHits == 0 && lastErr == "" && fpEarlyAcceptTwoSamples(model, outputs)
	det, detErr := fpActiveDetector()
	if detErr != nil {
		return fpProbeVerdict{TargetModel: model, Transient: true, TotalSamples: len(outputs), Millis: time.Since(start).Milliseconds(), Error: detErr.Error()}
	}
	inBank := fpIsModelInBank(model, det.models)
	fallbacks := codexDegradationFallbacks()

	collect := func(idx int) (stop bool, hardRes *fpProbeVerdict) {
		ch := challenges[idx]
		if serialize {
			delay := fpSampleStaggerMin + time.Duration(fpRandInt(int(fpSampleStaggerSpan)+1))
			timer := time.NewTimer(delay)
			select {
			case <-ctx.Done():
				timer.Stop()
				return true, nil
			case <-timer.C:
			}
		}
		text, srv, hm, trans, ttft, _, reas, outTok, errMsg := s.runFPSampleWithRetry(ctx, model, pin, wantUser, ch)
		addSample(ch, text, srv, ttft, reas, outTok, errMsg, trans)
		if hm {
			h := hard(srv, errMsg)
			return true, &h
		}
		if trans {
			return false, nil
		}
		if len(outputs) > fpSampleCount {
			if a, err := analyzeFPOutputs(outputs, true); err == nil && a.usedOutputs >= fpSampleCount && len(a.results) > 0 {
				top := a.results[0]
				var ru *fpModelScore
				if len(a.results) > 1 {
					ru = &a.results[1]
				}
				mixed := fpDetectMixedRouting(model, outputs, inBank)
				degr, known := fpEvaluateDegradation(model, top.model, top.displayName, inBank)
				if !known || (degr && fpVerdictConfident(top, ru)) || (!degr && !fpNormalUncertain(model, top, ru, mixed)) {
					return true, nil
				}
			}
		}
		return false, nil
	}

	if !early {
		if _, hr := collect(2); hr != nil {
			return *hr
		}
		// Check if 3 samples already settle the verdict; otherwise gather up to 2 extra samples.
		needExtra := true
		if a, err := analyzeFPOutputs(outputs, true); err == nil && a.usedOutputs >= fpSampleCount && len(a.results) > 0 {
			top := a.results[0]
			var ru *fpModelScore
			if len(a.results) > 1 {
				ru = &a.results[1]
			}
			mixed := fpDetectMixedRouting(model, outputs, inBank)
			degr, known := fpEvaluateDegradation(model, top.model, top.displayName, inBank)
			if !known || (degr && fpVerdictConfident(top, ru)) || (!degr && !fpNormalUncertain(model, top, ru, mixed)) {
				needExtra = false
			}
		}
		if needExtra {
			for idx := fpSampleCount; idx < maxSamples; idx++ {
				stop, hr := collect(idx)
				if hr != nil {
					return *hr
				}
				if stop {
					break
				}
			}
		}
	}

	mixed := fpDetectMixedRouting(model, outputs, inBank)
	analysis, err := analyzeFPOutputs(outputs, true)
	if err != nil {
		return fpProbeVerdict{TargetModel: model, Transient: true, TotalSamples: len(outputs), AvgTTFT: avgTTFT(), Millis: time.Since(start).Milliseconds(), Error: err.Error()}
	}
	if len(analysis.results) == 0 {
		msg := lastErr
		if msg == "" {
			if analysis.decision == "not_model" {
				msg = "fingerprint number distribution did not resemble an LLM"
			} else {
				msg = "insufficient valid fingerprint samples"
			}
		}
		return fpProbeVerdict{
			TargetModel:  model,
			Transient:    true,
			ValidSamples: analysis.usedOutputs,
			TotalSamples: max(len(outputs), 1),
			AvgTTFT:      avgTTFT(),
			Millis:       time.Since(start).Milliseconds(),
			Served:       served,
			Reasoning:    totalReas,
			Output:       totalOut,
			Error:        msg,
		}
	}

	top := analysis.results[0]
	var ru *fpModelScore
	var runnerName string
	margin := 0.0
	if len(analysis.results) > 1 {
		ru = &analysis.results[1]
		runnerName = ru.displayName
		margin = top.score - ru.score
	}
	// Require at least fpFastPathMinSamples (2) valid outputs before declaring a
	// confident downgrade or healthy recovery: a single surviving sample after
	// timeouts stays Uncertain so it neither escalates cold storage nor falsely
	// clears a degraded account.
	enoughSamples := analysis.usedOutputs >= fpFastPathMinSamples
	confident := enoughSamples && fpVerdictConfident(top, ru)
	degr, known := fpEvaluateDegradation(model, top.model, top.displayName, inBank)
	// Honor user's configured degradation allowlist.
	if degr {
		for _, allow := range fallbacks {
			if normalizeCodexModel(allow) == normalizeCodexModel(top.model) {
				degr = false
				break
			}
		}
	}
	out := fpProbeVerdict{
		TargetModel:     model,
		DetectedModel:   top.displayName,
		DetectedModelID: top.model,
		Confidence:      top.probability,
		HasConfidence:   top.hasProb,
		Score:           top.score,
		Margin:          margin,
		RunnerUpModel:   runnerName,
		MixedRouting:    mixed,
		ValidSamples:    analysis.usedOutputs,
		TotalSamples:    max(len(outputs), 1),
		AvgTTFT:         avgTTFT(),
		Millis:          time.Since(start).Milliseconds(),
		Served:          served,
		Reasoning:       totalReas,
		Output:          totalOut,
	}
	switch {
	case !known || !enoughSamples:
		out.Uncertain = true
	case degr:
		out.Degraded = confident
		out.Uncertain = !confident
	default:
		out.Uncertain = fpNormalUncertain(model, top, ru, mixed)
	}
	return out
}

// keepFPBankUpdated periodically fetches newer lmfpd-data detector banks from
// public mirrors and swaps them in atomically once SHA-256 verified.
func keepFPBankUpdated(ctx context.Context) {
	if testing.Testing() {
		return
	}
	grace := time.NewTimer(fpBankStartupDelay)
	select {
	case <-ctx.Done():
		grace.Stop()
		return
	case <-grace.C:
	}
	refreshFPBank(ctx)
	tick := time.NewTicker(fpBankRefreshInterval)
	defer tick.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
			refreshFPBank(ctx)
		}
	}
}

func refreshFPBank(ctx context.Context) {
	if !fpRefreshMu.TryLock() {
		return
	}
	defer fpRefreshMu.Unlock()
	cur, err := fpActiveDetector()
	if err != nil {
		return
	}
	client := &http.Client{Timeout: fpBankChunkTimeout}
	for _, mirror := range fpBankMirrors {
		if ctx.Err() != nil {
			return
		}
		updated, err := tryRefreshFPBankFromMirror(ctx, client, mirror, cur)
		if err != nil {
			continue
		}
		if updated != nil {
			fpDetectorMu.Lock()
			fpDetectorLoaded = updated
			fpDetectorErr = nil
			fpDetectorInit = true
			fpDetectorMu.Unlock()
			log.Printf("codex fingerprint: updated bank from %s built_at=%s models=%d", mirror, updated.builtAt, len(updated.models))
			return
		}
		return // mirror confirmed current or newer already loaded
	}
}

func tryRefreshFPBankFromMirror(ctx context.Context, client *http.Client, mirror string, cur *fpLoadedDetector) (*fpLoadedDetector, error) {
	bctx, cancel := context.WithTimeout(ctx, fpBankBundleTimeout)
	bundleBytes, err := fpDownloadBounded(bctx, client, mirror+"bundle.json", fpBankMaxBundleBytes)
	cancel()
	if err != nil {
		return nil, err
	}
	var manifest fpRemoteManifest
	if json.Unmarshal(bundleBytes, &manifest) != nil || manifest.Schema != fpDataSchema || manifest.DetectorSchema != fpDetectorSchema {
		return nil, errors.New("incompatible fingerprint manifest")
	}
	entry, ok := manifest.Files["shared_detector.bin"]
	if !ok || len(entry.Parts) == 0 {
		return nil, errors.New("manifest missing shared_detector.bin")
	}
	if strings.EqualFold(entry.SHA256, cur.detectorSHA256) || compareFPBuiltAt(manifest.BuiltAt, cur.builtAt) < 0 {
		return nil, nil
	}
	var compressed []byte
	for _, part := range entry.Parts {
		if !fpSafeChunkName(part) {
			return nil, errors.New("unsafe fingerprint chunk name")
		}
		rem := fpBankMaxCompressed - len(compressed)
		if rem <= 0 {
			return nil, errors.New("fingerprint chunks exceed limit")
		}
		cctx, ccancel := context.WithTimeout(ctx, fpBankChunkTimeout)
		chunk, err := fpDownloadBounded(cctx, client, mirror+"chunks/"+part, rem)
		ccancel()
		if err != nil {
			return nil, err
		}
		compressed = append(compressed, chunk...)
	}
	dec, err := zstd.NewReader(bytes.NewReader(compressed))
	if err != nil {
		return nil, err
	}
	detBytes, err := io.ReadAll(io.LimitReader(dec, fpBankMaxDetectorBytes+1))
	dec.Close()
	if err != nil || len(detBytes) > fpBankMaxDetectorBytes {
		return nil, errors.New("fingerprint decompression failed or too large")
	}
	if !strings.EqualFold(fpSHA256Hex(detBytes), entry.SHA256) {
		return nil, errors.New("fingerprint SHA-256 mismatch")
	}
	loaded, err := decodeFPDetector(bundleBytes, detBytes, "remote")
	if err != nil {
		return nil, err
	}
	_ = writeFPBankCache(bundleBytes, detBytes)
	return loaded, nil
}

func fpSafeChunkName(part string) bool {
	if part == "" || len(part) > 256 || strings.Contains(part, "..") {
		return false
	}
	for i := range len(part) {
		c := part[i]
		ok := (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-'
		if !ok {
			return false
		}
	}
	return true
}

func fpDownloadBounded(ctx context.Context, client *http.Client, url string, maxBytes int) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	res, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("HTTP %d", res.StatusCode)
	}
	b, err := io.ReadAll(io.LimitReader(res.Body, int64(maxBytes)+1))
	if err != nil {
		return nil, err
	}
	if len(b) > maxBytes {
		return nil, errors.New("response exceeds size limit")
	}
	return b, nil
}
