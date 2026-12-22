package gateway

import (
	"bytes"
	"cmp"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/CleoCheng/magpie/internal/settings"
	"github.com/CleoCheng/magpie/internal/steady"
	"github.com/tidwall/gjson"
)

// Anti-degradation sentinel, real-time opening downgrade preflight, and
// closed-loop cold-storage recovery gate for ChatGPT/Codex accounts.
//
// Three defenses work together:
//  1. Opening preflight (in holdWriter.scan / whole check): intercepts
//     hard response.model downgrades before a single content byte reaches the
//     client, aborts the upstream HTTP SSE or WebSocket stream, banishes
//     the account into persisted cold storage, and transparently fails over
//     to the next healthy account.
//  2. Zero-probe passive soft-degradation sentinel: monitors every completed
//     Codex turn's reasoning_tokens against sliding per-account (window 24)
//     and pool-wide (window 48) healthy heavy-effort medians. Detects extreme
//     reasoning collapse (3 strikes -> immediate traffic switch + suspect
//     verify), effort-tier routing split relapse, and soft/long-context
//     reasoning budget collapse (4 strikes -> persisted cold storage +
//     confirm verify).
//  3. Persisted cold storage & recovery admission gate: degraded accounts sit
//     in escalating cold storage ([2h, 3h, 4h, 6h]) saved to
//     codex-sentinel.json so restarts never release them. Once cold storage
//     expires, the account enters pending_recovery and stays out of live
//     traffic until a low-frequency staggered background recovery probe
//     passes (strictly respecting enabled status, non-resting status, and
//     5h >= 20% remaining quota floor).

const failDegraded = "degraded"

// codexOverloadBreakerAccounts caps how many distinct Codex accounts a single
// request may try after consecutive 529 / server_is_overloaded failures on the
// same model before halting pool sweep and moving on to cross-provider
// fallbacks (or returning the error). A var so tests can tune it.
var codexOverloadBreakerAccounts = 3

const (
	sentinelAlertModelMismatch          = "model_mismatch"
	sentinelAlertFingerprintMismatch    = "fingerprint_mismatch"
	sentinelAlertLowReasoning           = "low_reasoning"
	sentinelAlertEffortMismatch         = "effort_mismatch"
	sentinelAlertSoftDegraded           = "soft_degraded"
	sentinelAlertLongContextSoftDegrade = "long_context_soft_degraded"
)

const (
	codexProbeSuspect  = "suspect"
	codexProbeConfirm  = "confirm"
	codexProbeRecovery = "recovery"
)

const (
	codexSentinelFileVersion = 1

	// Non-overlapping thresholds calibrated from real multi-turn Codex coding
	// logs (tool calls routinely use 0..60 reasoning tokens on short/medium
	// outputs while hard planning turns use 200..2100+).
	// Invariant: sentinelSoftDropMaxCeil (64) < sentinelBaselineHealthyMin (128),
	// so no turn can simultaneously enter the healthy baseline and accrue a soft strike.
	sentinelLowReasoningThreshold = 16
	sentinelLowReasoningMinIn     = 800
	sentinelLowReasoningMinOut    = 100
	sentinelLowReasoningMinUncach = 300
	sentinelLowReasoningAltOut    = 200
	sentinelLowReasoningStrikes   = 5

	sentinelSoftMinIn             = 1200
	sentinelSoftMinOut            = 250
	sentinelSoftMinUncached       = 300
	sentinelSoftAltOut            = 350
	sentinelSoftDropStrikes       = 6
	sentinelLongContextTokens     = 32000
	sentinelAccountBaselineWindow = 24
	sentinelPoolBaselineWindow    = 48
	sentinelBaselineMinSamples    = 6
	sentinelBaselineHealthyMin    = 128
	sentinelBaselineMedianFloor   = 240.0
	sentinelSoftDropMinFloor      = 24.0
	sentinelSoftDropMaxCeil       = 64.0
	sentinelSoftDropMedianRatio   = 0.20
	sentinelSoftDropOutputRatio   = 0.12
	sentinelHealthyRecoveryFloor  = 128
	sentinelHealthyRecoveryRatio  = 0.50

	sentinelLowReasoningQuarantine = 3 * time.Minute
	sentinelSoftQuarantine         = 5 * time.Minute
	sentinelEffortMismatchWindow   = 30 * time.Minute
	sentinelAuditCooldown          = 60 * time.Minute
	sentinelProbeMinGap            = 15 * time.Minute
	sentinelUncertainRecheck       = 90 * time.Minute
	sentinelRecoveryTick           = 3 * time.Minute
	sentinelFiveHourFloorPct       = 80.0
	sentinelSevenDayFloorPct       = 95.0
)

var (
	// sentinelColdBackoff is the escalating cold-storage ("冷宫") cooldown
	// ladder applied whenever degradation is confirmed or a recovery probe
	// fails: 2h -> 3h -> 4h -> 6h (capped at 6h so recovered accounts return
	// to the pool promptly instead of sitting out 12-24h).
	sentinelColdBackoff = []time.Duration{
		2 * time.Hour,
		3 * time.Hour,
		4 * time.Hour,
		6 * time.Hour,
	}

	// codexDegradationFallbacksOverride lets settings or tests supply allowed
	// fallback model IDs that should not trigger hard downgrade interception.
	codexDegradationFallbacksMu  sync.RWMutex
	codexDegradationFallbackList []string
)

// SetCodexDegradationFallbacks configures the allowlist of model IDs accepted
// as legitimate fallback targets without triggering downgrade interception.
func SetCodexDegradationFallbacks(models []string) {
	codexDegradationFallbacksMu.Lock()
	defer codexDegradationFallbacksMu.Unlock()
	if len(models) == 0 {
		codexDegradationFallbackList = nil
		return
	}
	out := make([]string, 0, len(models))
	for _, m := range models {
		if m = strings.TrimSpace(m); m != "" {
			out = append(out, m)
		}
	}
	codexDegradationFallbackList = out
}

func codexDegradationFallbacks() []string {
	codexDegradationFallbacksMu.RLock()
	defer codexDegradationFallbacksMu.RUnlock()
	if len(codexDegradationFallbackList) == 0 {
		return nil
	}
	return slices.Clone(codexDegradationFallbackList)
}

// CodexSentinelStatus is the externally observable anti-degradation status of
// one Codex account (returned by CodexSentinelSnapshot and exposed in API/GUI).
type CodexSentinelStatus struct {
	User                 string    `json:"user"`
	State                string    `json:"state,omitempty"` // "healthy" | "warn" | "degraded" | "verifying" | "cold" | "pending_recovery"
	AlertKind            string    `json:"alertKind,omitempty"`
	AlertReason          string    `json:"alertReason,omitempty"`
	Model                string    `json:"model,omitempty"`
	ServedModel          string    `json:"servedModel,omitempty"`
	DetectedModel        string    `json:"detectedModel,omitempty"`
	DetectedModelID      string    `json:"detectedModelId,omitempty"`
	Confidence           float64   `json:"confidence,omitempty"`
	Margin               float64   `json:"margin,omitempty"`
	MixedRouting         bool      `json:"mixedRouting,omitempty"`
	FingerprintUncertain bool      `json:"fingerprintUncertain,omitempty"`
	ProbeSamples         int       `json:"probeSamples,omitempty"`
	LastProbeAt          time.Time `json:"lastProbeAt,omitzero"`
	LastReasoning        int       `json:"lastReasoning,omitempty"`
	MedianReasoning      int       `json:"medianReasoning,omitempty"`
	Samples              int       `json:"samples,omitempty"`
	LastAt               time.Time `json:"lastAt,omitzero"`
	AlertAt              time.Time `json:"alertAt,omitzero"`
	QuarantinedUntil     time.Time `json:"quarantinedUntil,omitzero"`
	Quarantined          bool      `json:"quarantined,omitempty"`
	Cold                 bool      `json:"cold,omitempty"`
	PendingRecovery      bool      `json:"pendingRecovery,omitempty"`
	Verifying            bool      `json:"verifying,omitempty"`
	ColdLevel            int       `json:"coldLevel,omitempty"`
}

// codexSentinelObs carries one completed Codex turn's telemetry into the
// zero-probe passive sentinel.
type codexSentinelObs struct {
	User              string
	RequestedModel    string
	ServedModel       string
	Effort            string
	InputTokens       int
	CachedInputTokens int
	OutputTokens      int
	ReasoningTokens   int
	At                time.Time
}

// codexProbeJob describes one background verification or recovery probe
// claimed from the sentinel engine.
type codexProbeJob struct {
	User             string
	Kind             string // codexProbeSuspect | codexProbeConfirm | codexProbeRecovery
	Model            string
	RequireReasoning bool
	Gen              uint64
}

// codexProbeOutcome captures the verdict of one isolated background probe
// (either an lmfpd fingerprint verification or a hard header mismatch).
type codexProbeOutcome struct {
	Transient       bool
	Uncertain       bool
	Degraded        bool
	HardMismatch    bool
	Model           string
	ServedModel     string
	DetectedModel   string
	DetectedModelID string
	Confidence      float64
	HasConfidence   bool
	Margin          float64
	MixedRouting    bool
	ProbeSamples    int
	Reasoning       int
	Reason          string
}

type codexSentinelAccountState struct {
	user                   string
	quarantinedUntil       time.Time
	cold                   bool
	coldLevel              int
	needsVerify            bool
	verifyKind             string
	verifyModel            string
	verifyRequireReasoning bool
	verifying              bool
	probeGen               uint64
	lastProbeAt            time.Time
	lastHealthyProbeAt     time.Time
	detectedModel          string
	detectedModelID        string
	confidence             float64
	hasConfidence          bool
	margin                 float64
	mixedRouting           bool
	fpUncertain            bool
	probeSamples           int
	alertKind              string
	alertReason            string
	alertModel             string
	alertServed            string
	alertAt                time.Time
	mismatchLevel          int
	lowStrikes             int
	lowLongCtx             int
	lastLowTriggerAt       time.Time
	effortMismatchLevel    int
	softStrikes            int
	softLongCtx            int
	softLevel              int
	lastModel              string
	lastServed             string
	lastEffort             string
	lastReasoning          int
	lastAt                 time.Time
	samples                int
	baselines              map[string][]int // normModel + "\x00" + normEffort -> healthy reasoning samples
}

type codexSentinelDisk struct {
	Version       int                         `json:"version"`
	Accounts      map[string]codexSentinelRec `json:"accounts,omitempty"`
	PoolBaselines map[string][]int            `json:"poolBaselines,omitempty"`
}

type codexSentinelRec struct {
	User                   string           `json:"user"`
	QuarantinedUntil       time.Time        `json:"quarantinedUntil,omitzero"`
	Cold                   bool             `json:"cold,omitempty"`
	ColdLevel              int              `json:"coldLevel,omitempty"`
	NeedsVerify            bool             `json:"needsVerify,omitempty"`
	VerifyKind             string           `json:"verifyKind,omitempty"`
	VerifyModel            string           `json:"verifyModel,omitempty"`
	VerifyRequireReasoning bool             `json:"verifyRequireReasoning,omitempty"`
	LastProbeAt            time.Time        `json:"lastProbeAt,omitzero"`
	LastHealthyProbeAt     time.Time        `json:"lastHealthyProbeAt,omitzero"`
	DetectedModel          string           `json:"detectedModel,omitempty"`
	DetectedModelID        string           `json:"detectedModelId,omitempty"`
	Confidence             float64          `json:"confidence,omitempty"`
	HasConfidence          bool             `json:"hasConfidence,omitempty"`
	Margin                 float64          `json:"margin,omitempty"`
	MixedRouting           bool             `json:"mixedRouting,omitempty"`
	FPUncertain            bool             `json:"fpUncertain,omitempty"`
	ProbeSamples           int              `json:"probeSamples,omitempty"`
	AlertKind              string           `json:"alertKind,omitempty"`
	AlertReason            string           `json:"alertReason,omitempty"`
	AlertModel             string           `json:"alertModel,omitempty"`
	AlertServed            string           `json:"alertServed,omitempty"`
	AlertAt                time.Time        `json:"alertAt,omitzero"`
	MismatchLevel          int              `json:"mismatchLevel,omitempty"`
	EffortMismatchLevel    int              `json:"effortMismatchLevel,omitempty"`
	SoftLevel              int              `json:"softLevel,omitempty"`
	LastModel              string           `json:"lastModel,omitempty"`
	LastServed             string           `json:"lastServed,omitempty"`
	LastEffort             string           `json:"lastEffort,omitempty"`
	LastReasoning          int              `json:"lastReasoning,omitempty"`
	LastAt                 time.Time        `json:"lastAt,omitzero"`
	Samples                int              `json:"samples,omitempty"`
	Baselines              map[string][]int `json:"baselines,omitempty"`
}

type codexSentinelEngine struct {
	saveMu        sync.Mutex // lock order: saveMu -> mu (never inverted)
	mu            sync.Mutex
	accounts      map[string]*codexSentinelAccountState // lower(user) -> state
	poolBaselines map[string][]int                      // normModel + "\x00" + normEffort -> healthy reasoning samples
	persist       func() string
	loadedPath    string
	wakeCh        chan struct{}
}

func codexSentinelPath() string {
	dir := settings.Dir()
	if dir == "" {
		return ""
	}
	return filepath.Join(dir, "codex-sentinel.json")
}

var codexSentinel = newPersistedCodexSentinelEngine(codexSentinelPath)

func newCodexSentinelEngine() *codexSentinelEngine {
	return &codexSentinelEngine{
		accounts:      map[string]*codexSentinelAccountState{},
		poolBaselines: map[string][]int{},
		wakeCh:        make(chan struct{}, 1),
	}
}

func newPersistedCodexSentinelEngine(pathFn func() string) *codexSentinelEngine {
	e := newCodexSentinelEngine()
	e.persist = pathFn
	return e
}

func resetCodexSentinel() {
	p := codexSentinel.persistPath()
	codexSentinel.mu.Lock()
	codexSentinel.accounts = map[string]*codexSentinelAccountState{}
	codexSentinel.poolBaselines = map[string][]int{}
	codexSentinel.loadedPath = p
	codexSentinel.mu.Unlock()
	if p != "" && testing.Testing() {
		_ = os.Remove(p)
	}
}

func (e *codexSentinelEngine) persistPath() string {
	if e.persist == nil {
		return ""
	}
	return e.persist()
}

func (e *codexSentinelEngine) signalWake() {
	if e.wakeCh == nil {
		return
	}
	select {
	case e.wakeCh <- struct{}{}:
	default:
	}
}

func (e *codexSentinelEngine) ensureLoadedLocked() {
	path := e.persistPath()
	if path == "" || e.loadedPath == path {
		return
	}
	e.accounts = map[string]*codexSentinelAccountState{}
	e.poolBaselines = map[string][]int{}
	e.loadedPath = path
	b, err := steady.ReadFile(path)
	if err != nil || len(bytes.TrimSpace(b)) == 0 {
		return
	}
	var disk codexSentinelDisk
	if json.Unmarshal(b, &disk) != nil || disk.Version != codexSentinelFileVersion {
		return
	}
	for k, vals := range disk.PoolBaselines {
		if len(vals) == 0 {
			continue
		}
		if len(vals) > sentinelPoolBaselineWindow {
			vals = vals[len(vals)-sentinelPoolBaselineWindow:]
		}
		e.poolBaselines[k] = slices.Clone(vals)
	}
	for k, rec := range disk.Accounts {
		key := strings.ToLower(strings.TrimSpace(cmp.Or(rec.User, k)))
		if key == "" {
			continue
		}
		qUntil := rec.QuarantinedUntil
		if rec.Cold && !rec.LastProbeAt.IsZero() && len(sentinelColdBackoff) > 0 {
			if capUntil := rec.LastProbeAt.Add(sentinelColdBackoff[len(sentinelColdBackoff)-1]); qUntil.After(capUntil) {
				qUntil = capUntil
			}
		}
		st := &codexSentinelAccountState{
			user:                   strings.TrimSpace(cmp.Or(rec.User, k)),
			quarantinedUntil:       qUntil,
			cold:                   rec.Cold,
			coldLevel:              min(max(rec.ColdLevel, 0), len(sentinelColdBackoff)),
			needsVerify:            rec.NeedsVerify,
			verifyKind:             rec.VerifyKind,
			verifyModel:            rec.VerifyModel,
			verifyRequireReasoning: rec.VerifyRequireReasoning,
			lastProbeAt:            rec.LastProbeAt,
			lastHealthyProbeAt:     rec.LastHealthyProbeAt,
			detectedModel:          rec.DetectedModel,
			detectedModelID:        rec.DetectedModelID,
			confidence:             rec.Confidence,
			hasConfidence:          rec.HasConfidence,
			margin:                 rec.Margin,
			mixedRouting:           rec.MixedRouting,
			fpUncertain:            rec.FPUncertain,
			probeSamples:           rec.ProbeSamples,
			alertKind:              rec.AlertKind,
			alertReason:            rec.AlertReason,
			alertModel:             rec.AlertModel,
			alertServed:            rec.AlertServed,
			alertAt:                rec.AlertAt,
			mismatchLevel:          rec.MismatchLevel,
			effortMismatchLevel:    rec.EffortMismatchLevel,
			softLevel:              rec.SoftLevel,
			lastModel:              rec.LastModel,
			lastServed:             rec.LastServed,
			lastEffort:             rec.LastEffort,
			lastReasoning:          rec.LastReasoning,
			lastAt:                 rec.LastAt,
			samples:                rec.Samples,
			baselines:              map[string][]int{},
		}
		for bk, vals := range rec.Baselines {
			if len(vals) == 0 {
				continue
			}
			if len(vals) > sentinelAccountBaselineWindow {
				vals = vals[len(vals)-sentinelAccountBaselineWindow:]
			}
			st.baselines[bk] = slices.Clone(vals)
		}
		e.accounts[key] = st
	}
}

func (e *codexSentinelEngine) marshalLocked() ([]byte, error) {
	disk := codexSentinelDisk{
		Version:       codexSentinelFileVersion,
		Accounts:      make(map[string]codexSentinelRec, len(e.accounts)),
		PoolBaselines: make(map[string][]int, len(e.poolBaselines)),
	}
	for k, vals := range e.poolBaselines {
		if len(vals) > 0 {
			disk.PoolBaselines[k] = slices.Clone(vals)
		}
	}
	for k, st := range e.accounts {
		if !st.cold && st.alertKind == "" && !st.needsVerify && !st.fpUncertain && st.samples == 0 && len(st.baselines) == 0 {
			continue
		}
		rec := codexSentinelRec{
			User:                   st.user,
			QuarantinedUntil:       st.quarantinedUntil,
			Cold:                   st.cold,
			ColdLevel:              st.coldLevel,
			NeedsVerify:            st.needsVerify,
			VerifyKind:             st.verifyKind,
			VerifyModel:            st.verifyModel,
			VerifyRequireReasoning: st.verifyRequireReasoning,
			LastProbeAt:            st.lastProbeAt,
			LastHealthyProbeAt:     st.lastHealthyProbeAt,
			DetectedModel:          st.detectedModel,
			DetectedModelID:        st.detectedModelID,
			Confidence:             st.confidence,
			HasConfidence:          st.hasConfidence,
			Margin:                 st.margin,
			MixedRouting:           st.mixedRouting,
			FPUncertain:            st.fpUncertain,
			ProbeSamples:           st.probeSamples,
			AlertKind:              st.alertKind,
			AlertReason:            st.alertReason,
			AlertModel:             st.alertModel,
			AlertServed:            st.alertServed,
			AlertAt:                st.alertAt,
			MismatchLevel:          st.mismatchLevel,
			EffortMismatchLevel:    st.effortMismatchLevel,
			SoftLevel:              st.softLevel,
			LastModel:              st.lastModel,
			LastServed:             st.lastServed,
			LastEffort:             st.lastEffort,
			LastReasoning:          st.lastReasoning,
			LastAt:                 st.lastAt,
			Samples:                st.samples,
		}
		if len(st.baselines) > 0 {
			rec.Baselines = make(map[string][]int, len(st.baselines))
			for bk, vals := range st.baselines {
				if len(vals) > 0 {
					rec.Baselines[bk] = slices.Clone(vals)
				}
			}
		}
		disk.Accounts[k] = rec
	}
	return json.MarshalIndent(disk, "", "  ")
}

// save snapshots and writes sentinel state to disk outside e.mu (under saveMu)
// so concurrent writers stay ordered and disk I/O never stalls hot routing.
func (e *codexSentinelEngine) save() {
	path := e.persistPath()
	if path == "" {
		return
	}
	e.saveMu.Lock()
	defer e.saveMu.Unlock()
	e.mu.Lock()
	e.ensureLoadedLocked()
	b, err := e.marshalLocked()
	e.mu.Unlock()
	if err != nil {
		return
	}
	if os.MkdirAll(filepath.Dir(path), 0o700) != nil {
		return
	}
	_ = steady.WriteFile(path, b, 0o600)
}

// CodexSentinelSnapshot returns a copy of every Codex account currently
// holding a sentinel alert, active quarantine, cold storage, or healthy telemetry.
func CodexSentinelSnapshot() map[string]CodexSentinelStatus {
	return codexSentinel.Snapshot(time.Now())
}

// ClearCodexSentinel manually clears an account's sentinel quarantine, cold
// storage, and alert.
func ClearCodexSentinel(user string) bool {
	return codexSentinel.Clear(user)
}

func (e *codexSentinelEngine) accountLocked(user string) *codexSentinelAccountState {
	k := strings.ToLower(strings.TrimSpace(user))
	if k == "" {
		return nil
	}
	st, ok := e.accounts[k]
	if !ok {
		st = &codexSentinelAccountState{
			user:      strings.TrimSpace(user),
			baselines: map[string][]int{},
		}
		e.accounts[k] = st
	}
	return st
}

func (e *codexSentinelEngine) enterColdLocked(st *codexSentinelAccountState, now time.Time) time.Duration {
	idx := min(st.coldLevel, len(sentinelColdBackoff)-1)
	dur := sentinelColdBackoff[idx]
	st.cold = true
	st.coldLevel = min(st.coldLevel+1, len(sentinelColdBackoff))
	if until := now.Add(dur); until.After(st.quarantinedUntil) {
		st.quarantinedUntil = until
	}
	return dur
}

func (e *codexSentinelEngine) clearAlertLocked(st *codexSentinelAccountState) {
	st.quarantinedUntil = time.Time{}
	st.cold = false
	st.coldLevel = 0
	st.needsVerify = false
	st.verifyKind = ""
	st.verifyModel = ""
	st.verifyRequireReasoning = false
	st.verifying = false
	st.probeGen++
	st.alertKind = ""
	st.alertReason = ""
	st.alertModel = ""
	st.alertServed = ""
	st.alertAt = time.Time{}
	st.detectedModel = ""
	st.detectedModelID = ""
	st.confidence = 0
	st.hasConfidence = false
	st.margin = 0
	st.mixedRouting = false
	st.fpUncertain = false
	st.probeSamples = 0
	if st.samples == 0 {
		st.lastServed = ""
	}
	st.mismatchLevel = 0
	st.lowStrikes = 0
	st.lowLongCtx = 0
	st.effortMismatchLevel = 0
	st.softStrikes = 0
	st.softLongCtx = 0
	st.softLevel = 0
}

// Snapshot returns observable status for every account that has an alert,
// active quarantine, cold storage, or observed healthy telemetry at now.
func (e *codexSentinelEngine) Snapshot(now time.Time) map[string]CodexSentinelStatus {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.ensureLoadedLocked()
	if len(e.accounts) == 0 {
		return nil
	}
	out := map[string]CodexSentinelStatus{}
	for k, st := range e.accounts {
		inWindow := now.Before(st.quarantinedUntil)
		pendingRecovery := st.cold && !inWindow
		quarantined := st.cold || inWindow
		hasAlert := quarantined || st.alertKind != "" || st.verifying
		if !hasAlert && st.samples == 0 {
			continue
		}
		state := "healthy"
		switch {
		case st.verifying:
			state = "verifying"
		case pendingRecovery:
			state = "pending_recovery"
		case st.cold:
			state = "cold"
		case hasAlert:
			switch st.alertKind {
			case sentinelAlertModelMismatch, sentinelAlertFingerprintMismatch, sentinelAlertEffortMismatch:
				state = "degraded"
			default:
				state = "warn"
			}
		}
		model := st.alertModel
		if model == "" {
			model = st.lastModel
		}
		served := st.alertServed
		if served == "" {
			served = st.lastServed
		}
		med := 0
		if st.lastModel != "" && st.lastEffort != "" {
			key := normalizeCodexModel(st.lastModel) + "\x00" + normalizeSentinelEffort(st.lastEffort)
			if m := e.baselineMedianLocked(st, key); m > 0 {
				med = int(math.Round(m))
			}
		}
		conf := 0.0
		if st.hasConfidence {
			conf = st.confidence
		}
		out[k] = CodexSentinelStatus{
			User:                 st.user,
			State:                state,
			AlertKind:            st.alertKind,
			AlertReason:          st.alertReason,
			Model:                model,
			ServedModel:          served,
			DetectedModel:        st.detectedModel,
			DetectedModelID:      st.detectedModelID,
			Confidence:           conf,
			Margin:               st.margin,
			MixedRouting:         st.mixedRouting,
			FingerprintUncertain: st.fpUncertain,
			ProbeSamples:         st.probeSamples,
			LastProbeAt:          st.lastProbeAt,
			LastReasoning:        st.lastReasoning,
			MedianReasoning:      med,
			Samples:              st.samples,
			LastAt:               st.lastAt,
			AlertAt:              st.alertAt,
			QuarantinedUntil:     st.quarantinedUntil,
			Quarantined:          quarantined,
			Cold:                 st.cold,
			PendingRecovery:      pendingRecovery,
			Verifying:            st.verifying,
			ColdLevel:            st.coldLevel,
		}
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

// Clear resets quarantine, cold storage, strikes, and active alerts for user
// while keeping its learned healthy baseline samples.
func (e *codexSentinelEngine) Clear(user string) bool {
	k := strings.ToLower(strings.TrimSpace(user))
	if k == "" {
		return false
	}
	e.mu.Lock()
	e.ensureLoadedLocked()
	st, ok := e.accounts[k]
	if !ok {
		e.mu.Unlock()
		return false
	}
	had := st.cold || st.alertKind != "" || !st.quarantinedUntil.IsZero() || st.lowStrikes > 0 || st.softStrikes > 0 || st.needsVerify || st.verifying
	e.clearAlertLocked(st)
	e.mu.Unlock()
	if had {
		e.save()
	}
	return had
}

// Quarantined reports whether user is currently demoted by the sentinel at now.
// Accounts in cold storage remain quarantined even after quarantinedUntil
// passes (pending_recovery) until a background recovery probe passes or the
// user manually lifts them.
func (e *codexSentinelEngine) Quarantined(user string, now time.Time) bool {
	k := strings.ToLower(strings.TrimSpace(user))
	if k == "" {
		return false
	}
	e.mu.Lock()
	e.ensureLoadedLocked()
	st := e.accounts[k]
	quarantined := st != nil && (st.cold || now.Before(st.quarantinedUntil))
	e.mu.Unlock()
	return quarantined
}

// NoteModelMismatch records a hard response.model downgrade intercepted during
// SSE/WS opening preflight or completed reply inspection, banishing the account
// directly into persisted escalating cold storage ([2h..6h]).
func (e *codexSentinelEngine) NoteModelMismatch(user, requested, served string, now time.Time) {
	if strings.TrimSpace(user) == "" {
		return
	}
	if now.IsZero() {
		now = time.Now()
	}
	e.mu.Lock()
	e.ensureLoadedLocked()
	st := e.accountLocked(user)
	if st == nil {
		e.mu.Unlock()
		return
	}
	e.enterColdLocked(st, now)
	st.mismatchLevel = st.coldLevel
	st.needsVerify = false
	st.verifyKind = ""
	st.verifyModel = ""
	st.verifyRequireReasoning = false
	st.verifying = false
	st.probeGen++
	st.alertKind = sentinelAlertModelMismatch
	st.alertModel = requested
	st.alertServed = served
	st.alertAt = now
	st.alertReason = fmt.Sprintf("requested %s, upstream served %s", requested, served)
	st.lastModel = requested
	st.lastServed = served
	st.lastAt = now
	e.mu.Unlock()
	e.save()
}

// NoteProbeResult records the result of an explicit user-triggered CheckServed
// probe for a Codex account: a downgraded served model banishes the account
// into cold storage, while a clean answer records a healthy observation and
// clears mismatch alerts for that model.
func (e *codexSentinelEngine) NoteProbeResult(user, requested, served string, ok, moved bool, reasoning int, now time.Time) {
	if strings.TrimSpace(user) == "" {
		return
	}
	if now.IsZero() {
		now = time.Now()
	}
	if moved && served != "" && isCodexModelDegraded(requested, served, codexDegradationFallbacks()) {
		e.NoteModelMismatch(user, requested, served, now)
		return
	}
	if !ok {
		return
	}
	e.mu.Lock()
	e.ensureLoadedLocked()
	st := e.accountLocked(user)
	if st == nil {
		e.mu.Unlock()
		return
	}
	st.lastModel = requested
	if served != "" {
		st.lastServed = served
	} else {
		st.lastServed = requested
	}
	if reasoning > 0 {
		st.lastReasoning = reasoning
	}
	st.lastAt = now
	st.samples++
	dirty := false
	if st.alertKind == sentinelAlertModelMismatch && normalizeCodexModel(st.alertModel) == normalizeCodexModel(requested) {
		e.clearAlertLocked(st)
		dirty = true
	} else if st.cold && reasoning >= sentinelHealthyRecoveryFloor {
		e.clearAlertLocked(st)
		dirty = true
	}
	e.mu.Unlock()
	if dirty {
		e.save()
	}
}

// NoteFingerprintResult persists the outcome of an explicit user-triggered
// lmfpd fingerprint check on a Codex account.
func (e *codexSentinelEngine) NoteFingerprintResult(user, requested string, v fpProbeVerdict, now time.Time) {
	if strings.TrimSpace(user) == "" {
		return
	}
	if now.IsZero() {
		now = time.Now()
	}
	outcome := codexProbeOutcome{
		Transient:       v.Transient,
		Uncertain:       v.Uncertain,
		Degraded:        v.Degraded,
		HardMismatch:    v.HardMismatch,
		Model:           requested,
		ServedModel:     cmp.Or(v.Served, v.DetectedModelID),
		DetectedModel:   v.DetectedModel,
		DetectedModelID: v.DetectedModelID,
		Confidence:      v.Confidence,
		HasConfidence:   v.HasConfidence,
		Margin:          v.Margin,
		MixedRouting:    v.MixedRouting,
		ProbeSamples:    v.ValidSamples,
		Reasoning:       v.Reasoning,
		Reason:          v.Error,
	}
	if v.Degraded && outcome.Reason == "" {
		if v.HasConfidence {
			outcome.Reason = fmt.Sprintf("fingerprint detected %s (%.0f%%) instead of %s", v.DetectedModel, v.Confidence*100, requested)
		} else {
			outcome.Reason = fmt.Sprintf("fingerprint detected %s instead of %s", v.DetectedModel, requested)
		}
	}
	e.mu.Lock()
	e.ensureLoadedLocked()
	st := e.accountLocked(user)
	if st == nil {
		e.mu.Unlock()
		return
	}
	e.applyProbeOutcomeLocked(st, codexProbeJob{User: user, Kind: codexProbeSuspect, Model: requested}, outcome, now)
	e.mu.Unlock()
	e.save()
}

// RecordPassiveSuspect helper queues a background fingerprint verification only
// when not within the healthy audit cooldown and no probe is already active.
func (e *codexSentinelEngine) queueSuspectLocked(st *codexSentinelAccountState, kind, model string, now time.Time) bool {
	if st.verifying {
		return false
	}
	if !st.lastHealthyProbeAt.IsZero() && now.Sub(st.lastHealthyProbeAt) < sentinelAuditCooldown {
		return false
	}
	st.needsVerify = true
	st.verifyKind = kind
	st.verifyModel = model
	st.verifyRequireReasoning = true
	return true
}

// Observe updates passive degradation detectors from one completed Codex turn.
func (e *codexSentinelEngine) Observe(obs codexSentinelObs) {
	if strings.TrimSpace(obs.User) == "" {
		return
	}
	now := obs.At
	if now.IsZero() {
		now = time.Now()
	}
	reqModel := normalizeCodexModel(obs.RequestedModel)
	servedModel := normalizeCodexModel(obs.ServedModel)

	// Layer 1: hard response.model mismatch (always checked, even in persistent mode).
	if reqModel != "" && servedModel != "" && isCodexModelDegraded(obs.RequestedModel, obs.ServedModel, codexDegradationFallbacks()) {
		e.NoteModelMismatch(obs.User, obs.RequestedModel, obs.ServedModel, now)
		return
	}

	dirty := false
	wake := false
	e.mu.Lock()
	e.ensureLoadedLocked()
	st := e.accountLocked(obs.User)
	if st == nil {
		e.mu.Unlock()
		return
	}
	st.samples++
	if obs.RequestedModel != "" {
		st.lastModel = obs.RequestedModel
	}
	if obs.ServedModel != "" {
		st.lastServed = obs.ServedModel
	} else if obs.RequestedModel != "" {
		st.lastServed = obs.RequestedModel
	}
	if obs.Effort != "" {
		st.lastEffort = obs.Effort
	}
	if obs.ReasoningTokens > 0 {
		st.lastReasoning = obs.ReasoningTokens
	}
	st.lastAt = now

	// If the exact model that previously mismatched now serves cleanly, clear the mismatch alert.
	if st.alertKind == sentinelAlertModelMismatch && reqModel != "" && servedModel != "" &&
		normalizeCodexModel(st.alertModel) == reqModel && !isCodexModelDegraded(obs.RequestedModel, obs.ServedModel, codexDegradationFallbacks()) {
		e.clearAlertLocked(st)
		dirty = true
	}

	effort := normalizeSentinelEffort(obs.Effort)
	// Persistent / disabled effort is passive traffic: never causes false
	// low-reasoning strikes and never resets active heavy-effort streaks.
	if isPassiveEffort(effort) || !isHeavyEffort(effort) || reqModel == "" || isLightweightCodexModel(reqModel) {
		e.mu.Unlock()
		if dirty {
			e.save()
		}
		return
	}

	uncached := obs.InputTokens
	if obs.CachedInputTokens > 0 && obs.CachedInputTokens <= obs.InputTokens {
		uncached = obs.InputTokens - obs.CachedInputTokens
	}
	baseKey := reqModel + "\x00" + effort
	median := e.baselineMedianLocked(st, baseKey)

	// Record healthy heavy-reasoning sample and check self-healing first.
	if obs.ReasoningTokens >= sentinelBaselineHealthyMin {
		e.recordBaselineLocked(st, baseKey, obs.ReasoningTokens)
		if st.samples%8 == 0 {
			dirty = true
		}
		if obs.ReasoningTokens >= sentinelHealthyRecoveryFloor ||
			(median >= sentinelBaselineMedianFloor && float64(obs.ReasoningTokens) >= median*sentinelHealthyRecoveryRatio) {
			if !st.cold && st.alertKind != sentinelAlertModelMismatch && st.alertKind != sentinelAlertFingerprintMismatch {
				if st.alertKind != "" || !st.quarantinedUntil.IsZero() || st.needsVerify {
					dirty = true
				}
				e.clearAlertLocked(st)
			} else {
				st.lowStrikes = 0
				st.lowLongCtx = 0
				st.effortMismatchLevel = 0
				st.softStrikes = 0
				st.softLongCtx = 0
				st.softLevel = 0
			}
			e.mu.Unlock()
			if dirty {
				e.save()
			}
			return
		}
	}

	// Layer 2: extreme reasoning collapse (<= 16 reasoning tokens on substantive heavy turn).
	lowSubstantive := obs.InputTokens >= sentinelLowReasoningMinIn &&
		obs.OutputTokens >= sentinelLowReasoningMinOut &&
		(obs.CachedInputTokens == 0 || uncached >= sentinelLowReasoningMinUncach || obs.OutputTokens >= sentinelLowReasoningAltOut)
	if lowSubstantive && obs.ReasoningTokens <= sentinelLowReasoningThreshold {
		st.lowStrikes++
		if obs.InputTokens >= sentinelLongContextTokens {
			st.lowLongCtx++
		}
		if st.lowStrikes >= sentinelLowReasoningStrikes {
			relapsed := !st.lastLowTriggerAt.IsZero() && now.Sub(st.lastLowTriggerAt) <= sentinelEffortMismatchWindow
			st.lastLowTriggerAt = now
			longCtx := st.lowLongCtx >= 2
			st.lowStrikes = 0
			st.lowLongCtx = 0
			if relapsed {
				// Short temporary quarantine only; never banish straight into
				// 2h cold storage without fingerprint confirmation.
				if until := now.Add(sentinelSoftQuarantine); until.After(st.quarantinedUntil) {
					st.quarantinedUntil = until
				}
				if longCtx {
					st.alertKind = sentinelAlertLongContextSoftDegrade
					st.alertReason = fmt.Sprintf("repeated reasoning collapse (%d tokens) on long-context %s (%s)", obs.ReasoningTokens, obs.RequestedModel, effort)
				} else {
					st.alertKind = sentinelAlertEffortMismatch
					st.alertReason = fmt.Sprintf("repeated reasoning collapse (%d tokens) on %s (%s)", obs.ReasoningTokens, obs.RequestedModel, effort)
				}
				wake = e.queueSuspectLocked(st, codexProbeConfirm, obs.RequestedModel, now)
			} else {
				if until := now.Add(sentinelLowReasoningQuarantine); until.After(st.quarantinedUntil) {
					st.quarantinedUntil = until
				}
				st.alertKind = sentinelAlertLowReasoning
				st.alertReason = fmt.Sprintf("%d consecutive turns with <=%d reasoning tokens on %s (%s)", sentinelLowReasoningStrikes, sentinelLowReasoningThreshold, obs.RequestedModel, effort)
				wake = e.queueSuspectLocked(st, codexProbeSuspect, obs.RequestedModel, now)
			}
			st.alertModel = obs.RequestedModel
			st.alertServed = obs.ServedModel
			st.alertAt = now
			dirty = true
			e.mu.Unlock()
			e.save()
			if wake {
				e.signalWake()
			}
			return
		}
	} else if lowSubstantive && obs.ReasoningTokens > sentinelLowReasoningThreshold {
		st.lowStrikes = 0
		st.lowLongCtx = 0
	}

	// Layer 3: zero-probe soft-degradation reasoning-budget median baseline.
	softSubstantive := obs.InputTokens >= sentinelSoftMinIn &&
		obs.OutputTokens >= sentinelSoftMinOut &&
		(obs.CachedInputTokens == 0 || uncached >= sentinelSoftMinUncached || obs.OutputTokens >= sentinelSoftAltOut)
	if !softSubstantive || median < sentinelBaselineMedianFloor {
		e.mu.Unlock()
		if dirty {
			e.save()
		}
		return
	}
	dropThreshold := math.Max(sentinelSoftDropMinFloor, math.Min(sentinelSoftDropMaxCeil, median*sentinelSoftDropMedianRatio))
	ratio := float64(obs.ReasoningTokens) / float64(obs.OutputTokens)
	if float64(obs.ReasoningTokens) < dropThreshold && ratio < sentinelSoftDropOutputRatio {
		st.softStrikes++
		if obs.InputTokens >= sentinelLongContextTokens {
			st.softLongCtx++
		}
		if st.softStrikes >= sentinelSoftDropStrikes {
			// Hold briefly away from live traffic and let the lmfpd fingerprint
			// detector confirm before banishing into persisted cold storage.
			if until := now.Add(sentinelSoftQuarantine); until.After(st.quarantinedUntil) {
				st.quarantinedUntil = until
			}
			if st.softLongCtx >= 2 {
				st.alertKind = sentinelAlertLongContextSoftDegrade
				st.alertReason = fmt.Sprintf("long-context reasoning dropped to %d vs baseline %.0f on %s (%s)", obs.ReasoningTokens, median, obs.RequestedModel, effort)
			} else {
				st.alertKind = sentinelAlertSoftDegraded
				st.alertReason = fmt.Sprintf("reasoning dropped to %d vs baseline %.0f on %s (%s)", obs.ReasoningTokens, median, obs.RequestedModel, effort)
			}
			st.alertModel = obs.RequestedModel
			st.alertServed = obs.ServedModel
			st.alertAt = now
			st.softStrikes = 0
			st.softLongCtx = 0
			dirty = true
			wake = e.queueSuspectLocked(st, codexProbeConfirm, obs.RequestedModel, now)
		}
	} else {
		st.softStrikes = 0
		st.softLongCtx = 0
	}
	e.mu.Unlock()
	if dirty {
		e.save()
	}
	if wake {
		e.signalWake()
	}
}

// hasPendingSuspect reports whether any account has an unstarted suspect or
// confirm verification job ready to run at now.
func (e *codexSentinelEngine) hasPendingSuspect(now time.Time) bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.ensureLoadedLocked()
	for _, st := range e.accounts {
		if st.verifying || !st.needsVerify {
			continue
		}
		if !st.lastProbeAt.IsZero() && now.Sub(st.lastProbeAt) < sentinelProbeMinGap {
			continue
		}
		return true
	}
	return false
}

// ClaimNextProbe picks at most one account needing background verification
// (prioritizing immediate suspect/confirm jobs, then expired cold-storage
// recovery jobs, then stale uncertain/mixed-routing accounts) that passes
// eligible(user) and respects sentinelProbeMinGap.
// eligible is invoked outside e.mu to avoid lock inversion with provider/rest.
func (e *codexSentinelEngine) ClaimNextProbe(now time.Time, eligible func(user string) bool) (codexProbeJob, bool) {
	type cand struct {
		key      string
		user     string
		kind     string
		priority int // 0 = suspect/confirm, 1 = recovery, 2 = uncertain recheck
		orderAt  time.Time
	}
	e.mu.Lock()
	e.ensureLoadedLocked()
	var cands []cand
	for k, st := range e.accounts {
		if st.verifying {
			continue
		}
		if !st.lastProbeAt.IsZero() && now.Sub(st.lastProbeAt) < sentinelProbeMinGap {
			continue
		}
		switch {
		case st.needsVerify:
			kind := cmp.Or(st.verifyKind, codexProbeSuspect)
			cands = append(cands, cand{key: k, user: st.user, kind: kind, priority: 0, orderAt: st.alertAt})
		case st.cold && !now.Before(st.quarantinedUntil):
			cands = append(cands, cand{key: k, user: st.user, kind: codexProbeRecovery, priority: 1, orderAt: st.quarantinedUntil})
		case !st.cold && st.fpUncertain && (st.lastProbeAt.IsZero() || now.Sub(st.lastProbeAt) >= sentinelUncertainRecheck):
			cands = append(cands, cand{key: k, user: st.user, kind: codexProbeSuspect, priority: 2, orderAt: st.lastProbeAt})
		}
	}
	e.mu.Unlock()
	if len(cands) == 0 {
		return codexProbeJob{}, false
	}
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].priority != cands[j].priority {
			return cands[i].priority < cands[j].priority
		}
		if !cands[i].orderAt.Equal(cands[j].orderAt) {
			return cands[i].orderAt.Before(cands[j].orderAt)
		}
		return cands[i].key < cands[j].key
	})
	for _, c := range cands {
		if eligible != nil && !eligible(c.user) {
			continue
		}
		e.mu.Lock()
		st := e.accounts[c.key]
		if st == nil || st.verifying {
			e.mu.Unlock()
			continue
		}
		if !st.lastProbeAt.IsZero() && now.Sub(st.lastProbeAt) < sentinelProbeMinGap {
			e.mu.Unlock()
			continue
		}
		var job codexProbeJob
		switch {
		case c.priority == 0 && st.needsVerify:
			job = codexProbeJob{
				User:             st.user,
				Kind:             cmp.Or(st.verifyKind, codexProbeSuspect),
				Model:            cmp.Or(st.verifyModel, st.alertModel, st.lastModel),
				RequireReasoning: st.verifyRequireReasoning,
				Gen:              st.probeGen,
			}
			st.needsVerify = false
			st.verifyKind = ""
		case c.priority == 1 && st.cold && !now.Before(st.quarantinedUntil):
			model := cmp.Or(st.alertModel, st.lastModel)
			job = codexProbeJob{
				User:             st.user,
				Kind:             codexProbeRecovery,
				Model:            model,
				RequireReasoning: !isLightweightCodexModel(model),
				Gen:              st.probeGen,
			}
		case c.priority == 2 && !st.cold && st.fpUncertain && (st.lastProbeAt.IsZero() || now.Sub(st.lastProbeAt) >= sentinelUncertainRecheck):
			model := cmp.Or(st.alertModel, st.lastModel)
			job = codexProbeJob{
				User:             st.user,
				Kind:             codexProbeSuspect,
				Model:            model,
				RequireReasoning: !isLightweightCodexModel(model),
				Gen:              st.probeGen,
			}
		default:
			e.mu.Unlock()
			continue
		}
		st.verifying = true
		st.lastProbeAt = now
		e.mu.Unlock()
		return job, true
	}
	return codexProbeJob{}, false
}

// FinishProbe applies the verdict of one background fingerprint verification
// or recovery probe. Transient/uncertain outcomes defer without escalating
// cold-storage backoff; confident model downgrades enter or escalate cold
// storage ([2h..6h]); healthy fingerprint matches release or re-admit the
// account immediately and start the 60m audit cooldown.
func (e *codexSentinelEngine) FinishProbe(job codexProbeJob, outcome codexProbeOutcome, now time.Time) (verdict string) {
	k := strings.ToLower(strings.TrimSpace(job.User))
	if k == "" {
		return ""
	}
	if now.IsZero() {
		now = time.Now()
	}
	e.mu.Lock()
	e.ensureLoadedLocked()
	st := e.accounts[k]
	if st == nil {
		e.mu.Unlock()
		return ""
	}
	if st.probeGen != job.Gen {
		// Superseded by manual Clear or a newer hard downgrade while in flight.
		e.mu.Unlock()
		return "stale"
	}
	verdict = e.applyProbeOutcomeLocked(st, job, outcome, now)
	e.mu.Unlock()
	e.save()
	return verdict
}

func (e *codexSentinelEngine) applyProbeOutcomeLocked(st *codexSentinelAccountState, job codexProbeJob, outcome codexProbeOutcome, now time.Time) string {
	st.verifying = false
	st.lastProbeAt = now
	if outcome.Transient {
		return "transient"
	}
	model := cmp.Or(outcome.Model, job.Model, st.alertModel, st.lastModel)
	if model != "" {
		st.lastModel = model
	}
	if outcome.ServedModel != "" {
		st.lastServed = outcome.ServedModel
	} else if model != "" {
		st.lastServed = model
	}
	if outcome.Reasoning > 0 {
		st.lastReasoning = outcome.Reasoning
	}
	st.lastAt = now

	saveFP := func() {
		st.fpUncertain = outcome.Uncertain
		if outcome.DetectedModel != "" {
			st.detectedModel = outcome.DetectedModel
			st.detectedModelID = outcome.DetectedModelID
			st.confidence = outcome.Confidence
			st.hasConfidence = outcome.HasConfidence
			st.margin = outcome.Margin
			st.mixedRouting = outcome.MixedRouting
			if outcome.ProbeSamples > 0 {
				st.probeSamples = outcome.ProbeSamples
			}
		}
	}

	if outcome.Degraded {
		st.alertModel = model
		st.alertServed = cmp.Or(outcome.ServedModel, outcome.DetectedModel)
		st.alertAt = now
		if outcome.HardMismatch {
			st.alertKind = sentinelAlertModelMismatch
		} else {
			st.alertKind = sentinelAlertFingerprintMismatch
		}
		if outcome.Reason != "" {
			st.alertReason = outcome.Reason
		}
		st.needsVerify = false
		st.verifyKind = ""
		saveFP()
		if job.Kind == codexProbeConfirm && st.cold && now.Before(st.quarantinedUntil) {
			return "confirmed_cold"
		}
		e.enterColdLocked(st, now)
		if job.Kind == codexProbeRecovery {
			return "escalated_cold"
		}
		return "banished_cold"
	}
	if outcome.Uncertain {
		saveFP()
		return "uncertain"
	}
	st.samples++
	e.clearAlertLocked(st)
	st.lastHealthyProbeAt = now
	saveFP()
	if job.Kind == codexProbeRecovery {
		return "recovered"
	}
	return "released"
}

func (e *codexSentinelEngine) recordBaselineLocked(st *codexSentinelAccountState, key string, tokens int) {
	acct := append(st.baselines[key], tokens)
	if len(acct) > sentinelAccountBaselineWindow {
		acct = acct[len(acct)-sentinelAccountBaselineWindow:]
	}
	st.baselines[key] = acct

	pool := append(e.poolBaselines[key], tokens)
	if len(pool) > sentinelPoolBaselineWindow {
		pool = pool[len(pool)-sentinelPoolBaselineWindow:]
	}
	e.poolBaselines[key] = pool
}

func (e *codexSentinelEngine) baselineMedianLocked(st *codexSentinelAccountState, key string) float64 {
	if s := st.baselines[key]; len(s) >= sentinelBaselineMinSamples {
		return medianInt(s)
	}
	if s := e.poolBaselines[key]; len(s) >= sentinelBaselineMinSamples {
		return medianInt(s)
	}
	return 0
}

func medianInt(xs []int) float64 {
	if len(xs) == 0 {
		return 0
	}
	cp := slices.Clone(xs)
	slices.Sort(cp)
	mid := len(cp) / 2
	if len(cp)%2 == 1 {
		return float64(cp[mid])
	}
	return float64(cp[mid-1]+cp[mid]) / 2.0
}

// codexCandidateDegraded reports whether c is a Codex account currently
// quarantined by the anti-degradation sentinel at now.
func codexCandidateDegraded(c candidate, now time.Time) bool {
	return c.p.Account != nil && c.p.Account.Agent == "codex" && codexSentinel.Quarantined(c.p.Account.User, now)
}

// hasHealthyCodexAhead reports whether any non-resting, non-degraded candidate
// stands ahead of index at in cs.
func hasHealthyCodexAhead(cs []candidate, order []Weighed, at int, now time.Time) bool {
	for i := 0; i < at && i < len(cs); i++ {
		if i < len(order) && (order[i].Rest != nil || order[i].Aside) {
			continue
		}
		if _, r := restingOf(cs[i]); r {
			continue
		}
		if !codexCandidateDegraded(cs[i], now) {
			return true
		}
	}
	return false
}

// hasUsableCandidateAfter reports whether any candidate after index i in cs is
// neither resting nor already quarantined by the Codex sentinel. Opening
// preflight downgrade interception only aborts a stream when a live alternative
// exists to fail over to; when the current account is the last usable candidate
// standing, the turn completes instead of failing with a resting/529 error.
func hasUsableCandidateAfter(cs []candidate, i int, now time.Time) bool {
	for j := i + 1; j < len(cs); j++ {
		if _, r := restingOf(cs[j]); r {
			continue
		}
		if codexCandidateDegraded(cs[j], now) {
			continue
		}
		return true
	}
	return false
}

// demoteDegradedCodex stably moves sentinel-quarantined Codex accounts behind
// healthy non-resting candidates while leaving hard-resting candidates at the
// back and preserving explicit X-Magpie-Account pins.
func demoteDegradedCodex(cs []candidate, pin string, now time.Time) []candidate {
	if len(cs) < 2 || pin != "" {
		return cs
	}
	var healthy, degraded, rested []candidate
	hasDegraded := false
	for _, c := range cs {
		if _, r := restingOf(c); r {
			rested = append(rested, c)
			continue
		}
		if c.p.Account != nil && c.p.Account.Agent == "codex" && codexSentinel.Quarantined(c.p.Account.User, now) {
			degraded = append(degraded, c)
			hasDegraded = true
			continue
		}
		healthy = append(healthy, c)
	}
	if !hasDegraded {
		return cs
	}
	out := make([]candidate, 0, len(cs))
	out = append(out, healthy...)
	out = append(out, degraded...)
	out = append(out, rested...)
	return out
}

// codexOpeningModel extracts the actual served model from a single SSE event
// block during opening preflight, checking event/response openai-model headers
// (servedInEvent) ahead of JSON response.model / model fields.
func codexOpeningModel(event []byte) string {
	if !bytes.Contains(event, []byte(`"model"`)) && !bytes.Contains(event, []byte(`"headers"`)) {
		return ""
	}
	for _, line := range bytes.Split(event, []byte("\n")) {
		line = bytes.TrimSpace(line)
		data, ok := bytes.CutPrefix(line, []byte("data:"))
		if !ok {
			continue
		}
		data = bytes.TrimSpace(data)
		if len(data) == 0 || data[0] != '{' {
			continue
		}
		if m := servedInEvent(data); m != "" {
			return m
		}
		if m := gjson.GetBytes(data, "response.model").String(); m != "" {
			return m
		}
		if m := gjson.GetBytes(data, "model").String(); m != "" {
			return m
		}
	}
	return ""
}

// codexEffectiveServed combines body-reported served model with HTTP/WS
// openai-model headers, preferring a degraded header model when the JSON body
// echoes the requested model name.
func codexEffectiveServed(requested, usageServed, headerServed, ctxServed string) string {
	fallbacks := codexDegradationFallbacks()
	for _, h := range []string{headerServed, ctxServed} {
		if h != "" && isCodexModelDegraded(requested, h, fallbacks) {
			return h
		}
	}
	return cmp.Or(usageServed, headerServed, ctxServed)
}

// codexWholeModel extracts the served model from a non-streaming JSON reply.
func codexWholeModel(body []byte) string {
	if len(body) == 0 || !bytes.Contains(body, []byte(`"model"`)) {
		return ""
	}
	if m := gjson.GetBytes(body, "response.model").String(); m != "" {
		return m
	}
	if m := gjson.GetBytes(body, "model").String(); m != "" {
		return m
	}
	var obj struct {
		Model    string `json:"model"`
		Response struct {
			Model string `json:"model"`
		} `json:"response"`
	}
	if json.Unmarshal(body, &obj) == nil {
		if obj.Response.Model != "" {
			return obj.Response.Model
		}
		return obj.Model
	}
	return ""
}

// normalizeCodexModel canonicalizes a Codex/OpenAI model slug for downgrade
// comparison: lower-cases, strips provider prefix and trailing date snapshot.
func normalizeCodexModel(m string) string {
	m = strings.ToLower(strings.TrimSpace(m))
	if i := strings.LastIndex(m, "/"); i >= 0 {
		m = m[i+1:]
	}
	if i := strings.Index(m, ":"); i >= 0 {
		m = m[:i]
	}
	// Strip trailing -YYYY-MM-DD snapshot suffix if present.
	if len(m) > 11 && m[len(m)-11] == '-' && m[len(m)-6] == '-' && m[len(m)-3] == '-' {
		tail := m[len(m)-10:]
		if isDigits(tail[0:4]) && isDigits(tail[5:7]) && isDigits(tail[8:10]) {
			m = m[:len(m)-11]
		}
	}
	return strings.TrimSpace(m)
}

func isDigits(s string) bool {
	if s == "" {
		return false
	}
	for i := range len(s) {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return true
}

func normalizeSentinelEffort(effort string) string {
	e := strings.ToLower(strings.TrimSpace(effort))
	switch e {
	case "minimal":
		return "low"
	default:
		return e
	}
}

func isPassiveEffort(effort string) bool {
	return effort == "disabled" || effort == "persistent"
}

func isHeavyEffort(effort string) bool {
	switch effort {
	case "high", "xhigh", "max", "ultra":
		return true
	}
	return false
}

func isLightweightCodexModel(m string) bool {
	m = normalizeCodexModel(m)
	for _, kw := range []string{"luna", "mini", "nano", "spark", "haiku", "flash"} {
		if strings.Contains(m, kw) {
			return true
		}
	}
	return false
}

// codexModelRank captures generation (major*100+minor) and tier rank for
// OpenAI/GPT models so silent downgrades (e.g. gpt-6.3-astra -> gpt-6.2-sol
// or gpt-6-luna) are identified cleanly without penalizing upgrades or custom
// model aliases.
type codexModelRank struct {
	known bool
	gen   int
	tier  int
}

func parseCodexModelRank(m string) codexModelRank {
	m = normalizeCodexModel(m)
	if m == "" {
		return codexModelRank{}
	}
	// Parse gpt-<major>[.<minor>][-<rest>]
	if rest, ok := strings.CutPrefix(m, "gpt-"); ok {
		gen, tail, ok := parseGPTGen(rest)
		if !ok {
			return codexModelRank{}
		}
		return codexModelRank{known: true, gen: gen, tier: parseGPTTier(tail)}
	}
	// Legacy o-series (o1, o3, o4-mini)
	if len(m) >= 2 && m[0] == 'o' && m[1] >= '1' && m[1] <= '9' {
		major := int(m[1] - '0')
		tail := m[2:]
		if strings.HasPrefix(tail, "-") {
			tail = tail[1:]
		}
		// Place o-series around GPT-4.5 generation range.
		return codexModelRank{known: true, gen: 400 + major*10, tier: parseGPTTier(tail)}
	}
	return codexModelRank{}
}

func parseGPTGen(s string) (int, string, bool) {
	// Handle "4o" / "4o-mini"
	if strings.HasPrefix(s, "4o") {
		tail := strings.TrimPrefix(s[2:], "-")
		return 400, tail, true
	}
	i := 0
	for i < len(s) && s[i] >= '0' && s[i] <= '9' {
		i++
	}
	if i == 0 {
		return 0, "", false
	}
	major, err := strconv.Atoi(s[:i])
	if err != nil {
		return 0, "", false
	}
	minor := 0
	rem := s[i:]
	if strings.HasPrefix(rem, ".") {
		rem = rem[1:]
		j := 0
		for j < len(rem) && rem[j] >= '0' && rem[j] <= '9' {
			j++
		}
		if j > 0 {
			minor, _ = strconv.Atoi(rem[:j])
			rem = rem[j:]
		}
	}
	rem = strings.TrimPrefix(rem, "-")
	return major*100 + minor, rem, true
}

func parseGPTTier(tail string) int {
	switch {
	case strings.Contains(tail, "nano"), strings.Contains(tail, "spark"):
		return 5
	case strings.Contains(tail, "mini"):
		return 10
	case strings.Contains(tail, "luna"):
		return 15
	case strings.Contains(tail, "astra"), strings.Contains(tail, "pro"):
		return 40
	case strings.Contains(tail, "terra"), strings.Contains(tail, "sol"), strings.Contains(tail, "codex"):
		return 30
	default:
		return 25
	}
}

// isCodexModelDegraded reports whether upstream served a materially downgraded
// model relative to requested, honoring the user's allowedFallbacks allowlist.
func isCodexModelDegraded(requested, served string, allowedFallbacks []string) bool {
	req := normalizeCodexModel(requested)
	srv := normalizeCodexModel(served)
	if req == "" || srv == "" || req == srv {
		return false
	}
	// Same base slug with a variant suffix (e.g. gpt-6.3-astra -> gpt-6.3-astra-preview)
	// unless the suffix explicitly drops into a lightweight tier.
	if strings.HasPrefix(srv, req+"-") && !isLightweightCodexModel(srv) {
		return false
	}
	for _, allow := range allowedFallbacks {
		if normalizeCodexModel(allow) == srv {
			return false
		}
	}
	rr := parseCodexModelRank(req)
	sr := parseCodexModelRank(srv)
	if rr.known && sr.known {
		if sr.gen < rr.gen {
			return true
		}
		if sr.gen == rr.gen && sr.tier < rr.tier {
			return true
		}
		return false
	}
	// Unbanked/custom requested model: only flag clear drops into a known
	// lower-tier/lightweight family when the request itself isn't lightweight.
	if !isLightweightCodexModel(req) && sr.known && (isLightweightCodexModel(srv) || sr.gen < 500) {
		return true
	}
	return false
}
