package update

import (
	"context"
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

func TestDualNodeSelfHostedFailover(t *testing.T) {
	body := []byte("magpie-dual-node-binary-payload")
	sum := sha256.Sum256(body)
	digest := hex.EncodeToString(sum[:])
	version := "0.1.6651-cleo.3"
	assetName := BinaryAsset()

	if !Released(version) {
		t.Fatalf("Released(%q) = false, want true", version)
	}
	if !Newer("0.1.6651-cleo.4", version) {
		t.Fatalf("Newer(0.1.6651-cleo.4, %q) = false, want true", version)
	}

	pub, priv, err := ed25519.GenerateKey(nil)
	if err != nil {
		t.Fatal(err)
	}
	oldKey := signingKey
	signingKey = base64.StdEncoding.EncodeToString(pub)
	t.Cleanup(func() { signingKey = oldKey })

	sumsText := digest + "  " + assetName + "\n"
	sig := base64.StdEncoding.EncodeToString(ed25519.Sign(priv, []byte("magpie release "+version+"\n"+sumsText)))

	// Closed local port simulates unreachable primary node (mangor.cn:12896).
	dead, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	deadBase := "http://" + dead.Addr().String()
	dead.Close()

	// Live secondary self-hosted node (simulating 22oi.com/magpie).
	var backupSrv *httptest.Server
	backupSrv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/latest":
			rel := Release{
				Version: version,
				Notes:   "dual node test",
				URL:     "https://github.com/CleoCheng/magpie/releases/tag/v" + version,
				Assets: map[string]Asset{
					assetName: {
						URL:    deadBase + "/files/v" + version + "/" + assetName,
						Backup: backupSrv.URL + "/files/v" + version + "/" + assetName,
						Size:   int64(len(body)),
						SHA256: digest,
					},
				},
				Signed: &Signed{Sums: sumsText, Sig: sig},
			}
			_ = json.NewEncoder(w).Encode(rel)
		case "/files/v" + version + "/" + assetName:
			_, _ = w.Write(body)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(backupSrv.Close)

	oldFeed, oldBackupFeed := siteFeed, backupSiteFeed
	siteFeed = deadBase + "/api/latest"
	backupSiteFeed = backupSrv.URL + "/api/latest"
	t.Cleanup(func() { siteFeed, backupSiteFeed = oldFeed, oldBackupFeed })
	t.Setenv("MAGPIE_UPDATE_FEED", "")
	stableFor(t, "")
	quickRetries(t)

	// 1. Feed check fails over from dead primary to live backup self-hosted node.
	rel, err := Latest(context.Background())
	if err != nil {
		t.Fatalf("Latest failover failed: %v", err)
	}
	if rel.Version != version {
		t.Fatalf("got version %q, want %q", rel.Version, version)
	}

	// 2. Download fails over from dead primary URL to Asset.Backup and verifies SHA-256.
	a := rel.Assets[assetName]
	a.attest = false // attestation verified separately in attest_test.go
	dst := filepath.Join(t.TempDir(), assetName)
	if err := download(context.Background(), a, dst); err != nil {
		t.Fatalf("download failover failed: %v", err)
	}
	got, err := os.ReadFile(dst)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != string(body) {
		t.Fatalf("downloaded bytes mismatch: got %q, want %q", got, body)
	}
}
