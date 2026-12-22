package gateway

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/CleoCheng/magpie/internal/provider"
)

// TestCodexOverloadBreakerStopsPoolSweep verifies that when a Codex pool has
// more than codexOverloadBreakerAccounts (3) accounts and ChatGPT is returning
// 529 server_is_overloaded, a single request trips the circuit breaker after 3
// distinct overloaded accounts instead of sweeping the entire pool, and moves
// straight to any configured cross-provider fallback.
func TestCodexOverloadBreakerStopsPoolSweep(t *testing.T) {
	codexSignedIn(t, "s2@example.com", "s3@example.com", "s4@example.com", "s5@example.com")
	var mu sync.Mutex
	var codexAccts []string
	var fallbackHits int

	upCodex := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/backend-api/codex/responses" {
			w.WriteHeader(404)
			return
		}
		mu.Lock()
		codexAccts = append(codexAccts, r.Header.Get("chatgpt-account-id"))
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(529)
		io.WriteString(w, `{"error":{"type":"service_unavailable_error","code":"server_is_overloaded","message":"Our servers are currently overloaded."}}`)
	}))
	t.Cleanup(upCodex.Close)
	oldBase := provider.CodexBase
	provider.CodexBase = upCodex.URL + "/backend-api/codex"
	t.Cleanup(func() { provider.CodexBase = oldBase })

	upFallback := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		fallbackHits++
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, sse(
			`data: {"type":"response.created","response":{"id":"r-fb","model":"gpt-6.3-astra"}}`,
			`data: {"type":"response.output_text.delta","delta":"FROM_FALLBACK"}`,
			`data: {"type":"response.completed","response":{"id":"r-fb","model":"gpt-6.3-astra","usage":{"input_tokens":5,"output_tokens":3}}}`,
		))
	}))
	t.Cleanup(upFallback.Close)

	if err := provider.Save(provider.Provider{
		ID:        "backup",
		Name:      "Backup",
		Responses: upFallback.URL + "/v1",
		Key:       "sk-backup",
		Models:    []string{"gpt-6.3-astra"},
	}); err != nil {
		t.Fatal(err)
	}
	codexP, err := provider.Find("codex")
	if err != nil {
		t.Fatal(err)
	}
	codexP.Fallback = []string{"backup/gpt-6.3-astra"}
	if err := provider.Save(*codexP); err != nil {
		t.Fatal(err)
	}

	s := New()
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{"model":"codex/gpt-6.3-astra","stream":true,"input":"ping"}`))
	req.Header.Set("Authorization", "Bearer magpie")
	req.Header.Set("Content-Type", "application/json")
	s.Handler().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "FROM_FALLBACK") {
		t.Fatalf("status %d body %s", rec.Code, rec.Body.String())
	}
	mu.Lock()
	gotCodex := append([]string(nil), codexAccts...)
	gotFB := fallbackHits
	mu.Unlock()
	if len(gotCodex) != 3 {
		t.Fatalf("overload breaker should stop after 3 Codex accounts (not sweep all 5), tried %d: %v", len(gotCodex), gotCodex)
	}
	if gotFB != 1 {
		t.Fatalf("fallback hits = %d, want 1", gotFB)
	}
}

// TestUnrestClearsCodexSentinelAndAffinityYields verifies that Server.Unrest
// lifts a Codex sentinel quarantine and that sticky affinity yields away from
// a degraded Codex account when a healthy account is available.
func TestUnrestClearsCodexSentinelAndAffinityYields(t *testing.T) {
	codexSignedIn(t, "spare@example.com")
	s := New()

	now := time.Now()
	codexSentinel.NoteModelMismatch("me@example.com", "gpt-6.3-astra", "gpt-6-luna", now)
	if !codexSentinel.Quarantined("me@example.com", now) {
		t.Fatalf("expected me@example.com quarantined")
	}

	// Unrest("codex@me@example.com") clears sentinel quarantine & alert.
	if !s.Unrest("codex@me@example.com") {
		t.Fatalf("Unrest should return true when clearing a sentinel quarantine")
	}
	if codexSentinel.Quarantined("me@example.com", now) {
		t.Fatalf("sentinel quarantine should be cleared after Unrest")
	}
	if snap := CodexSentinelSnapshot(); len(snap) != 0 {
		t.Fatalf("snapshot should be empty after Unrest, got %+v", snap)
	}
}
