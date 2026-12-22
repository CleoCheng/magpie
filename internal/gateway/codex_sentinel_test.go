package gateway

import (
	"context"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/CleoCheng/magpie/internal/provider"
)

func TestIsCodexModelDegraded(t *testing.T) {
	cases := []struct {
		req, srv string
		allow    []string
		want     bool
	}{
		{"gpt-6.3-astra", "gpt-6.3-astra", nil, false},
		{"codex/gpt-6.3-astra", "gpt-6.3-astra-2026-12-15", nil, false},
		{"gpt-6.3-astra", "gpt-6.3-astra-preview", nil, false},
		{"gpt-6.3-astra", "gpt-6-luna", nil, true},
		{"gpt-6.3-astra", "gpt-6.2-sol", nil, true},
		{"gpt-6.3-astra", "gpt-6.3-mini", nil, true},
		{"gpt-6.3-astra", "gpt-5.6-terra", nil, true},
		{"gpt-6.3-astra", "gpt-4o", nil, true},
		{"gpt-6.2-sol", "gpt-6.2-luna", nil, true},
		{"gpt-6.2-sol", "gpt-6.3-astra", nil, false}, // upgrade is not degradation
		{"gpt-6.3-astra", "gpt-6.2-sol", []string{"gpt-6.2-sol"}, false},
		{"custom-unranked-model", "custom-other", nil, false},
		{"custom-unranked-model", "gpt-6-luna", nil, true},
	}
	for _, tc := range cases {
		if got := isCodexModelDegraded(tc.req, tc.srv, tc.allow); got != tc.want {
			t.Errorf("isCodexModelDegraded(%q, %q, %v) = %v, want %v", tc.req, tc.srv, tc.allow, got, tc.want)
		}
	}
}

func TestCodexSentinelPassiveSoftDegradationAndSelfHeal(t *testing.T) {
	eng := newCodexSentinelEngine()
	base := time.Date(2026, 12, 18, 12, 0, 0, 0, time.UTC)

	// Build a healthy baseline across 6 heavy-reasoning turns (~400 reasoning tokens).
	for i := range 6 {
		eng.Observe(codexSentinelObs{
			User:              "alice@example.com",
			RequestedModel:    "gpt-6.3-astra",
			ServedModel:       "gpt-6.3-astra",
			Effort:            "high",
			InputTokens:       2000,
			CachedInputTokens: 200,
			OutputTokens:      400,
			ReasoningTokens:   380 + i*10,
			At:                base.Add(time.Duration(i) * time.Minute),
		})
	}
	if eng.Quarantined("alice@example.com", base.Add(10*time.Minute)) {
		t.Fatalf("healthy account should not be quarantined")
	}

	// Persistent/disabled effort must never trigger strikes or reset state.
	for i := range 5 {
		eng.Observe(codexSentinelObs{
			User:            "alice@example.com",
			RequestedModel:  "gpt-6.3-astra",
			ServedModel:     "gpt-6.3-astra",
			Effort:          "disabled",
			InputTokens:     5000,
			OutputTokens:    500,
			ReasoningTokens: 0,
			At:              base.Add(time.Duration(10+i) * time.Minute),
		})
	}
	if eng.Quarantined("alice@example.com", base.Add(15*time.Minute)) {
		t.Fatalf("persistent/disabled effort must not trigger low-reasoning quarantine")
	}

	// Mid-zone reasoning (64 <= 76 < 128) must neither pollute the healthy
	// baseline nor accrue a soft-degradation strike.
	eng.Observe(codexSentinelObs{
		User:            "alice@example.com",
		RequestedModel:  "gpt-6.3-astra",
		ServedModel:     "gpt-6.3-astra",
		Effort:          "high",
		InputTokens:     3000,
		OutputTokens:    400,
		ReasoningTokens: 76,
		At:              base.Add(16 * time.Minute),
	})
	if st := eng.Snapshot(base.Add(16 * time.Minute))["alice@example.com"]; st.Samples != 12 || st.MedianReasoning != 405 {
		t.Fatalf("mid-zone turn polluted baseline: got %+v", st)
	}

	// 6 consecutive soft drops (< clamp(0.20*405=81, 24, 64) = 64, ratio < 0.12)
	// with 2 of them >= 32k tokens -> long_context_soft_degraded with SHORT
	// quarantine (never direct 2h cold storage before fingerprint verification).
	for i := range 6 {
		inTok := 2500
		if i >= 4 {
			inTok = 35000
		}
		eng.Observe(codexSentinelObs{
			User:              "alice@example.com",
			RequestedModel:    "gpt-6.3-astra",
			ServedModel:       "gpt-6.3-astra",
			Effort:            "high",
			InputTokens:       inTok,
			CachedInputTokens: 400,
			OutputTokens:      400,
			ReasoningTokens:   32, // > 16 (not extreme collapse), < 64 and 32/400=0.08 < 0.12
			At:                base.Add(time.Duration(20+i) * time.Minute),
		})
	}
	checkAt := base.Add(26 * time.Minute)
	if !eng.Quarantined("alice@example.com", checkAt) {
		t.Fatalf("account should be soft-quarantined after 6 consecutive soft drops")
	}
	snap := eng.Snapshot(checkAt)
	st, ok := snap["alice@example.com"]
	if !ok || st.AlertKind != sentinelAlertLongContextSoftDegrade || st.Cold {
		t.Fatalf("snapshot = %+v, want non-cold %q", snap, sentinelAlertLongContextSoftDegrade)
	}

	// Pool-wide cold-start baseline detects soft degradation on a brand-new account
	// that has not yet built its own 6-sample window, holding it briefly for probing.
	for i := range 6 {
		eng.Observe(codexSentinelObs{
			User:              "bob@example.com",
			RequestedModel:    "gpt-6.3-astra",
			ServedModel:       "gpt-6.3-astra",
			Effort:            "high",
			InputTokens:       2400,
			CachedInputTokens: 200,
			OutputTokens:      350,
			ReasoningTokens:   30,
			At:                base.Add(time.Duration(27+i) * time.Minute),
		})
	}
	if !eng.Quarantined("bob@example.com", base.Add(33*time.Minute)) {
		t.Fatalf("cold-start account should use pool baseline to detect soft degradation")
	}
	if bobSt := eng.Snapshot(base.Add(33 * time.Minute))["bob@example.com"]; bobSt.AlertKind != sentinelAlertSoftDegraded || bobSt.Cold {
		t.Fatalf("bob = %+v, want non-cold %q", bobSt, sentinelAlertSoftDegraded)
	}

	// Instant self-healing on a healthy heavy-reasoning turn (>= 128 tokens) for non-cold alerts.
	eng.Observe(codexSentinelObs{
		User:            "alice@example.com",
		RequestedModel:  "gpt-6.3-astra",
		ServedModel:     "gpt-6.3-astra",
		Effort:          "high",
		InputTokens:     2500,
		OutputTokens:    350,
		ReasoningTokens: 360,
		At:              base.Add(34 * time.Minute),
	})
	if eng.Quarantined("alice@example.com", base.Add(35*time.Minute)) {
		t.Fatalf("healthy turn should self-heal non-cold quarantine")
	}
	if st := eng.Snapshot(base.Add(35 * time.Minute))["alice@example.com"]; st.AlertKind != "" || st.Quarantined || st.State != "healthy" || st.LastReasoning != 360 {
		t.Fatalf("healthy turn should clear alert and report healthy telemetry, got %+v", st)
	}

	// A fingerprint-confirmed cold account must NOT be cleared by a single passive reasoning turn.
	eng.NoteFingerprintResult("fp-cold@example.com", "gpt-6.3-astra", fpProbeVerdict{
		TargetModel:     "gpt-6.3-astra",
		DetectedModel:   "GPT-6.2-Sol",
		DetectedModelID: "gpt-6.2-sol",
		Confidence:      0.95,
		HasConfidence:   true,
		Margin:          1.8,
		Degraded:        true,
		ValidSamples:    3,
	}, base.Add(36*time.Minute))
	eng.Observe(codexSentinelObs{
		User:            "fp-cold@example.com",
		RequestedModel:  "gpt-6.3-astra",
		ServedModel:     "gpt-6.3-astra",
		Effort:          "high",
		InputTokens:     2500,
		OutputTokens:    350,
		ReasoningTokens: 360,
		At:              base.Add(37 * time.Minute),
	})
	if st := eng.Snapshot(base.Add(38 * time.Minute))["fp-cold@example.com"]; !st.Cold || st.AlertKind != sentinelAlertFingerprintMismatch {
		t.Fatalf("passive healthy turn must not clear fingerprint_mismatch cold storage, got %+v", st)
	}

	// Manual Clear resets bob's alert & quarantine.
	if !eng.Clear("bob@example.com") {
		t.Fatalf("Clear should report true for quarantined account")
	}
	if eng.Quarantined("bob@example.com", base.Add(38*time.Minute)) {
		t.Fatalf("bob should no longer be quarantined after Clear")
	}
}

func TestCodexSentinelExtremeCollapseAndRelapseEscalation(t *testing.T) {
	eng := newCodexSentinelEngine()
	base := time.Date(2026, 12, 18, 12, 0, 0, 0, time.UTC)

	// 5 consecutive <=16 reasoning turns -> low_reasoning (3m short quarantine, not cold).
	for i := range 5 {
		eng.Observe(codexSentinelObs{
			User:            "carol@example.com",
			RequestedModel:  "gpt-6.3-astra",
			ServedModel:     "gpt-6.3-astra",
			Effort:          "xhigh",
			InputTokens:     1500,
			OutputTokens:    150,
			ReasoningTokens: 8,
			At:              base.Add(time.Duration(i) * time.Minute),
		})
	}
	snap := eng.Snapshot(base.Add(5 * time.Minute))
	if snap["carol@example.com"].AlertKind != sentinelAlertLowReasoning || snap["carol@example.com"].Cold {
		t.Fatalf("first collapse = %+v, want non-cold %q", snap["carol@example.com"], sentinelAlertLowReasoning)
	}
	// Relapse within 30m -> escalates to effort_mismatch (5m short quarantine + confirm probe, never direct cold).
	for i := range 5 {
		eng.Observe(codexSentinelObs{
			User:            "carol@example.com",
			RequestedModel:  "gpt-6.3-astra",
			ServedModel:     "gpt-6.3-astra",
			Effort:          "xhigh",
			InputTokens:     1500,
			OutputTokens:    150,
			ReasoningTokens: 4,
			At:              base.Add(time.Duration(10+i) * time.Minute),
		})
	}
	snap = eng.Snapshot(base.Add(16 * time.Minute))
	if !snap["carol@example.com"].Quarantined || snap["carol@example.com"].Cold || snap["carol@example.com"].AlertKind != sentinelAlertEffortMismatch {
		t.Fatalf("relapse should escalate to short non-cold effort_mismatch, got %+v", snap["carol@example.com"])
	}
}

// TestCodexOpeningDowngradePreflightTransparentFailover verifies that when
// account 1 opens an SSE stream with a silently downgraded response.model
// (gpt-6-luna instead of gpt-6.3-astra), holdWriter intercepts it before any
// content bytes reach the client, transparently fails over to account 2,
// quarantines account 1, and demotes account 1 on subsequent turns.
func TestCodexOpeningDowngradePreflightTransparentFailover(t *testing.T) {
	codexSignedIn(t, "healthy@example.com")
	var mu sync.Mutex
	var seenAccts []string

	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/backend-api/codex/responses" {
			w.WriteHeader(404)
			return
		}
		acct := r.Header.Get("chatgpt-account-id")
		mu.Lock()
		seenAccts = append(seenAccts, acct)
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		if acct == "acct-1" {
			io.WriteString(w, sse(
				`data: {"type":"response.created","response":{"id":"r-bad","model":"gpt-6-luna"}}`,
				`data: {"type":"response.output_text.delta","delta":"DEGRADED_TEXT"}`,
				`data: {"type":"response.completed","response":{"id":"r-bad","model":"gpt-6-luna","usage":{"input_tokens":10,"output_tokens":5}}}`,
			))
			return
		}
		io.WriteString(w, sse(
			`data: {"type":"response.created","response":{"id":"r-good","model":"gpt-6.3-astra"}}`,
			`data: {"type":"response.output_text.delta","delta":"HEALTHY_REPLY"}`,
			`data: {"type":"response.completed","response":{"id":"r-good","model":"gpt-6.3-astra","usage":{"input_tokens":10,"output_tokens":5}}}`,
		))
	}))
	t.Cleanup(up.Close)
	old := provider.CodexBase
	provider.CodexBase = up.URL + "/backend-api/codex"
	t.Cleanup(func() { provider.CodexBase = old })

	s := New()
	post := func() *httptest.ResponseRecorder {
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{"model":"codex/gpt-6.3-astra","stream":true,"input":"hello"}`))
		req.Header.Set("Authorization", "Bearer magpie")
		req.Header.Set("Content-Type", "application/json")
		s.Handler().ServeHTTP(rec, req)
		return rec
	}

	// Turn 1: acct-1 opens with gpt-6-luna -> intercepted with ZERO degraded
	// bytes leaked, transparently fails over to acct-2 returning HEALTHY_REPLY.
	rec1 := post()
	if rec1.Code != http.StatusOK {
		t.Fatalf("turn 1 status %d: %s", rec1.Code, rec1.Body.String())
	}
	if strings.Contains(rec1.Body.String(), "DEGRADED_TEXT") || strings.Contains(rec1.Body.String(), "gpt-6-luna") {
		t.Fatalf("degraded bytes leaked to client: %s", rec1.Body.String())
	}
	if !strings.Contains(rec1.Body.String(), "HEALTHY_REPLY") {
		t.Fatalf("expected healthy failover reply, got: %s", rec1.Body.String())
	}
	if snap := CodexSentinelSnapshot(); !snap["me@example.com"].Quarantined || snap["me@example.com"].AlertKind != sentinelAlertModelMismatch {
		t.Fatalf("expected me@example.com quarantined for model_mismatch, got %+v", snap)
	}

	// Turn 2: quarantined acct-1 is demoted, so acct-2 is picked first directly.
	mu.Lock()
	before := len(seenAccts)
	mu.Unlock()
	rec2 := post()
	if rec2.Code != http.StatusOK || !strings.Contains(rec2.Body.String(), "HEALTHY_REPLY") {
		t.Fatalf("turn 2 status %d: %s", rec2.Code, rec2.Body.String())
	}
	mu.Lock()
	turn2Accts := append([]string(nil), seenAccts[before:]...)
	mu.Unlock()
	if len(turn2Accts) != 1 || turn2Accts[0] != "acct-2" {
		t.Fatalf("turn 2 should route directly to healthy acct-2 without retrying quarantined acct-1, got %v", turn2Accts)
	}
}

func TestCodexSentinelColdStorageLadderAndPersistence(t *testing.T) {
	diskPath := filepath.Join(t.TempDir(), "codex-sentinel.json")
	pathFn := func() string { return diskPath }
	eng := newPersistedCodexSentinelEngine(pathFn)
	base := time.Date(2026, 12, 19, 10, 0, 0, 0, time.UTC)

	// Hard downgrade enters Tier 1 cold storage (2h) and persists to disk.
	eng.NoteModelMismatch("cold@example.com", "gpt-6.3-astra", "gpt-6-luna", base)
	snap := eng.Snapshot(base.Add(30 * time.Minute))
	st := snap["cold@example.com"]
	if !st.Cold || st.ColdLevel != 1 || st.State != "cold" || !st.Quarantined {
		t.Fatalf("expected Tier 1 cold storage, got %+v", st)
	}
	if !st.QuarantinedUntil.Equal(base.Add(2 * time.Hour)) {
		t.Fatalf("Tier 1 until = %v, want %v", st.QuarantinedUntil, base.Add(2*time.Hour))
	}

	// Simulate process restart: a fresh engine loads cold storage from disk.
	reloaded := newPersistedCodexSentinelEngine(pathFn)
	if !reloaded.Quarantined("cold@example.com", base.Add(30*time.Minute)) {
		t.Fatalf("reloaded engine lost persisted cold storage")
	}
	// After 2h expires, account stays excluded (pending_recovery) until probe passes.
	after2h := base.Add(2*time.Hour + time.Minute)
	if !reloaded.Quarantined("cold@example.com", after2h) {
		t.Fatalf("expired cold-storage account must remain quarantined until recovery probe passes")
	}
	st = reloaded.Snapshot(after2h)["cold@example.com"]
	if st.State != "pending_recovery" || !st.PendingRecovery || !st.Cold {
		t.Fatalf("expected pending_recovery after cooldown, got %+v", st)
	}

	// Transient probe failure defers without escalating cold tier.
	job, ok := reloaded.ClaimNextProbe(after2h, nil)
	if !ok || job.Kind != codexProbeRecovery || job.User != "cold@example.com" {
		t.Fatalf("expected recovery job, got ok=%v job=%+v", ok, job)
	}
	if v := reloaded.FinishProbe(job, codexProbeOutcome{Transient: true, Reason: "429"}, after2h); v != "transient" {
		t.Fatalf("verdict = %q, want transient", v)
	}
	if got := reloaded.Snapshot(after2h.Add(time.Minute))["cold@example.com"]; got.ColdLevel != 1 || !got.PendingRecovery {
		t.Fatalf("transient failure must not escalate cold tier, got %+v", got)
	}
	// Respects sentinelProbeMinGap (15m) before retrying.
	if _, ok := reloaded.ClaimNextProbe(after2h.Add(10*time.Minute), nil); ok {
		t.Fatalf("ClaimNextProbe should enforce sentinelProbeMinGap")
	}

	// Failed recovery probes escalate cleanly: 3h -> 4h -> 6h -> 6h (capped at 6h).
	wantDurs := []time.Duration{3 * time.Hour, 4 * time.Hour, 6 * time.Hour, 6 * time.Hour}
	wantLevels := []int{2, 3, 4, 4}
	cur := after2h.Add(16 * time.Minute)
	for i, wantDur := range wantDurs {
		job, ok := reloaded.ClaimNextProbe(cur, nil)
		if !ok {
			t.Fatalf("step %d: expected recovery job at %v", i, cur)
		}
		v := reloaded.FinishProbe(job, codexProbeOutcome{
			Degraded:     true,
			HardMismatch: true,
			Model:        "gpt-6.3-astra",
			ServedModel:  "gpt-6-luna",
			Reason:       "still downgraded",
		}, cur)
		if v != "escalated_cold" {
			t.Fatalf("step %d: verdict = %q, want escalated_cold", i, v)
		}
		got := reloaded.Snapshot(cur.Add(time.Minute))["cold@example.com"]
		if got.ColdLevel != wantLevels[i] || !got.QuarantinedUntil.Equal(cur.Add(wantDur)) {
			t.Fatalf("step %d: level=%d until=%v, want level=%d until=%v", i, got.ColdLevel, got.QuarantinedUntil, wantLevels[i], cur.Add(wantDur))
		}
		cur = got.QuarantinedUntil.Add(time.Minute)
	}

	// Passing recovery probe re-admits the account and persists recovery to disk.
	job, ok = reloaded.ClaimNextProbe(cur, nil)
	if !ok {
		t.Fatalf("expected recovery job for final pass")
	}
	if v := reloaded.FinishProbe(job, codexProbeOutcome{Model: "gpt-6.3-astra", ServedModel: "gpt-6.3-astra", Reasoning: 210}, cur); v != "recovered" {
		t.Fatalf("verdict = %q, want recovered", v)
	}
	if reloaded.Quarantined("cold@example.com", cur.Add(time.Second)) {
		t.Fatalf("recovered account should no longer be quarantined")
	}
	reloaded2 := newPersistedCodexSentinelEngine(pathFn)
	if reloaded2.Quarantined("cold@example.com", cur.Add(time.Second)) {
		t.Fatalf("recovery should be persisted to disk")
	}
	if got := reloaded2.Snapshot(cur.Add(time.Second))["cold@example.com"]; got.State != "healthy" || got.Cold || got.ColdLevel != 0 {
		t.Fatalf("reloaded recovered state = %+v, want healthy", got)
	}
}

func TestCodexSentinelSuspectAutoVerifyAndConfirmNoDoubleEscalation(t *testing.T) {
	eng := newCodexSentinelEngine()
	base := time.Date(2026, 12, 19, 12, 0, 0, 0, time.UTC)

	// 1) 5-strike low_reasoning -> short quarantine + suspect probe -> confident fingerprint downgrade banishes to Tier 1 cold.
	for i := range 5 {
		eng.Observe(codexSentinelObs{
			User:            "suspect@example.com",
			RequestedModel:  "gpt-6.3-astra",
			ServedModel:     "gpt-6.3-astra",
			Effort:          "high",
			InputTokens:     1600,
			OutputTokens:    120,
			ReasoningTokens: 4,
			At:              base.Add(time.Duration(i) * time.Minute),
		})
	}
	t5 := base.Add(5 * time.Minute)
	if st := eng.Snapshot(t5)["suspect@example.com"]; st.Cold || !st.Quarantined || st.AlertKind != sentinelAlertLowReasoning {
		t.Fatalf("expected non-cold suspect quarantine, got %+v", st)
	}
	job, ok := eng.ClaimNextProbe(t5, nil)
	if !ok || job.Kind != codexProbeSuspect || !job.RequireReasoning {
		t.Fatalf("expected suspect probe, got ok=%v job=%+v", ok, job)
	}
	if st := eng.Snapshot(t5)["suspect@example.com"]; !st.Verifying || st.State != "verifying" {
		t.Fatalf("expected verifying state while probe in flight, got %+v", st)
	}
	if v := eng.FinishProbe(job, codexProbeOutcome{
		Degraded:        true,
		Model:           "gpt-6.3-astra",
		DetectedModel:   "GPT-6-Luna",
		DetectedModelID: "gpt-6-luna",
		Confidence:      0.94,
		HasConfidence:   true,
		Margin:          2.1,
		ProbeSamples:    3,
		Reason:          "fingerprint mismatch",
	}, t5); v != "banished_cold" {
		t.Fatalf("verdict = %q, want banished_cold", v)
	}
	if st := eng.Snapshot(t5.Add(time.Minute))["suspect@example.com"]; !st.Cold || st.ColdLevel != 1 || st.AlertKind != sentinelAlertFingerprintMismatch || st.DetectedModel != "GPT-6-Luna" {
		t.Fatalf("failed suspect probe must enter Tier 1 cold fingerprint_mismatch, got %+v", st)
	}

	// 2) 6-strike soft_degraded holds briefly (non-cold) + confirm probe;
	// uncertain defers without cold storage, and confident degrade enters Tier 1 only (never Tier 2).
	for i := range 6 {
		eng.Observe(codexSentinelObs{
			User:            "soft@example.com",
			RequestedModel:  "gpt-6.3-astra",
			ServedModel:     "gpt-6.3-astra",
			Effort:          "high",
			InputTokens:     2000,
			OutputTokens:    400,
			ReasoningTokens: 400,
			At:              base.Add(time.Duration(i) * time.Minute),
		})
	}
	for i := range 6 {
		eng.Observe(codexSentinelObs{
			User:            "soft@example.com",
			RequestedModel:  "gpt-6.3-astra",
			ServedModel:     "gpt-6.3-astra",
			Effort:          "high",
			InputTokens:     2400,
			OutputTokens:    400,
			ReasoningTokens: 30,
			At:              base.Add(time.Duration(10+i) * time.Minute),
		})
	}
	t16 := base.Add(16 * time.Minute)
	if st := eng.Snapshot(t16)["soft@example.com"]; st.Cold || !st.Quarantined {
		t.Fatalf("soft_degraded must wait for fingerprint confirmation before cold storage, got %+v", st)
	}
	job, ok = eng.ClaimNextProbe(t16, nil)
	if !ok || job.Kind != codexProbeConfirm || job.User != "soft@example.com" {
		t.Fatalf("expected confirm job for soft@example.com, got ok=%v job=%+v", ok, job)
	}
	if v := eng.FinishProbe(job, codexProbeOutcome{
		Uncertain:       true,
		Model:           "gpt-6.3-astra",
		DetectedModel:   "GPT-6.2-Sol",
		DetectedModelID: "gpt-6.2-sol",
		Confidence:      0.52,
		HasConfidence:   true,
		ProbeSamples:    5,
	}, t16); v != "uncertain" {
		t.Fatalf("verdict = %q, want uncertain", v)
	}
	if st := eng.Snapshot(t16.Add(time.Minute))["soft@example.com"]; st.Cold || !st.FingerprintUncertain {
		t.Fatalf("uncertain probe must not banish to cold storage, got %+v", st)
	}

	// Confident fingerprint release clears alert AND enforces 60m audit cooldown against repeated passive triggers.
	if v := eng.FinishProbe(codexProbeJob{User: "soft@example.com", Kind: codexProbeConfirm, Model: "gpt-6.3-astra", Gen: eng.accounts["soft@example.com"].probeGen}, codexProbeOutcome{
		Model:           "gpt-6.3-astra",
		ServedModel:     "gpt-6.3-astra",
		DetectedModel:   "GPT-6.3-Astra",
		DetectedModelID: "gpt-6.3-astra",
		Confidence:      0.96,
		HasConfidence:   true,
		ProbeSamples:    3,
	}, t16.Add(2*time.Minute)); v != "released" {
		t.Fatalf("verdict = %q, want released", v)
	}
	if st := eng.Snapshot(t16.Add(3 * time.Minute))["soft@example.com"]; st.Cold || st.AlertKind != "" || st.DetectedModel != "GPT-6.3-Astra" || st.Confidence != 0.96 {
		t.Fatalf("healthy confirmation should clear alert and retain fingerprint badge, got %+v", st)
	}
	for i := range 6 {
		eng.Observe(codexSentinelObs{
			User:            "soft@example.com",
			RequestedModel:  "gpt-6.3-astra",
			ServedModel:     "gpt-6.3-astra",
			Effort:          "high",
			InputTokens:     2400,
			OutputTokens:    400,
			ReasoningTokens: 20,
			At:              t16.Add(time.Duration(20+i) * time.Minute),
		})
	}
	if eng.hasPendingSuspect(t16.Add(30 * time.Minute)) {
		t.Fatalf("audit cooldown (60m) must suppress repeated suspect probing right after healthy confirmation")
	}

	// Once a confirm probe confirms degradation on an already-cold account, it stays at Tier 1 (no double escalation).
	eng.NoteModelMismatch("already-cold@example.com", "gpt-6.3-astra", "gpt-6-luna", t16)
	if v := eng.FinishProbe(codexProbeJob{User: "already-cold@example.com", Kind: codexProbeConfirm, Model: "gpt-6.3-astra", Gen: eng.accounts["already-cold@example.com"].probeGen}, codexProbeOutcome{
		Degraded:        true,
		Model:           "gpt-6.3-astra",
		DetectedModel:   "GPT-6-Luna",
		DetectedModelID: "gpt-6-luna",
		Confidence:      0.97,
		HasConfidence:   true,
		ProbeSamples:    3,
	}, t16.Add(time.Minute)); v != "confirmed_cold" {
		t.Fatalf("verdict = %q, want confirmed_cold", v)
	}
	if st := eng.Snapshot(t16.Add(2 * time.Minute))["already-cold@example.com"]; !st.Cold || st.ColdLevel != 1 {
		t.Fatalf("confirm probe must stay at Tier 1 (no double escalation), got %+v", st)
	}
}

func TestCodexFingerprintDetectorLoadsAndScores(t *testing.T) {
	det, err := fpActiveDetector()
	if err != nil {
		t.Fatalf("fpActiveDetector: %v", err)
	}
	if det.source != "bundled" {
		t.Fatalf("detector source = %q, want bundled", det.source)
	}
	if !det.hasCal || det.calTau <= 0 {
		t.Fatalf("expected calibrated detector, got hasCal=%v tau=%v", det.hasCal, det.calTau)
	}
	for _, id := range []string{"gpt-6.3-astra", "gpt-6.2-sol", "gpt-6-luna", "qwen4-35b-a3b"} {
		if !fpIsModelInBank(id, det.models) {
			t.Errorf("expected model %q in bundled fingerprint bank", id)
		}
	}

	// parseFPNumbers returns the longest contiguous in-range run unbroken by letters
	// (matching Codex-Tools' parse_numbers: [12 355] vs [42 99 7]).
	nums := parseFPNumbers("12, 355, 0, 356, foo, 42\n99; 7")
	if len(nums) != 3 || nums[0] != 42 || nums[1] != 99 || nums[2] != 7 {
		t.Fatalf("parseFPNumbers got %v, want [42 99 7]", nums)
	}
	if min := fpMinNumbersForExpected(300); min <= 0 || min > 300 {
		t.Fatalf("unexpected fpMinNumbersForExpected(300) = %d", min)
	}

	// Deterministic counting must be rejected as not model-like.
	counting := make([]uint32, 300)
	for i := range counting {
		counting[i] = uint32(i + 1)
	}
	if fpSequenceModelLike([][]uint32{counting}) {
		t.Fatalf("expected monotonic counting sequence to fail fpSequenceModelLike")
	}

	// Degradation evaluation rules (in-bank vs out-of-bank).
	for _, tc := range []struct {
		target, id, display string
		inBank              bool
		wantDegr, wantKnown bool
	}{
		{"gpt-6.3-astra", "gpt-6.3-astra", "GPT-6.3-Astra", true, false, true},
		{"gpt-6.3-astra", "gpt-6.2-sol", "GPT-6.2-Sol", true, true, true},
		{"gpt-6.3-astra", "gpt-6-luna", "GPT-6-Luna", true, true, true},
		{"gpt-6.9-future", "gpt-6-luna", "GPT-6-Luna", false, true, true},
		{"gpt-6.9-future", "gpt-6.3-astra", "GPT-6.3-Astra", false, false, false},
	} {
		degr, known := fpEvaluateDegradation(tc.target, tc.id, tc.display, tc.inBank)
		if degr != tc.wantDegr || known != tc.wantKnown {
			t.Errorf("fpEvaluateDegradation(%q,%q,%v) = (%v,%v), want (%v,%v)",
				tc.target, tc.id, tc.inBank, degr, known, tc.wantDegr, tc.wantKnown)
		}
	}

	ru := fpModelScore{model: "gpt-6.3-astra", displayName: "GPT-6.3-Astra", score: 1.0}
	topDegr := fpModelScore{model: "gpt-6.2-sol", displayName: "GPT-6.2-Sol", score: 1.5, probability: 0.90, hasProb: true}
	if !fpVerdictConfident(topDegr, &ru) {
		t.Fatalf("expected confident degraded verdict")
	}
	lowTop := fpModelScore{model: "gpt-6.2-sol", displayName: "GPT-6.2-Sol", score: 1.2, probability: 0.70, hasProb: true}
	if fpVerdictConfident(lowTop, &ru) {
		t.Fatalf("expected low-confidence degraded verdict to be uncertain")
	}
	topNorm := fpModelScore{model: "gpt-6.3-astra", displayName: "GPT-6.3-Astra", score: 2.0, probability: 0.55, hasProb: true}
	if !fpNormalUncertain("gpt-6.3-astra", topNorm, &topDegr, false) {
		t.Fatalf("expected low-probability normal verdict to be flagged uncertain")
	}

	// Score 3 synthetic alternating high/low sequences to confirm zero panics,
	// finite descending rankings, and calibrated probabilities summing to ~1.0.
	mkSeq := func(seed uint64) string {
		s := seed
		parts := make([]string, 300)
		for i := range 300 {
			s = s*6364136223846793005 + 1442695040888963407
			span := uint32((s >> 32) % 120)
			val := 1 + span
			if i%2 == 1 {
				val = 236 + span
			}
			parts[i] = strconv.Itoa(int(val))
		}
		return strings.Join(parts, " ")
	}
	analysis, err := analyzeFPOutputs([]fpOutputSample{
		{text: mkSeq(11), expectedCount: 300},
		{text: mkSeq(29), expectedCount: 300},
		{text: mkSeq(47), expectedCount: 300},
	}, false)
	if err != nil {
		t.Fatalf("analyzeFPOutputs: %v", err)
	}
	if analysis.decision != "scored" || analysis.usedOutputs != 3 || len(analysis.results) != len(det.models) {
		t.Fatalf("unexpected analysis: decision=%q used=%d len=%d", analysis.decision, analysis.usedOutputs, len(analysis.results))
	}
	probSum := 0.0
	for i, r := range analysis.results {
		if math.IsNaN(r.score) || math.IsInf(r.score, 0) || math.IsNaN(r.probability) || !r.hasProb {
			t.Fatalf("invalid score/prob at %d: %+v", i, r)
		}
		if i > 0 && analysis.results[i-1].score < r.score {
			t.Fatalf("results not sorted descending at %d: %v < %v", i, analysis.results[i-1].score, r.score)
		}
		probSum += r.probability
	}
	if math.Abs(probSum-1.0) > 1e-6 {
		t.Fatalf("calibrated probability sum = %v, want ~1.0", probSum)
	}
}

func TestCodexSentinelBackgroundLoopEndToEndAndQuotaFloor(t *testing.T) {
	codexSignedIn(t, "healthy@example.com")
	var mu sync.Mutex
	var hits int
	mode := "degraded"

	oldHook := codexProbeQuotaHook
	oldOverride := codexSentinelProbeOverride
	t.Cleanup(func() {
		codexProbeQuotaHook = oldHook
		codexSentinelProbeOverride = oldOverride
	})
	codexSentinelProbeOverride = func(_ context.Context, model, _, _ string) codexProbeOutcome {
		mu.Lock()
		hits++
		m := mode
		mu.Unlock()
		if m == "degraded" {
			return codexProbeOutcome{
				Degraded:        true,
				Model:           model,
				DetectedModel:   "GPT-6.2-Sol",
				DetectedModelID: "gpt-6.2-sol",
				Confidence:      0.95,
				HasConfidence:   true,
				Margin:          1.8,
				ProbeSamples:    3,
				Reason:          "fingerprint downgraded",
			}
		}
		return codexProbeOutcome{
			Model:           model,
			ServedModel:     model,
			DetectedModel:   "GPT-6.3-Astra",
			DetectedModelID: "gpt-6.3-astra",
			Confidence:      0.96,
			HasConfidence:   true,
			Margin:          2.0,
			ProbeSamples:    3,
			Reasoning:       180,
		}
	}

	s := New()
	base := time.Date(2026, 12, 19, 14, 0, 0, 0, time.UTC)
	codexSentinel.NoteModelMismatch("me@example.com", "gpt-6.3-astra", "gpt-6-luna", base)

	// Expired cold storage, but 5h remaining quota < 20% -> must skip without probing.
	expired := base.Add(2*time.Hour + time.Minute)
	codexProbeQuotaHook = func(_ *provider.Provider, _ string, _ time.Time) (bool, bool) {
		return false, true
	}
	if s.runCodexSentinelStep(context.Background(), expired) {
		t.Fatalf("expected step to skip account below 5h quota floor")
	}
	mu.Lock()
	h0 := hits
	mu.Unlock()
	if h0 != 0 {
		t.Fatalf("expected 0 probe calls while below quota floor, got %d", h0)
	}

	// Quota safe, fingerprint confirms downgrade -> escalates to Tier 2 (3h) cold storage.
	codexProbeQuotaHook = func(_ *provider.Provider, _ string, _ time.Time) (bool, bool) {
		return true, true
	}
	if !s.runCodexSentinelStep(context.Background(), expired) {
		t.Fatalf("expected recovery step to run when quota is safe")
	}
	st := codexSentinel.Snapshot(expired.Add(time.Minute))["me@example.com"]
	if !st.Cold || st.ColdLevel != 2 || st.AlertKind != sentinelAlertFingerprintMismatch || !st.QuarantinedUntil.Equal(expired.Add(3*time.Hour)) {
		t.Fatalf("degraded recovery probe should escalate to Tier 2 (3h), got %+v", st)
	}

	// After 3h expires, healthy fingerprint match re-admits account and keeps badge!
	after3h := expired.Add(3*time.Hour + time.Minute)
	mu.Lock()
	mode = "healthy"
	mu.Unlock()
	if !s.runCodexSentinelStep(context.Background(), after3h) {
		t.Fatalf("expected recovery step to run after Tier 2 expiry")
	}
	if codexSentinel.Quarantined("me@example.com", after3h.Add(time.Second)) {
		t.Fatalf("healthy recovery probe should re-admit me@example.com")
	}
	if got := codexSentinel.Snapshot(after3h.Add(time.Second))["me@example.com"]; got.State != "healthy" || got.Cold || got.DetectedModel != "GPT-6.3-Astra" || got.Confidence != 0.96 {
		t.Fatalf("expected healthy state with fingerprint badge after recovery, got %+v", got)
	}
}

func TestCodexSentinelUncertainAutoRecheckAndLegacyBackoffClamp(t *testing.T) {
	diskPath := filepath.Join(t.TempDir(), "codex-sentinel.json")
	pathFn := func() string { return diskPath }
	eng := newPersistedCodexSentinelEngine(pathFn)
	base := time.Date(2026, 12, 21, 16, 0, 0, 0, time.UTC)

	// An Uncertain (mixed-routing) fingerprint result is persisted and auto-rechecked
	// after sentinelUncertainRecheck (90m) instead of staying stuck forever.
	eng.NoteFingerprintResult("mixed@example.com", "gpt-6.3-astra", fpProbeVerdict{
		TargetModel:     "gpt-6.3-astra",
		DetectedModel:   "gpt-6.3-astra",
		DetectedModelID: "gpt-6.3-astra",
		Uncertain:       true,
		MixedRouting:    true,
		ValidSamples:    5,
	}, base)
	if _, ok := eng.ClaimNextProbe(base.Add(30*time.Minute), nil); ok {
		t.Fatalf("uncertain account should wait for sentinelUncertainRecheck before background retry")
	}
	reloaded := newPersistedCodexSentinelEngine(pathFn)
	t90 := base.Add(sentinelUncertainRecheck + time.Minute)
	job, ok := reloaded.ClaimNextProbe(t90, nil)
	if !ok || job.User != "mixed@example.com" || job.Kind != codexProbeSuspect {
		t.Fatalf("expected uncertain account to be auto-rechecked after 90m, got ok=%v job=%+v", ok, job)
	}
	if v := reloaded.FinishProbe(job, codexProbeOutcome{
		Model:           "gpt-6.3-astra",
		ServedModel:     "gpt-6.3-astra",
		DetectedModel:   "gpt-6.3-astra",
		DetectedModelID: "gpt-6.3-astra",
		Confidence:      0.99,
		HasConfidence:   true,
		ProbeSamples:    3,
	}, t90); v != "released" {
		t.Fatalf("verdict = %q, want released", v)
	}
	if got := reloaded.Snapshot(t90.Add(time.Second))["mixed@example.com"]; got.FingerprintUncertain || got.State != "healthy" {
		t.Fatalf("rechecked uncertain account should become healthy, got %+v", got)
	}

	// Legacy persisted 12h/24h cold-storage windows clamp down to the 6h cap on reload.
	eng2 := newPersistedCodexSentinelEngine(pathFn)
	eng2.mu.Lock()
	eng2.ensureLoadedLocked()
	eng2.accounts["legacy@example.com"] = &codexSentinelAccountState{
		user:             "legacy@example.com",
		cold:             true,
		coldLevel:        5,
		lastProbeAt:      base,
		quarantinedUntil: base.Add(24 * time.Hour),
		alertKind:        sentinelAlertFingerprintMismatch,
		alertModel:       "gpt-6.3-astra",
		baselines:        map[string][]int{},
	}
	eng2.mu.Unlock()
	eng2.save()

	clamped := newPersistedCodexSentinelEngine(pathFn)
	got := clamped.Snapshot(base.Add(time.Hour))["legacy@example.com"]
	wantCap := base.Add(6 * time.Hour)
	if got.ColdLevel != len(sentinelColdBackoff) || !got.QuarantinedUntil.Equal(wantCap) {
		t.Fatalf("legacy 24h cold entry should clamp to level=%d until=%v, got level=%d until=%v",
			len(sentinelColdBackoff), wantCap, got.ColdLevel, got.QuarantinedUntil)
	}
}

func TestCodexHeaderDowngradePreflightAndEventHeaders(t *testing.T) {
	// Event header openai-model wins over JSON response.model.
	ev := []byte("data: {\"type\":\"response.created\",\"response\":{\"model\":\"gpt-6.3-astra\",\"headers\":{\"openai-model\":\"gpt-6-luna\"}}}\n\n")
	if got := codexOpeningModel(ev); got != "gpt-6-luna" {
		t.Fatalf("codexOpeningModel(event headers) = %q, want gpt-6-luna", got)
	}

	codexSignedIn(t, "healthy@example.com")
	var mu sync.Mutex
	var seen []string
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/backend-api/codex/responses" {
			w.WriteHeader(404)
			return
		}
		acct := r.Header.Get("chatgpt-account-id")
		mu.Lock()
		seen = append(seen, acct)
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		if acct == "acct-1" {
			// Real ChatGPT downgrade shape: header names gpt-6-luna while JSON echoes gpt-6.3-astra!
			w.Header().Set("Openai-Model", "gpt-6-luna")
			io.WriteString(w, sse(
				`data: {"type":"response.created","response":{"id":"r-hdr-bad","model":"gpt-6.3-astra"}}`,
				`data: {"type":"response.output_text.delta","delta":"HEADER_DEGRADED"}`,
				`data: {"type":"response.completed","response":{"id":"r-hdr-bad","model":"gpt-6.3-astra","usage":{"input_tokens":10,"output_tokens":5}}}`,
			))
			return
		}
		w.Header().Set("Openai-Model", "gpt-6.3-astra")
		io.WriteString(w, sse(
			`data: {"type":"response.created","response":{"id":"r-hdr-ok","model":"gpt-6.3-astra"}}`,
			`data: {"type":"response.output_text.delta","delta":"HEADER_HEALTHY"}`,
			`data: {"type":"response.completed","response":{"id":"r-hdr-ok","model":"gpt-6.3-astra","usage":{"input_tokens":10,"output_tokens":5}}}`,
		))
	}))
	t.Cleanup(up.Close)
	oldBase := provider.CodexBase
	provider.CodexBase = up.URL + "/backend-api/codex"
	t.Cleanup(func() { provider.CodexBase = oldBase })

	s := New()
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{"model":"codex/gpt-6.3-astra","stream":true,"input":"hello"}`))
	req.Header.Set("Authorization", "Bearer magpie")
	req.Header.Set("Content-Type", "application/json")
	s.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status %d: %s", rec.Code, rec.Body.String())
	}
	if strings.Contains(rec.Body.String(), "HEADER_DEGRADED") || !strings.Contains(rec.Body.String(), "HEADER_HEALTHY") {
		t.Fatalf("expected clean header-downgrade failover, got: %s", rec.Body.String())
	}
	if st := CodexSentinelSnapshot()["me@example.com"]; !st.Cold || st.AlertKind != sentinelAlertModelMismatch || st.ServedModel != "gpt-6-luna" {
		t.Fatalf("expected me@example.com banished to cold storage from Openai-Model header, got %+v", st)
	}
}

func TestCodexKeepAtOnceAndLaneMateSkipColdAccounts(t *testing.T) {
	resetCodexSentinel()
	t.Cleanup(resetCodexSentinel)

	now := time.Now()
	codexSentinel.NoteModelMismatch("cold@example.com", "gpt-6.3-astra", "gpt-6-luna", now)

	mk := func(user string, rank int) candidate {
		lim := 1
		return candidate{
			p: provider.Provider{
				ID:             "codex",
				Name:           "ChatGPT",
				MaxConcurrency: &lim,
				Account:        &provider.Account{Agent: "codex", User: user},
			},
			model: "gpt-6.3-astra",
			rest:  "codex@" + user,
			rank:  rank,
		}
	}

	cCold := mk("cold@example.com", 0)
	cGood1 := mk("good1@example.com", 1)
	cGood2 := mk("good2@example.com", 2)

	// keepAtOnce(2) must promote healthy reserve good2 over cold@example.com!
	kept, aside := keepAtOnce(2, []candidate{cCold, cGood1, cGood2}, nil)
	if len(kept) != 2 || kept[0].p.Account.User != "good1@example.com" || kept[1].p.Account.User != "good2@example.com" {
		t.Fatalf("keepAtOnce kept = [%s, %s], want [good1, good2]", kept[0].p.Account.User, kept[1].p.Account.User)
	}
	if len(aside) != 1 || aside[0].p.Account.User != "cold@example.com" || aside[0].reserve != 2 {
		t.Fatalf("keepAtOnce aside = %+v, want cold@example.com marked reserve=2", aside)
	}

	// laneMate must skip a free cold account and choose the healthy mate instead.
	s := New()
	rel, _, err := s.lanes.take(context.Background(), cGood1.who(), 1, 0, 0, nil)
	if err != nil {
		t.Fatalf("take lane: %v", err)
	}
	defer rel()
	cands := []candidate{cGood1, cCold, cGood2}
	if idx := s.laneMate(cands, 0, false, nil); idx != 2 {
		t.Fatalf("laneMate picked index %d (%s), want 2 (good2@example.com)", idx, cands[max(idx, 0)].p.Account.User)
	}
	// If only a cold account stands behind a busy account, laneMate must NOT spill onto it.
	if idx := s.laneMate([]candidate{cGood1, cCold}, 0, false, nil); idx != -1 {
		t.Fatalf("laneMate must not spill onto cold account, got index %d", idx)
	}
}
