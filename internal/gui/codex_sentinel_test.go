package gui

import (
	"testing"
	"time"

	"github.com/CleoCheng/magpie/internal/gateway"
	"github.com/CleoCheng/magpie/internal/provider"
)

func TestCodexSentinelExposedInProviderInfoAndAccountRests(t *testing.T) {
	wasRests, wasNotices, wasSentinel := restsUnder, limitNoticesUnder, codexSentinelSnapshot
	t.Cleanup(func() {
		restsUnder, limitNoticesUnder, codexSentinelSnapshot = wasRests, wasNotices, wasSentinel
	})
	restsUnder = func(string) []gateway.Rest { return nil }
	limitNoticesUnder = func(string) []gateway.LimitNotice { return nil }

	until := time.Now().Add(20 * time.Minute).UTC().Truncate(time.Second)
	at := time.Now().UTC().Truncate(time.Second)
	codexSentinelSnapshot = func() map[string]gateway.CodexSentinelStatus {
		return map[string]gateway.CodexSentinelStatus{
			"alice@example.com": {
				User:             "alice@example.com",
				State:            "warn",
				AlertKind:        "soft_degraded",
				AlertReason:      "reasoning dropped to 28 vs baseline 400 on gpt-6.3-astra (high)",
				Model:            "gpt-6.3-astra",
				AlertAt:          at,
				QuarantinedUntil: until,
				Quarantined:      true,
			},
			"bob@example.com": {
				User:                 "bob@example.com",
				State:                "healthy",
				Model:                "gpt-6.3-astra",
				ServedModel:          "gpt-6.3-astra",
				DetectedModel:        "GPT-6.3-Astra",
				DetectedModelID:      "gpt-6.3-astra",
				Confidence:           0.96,
				Margin:               1.42,
				FingerprintUncertain: false,
				ProbeSamples:         3,
				LastReasoning:        260,
				MedianReasoning:      240,
				Samples:              8,
				LastAt:               at,
			},
			"cold@example.com": {
				User:             "cold@example.com",
				State:            "pending_recovery",
				AlertKind:        "model_mismatch",
				AlertReason:      "requested gpt-6.3-astra, upstream served gpt-6-luna",
				Model:            "gpt-6.3-astra",
				ServedModel:      "gpt-6-luna",
				AlertAt:          at.Add(-3 * time.Hour),
				QuarantinedUntil: at.Add(-1 * time.Hour),
				Quarantined:      true,
				Cold:             true,
				PendingRecovery:  true,
				ColdLevel:        2,
			},
		}
	}

	p := provider.Provider{
		ID:      "codex",
		Name:    "Codex",
		Account: &provider.Account{Agent: "codex", User: "alice@example.com"},
	}
	info := providerInfo(p, nil)
	bob := info.CodexSentinel["bob@example.com"]
	if len(info.CodexSentinel) != 3 || info.CodexSentinel["alice@example.com"].AlertKind != "soft_degraded" || bob.State != "healthy" || bob.DetectedModel != "GPT-6.3-Astra" || bob.Confidence != 0.96 || bob.FingerprintUncertain || bob.ProbeSamples != 3 || !info.CodexSentinel["cold@example.com"].Cold || !info.CodexSentinel["cold@example.com"].PendingRecovery {
		t.Fatalf("CodexSentinel = %+v", info.CodexSentinel)
	}
	rs := info.AccountRests["alice@example.com"]
	if len(rs) != 1 || rs[0].Why != "degraded" || rs[0].By != "soft_degraded" || rs[0].Key != "codex@alice@example.com" || rs[0].Notice {
		t.Fatalf("AccountRests = %+v", rs)
	}
	coldRs := info.AccountRests["cold@example.com"]
	if len(coldRs) != 1 || coldRs[0].Why != "degraded" || coldRs[0].By != "model_mismatch" || coldRs[0].Notice {
		t.Fatalf("cold AccountRests = %+v", coldRs)
	}
	if len(info.AccountRests["bob@example.com"]) != 0 {
		t.Fatalf("healthy sentinel account leaked into AccountRests: %+v", info.AccountRests["bob@example.com"])
	}

	// Non-codex providers never include Codex sentinel entries.
	other := provider.Provider{
		ID:      "claude",
		Name:    "Claude",
		Account: &provider.Account{Agent: "claude", User: "alice@example.com"},
	}
	otherInfo := providerInfo(other, nil)
	if len(otherInfo.CodexSentinel) != 0 || len(otherInfo.AccountRests) != 0 {
		t.Fatalf("non-codex provider leaked sentinel state: %+v %+v", otherInfo.CodexSentinel, otherInfo.AccountRests)
	}
}
