package provider

import (
	"testing"
	"time"
)

// TestDefaultAccountCapWildcard verifies that setting a provider-wide default
// window cap via DefaultAccountCap ("*") — e.g. 5 hours at 80.5% (19.5% floor)
// — applies to every account automatically while honoring per-account overrides
// and 100% opt-outs.
func TestDefaultAccountCapWildcard(t *testing.T) {
	home := signIn(t)
	rememberLogins(true)
	codexSignIn(t, home, "vip@example.com", "r-vip")
	rememberLogins(true)

	// Set a provider-wide default 5h cap of 80.5% (preserving 19.5% remaining).
	if err := SetWindowCap("codex", DefaultAccountCap, "5 hours", 80.5); err != nil {
		t.Fatalf("SetWindowCap(*): %v", err)
	}
	// Opt vip@ out of the 5h default (100% = no cap on that window).
	if err := SetWindowCap("codex", "vip@example.com", "5 hours", 100); err != nil {
		t.Fatalf("SetWindowCap(vip, 100): %v", err)
	}

	p, err := Find("codex")
	if err != nil {
		t.Fatal(err)
	}
	// Regular account (and any future account) inherits the 80.5% 5h cap.
	meCaps := p.CapsOf("me@example.com")
	if share, _ := meCaps.Of("5 hours"); share != 80.5 {
		t.Fatalf("me@ 5h cap = %v, want 80.5", share)
	}
	newCaps := p.CapsOf("brandnew@example.com")
	if share, _ := newCaps.Of("5 hours"); share != 80.5 {
		t.Fatalf("brandnew@ 5h cap = %v, want 80.5", share)
	}
	// vip@ opted out with 100 -> 0 (uncapped).
	vipCaps := p.CapsOf("vip@example.com")
	if share, _ := vipCaps.Of("5 hours"); share != 0 {
		t.Fatalf("vip@ 5h cap = %v, want 0 (opted out)", share)
	}

	// Verify Allowance.CapHeld enforces the inherited 5h cap.
	now := time.Date(2026, 12, 18, 12, 0, 0, 0, time.UTC)
	al := Allowance{{Name: "5 hours", Used: 81, Resets: now.Add(2 * time.Hour)}}
	if hold := al.CapHeld("gpt-6.3-astra", meCaps, now); hold == nil || hold.Cap != 80.5 {
		t.Fatalf("me@ at 81%% should be held by 80.5%% default cap, got %+v", hold)
	}
	if hold := al.CapHeld("gpt-6.3-astra", vipCaps, now); hold != nil {
		t.Fatalf("vip@ opted out should not be held, got %+v", hold)
	}

	// Provider-wide default whole-account cap works too and can be cleared.
	if err := SetAccountCap("codex", DefaultAccountCap, 75); err != nil {
		t.Fatalf("SetAccountCap(*): %v", err)
	}
	p, _ = Find("codex")
	if got := p.AccountCap("me@example.com"); got != 75 {
		t.Fatalf("inherited AccountCap = %v, want 75", got)
	}
	if err := SetAccountCap("codex", DefaultAccountCap, 0); err != nil {
		t.Fatalf("clear SetAccountCap(*): %v", err)
	}
	if err := SetWindowCap("codex", DefaultAccountCap, "5 hours", 0); err != nil {
		t.Fatalf("clear SetWindowCap(*): %v", err)
	}
	p, _ = Find("codex")
	if share, _ := p.CapsOf("me@example.com").Of("5 hours"); share != 0 {
		t.Fatalf("after clearing wildcard cap, got %v", share)
	}
}
