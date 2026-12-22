package gateway

import (
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
)

func isUUIDv4(s string) bool {
	if len(s) != 36 {
		return false
	}
	for i, ch := range s {
		switch i {
		case 8, 13, 18, 23:
			if ch != '-' {
				return false
			}
		case 14:
			if ch != '4' {
				return false
			}
		case 19:
			if ch != '8' && ch != '9' && ch != 'a' && ch != 'b' {
				return false
			}
		default:
			if !((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f')) {
				return false
			}
		}
	}
	return true
}

func TestScopeCodexAccountIsolationAndDeterminism(t *testing.T) {
	fresh(t)
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("XDG_CONFIG_HOME", filepath.Join(home, ".config"))

	in := http.Header{}
	in.Set("Chatgpt-Account-Id", "acct-native")

	makeReq := func(outAcct string) (*http.Request, []byte) {
		body := []byte(`{"model":"gpt-6.3-astra","prompt_cache_key":"raw-thread-1","input":"hi"}`)
		req := httptest.NewRequest(http.MethodPost, "https://chatgpt.com/backend-api/codex/responses", strings.NewReader(string(body)))
		req.Header.Set("Chatgpt-Account-Id", outAcct)
		req.Header.Set("X-Codex-Installation-Id", "raw-install-1")
		req.Header.Set("X-Codex-Window-Id", "raw-thread-1:2")
		req.Header.Set("Session-Id", "raw-thread-1")
		req.Header.Set("Thread-Id", "raw-thread-1")
		req.Header.Set("X-Codex-Parent-Thread-Id", "raw-parent-1")
		req.Header.Set("X-Client-Request-Id", "raw-req-1")
		req.Header.Set("Traceparent", "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01")
		req.Header.Set("Tracestate", "vendor=1")
		return req, body
	}

	// Native Codex account keeps raw IDs but strips W3C trace headers.
	reqNative, bodyNative := makeReq("acct-native")
	bodyNative = scopeCodexAccount(in, reqNative, bodyNative, "codex\x00u1\x00acct-native")
	if reqNative.Header.Get("X-Codex-Installation-Id") != "raw-install-1" {
		t.Fatalf("native account should keep raw installation id, got %q", reqNative.Header.Get("X-Codex-Installation-Id"))
	}
	if got := topGet(bodyNative, "prompt_cache_key").String(); got != "raw-thread-1" {
		t.Fatalf("native account should keep raw prompt_cache_key, got %q", got)
	}
	if reqNative.Header.Get("Traceparent") != "" || reqNative.Header.Get("Tracestate") != "" {
		t.Fatalf("trace headers should be stripped")
	}

	// Pool account A: deterministic across turns, valid UUIDv4, preserves :2 window suffix,
	// aligns session-id == thread-id == prompt_cache_key == window prefix, fresh x-client-request-id.
	reqA1, bodyA1 := makeReq("acct-a")
	bodyA1 = scopeCodexAccount(in, reqA1, bodyA1, "codex\x00a@example.com\x00acct-a")
	reqA2, bodyA2 := makeReq("acct-a")
	bodyA2 = scopeCodexAccount(in, reqA2, bodyA2, "codex\x00a@example.com\x00acct-a")

	instA1 := reqA1.Header.Get("X-Codex-Installation-Id")
	if !isUUIDv4(instA1) || instA1 == "raw-install-1" {
		t.Fatalf("expected scoped UUIDv4 installation id, got %q", instA1)
	}
	if instA1 != reqA2.Header.Get("X-Codex-Installation-Id") {
		t.Fatalf("same account installation id must be deterministic across turns")
	}

	sidA1 := reqA1.Header.Get("Session-Id")
	tidA1 := reqA1.Header.Get("Thread-Id")
	pckA1 := topGet(bodyA1, "prompt_cache_key").String()
	winA1 := reqA1.Header.Get("X-Codex-Window-Id")
	if !isUUIDv4(sidA1) || sidA1 != tidA1 || sidA1 != pckA1 {
		t.Fatalf("session-id=%q thread-id=%q prompt_cache_key=%q should match as one scoped UUIDv4", sidA1, tidA1, pckA1)
	}
	if winA1 != sidA1+":2" {
		t.Fatalf("x-codex-window-id=%q, want %q", winA1, sidA1+":2")
	}
	if sidA1 != reqA2.Header.Get("Session-Id") || pckA1 != topGet(bodyA2, "prompt_cache_key").String() {
		t.Fatalf("same account session/cache key must stay stable for prompt caching")
	}
	if reqA1.Header.Get("X-Client-Request-Id") == reqA2.Header.Get("X-Client-Request-Id") {
		t.Fatalf("x-client-request-id must be freshly generated per attempt")
	}
	if reqA1.Header.Get("Traceparent") != "" || reqA1.Header.Get("Tracestate") != "" {
		t.Fatalf("trace headers must be stripped on pool accounts")
	}

	// Pool account B: completely uncorrelated with account A.
	reqB, bodyB := makeReq("acct-b")
	bodyB = scopeCodexAccount(in, reqB, bodyB, "codex\x00b@example.com\x00acct-b")
	if reqB.Header.Get("X-Codex-Installation-Id") == instA1 {
		t.Fatalf("different accounts must not share installation id")
	}
	if reqB.Header.Get("Session-Id") == sidA1 {
		t.Fatalf("different accounts must not share session-id")
	}
	if topGet(bodyB, "prompt_cache_key").String() == pckA1 {
		t.Fatalf("different accounts must not share prompt_cache_key")
	}
	if reqB.Header.Get("X-Codex-Parent-Thread-Id") == reqA1.Header.Get("X-Codex-Parent-Thread-Id") {
		t.Fatalf("different accounts must not share parent-thread-id")
	}

	// Subagent parent-thread-id on account A matches parent's thread-id on account A.
	childReq := httptest.NewRequest(http.MethodPost, "https://chatgpt.com/backend-api/codex/responses", strings.NewReader(`{"model":"gpt-6.3-astra"}`))
	childReq.Header.Set("Chatgpt-Account-Id", "acct-a")
	childReq.Header.Set("Thread-Id", "raw-child-1")
	childReq.Header.Set("X-Codex-Parent-Thread-Id", "raw-thread-1")
	scopeCodexAccount(http.Header{}, childReq, []byte(`{"model":"gpt-6.3-astra"}`), "codex\x00a@example.com\x00acct-a")
	if got := childReq.Header.Get("X-Codex-Parent-Thread-Id"); got != tidA1 {
		t.Fatalf("subagent parent-thread-id=%q, want parent's scoped thread-id %q", got, tidA1)
	}
	if !isUUIDv4(childReq.Header.Get("X-Codex-Installation-Id")) {
		t.Fatalf("missing installation id should synthesize deterministic scoped UUIDv4, got %q", childReq.Header.Get("X-Codex-Installation-Id"))
	}
}
