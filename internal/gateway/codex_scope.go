package gateway

import (
	"bytes"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/CleoCheng/magpie/internal/provider"
	"github.com/CleoCheng/magpie/internal/steady"
)

// Per-account Codex context isolation: when a pool account serves a turn
// (either from a non-Codex agent, or after routing/failover onto a different
// ChatGPT account than Codex Desktop's own sign-in), deterministic per-account
// UUIDs replace shared client identifiers (x-codex-installation-id,
// x-codex-window-id, session-id, thread-id, x-codex-parent-thread-id,
// x-codex-image-turn-id, and prompt_cache_key). Within one account the derived
// IDs stay constant across turns and parent/subagent calls so Prompt Cache
// hits and thread lineage are preserved; across different accounts they are
// cryptographically uncorrelated, preventing multi-account pool linkage.

const codexScopeVersion = "magpie-codex-scope-v1"

var codexSaltCache = struct {
	sync.Mutex
	byDir map[string][]byte
}{byDir: map[string][]byte{}}

// codexScopeSalt returns the per-machine persistent HMAC key stored beside
// providers.json, keyed by settings directory so isolated tests never collide.
func codexScopeSalt() []byte {
	dir := filepath.Dir(provider.Path())
	codexSaltCache.Lock()
	defer codexSaltCache.Unlock()
	if s, ok := codexSaltCache.byDir[dir]; ok {
		return s
	}
	path := filepath.Join(dir, "codex-scope-salt")
	if b, err := os.ReadFile(path); err == nil {
		if raw, derr := hex.DecodeString(strings.TrimSpace(string(b))); derr == nil && len(raw) >= 16 {
			codexSaltCache.byDir[dir] = raw
			return raw
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		// Unreadable file: keep an ephemeral in-memory salt without clobbering disk.
		s := make([]byte, 32)
		_, _ = rand.Read(s)
		codexSaltCache.byDir[dir] = s
		return s
	}
	s := make([]byte, 32)
	_, _ = rand.Read(s)
	_ = steady.WriteFile(path, []byte(hex.EncodeToString(s)), 0o600)
	codexSaltCache.byDir[dir] = s
	return s
}

// codexScopedUUID deterministically derives an RFC 4122 UUIDv4 from
// (salt, account, namespace, raw) so values are stable within one account
// and uncorrelated across accounts.
func codexScopedUUID(acct, namespace, raw string) string {
	mac := hmac.New(sha256.New, codexScopeSalt())
	for _, part := range []string{codexScopeVersion, acct, namespace, raw} {
		mac.Write([]byte(part))
		mac.Write([]byte{0})
	}
	sum := mac.Sum(nil)
	return formatUUIDv4(sum[:16])
}

// codexFreshUUID generates a fresh random RFC 4122 UUIDv4 for per-attempt IDs.
func codexFreshUUID() string {
	var b [16]byte
	_, _ = rand.Read(b[:])
	return formatUUIDv4(b[:])
}

func formatUUIDv4(b []byte) string {
	var u [16]byte
	copy(u[:], b)
	u[6] = (u[6] & 0x0f) | 0x40
	u[8] = (u[8] & 0x3f) | 0x80
	return fmt.Sprintf("%08x-%04x-%04x-%04x-%012x",
		u[0:4], u[4:6], u[6:8], u[8:10], u[10:16])
}

// codexScopedWindowID scopes the UUID prefix of x-codex-window-id while
// preserving any ":<generation>" suffix Codex appends (e.g. "<uuid>:0").
func codexScopedWindowID(acct, raw string) string {
	if prefix, suffix, ok := strings.Cut(raw, ":"); ok {
		return codexScopedUUID(acct, "thread", prefix) + ":" + suffix
	}
	return codexScopedUUID(acct, "thread", raw)
}

// shouldScopeCodexAccount reports whether a ChatGPT request should have its
// client/session identifiers isolated for acct. When Codex Desktop or CLI is
// talking natively on its own signed-in chatgpt-account-id (the incoming
// header names the exact same account), its raw IDs are preserved so local
// state stays consistent with direct Codex traffic. Every pool account,
// failover account, and non-Codex caller gets isolated per-account IDs.
func shouldScopeCodexAccount(in, out http.Header) bool {
	if in == nil || out == nil {
		return true
	}
	inAcct := strings.TrimSpace(in.Get("Chatgpt-Account-Id"))
	outAcct := strings.TrimSpace(out.Get("Chatgpt-Account-Id"))
	if inAcct != "" && outAcct != "" && strings.EqualFold(inAcct, outAcct) {
		return false
	}
	return true
}

// scopeCodexAccount isolates per-account identifiers in req's headers and
// JSON body (prompt_cache_key), strips tracing headers, and issues a fresh
// x-client-request-id per upstream attempt. It returns the (possibly updated)
// body and updates req.Body/ContentLength/GetBody when body changes.
func scopeCodexAccount(in http.Header, req *http.Request, body []byte, acct string) []byte {
	if acct == "" || req == nil {
		return body
	}
	req.Header.Del("Traceparent")
	req.Header.Del("Tracestate")
	if !shouldScopeCodexAccount(in, req.Header) {
		return body
	}
	install := strings.TrimSpace(req.Header.Get("X-Codex-Installation-Id"))
	if install == "" {
		install = "codex-cli"
	}
	req.Header.Set("X-Codex-Installation-Id", codexScopedUUID(acct, "installation", install))

	if win := strings.TrimSpace(req.Header.Get("X-Codex-Window-Id")); win != "" {
		req.Header.Set("X-Codex-Window-Id", codexScopedWindowID(acct, win))
	}
	for _, k := range []string{
		"Session-Id",
		"Session_id",
		"Thread-Id",
		"Conversation_id",
		"X-Codex-Parent-Thread-Id",
		"X-Codex-Image-Turn-Id",
	} {
		if v := strings.TrimSpace(req.Header.Get(k)); v != "" {
			req.Header.Set(k, codexScopedUUID(acct, "thread", v))
		}
	}
	req.Header.Set("X-Client-Request-Id", codexFreshUUID())

	if updated, ok := scopeCodexBody(acct, body); ok {
		body = updated
		setCodexRequestBody(req, body)
	}
	return body
}

// scopeCodexBody rewrites top-level prompt_cache_key deterministically for acct.
func scopeCodexBody(acct string, body []byte) ([]byte, bool) {
	if len(body) == 0 {
		return body, false
	}
	rawKey := strings.TrimSpace(topGet(body, "prompt_cache_key").String())
	if rawKey == "" {
		return body, false
	}
	q, err := rawObject(body)
	if err != nil || q == nil {
		return body, false
	}
	q["prompt_cache_key"], _ = json.Marshal(codexScopedUUID(acct, "thread", rawKey))
	out, err := marshalJSON(q)
	if err != nil {
		return body, false
	}
	return out, true
}

func setCodexRequestBody(req *http.Request, body []byte) {
	req.Body = io.NopCloser(bytes.NewReader(body))
	req.ContentLength = int64(len(body))
	req.GetBody = func() (io.ReadCloser, error) {
		return io.NopCloser(bytes.NewReader(body)), nil
	}
}
