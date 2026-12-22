package netproxy

import (
	"context"
	"crypto/tls"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"
)

type connIDKey struct{}

// TestAccountTransportIsolation verifies that two different subscription
// accounts sharing the same proxy/direct route never reuse each other's
// TCP Keep-Alive sockets, while repeated requests for the same account still
// reuse its own warm connection.
func TestAccountTransportIsolation(t *testing.T) {
	var (
		mu      sync.Mutex
		nextID  int
		connIDs = map[net.Conn]int{}
	)
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		id := r.Context().Value(connIDKey{}).(int)
		w.Header().Set("X-Conn-ID", string(rune('A'+id)))
		io.WriteString(w, "ok")
	}))
	srv.Config.ConnContext = func(ctx context.Context, c net.Conn) context.Context {
		mu.Lock()
		id, ok := connIDs[c]
		if !ok {
			nextID++
			id = nextID
			connIDs[c] = id
		}
		mu.Unlock()
		return context.WithValue(ctx, connIDKey{}, id)
	}
	srv.Start()
	t.Cleanup(srv.Close)

	base := &http.Transport{
		MaxIdleConnsPerHost: 8,
		IdleConnTimeout:     30 * time.Second,
		TLSClientConfig:     &tls.Config{ClientSessionCache: tls.NewLRUClientSessionCache(16)},
	}
	rt := Dispatch(base)
	client := &http.Client{Transport: rt}
	t.Cleanup(func() { rt.(*dispatch).CloseIdleConnections() })

	ask := func(ctx context.Context) string {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, srv.URL+"/responses", nil)
		if err != nil {
			t.Fatal(err)
		}
		res, err := client.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		io.Copy(io.Discard, res.Body)
		res.Body.Close()
		return res.Header.Get("X-Conn-ID")
	}

	ctxA := WithAccount(context.Background(), "codex\x00alice@example.com")
	ctxB := WithAccount(context.Background(), "codex\x00bob@example.com")

	a1 := ask(ctxA)
	a2 := ask(ctxA)
	if a1 != a2 {
		t.Fatalf("same account should reuse its warm Keep-Alive connection: got %q then %q", a1, a2)
	}

	b1 := ask(ctxB)
	if b1 == a1 {
		t.Fatalf("different accounts shared the same TCP connection %q", a1)
	}
	b2 := ask(ctxB)
	if b1 != b2 {
		t.Fatalf("second account should reuse its own Keep-Alive connection: got %q then %q", b1, b2)
	}

	// Verify TLS ClientSessionCache is stripped on isolated account clones.
	d := rt.(*dispatch)
	d.mu.Lock()
	for r, e := range d.own {
		if r.account != "" && e.t.TLSClientConfig != nil && e.t.TLSClientConfig.ClientSessionCache != nil {
			d.mu.Unlock()
			t.Fatalf("isolated account transport %q retained shared TLS ClientSessionCache", r.account)
		}
	}
	d.mu.Unlock()
}

// TestAccountTransportLRUEviction verifies that evicting an entry past
// maxOwnTransports removes only the least-recently-used account pool while
// keeping hot accounts intact.
func TestAccountTransportLRUEviction(t *testing.T) {
	oldCap := maxOwnTransports
	maxOwnTransports = 2
	t.Cleanup(func() { maxOwnTransports = oldCap })

	d := Dispatch(&http.Transport{}).(*dispatch)
	t.Cleanup(d.CloseIdleConnections)

	rA := route{account: "codex\x00a"}
	rB := route{account: "codex\x00b"}
	rC := route{account: "codex\x00c"}

	tA := d.transport(rA)
	tB := d.transport(rB)
	// Touch A so B becomes least recently used.
	if got := d.transport(rA); got != tA {
		t.Fatalf("expected cached transport for A")
	}
	_ = d.transport(rC)

	d.mu.Lock()
	_, hasA := d.own[rA]
	_, hasB := d.own[rB]
	_, hasC := d.own[rC]
	d.mu.Unlock()

	if !hasA || hasB || !hasC {
		t.Fatalf("LRU eviction wrong: hasA=%v hasB=%v hasC=%v (want true, false, true)", hasA, hasB, hasC)
	}
	if got := d.transport(rB); got == tB {
		t.Fatalf("evicted transport B should be recreated")
	}
}

// TestWithClearsAccountScope ensures switching to another provider via With
// clears any outer per-account transport isolation key.
func TestWithClearsAccountScope(t *testing.T) {
	ctx := WithAccount(context.Background(), "codex\x00alice@example.com")
	if got := AccountOf(ctx); got != "codex\x00alice@example.com" {
		t.Fatalf("AccountOf = %q", got)
	}
	cleared := With(ctx, "")
	if got := AccountOf(cleared); got != "" {
		t.Fatalf("With(\"\") kept outer account scope %q", got)
	}
	other := With(ctx, "direct")
	if got := AccountOf(other); got != "" {
		t.Fatalf("With(\"direct\") kept outer account scope %q", got)
	}
}
