package provider

import (
	"context"
	"hash/fnv"
	"math/rand/v2"
	"strings"
	"sync"
	"testing"
	"time"
)

// Anti-burst pacing for Codex /wham/usage background polling and routing
// refreshes. Sending N simultaneous /wham/usage requests on one IP every
// minute is a strong multi-account pool fingerprint, and active Codex
// accounts already report real-time usage on every reply via headers and
// SSE codex.rate_limits (gateway/codex_limits.go).

var (
	// codexUsageMaxWorkers caps concurrent outbound /wham/usage calls across
	// the Codex account pool.
	codexUsageMaxWorkers = 2

	// codexUsageStaggerMin and codexUsageStaggerMax bound the random delay
	// inserted between consecutive Codex /wham/usage start times in production.
	codexUsageStaggerMin = 300 * time.Millisecond
	codexUsageStaggerMax = 750 * time.Millisecond

	// codexUsageStaggerInTest enables the stagger sleep inside `go test`;
	// disabled by default so unrelated unit tests stay fast.
	codexUsageStaggerInTest = false

	// codexAllowanceMinAge and codexAllowanceJitterMax widen passive routing
	// allowance refreshes for Codex to 5m + 0..45s random jitter. Active
	// accounts stay fresh via NoteCodexLimits; StaleAllowance and near-cap
	// reads still trigger immediate targeted refreshes.
	codexAllowanceMinAge    = 5 * time.Minute
	codexAllowanceJitterMax = 45 * time.Second
	codexAllowancePaceTest  = false
)

var codexUsagePacer = struct {
	mu      sync.Mutex
	active  int
	waiters []chan struct{}
	nextAt  time.Time
}{}

// codexUsagePace acquires one of codexUsageMaxWorkers slots and paces
// consecutive Codex /wham/usage starts with random jitter. It never sleeps
// while holding its mutex and respects ctx cancellation.
func codexUsagePace(ctx context.Context) (func(), error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := acquireCodexUsageSlot(ctx); err != nil {
		return nil, err
	}
	wait := reserveCodexUsageDelay(ctx)
	if wait > 0 {
		timer := time.NewTimer(wait)
		select {
		case <-timer.C:
		case <-ctx.Done():
			timer.Stop()
			releaseCodexUsageSlot()
			return nil, ctx.Err()
		}
	}
	var once sync.Once
	return func() { once.Do(releaseCodexUsageSlot) }, nil
}

func acquireCodexUsageSlot(ctx context.Context) error {
	for {
		codexUsagePacer.mu.Lock()
		limit := codexUsageMaxWorkers
		if limit < 1 {
			limit = 1
		}
		if codexUsagePacer.active < limit {
			codexUsagePacer.active++
			codexUsagePacer.mu.Unlock()
			return nil
		}
		ch := make(chan struct{})
		codexUsagePacer.waiters = append(codexUsagePacer.waiters, ch)
		codexUsagePacer.mu.Unlock()

		select {
		case <-ch:
		case <-ctx.Done():
			var wake chan struct{}
			codexUsagePacer.mu.Lock()
			found := false
			for i, w := range codexUsagePacer.waiters {
				if w == ch {
					codexUsagePacer.waiters = append(codexUsagePacer.waiters[:i], codexUsagePacer.waiters[i+1:]...)
					found = true
					break
				}
			}
			// If releaseCodexUsageSlot already popped and closed ch in the
			// same instant ctx expired, pass the wakeup to the next waiter.
			if !found && len(codexUsagePacer.waiters) > 0 {
				wake = codexUsagePacer.waiters[0]
				codexUsagePacer.waiters = codexUsagePacer.waiters[1:]
			}
			codexUsagePacer.mu.Unlock()
			if wake != nil {
				close(wake)
			}
			return ctx.Err()
		}
	}
}

func releaseCodexUsageSlot() {
	codexUsagePacer.mu.Lock()
	if codexUsagePacer.active > 0 {
		codexUsagePacer.active--
	}
	var wake chan struct{}
	if len(codexUsagePacer.waiters) > 0 {
		wake = codexUsagePacer.waiters[0]
		codexUsagePacer.waiters = codexUsagePacer.waiters[1:]
	}
	codexUsagePacer.mu.Unlock()
	if wake != nil {
		close(wake)
	}
}

func reserveCodexUsageDelay(ctx context.Context) time.Duration {
	if testing.Testing() && !codexUsageStaggerInTest {
		return 0
	}
	minGap, maxGap := codexUsageStaggerMin, codexUsageStaggerMax
	if maxGap < minGap {
		maxGap = minGap
	}
	if maxGap <= 0 {
		return 0
	}
	// If the caller's deadline is already tight, skip stagger sleep so large
	// account pools still finish inside subscriptionTimeout.
	if deadline, ok := ctx.Deadline(); ok && time.Until(deadline) <= 4*time.Second {
		return 0
	}
	gap := minGap
	if span := maxGap - minGap; span > 0 {
		gap += rand.N(span + 1)
	}
	now := time.Now()
	codexUsagePacer.mu.Lock()
	defer codexUsagePacer.mu.Unlock()
	if codexUsagePacer.nextAt.Before(now) {
		codexUsagePacer.nextAt = now.Add(gap)
		return 0
	}
	wait := codexUsagePacer.nextAt.Sub(now)
	codexUsagePacer.nextAt = codexUsagePacer.nextAt.Add(gap)
	return wait
}

// codexAllowanceRefreshTTL returns how long routing reuses cached Codex
// allowances before scheduling another full-pool background refresh.
func codexAllowanceRefreshTTL(agent string) time.Duration {
	if agent != "codex" || (testing.Testing() && !codexAllowancePaceTest) {
		return time.Minute
	}
	ttl := codexAllowanceMinAge
	if codexAllowanceJitterMax > 0 {
		ttl += rand.N(codexAllowanceJitterMax + 1)
	}
	return ttl
}

// codexKeepAliveInterval deterministically spreads Codex saved-login keepalive
// across [7d+1h, 8d] per account (using FNV-1a) so batch-imported accounts
// never renew in lockstep while still staying within Codex's 8-day window.
func codexKeepAliveInterval(l savedLogin, every time.Duration) time.Duration {
	if l.Agent != "codex" || every != keepAliveEvery {
		return every
	}
	u := strings.ToLower(strings.TrimSpace(l.User))
	if u == "" {
		return every
	}
	h := fnv.New64a()
	_, _ = h.Write([]byte(u))
	const base = 7*24*time.Hour + time.Hour
	const span = 23 * time.Hour
	return base + time.Duration(h.Sum64()%uint64(span))
}
