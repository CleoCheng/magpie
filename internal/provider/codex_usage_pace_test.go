package provider

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestCodexUsagePaceBoundsConcurrencyAndStaggers(t *testing.T) {
	oldMax, oldMin, oldMaxGap, oldInTest := codexUsageMaxWorkers, codexUsageStaggerMin, codexUsageStaggerMax, codexUsageStaggerInTest
	codexUsageMaxWorkers = 2
	codexUsageStaggerMin = 20 * time.Millisecond
	codexUsageStaggerMax = 35 * time.Millisecond
	codexUsageStaggerInTest = true
	codexUsagePacer.mu.Lock()
	codexUsagePacer.nextAt = time.Time{}
	codexUsagePacer.mu.Unlock()
	t.Cleanup(func() {
		codexUsageMaxWorkers = oldMax
		codexUsageStaggerMin = oldMin
		codexUsageStaggerMax = oldMaxGap
		codexUsageStaggerInTest = oldInTest
		codexUsagePacer.mu.Lock()
		codexUsagePacer.nextAt = time.Time{}
		codexUsagePacer.mu.Unlock()
	})

	var inFlight, peak atomic.Int32
	var mu sync.Mutex
	var starts []time.Time

	const total = 8
	var wg sync.WaitGroup
	for range total {
		wg.Add(1)
		go func() {
			defer wg.Done()
			rel, err := codexUsagePace(context.Background())
			if err != nil {
				t.Errorf("codexUsagePace: %v", err)
				return
			}
			defer rel()
			cur := inFlight.Add(1)
			for {
				p := peak.Load()
				if cur <= p || peak.CompareAndSwap(p, cur) {
					break
				}
			}
			mu.Lock()
			starts = append(starts, time.Now())
			mu.Unlock()
			time.Sleep(15 * time.Millisecond)
			inFlight.Add(-1)
		}()
	}
	wg.Wait()

	if got := peak.Load(); got > 2 {
		t.Fatalf("peak concurrent Codex usage reads = %d, want <= 2", got)
	}
	if len(starts) != total {
		t.Fatalf("started %d reads, want %d", len(starts), total)
	}
	// Total elapsed spread from first start to last start must reflect staggering
	// (at least (total-1) gaps * minGap with generous timer slack).
	spread := starts[len(starts)-1].Sub(starts[0])
	minExpected := time.Duration(total-2) * (codexUsageStaggerMin / 2)
	if spread < minExpected {
		t.Fatalf("start spread %s too tight (want >= %s)", spread, minExpected)
	}
}

func TestCodexUsagePaceRespectsContextCancel(t *testing.T) {
	oldMax, oldInTest := codexUsageMaxWorkers, codexUsageStaggerInTest
	codexUsageMaxWorkers = 1
	codexUsageStaggerInTest = false
	t.Cleanup(func() {
		codexUsageMaxWorkers = oldMax
		codexUsageStaggerInTest = oldInTest
	})

	rel, err := codexUsagePace(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	defer rel()

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Millisecond)
	defer cancel()
	if _, err := codexUsagePace(ctx); err == nil {
		t.Fatalf("expected context deadline error while single slot is held")
	}
}

func TestCodexKeepAliveStaggeredAcross7To8Days(t *testing.T) {
	seen := map[time.Duration]bool{}
	for i := range 20 {
		l := savedLogin{Agent: "codex", User: fmt.Sprintf("user%d@example.com", i)}
		d := codexKeepAliveInterval(l, keepAliveEvery)
		if d < 7*24*time.Hour+time.Hour || d > 8*24*time.Hour {
			t.Fatalf("%s interval %s outside [7d+1h, 8d]", l.User, d)
		}
		// Deterministic across calls and case-insensitive.
		lUpper := savedLogin{Agent: "codex", User: fmt.Sprintf("USER%d@EXAMPLE.COM", i)}
		if d2 := codexKeepAliveInterval(lUpper, keepAliveEvery); d2 != d {
			t.Fatalf("non-deterministic keepalive interval: %s vs %s", d, d2)
		}
		seen[d] = true
	}
	if len(seen) < 10 {
		t.Fatalf("expected staggered spread across accounts, only got %d distinct intervals", len(seen))
	}
	// Non-codex and custom intervals are untouched.
	if got := codexKeepAliveInterval(savedLogin{Agent: "claude", User: "a@example.com"}, keepAliveEvery); got != keepAliveEvery {
		t.Fatalf("claude interval changed: %s", got)
	}
	if got := codexKeepAliveInterval(savedLogin{Agent: "codex", User: "a@example.com"}, 24*time.Hour); got != 24*time.Hour {
		t.Fatalf("custom interval changed: %s", got)
	}
}

func TestCodexAllowanceRefreshIntervalJitter(t *testing.T) {
	oldPace := codexAllowancePaceTest
	codexAllowancePaceTest = true
	t.Cleanup(func() { codexAllowancePaceTest = oldPace })

	for range 20 {
		d := codexAllowanceRefreshTTL("codex")
		if d < codexAllowanceMinAge || d > codexAllowanceMinAge+codexAllowanceJitterMax {
			t.Fatalf("codex allowance TTL %s outside [%s, %s]", d, codexAllowanceMinAge, codexAllowanceMinAge+codexAllowanceJitterMax)
		}
	}
	if got := codexAllowanceRefreshTTL("claude"); got != time.Minute {
		t.Fatalf("non-codex allowance TTL = %s, want 1m", got)
	}
}
