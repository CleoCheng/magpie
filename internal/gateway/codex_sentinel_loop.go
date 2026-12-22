package gateway

import (
	"cmp"
	"context"
	"fmt"
	"log"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/CleoCheng/magpie/internal/provider"
)

const (
	codexProbeTimeout    = 180 * time.Second
	codexProbeSuspectGap = 20 * time.Second
	codexProbeGrace      = 15 * time.Second
)

// codexSentinelProbeOverride lets unit tests substitute the network
// fingerprint verifier with deterministic outcomes. Nil in production.
var codexSentinelProbeOverride func(ctx context.Context, model, pin, wantUser string) codexProbeOutcome

// codexProbeQuotaHook lets tests override cached quota floor checks without
// touching global subscription usage caches. Nil in production.
var codexProbeQuotaHook func(p *provider.Provider, user string, now time.Time) (safe bool, handled bool)

// keepCodexSentinelVerified runs the closed-loop background verifier for
// ChatGPT/Codex accounts:
//   - Immediate (staggered) isolated lmfpd fingerprint verification when passive
//     monitoring flags a suspect account (5-strike low_reasoning or 6-strike
//     soft drop).
//   - Low-frequency (at most 1 account per 3m tick) recovery verification for
//     accounts whose cold-storage cooldown has expired (pending_recovery),
//     strictly respecting enabled status, non-resting status, and the 5h >= 20%
//     remaining quota floor before re-admitting any account into live traffic.
func (s *Server) keepCodexSentinelVerified(ctx context.Context) {
	if testing.Testing() {
		return
	}
	grace := time.NewTimer(codexProbeGrace)
	select {
	case <-ctx.Done():
		grace.Stop()
		return
	case <-grace.C:
	}

	tick := time.NewTicker(sentinelRecoveryTick)
	defer tick.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-codexSentinel.wakeCh:
			for s.runCodexSentinelStep(ctx, time.Now()) {
				if !codexSentinel.hasPendingSuspect(time.Now()) {
					break
				}
				pause := time.NewTimer(codexProbeSuspectGap)
				select {
				case <-ctx.Done():
					pause.Stop()
					return
				case <-pause.C:
				}
			}
		case <-tick.C:
			s.runCodexSentinelStep(ctx, time.Now())
		}
	}
}

// runCodexSentinelStep claims and executes at most one eligible Codex
// verification or recovery probe. Exported inside package gateway so tests can
// drive deterministic verification steps directly.
func (s *Server) runCodexSentinelStep(ctx context.Context, now time.Time) bool {
	if ctx.Err() != nil {
		return false
	}
	if now.IsZero() {
		now = time.Now()
	}
	p, err := provider.Find("codex")
	if err != nil || p == nil || p.Off {
		return false
	}
	off := map[string]bool{}
	for _, k := range p.TestPicks() {
		off[strings.ToLower(k.ID)] = k.Off
	}
	acctIDs := map[string]string{}
	for _, a := range p.AccountIDs() {
		if !a.Key && a.User != "" && a.ID != "" {
			acctIDs[strings.ToLower(a.User)] = a.ID
		}
	}
	if len(acctIDs) == 0 {
		return false
	}

	job, ok := codexSentinel.ClaimNextProbe(now, func(user string) bool {
		k := strings.ToLower(strings.TrimSpace(user))
		if acctIDs[k] == "" || off[k] {
			return false
		}
		if _, resting := restOf("codex@" + k); resting {
			return false
		}
		return codexAccountQuotaSafe(p, user, now)
	})
	if !ok {
		return false
	}
	acctID := acctIDs[strings.ToLower(strings.TrimSpace(job.User))]
	model := codexProbeModel(p, job.Model)
	if acctID == "" || model == "" {
		codexSentinel.FinishProbe(job, codexProbeOutcome{Transient: true}, now)
		return false
	}
	finished := false
	defer func() {
		if !finished {
			codexSentinel.FinishProbe(job, codexProbeOutcome{Transient: true, Reason: "probe aborted"}, now)
		}
	}()
	requireReasoning := job.RequireReasoning && !isLightweightCodexModel(model)
	pctx, cancel := context.WithTimeout(ctx, codexProbeTimeout)
	outcome := s.codexSentinelProbe(pctx, model, "codex/"+acctID, job.User, requireReasoning)
	cancel()
	doneAt := now
	if !testing.Testing() {
		doneAt = time.Now()
	}
	verdict := codexSentinel.FinishProbe(job, outcome, doneAt)
	finished = true
	log.Printf("codex sentinel: %s fingerprint user=%s model=%s detected=%s conf=%.0f%% margin=%.2f samples=%d verdict=%s %s",
		job.Kind, job.User, model, cmp.Or(outcome.DetectedModel, outcome.ServedModel, model), outcome.Confidence*100, outcome.Margin, outcome.ProbeSamples, verdict, outcome.Reason)
	return true
}

// codexAccountQuotaSafe checks cached subscription usage without triggering
// network requests, ensuring background probes never spend quota on accounts
// below the 20% 5-hour remaining floor, >= 95% weekly usage, or at a user cap.
func codexAccountQuotaSafe(p *provider.Provider, user string, now time.Time) bool {
	if codexProbeQuotaHook != nil {
		if safe, handled := codexProbeQuotaHook(p, user, now); handled {
			return safe
		}
	}
	caps := p.CapsOf(user)
	cards := provider.CachedCards(now)
	for _, q := range cards {
		if !strings.EqualFold(q.Provider, "codex") || !strings.EqualFold(q.User, user) {
			continue
		}
		if q.Error != "" {
			return true
		}
		for _, w := range q.Windows {
			if w.Text || w.Unlimited || w.Aside {
				continue
			}
			if w.ResetsAt != nil && !now.Before(*w.ResetsAt) {
				continue // window already renewed
			}
			lowName := strings.ToLower(strings.TrimSpace(w.Name))
			if (strings.Contains(lowName, "5 hour") || strings.Contains(lowName, "5h")) && w.Used >= sentinelFiveHourFloorPct {
				return false
			}
			if (strings.Contains(lowName, "7 day") || strings.Contains(lowName, "week")) && w.Used >= sentinelSevenDayFloorPct {
				return false
			}
			if capPct, _ := caps.Of(w.Name); capPct > 0 && capPct < 100 && w.Used >= capPct {
				return false
			}
		}
		return true
	}
	return true
}

// codexProbeModel selects the best non-lightweight model to probe for job.
func codexProbeModel(p *provider.Provider, preferred string) string {
	avail := p.Available()
	has := func(id string) bool {
		if id == "" {
			return false
		}
		for _, m := range avail {
			if strings.EqualFold(m.ID, id) {
				return true
			}
		}
		return false
	}
	if preferred != "" && (len(avail) == 0 || has(preferred)) {
		return preferred
	}
	for _, m := range avail {
		if !isLightweightCodexModel(m.ID) {
			return m.ID
		}
	}
	if len(avail) > 0 {
		return avail[0].ID
	}
	return cmp.Or(preferred, "gpt-6.3-astra")
}

// codexSentinelProbe runs the isolated single-account lmfpd numerical-preference
// fingerprint verifier (staggered sequentially inside the account) and maps
// its verdict into codexProbeOutcome.
func (s *Server) codexSentinelProbe(ctx context.Context, model, pin, wantUser string, _ bool) codexProbeOutcome {
	if codexSentinelProbeOverride != nil {
		return codexSentinelProbeOverride(ctx, model, pin, wantUser)
	}
	v := s.probeCodexFingerprint(ctx, model, pin, wantUser, true)
	out := codexProbeOutcome{
		Transient:       v.Transient,
		Uncertain:       v.Uncertain,
		Degraded:        v.Degraded,
		HardMismatch:    v.HardMismatch,
		Model:           model,
		ServedModel:     cmp.Or(v.Served, v.DetectedModelID),
		DetectedModel:   v.DetectedModel,
		DetectedModelID: v.DetectedModelID,
		Confidence:      v.Confidence,
		HasConfidence:   v.HasConfidence,
		Margin:          v.Margin,
		MixedRouting:    v.MixedRouting,
		ProbeSamples:    v.ValidSamples,
		Reasoning:       v.Reasoning,
		Reason:          v.Error,
	}
	if v.Degraded && out.Reason == "" {
		if v.HasConfidence {
			out.Reason = fmt.Sprintf("fingerprint detected %s (%.0f%%) instead of %s", v.DetectedModel, v.Confidence*100, model)
		} else {
			out.Reason = fmt.Sprintf("fingerprint detected %s instead of %s", v.DetectedModel, model)
		}
	}
	return out
}

func isTransientProbeStatus(code int, errMsg string) bool {
	switch code {
	case 0, 401, 403, 408, 429, 500, 502, 503, 504, 529:
		return true
	}
	return code != http.StatusOK && isTransientProbeError(errMsg)
}

func isTransientProbeError(msg string) bool {
	low := strings.ToLower(strings.TrimSpace(msg))
	if low == "" {
		return false
	}
	for _, kw := range []string{"timeout", "deadline", "canceled", "cancelled", "rate limit", "overload", "too many requests", "temporarily unavailable", "connection reset", "unexpected eof", "eof", "502", "503", "504", "429", "529"} {
		if strings.Contains(low, kw) {
			return true
		}
	}
	return false
}
