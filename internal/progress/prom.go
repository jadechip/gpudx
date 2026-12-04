package progress

import (
	"context"
	"fmt"
	"math"
	"strings"
	"time"

	"github.com/jadechip/gpudx/internal/prom"
)

// PromEvidence is what Prometheus progress metrics say about the run.
type PromEvidence struct {
	URL          string         `json:"url"`
	Metric       string         `json:"last_step_metric,omitempty"` // e.g. trainer_last_step
	At           time.Time      `json:"at"`
	LastStep     *int           `json:"last_step,omitempty"` // highest across ranks at At
	MinStep      *int           `json:"min_step,omitempty"`  // lowest across ranks at At
	Lagging      []string       `json:"lagging,omitempty"`   // ranks/instances behind the others
	Series       int            `json:"series,omitempty"`
	LastStepAge  *time.Duration `json:"last_step_age,omitempty"` // from *_last_step_timestamp*
	Checkpoints  []Checkpoint   `json:"checkpoints,omitempty"`
	Metrics      []string       `json:"metrics,omitempty"`
	Note         string         `json:"note,omitempty"`
	CheckpointMx string         `json:"checkpoint_metric,omitempty"`
}

// progressMetrics finds the progress metrics among names: last step, its timestamp, the
// checkpoint step and its timestamp.
func progressMetrics(names []string) (last, lastTS, ckpt, ckptTS string) {
	for _, n := range names {
		switch {
		case prom.Matches(n, "*_last_step") && last == "":
			last = n
		case prom.Matches(n, "*_last_step_timestamp*") && lastTS == "":
			lastTS = n
		case prom.Matches(n, "*checkpoint_step", "*ckpt_step") && ckpt == "":
			ckpt = n
		case prom.Matches(n, "*checkpoint_timestamp*", "*ckpt_timestamp*") && ckptTS == "":
			ckptTS = n
		}
	}
	return
}

func scalar(ctx context.Context, c *prom.Client, q string, at time.Time) (float64, bool) {
	ss, err := c.Query(ctx, q, at)
	if err != nil || len(ss) == 0 || len(ss[0].Samples) == 0 {
		return 0, false
	}
	v := ss[0].Last().V
	return v, !math.IsNaN(v) && !math.IsInf(v, 0)
}

func promEvidence(ctx context.Context, c *prom.Client, rep *Report) *PromEvidence {
	ref := rep.Now
	if !rep.Live {
		ref = rep.End
	}
	ref = ref.Truncate(time.Second)
	ev := &PromEvidence{URL: c.URL, At: ref}
	from := rep.Start.Add(-5 * time.Minute).Truncate(time.Second)
	names, err := c.LabelValues(ctx, "__name__", from, ref.Add(time.Minute))
	if err != nil {
		ev.Note = "Prometheus: " + err.Error()
		return ev
	}
	last, lastTS, ckpt, ckptTS := progressMetrics(names)
	ev.Metric, ev.CheckpointMx = last, ckpt
	for _, m := range []string{last, lastTS, ckpt, ckptTS} {
		if m != "" {
			ev.Metrics = append(ev.Metrics, m)
		}
	}
	if last == "" {
		ev.Note = "no *_last_step metric in Prometheus for this time range"
		return ev
	}
	if ss, err := c.Query(ctx, last, ref); err == nil && len(ss) > 0 {
		hi, lo := math.Inf(-1), math.Inf(1)
		for _, s := range ss {
			v := s.Last().V
			hi, lo = math.Max(hi, v), math.Min(lo, v)
		}
		h, l := int(hi), int(lo)
		ev.LastStep, ev.MinStep, ev.Series = &h, &l, len(ss)
		// Ranks are scraped at different moments, so a healthy rank can trail by a few
		// seconds of steps; lagging means well beyond that (stuck, or restarted later).
		tol := 20.0
		if n := len(rep.Attempts); n > 0 && rep.Attempts[n-1].StepsPerSec > 0 {
			tol = math.Max(tol, 20*rep.Attempts[n-1].StepsPerSec)
		}
		if hi-lo > tol {
			for _, s := range ss {
				if hi-s.Last().V > tol {
					ev.Lagging = append(ev.Lagging, seriesName(s))
				}
			}
		}
	} else if err == nil {
		ev.Note = fmt.Sprintf("no %s samples at %s (outside Prometheus retention, or the job was not scraped)", last, ref.Format("15:04:05"))
	}
	if lastTS != "" {
		if v, ok := scalar(ctx, c, "max("+lastTS+")", ref); ok {
			age := ref.Sub(time.Unix(0, int64(v*1e9))).Round(time.Second)
			ev.LastStepAge = &age
		}
	}
	// Per restart: the highest step reached before it (every step, not just logged ones) and
	// the newest checkpoint as of the failure.
	for i := 1; i < len(rep.Attempts); i++ {
		a, prev := &rep.Attempts[i], &rep.Attempts[i-1]
		if a.Start.IsZero() {
			continue
		}
		at := a.Start.Truncate(time.Second)
		look := 2 * time.Minute
		if !prev.FailedAt.IsZero() && at.Sub(prev.FailedAt)+time.Minute > look {
			look = (at.Sub(prev.FailedAt) + time.Minute).Round(time.Minute)
		}
		if v, ok := scalar(ctx, c, fmt.Sprintf("max(max_over_time(%s[%ds]))", last, int(look.Seconds())), at); ok {
			// Prometheus sees every step but samples every few seconds; a step logged just
			// before the process died can be newer than its last scrape. Take the higher.
			n := int(v)
			if h := highest(rep.Attempts[:i]); h > n {
				n = h
			} else {
				a.PrevExact = true
			}
			a.PrevMax = &n
		}
		if ckpt == "" {
			continue
		}
		cut := prev.FailedAt
		if cut.IsZero() {
			cut = at
		}
		cut = cut.Truncate(time.Second)
		// A checkpoint written just before the failure may only show in a scrape after it,
		// so look up to the restart (new processes report none until their first save).
		win := fmt.Sprintf("[%ds]", int(look.Seconds()))
		if v, ok := scalar(ctx, c, "max(max_over_time("+ckpt+win+"))", at); ok {
			ck := Checkpoint{Step: int(v), At: cut, Source: "Prometheus " + ckpt}
			if ckptTS != "" {
				if t, ok := scalar(ctx, c, "max(max_over_time("+ckptTS+win+"))", at); ok {
					ck.At = time.Unix(0, int64(t*1e9)).UTC()
				}
			}
			ev.Checkpoints = append(ev.Checkpoints, ck)
		}
	}
	return ev
}

// seriesName labels a per-rank series: "rank 3" when it has a rank label, else its instance.
func seriesName(s prom.Series) string {
	if r := s.Labels["rank"]; r != "" {
		return "rank " + r
	}
	if in := s.Labels["instance"]; in != "" {
		return in
	}
	var kv []string
	for k, v := range s.Labels {
		if k != "__name__" {
			kv = append(kv, k+"="+v)
		}
	}
	return strings.Join(kv, ",")
}
