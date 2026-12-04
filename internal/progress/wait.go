package progress

import (
	"bufio"
	"bytes"
	"context"
	"fmt"
	"io"
	"os"
	"regexp"
	"strconv"
	"time"

	"github.com/jadechip/gpudx/internal/prom"
	"github.com/jadechip/gpudx/internal/ui"
)

// WaitResult is the outcome of `progress --wait`: did steps advance past where they were by
// at least two log intervals before the deadline?
type WaitResult struct {
	From    int           `json:"from_step"`
	Target  int           `json:"target_step"`
	Reached int           `json:"reached_step"`
	Took    time.Duration `json:"took"`
	OK      bool          `json:"ok"`
	Text    string        `json:"text"`
	Source  string        `json:"source,omitempty"` // which log or metric showed it
}

var reProgressLine = regexp.MustCompile(`(?i)\b(?:step|iter(?:ation)?|update)["']?[ =:]*(\d+)\b.*loss`)

// WaitStart is the step --wait measures from: the newest logged step, or where the newest
// attempt resumed if it has not logged one yet.
func (r *Report) WaitStart() (int, bool) {
	if n := len(r.Attempts); n > 0 {
		a := r.Attempts[n-1]
		if a.Last == nil && a.Resumed != nil {
			return *a.Resumed, true
		}
	}
	if p := r.lastPoint(); p != nil {
		return p.Step, true
	}
	if r.Prom != nil && r.Prom.LastStep != nil {
		return *r.Prom.LastStep, true
	}
	return 0, false
}

// Wait follows the log files (new lines only) and Prometheus until a step at least two log
// intervals past the start is seen, or d passes. poll is how often to look (0 = 1 s).
func Wait(ctx context.Context, r *Report, c *prom.Client, d, poll time.Duration) WaitResult {
	if poll <= 0 {
		poll = time.Second
	}
	from, ok := r.WaitStart()
	every := max(1, r.logEvery())
	res := WaitResult{From: from, Target: from + 2*every, Reached: from}
	if !ok {
		res.Target = 2 * every
	}
	type tail struct {
		path string
		off  int64
		rest []byte
	}
	var tails []*tail
	for _, l := range r.Logs {
		if l.Path == "" {
			continue
		}
		if st, err := os.Stat(l.Path); err == nil {
			tails = append(tails, &tail{path: l.Path, off: st.Size()})
		}
	}
	metric := ""
	if c != nil && r.Prom != nil {
		metric = r.Prom.Metric
	}
	start := time.Now()
	deadline := start.Add(d)
	lastProm := time.Time{}
	seen := func(step int, src string) {
		if step > res.Reached {
			res.Reached, res.Source = step, src
		}
	}
	for {
		for _, t := range tails {
			f, err := os.Open(t.path)
			if err != nil {
				continue
			}
			if st, err := f.Stat(); err == nil && st.Size() < t.off {
				t.off, t.rest = 0, nil // truncated or rotated: start over
			}
			if _, err := f.Seek(t.off, io.SeekStart); err == nil {
				b, _ := io.ReadAll(io.LimitReader(f, 64<<20))
				t.off += int64(len(b))
				b = append(t.rest, b...)
				cut := bytes.LastIndexByte(b, '\n')
				if cut >= 0 {
					sc := bufio.NewScanner(bytes.NewReader(b[:cut]))
					sc.Buffer(make([]byte, 64*1024), 16<<20)
					for sc.Scan() {
						if m := reProgressLine.FindSubmatch(sc.Bytes()); m != nil {
							n, _ := strconv.Atoi(string(m[1]))
							seen(n, t.path)
						}
					}
					t.rest = append([]byte(nil), b[cut+1:]...)
				} else {
					t.rest = b
				}
			}
			f.Close()
		}
		if metric != "" && time.Since(lastProm) >= 5*time.Second {
			lastProm = time.Now()
			if v, ok := scalar(ctx, c, "max("+metric+")", time.Time{}); ok {
				seen(int(v), "Prometheus "+metric)
			}
		}
		if res.Reached >= res.Target {
			res.OK, res.Took = true, time.Since(start)
			res.Text = fmt.Sprintf("progressing again: step %d → %d in %s", res.From, res.Reached, ui.Dur(res.Took.Round(100*time.Millisecond)))
			return res
		}
		if time.Now().After(deadline) || ctx.Err() != nil {
			res.Took = time.Since(start)
			res.Text = fmt.Sprintf("not progressing: no step past %d within %s (needed step %d", res.From, ui.Dur(d), res.Target)
			if res.Reached > res.From {
				res.Text += fmt.Sprintf(", reached %d", res.Reached)
			}
			res.Text += ")"
			return res
		}
		select {
		case <-ctx.Done():
		case <-time.After(poll):
		}
	}
}
