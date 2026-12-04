package around

import (
	"context"
	"errors"
	"fmt"
	"regexp"
	"strings"
	"time"

	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/xid"
)

var (
	reKernNotable = regexp.MustCompile(`(?i)NVRM|\bXid\b|nvidia|\boom\b|out of memory|Killed process|segfault|\bAER\b|pcieport|hung_task|blocked for more than|soft lockup|BUG:|nv_peer|GPU has fallen off`)
	reKernISO     = regexp.MustCompile(`^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:[.,]\d+)?(?:Z|[+-]\d\d:?\d\d))\s+(.*)$`)
	reKernBracket = regexp.MustCompile(`^\[([A-Z][a-z]{2} [A-Z][a-z]{2} [ \d]\d \d\d:\d\d:\d\d \d{4})\]\s?(.*)$`)
)

// kernelTime reads a journalctl short-iso or dmesg -T timestamp (dmesg's is the host's
// local time, which on GPU nodes is normally UTC).
func kernelTime(line string) (time.Time, string, bool) {
	if m := reKernISO.FindStringSubmatch(line); m != nil {
		for _, layout := range []string{"2006-01-02T15:04:05.999999999-0700", "2006-01-02T15:04:05.999999999Z07:00"} {
			if t, err := time.Parse(layout, strings.Replace(m[1], ",", ".", 1)); err == nil {
				return t.UTC(), m[2], true
			}
		}
	}
	if m := reKernBracket.FindStringSubmatch(line); m != nil {
		if t, err := time.Parse("Mon Jan _2 15:04:05 2006", m[1]); err == nil {
			return t, m[2], true
		}
	}
	return time.Time{}, line, false
}

func whyFailed(name string, res runx.Result, err error) string {
	msg := strings.TrimSpace(res.Stderr)
	if i := strings.IndexByte(msg, '\n'); i >= 0 {
		msg = msg[:i]
	}
	if msg == "" {
		msg = err.Error()
		if errors.Is(err, runx.ErrNotFound) {
			msg = "not installed"
			if runx.Replaying() {
				msg = "not in the recorded fixtures"
			}
		}
	}
	if !strings.HasPrefix(msg, name+":") {
		msg = name + ": " + msg
	}
	return strings.TrimSuffix(msg, ".")
}

// probeKernel reads kernel messages in the window: journalctl -k --since/--until, else
// dmesg -T filtered by time. Containers usually can read neither; then it says why.
func probeKernel(ctx context.Context, from, to time.Time, sec *report.Section) []Event {
	from, to = from.Truncate(time.Second), to.Truncate(time.Second)
	var why []string
	text, source := "", ""
	args := []string{"-k", "--since", from.Format("2006-01-02 15:04:05") + " UTC", "--until", to.Format("2006-01-02 15:04:05") + " UTC", "--no-pager", "-q", "-o", "short-iso"}
	if res, err := runx.Run(ctx, "journalctl", args...); err != nil {
		why = append(why, whyFailed("journalctl", res, err))
	} else if out := strings.TrimSpace(res.Stdout); out == "" || strings.HasPrefix(out, "-- No entries --") {
		// Nothing in the window: fine if the journal holds kernel messages at all; inside
		// containers it usually holds none, which must not read as "no errors".
		if any, err := runx.Run(ctx, "journalctl", "-k", "-n", "1", "--no-pager", "-q", "-o", "short-iso"); err == nil && strings.TrimSpace(any.Stdout) != "" {
			text, source = "", "journalctl -k"
		} else {
			why = append(why, "journalctl: no kernel messages in the journal")
		}
	} else {
		text, source = res.Stdout, "journalctl -k"
	}
	if source == "" {
		if res, err := runx.Run(ctx, "dmesg", "-T"); err != nil {
			why = append(why, whyFailed("dmesg", res, err))
		} else {
			text, source = res.Stdout, "dmesg -T"
		}
	}
	if source == "" {
		sec.Skipped = "kernel log not readable here (" + strings.Join(why, "; ") + "); Xid errors would show there"
		return nil
	}
	sec.Source(source)
	var evs []Event
	t := report.NewTable("TIME", "MESSAGE")
	t.Title = "Kernel messages that matter for GPUs"
	n := 0
	for _, line := range strings.Split(text, "\n") {
		ts, msg, ok := kernelTime(line)
		if !ok || ts.Before(from) || ts.After(to) || !reKernNotable.MatchString(msg) {
			continue
		}
		n++
		sev := report.Warn
		what := "kernel: " + trunc(msg, 60)
		if xs := xid.Parse(line, source); len(xs) > 0 {
			x := xs[0]
			e := xid.Get(x.Code)
			sev = report.FromLevel(e.Severity)
			what = fmt.Sprintf("Xid %d on GPU %s: %s", x.Code, x.PCI, e.Name)
		} else if strings.Contains(strings.ToLower(msg), "out of memory") || strings.Contains(msg, "Killed process") {
			sev = report.Bad
		}
		evs = append(evs, Event{T: ts, Source: "kernel", What: what, Detail: trunc(msg, 120), Sev: sev, Ref: source})
		if n <= 15 {
			t.Row(ts.Format("15:04:05"), trunc(msg, 120))
		}
	}
	if n == 0 {
		sec.Summary = "nothing GPU-related in the window"
		sec.Add(report.Finding{Severity: report.OK, Area: "health", Title: fmt.Sprintf("No Xid, OOM-kill or PCIe errors in the kernel log between %s and %s", from.Format("15:04:05"), to.Format("15:04:05")),
			Evidence: []report.Evidence{{Source: source}}})
		return nil
	}
	sec.AddTable(t)
	return evs
}
