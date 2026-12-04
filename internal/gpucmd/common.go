// Package gpucmd holds the "inspect the GPUs on this node" commands: status, top, topo,
// nvlink and procs. Parsing lives in internal/smi and heuristics in internal/insight;
// this package only gathers data, decides what to say first, and renders it.
package gpucmd

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"os/signal"
	"sort"
	"strings"
	"syscall"
	"time"

	"github.com/charmbracelet/lipgloss"
	"github.com/spf13/cobra"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/cli"
	"github.com/jadechip/gpudx/internal/insight"
	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/smi"
	"github.com/jadechip/gpudx/internal/ui"
)

// NewCommands returns every GPU inspection command (group app.GroupGPU).
func NewCommands() []*cobra.Command {
	return []*cobra.Command{
		NewStatusCommand(),
		NewTopCommand(),
		NewTopoCommand(),
		NewNVLinkCommand(),
		NewProcsCommand(),
	}
}

// fail renders an nvidia-smi failure in plain words (or JSON) and exits 2.
func fail(err error) error {
	if err == nil {
		return nil
	}
	if errors.Is(err, context.Canceled) {
		return nil
	}
	var e *smi.Error
	what, hint := err.Error(), ""
	if errors.As(err, &e) {
		what, hint = e.What, e.Hint
	}
	if app.Opts.JSON {
		_ = ui.JSON(map[string]string{"error": what, "hint": hint})
		return cli.Exit(2)
	}
	ui.Finding(ui.Bad, "%s", what)
	if hint != "" {
		ui.Hint("%s", hint)
	}
	return cli.Exit(2)
}

// printFindings prints each finding as a headline plus a dim, wrapped "why" line, and
// returns their hints for printHints. limit <= 0 prints all.
func printFindings(fs []insight.Finding, limit int) []string {
	var hints []string
	for i, f := range fs {
		if limit > 0 && i >= limit {
			ui.Println(ui.Dim(fmt.Sprintf("  … %d more (see --json)", len(fs)-limit)))
			break
		}
		ui.Finding(f.Level, "%s", f.Title)
		if f.Why != "" {
			for _, l := range wrap(f.Why, min(ui.Width(), 110)-4) {
				ui.Println("  " + ui.Dim(l))
			}
		}
		if f.Hint != "" {
			hints = append(hints, f.Hint)
		}
	}
	return hints
}

// printHints prints de-duplicated next steps (at most max).
func printHints(hints []string, max int) {
	seen := map[string]bool{}
	n := 0
	for _, h := range hints {
		if h == "" || seen[h] {
			continue
		}
		if n == 0 {
			ui.Println()
		}
		seen[h] = true
		ui.Hint("%s", h)
		n++
		if n >= max {
			break
		}
	}
}

// withoutSelf drops hints that point at the command already running.
func withoutSelf(hints []string, prefix string) []string {
	var out []string
	for _, h := range hints {
		if !strings.HasPrefix(h, prefix) {
			out = append(out, h)
		}
	}
	return out
}

// wrap breaks s into lines of at most width runes at word boundaries.
func wrap(s string, width int) []string {
	if width < 20 {
		width = 20
	}
	var lines []string
	cur := ""
	for _, w := range strings.Fields(s) {
		if cur != "" && lipgloss.Width(cur)+1+lipgloss.Width(w) > width {
			lines = append(lines, cur)
			cur = w
			continue
		}
		if cur == "" {
			cur = w
		} else {
			cur += " " + w
		}
	}
	if cur != "" {
		lines = append(lines, cur)
	}
	return lines
}

// capture runs f with ui.Out redirected and returns what it printed (used to build a
// whole live frame before drawing it, so the screen does not flicker).
func capture(f func()) string {
	var b bytes.Buffer
	old := ui.Out
	ui.Out = &b
	defer func() { ui.Out = old }()
	f()
	return b.String()
}

// runLive calls render every interval and draws its output: redrawn in place on a
// terminal, appended frame after frame otherwise (pipes, tests, --json). It stops after
// count frames (0 = forever) or on Ctrl-C.
func runLive(ctx context.Context, interval time.Duration, count int, render func(ctx context.Context, frame int) (string, error)) error {
	if interval < 100*time.Millisecond {
		interval = 100 * time.Millisecond
	}
	ctx, stop := signal.NotifyContext(ctx, os.Interrupt, syscall.SIGTERM)
	defer stop()
	tty := ui.IsTTY() && !app.Opts.JSON && ui.Out == io.Writer(os.Stdout)
	if tty {
		fmt.Fprint(ui.Out, "\033[?25l\033[H\033[2J")
		defer fmt.Fprint(ui.Out, "\033[?25h")
	}
	for frame := 1; ; frame++ {
		out, err := render(ctx, frame)
		if err != nil {
			if ctx.Err() != nil {
				return nil
			}
			return err
		}
		switch {
		case tty:
			lines := strings.Split(strings.TrimRight(out, "\n"), "\n")
			fmt.Fprint(ui.Out, "\033[H"+strings.Join(lines, "\033[K\n")+"\033[K\n\033[J")
		case app.Opts.JSON:
			fmt.Fprint(ui.Out, out)
		default:
			if frame > 1 {
				fmt.Fprintln(ui.Out)
			}
			fmt.Fprint(ui.Out, out)
		}
		if count > 0 && frame >= count {
			return nil
		}
		select {
		case <-ctx.Done():
			return nil
		case <-time.After(interval):
		}
	}
}

// ---- formatting helpers ----------------------------------------------------------

// gib formats MiB as GiB: "4.2".
func gib(mib smi.Value) string {
	if !mib.OK() {
		return "?"
	}
	g := mib.F() / 1024
	if g >= 100 {
		return fmt.Sprintf("%.0f", g)
	}
	return fmt.Sprintf("%.1f", g)
}

// memCell: "4.2/80 GiB".
func memCell(used, total smi.Value) string {
	if !used.OK() && !total.OK() {
		return ui.Dim("n/a")
	}
	t := gib(total)
	if total.OK() && math.Abs(total.F()/1024-math.Round(total.F()/1024)) < 0.05 {
		t = fmt.Sprintf("%.0f", total.F()/1024)
	}
	return gib(used) + "/" + t + " GiB"
}

func tempCell(t, slowdown smi.Value) string {
	if !t.OK() {
		return ui.Dim("n/a")
	}
	s := fmt.Sprintf("%.0f°C", t.F())
	switch {
	case slowdown > 0 && t >= slowdown:
		return ui.C(ui.Bad, s)
	case slowdown > 0 && t >= slowdown-5:
		return ui.C(ui.Warn, s)
	}
	return s
}

func clockCell(sm, max smi.Value, util smi.Value) string {
	if !sm.OK() {
		return ui.Dim("n/a")
	}
	s := fmt.Sprintf("%.0f", sm.F())
	if max.OK() {
		s += ui.Dim(fmt.Sprintf("/%.0f", max.F()))
		if util >= 50 && sm.F() < 0.8*max.F() {
			return ui.C(ui.Warn, fmt.Sprintf("%.0f", sm.F())) + ui.Dim(fmt.Sprintf("/%.0f", max.F()))
		}
	}
	return s
}

func utilCell(u smi.Value, lvl ui.Level, width int) string {
	if !u.OK() {
		return ui.Bar(math.NaN(), 100, width, ui.Unknown) + " " + ui.Dim(" n/a")
	}
	return ui.Bar(u.F(), 100, width, lvl) + " " + fmt.Sprintf("%4s", ui.Pct(u.F()))
}

func powerCell(draw, limit smi.Value, lvl ui.Level, width int) string {
	if !draw.OK() {
		return ui.Bar(math.NaN(), 1, width, ui.Unknown) + " " + ui.Dim("n/a")
	}
	lim := ""
	if limit.OK() {
		lim = ui.Dim(fmt.Sprintf("/%.0f", limit.F()))
	}
	return ui.Bar(draw.F(), limit.Or(0), width, lvl) + " " + fmt.Sprintf("%3.0f", draw.F()) + lim + " W"
}

func activityCell(v insight.Verdict) string {
	if v.Level == ui.Unknown {
		return ui.Dim(string(v.Activity))
	}
	return ui.C(v.Level, string(v.Activity))
}

func flagsCell(is []insight.Issue, extra ...string) string {
	var parts []string
	parts = append(parts, extra...)
	sort.SliceStable(is, func(i, j int) bool { return is[i].Level > is[j].Level })
	for _, i := range is {
		parts = append(parts, ui.C(i.Level, i.Flag))
	}
	if len(parts) == 0 {
		return ui.Dim("-")
	}
	return strings.Join(parts, " ")
}

// modelSummary: "8× NVIDIA A100-SXM4-80GB" (or "2× A100 + 1× H100" for mixed nodes).
func modelSummary(names []string) string {
	count := map[string]int{}
	var order []string
	for _, n := range names {
		if count[n] == 0 {
			order = append(order, n)
		}
		count[n]++
	}
	var parts []string
	for _, n := range order {
		parts = append(parts, fmt.Sprintf("%d× %s", count[n], n))
	}
	return strings.Join(parts, " + ")
}

func dot() string { return ui.Dim(" · ") }

// truncate shortens s to n runes with an ellipsis.
func truncate(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n-1]) + "…"
}

func replayNote() string {
	if runx.Replaying() {
		return ui.Dim(" (replaying " + os.Getenv("GPUDX_FIXTURES") + ")")
	}
	return ""
}
