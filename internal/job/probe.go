package job

import (
	"context"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/ui"
)

// Probe discovers the job on this node and returns the ranks table plus what sets a
// rank apart (Skipped when no job runs here).
func Probe(ctx context.Context) *report.Section {
	j, err := Discover(ctx)
	return Section(j, err)
}

// Section renders a discovered job as a report section.
func Section(j *Job, err error) *report.Section {
	s := &report.Section{ID: "ranks", Title: "Ranks on this node"}
	if err != nil {
		if errors.Is(err, ErrNoJob) {
			s.Skipped = "no running job on this node (no process has RANK/LOCAL_RANK in its environment)"
		} else {
			s.Skipped = err.Error()
		}
		return s
	}
	s.Summary = Describe(j)
	s.Data = j
	anoms := Anomalies(j)
	odd := Odd(anoms)
	for _, a := range anoms {
		s.Add(report.Finding{Severity: a.Severity, Area: "job", Title: a.Text, Detail: a.Detail, Evidence: []report.Evidence{a.Evidence}})
	}
	if len(anoms) == 0 {
		s.Add(report.Finding{Severity: report.OK, Area: "job", Title: fmt.Sprintf("%d rank(s) look alike: no rank stands out", len(j.Ranks))})
	}
	if odd != nil && !odd.Missing {
		if r := j.Rank(odd.Rank); r != nil {
			s.Findings[0].Next = append(s.Findings[0].Next, report.Step{Text: "everything about that rank", Cmd: fmt.Sprintf("gpudx rank %d", r.Rank)})
		}
	}
	s.AddTable(RanksTable(j, odd))
	s.Notes = append(s.Notes, j.Notes...)
	s.Source(j.Sources...)
	return s
}

// Describe is the one-line summary of a job: "torchrun · 4 of 4 ranks here · restart 0 of 3".
func Describe(j *Job) string {
	parts := []string{j.Launcher}
	if j.World > 0 {
		parts = append(parts, fmt.Sprintf("%d of %d ranks on %s", len(j.Ranks), j.World, hostOr(j.Host)))
	} else {
		parts = append(parts, fmt.Sprintf("%d rank(s) on %s", len(j.Ranks), hostOr(j.Host)))
	}
	if j.Agent != nil {
		parts = append(parts, fmt.Sprintf("agent PID %d", j.Agent.PID))
	}
	if j.RestartCount >= 0 {
		s := fmt.Sprintf("restart %d", j.RestartCount)
		if j.MaxRestarts >= 0 {
			s += fmt.Sprintf(" of %d", j.MaxRestarts)
		}
		parts = append(parts, s)
	}
	if j.RunID != "" && j.RunID != "none" && len(j.RunID) <= 24 { // "none": torchrun's default
		parts = append(parts, "run "+j.RunID)
	}
	return strings.Join(parts, " · ")
}

func hostOr(h string) string {
	if h == "" {
		return "this node"
	}
	return h
}

// RanksTable is RANK | LOCAL | PID | STATE | CPU | GPU | ACTIVITY | ENDPOINT | LOG, with
// the odd one out highlighted.
func RanksTable(j *Job, odd *OddOneOut) *report.Table {
	t := report.NewTable("RANK", "LOCAL", "PID", "STATE", "CPU", "GPU", "ACTIVITY", "ENDPOINT", "LOG")
	t.AlignRight = []int{0, 1, 2, 4}
	oddKinds := map[string]bool{}
	oddRank := -2
	if odd != nil {
		oddRank = odd.Rank
		for _, a := range odd.Reasons {
			oddKinds[a.Kind] = true
		}
	}
	for _, r := range j.Ranks {
		isOdd := r.Rank == oddRank
		hi := func(kind string, c report.Cell) report.Cell {
			if isOdd && oddKinds[kind] {
				c.Severity = report.Bad
			}
			return c
		}
		rankCell := report.C(report.None, strconv.Itoa(r.Rank))
		if isOdd {
			rankCell = report.C(report.Bad, strconv.Itoa(r.Rank)+" ◀")
		}
		st := StateCell(r)
		cpu := report.C(report.None, CPUText(r.CPU))
		cpu = hi("cpu-idle", cpu)
		gpu, act := report.C(report.None, "-"), report.C(report.None, "-")
		if r.GPU != nil {
			g := strconv.Itoa(r.GPU.Index)
			if r.GPUSource == "CUDA_VISIBLE_DEVICES" || r.GPUSource == "LOCAL_RANK" {
				g += "*"
			}
			gpu = report.C(report.None, g)
			act = report.C(report.FromLevel(r.GPU.Activity.Level), ActivityText(r.GPU))
			act = hi("gpu-idle", act)
		}
		t.RowCells(rankCell, report.C(report.None, intOr(r.LocalRank)), report.C(report.None, strconv.Itoa(r.PID)), st, cpu, gpu, act,
			hi("no-answer", EndpointCell(r)), report.C(report.None, LogText(r)))
	}
	for _, m := range j.Missing {
		t.RowCells(report.C(report.Bad, intOr(m.Rank)+" ◀"), report.C(report.None, strconv.Itoa(m.LocalRank)), report.C(report.Bad, "-"),
			report.C(report.Bad, "missing"), report.C(report.None, "-"), report.C(report.None, "-"), report.C(report.None, "-"), report.C(report.None, "-"), report.C(report.None, "-"))
	}
	var cap []string
	for _, r := range j.Ranks {
		if r.GPUSource == "CUDA_VISIBLE_DEVICES" || r.GPUSource == "LOCAL_RANK" {
			cap = append(cap, "* GPU inferred from "+r.GPUSource)
			break
		}
	}
	if odd != nil {
		cap = append(cap, "◀ the odd one out")
	}
	t.Caption = strings.Join(cap, " · ")
	return t
}

func intOr(i int) string {
	if i < 0 {
		return "-"
	}
	return strconv.Itoa(i)
}

// CPUText is "98%" or "?".
func CPUText(v float64) string {
	if math.IsNaN(v) {
		return "?"
	}
	return fmt.Sprintf("%.0f%%", v)
}

// ActivityText is "spin? 100% · 89 W".
func ActivityText(g *GPU) string {
	if g == nil {
		return "-"
	}
	w := "?"
	if !math.IsNaN(g.PowerW) {
		w = fmt.Sprintf("%.0f W", g.PowerW)
	}
	return fmt.Sprintf("%s %s · %s", g.Activity.Activity, ui.Pct(g.UtilPct), w)
}

// EndpointCell is ":8002 ✓ step 199", ":8002 ✗ no answer" or ":45123 (not probed)".
func EndpointCell(r *Rank) report.Cell {
	e := r.Endpoint()
	if e == nil {
		if len(r.Endpoints) > 0 {
			return report.C(report.None, fmt.Sprintf("%d port(s), not probed", len(r.Endpoints)))
		}
		return report.C(report.None, "-")
	}
	if !e.Answers() {
		return report.C(report.Bad, fmt.Sprintf(":%d ✗ no answer", e.Port))
	}
	s := fmt.Sprintf(":%d ✓", e.Port)
	if m := e.Metrics; m != nil && !math.IsNaN(m.LastStep) {
		s += fmt.Sprintf(" step %.0f", m.LastStep)
	}
	return report.C(report.OK, s)
}

// LogText is the log's file name, or where the output goes.
func LogText(r *Rank) string {
	if r.Log == nil {
		return "-"
	}
	if r.Log.Path != "" {
		return filepath.Base(r.Log.Path)
	}
	return r.Log.Kind
}

// Ago is a short duration: "4m12s", "35s", "2h05m".
func Ago(d time.Duration) string {
	d = d.Round(time.Second)
	switch {
	case d < time.Minute:
		return fmt.Sprintf("%ds", int(d.Seconds()))
	case d < time.Hour:
		return fmt.Sprintf("%dm%02ds", int(d.Minutes()), int(d.Seconds())%60)
	}
	return fmt.Sprintf("%dh%02dm", int(d.Hours()), int(d.Minutes())%60)
}

// Secs is a cadence: "9.8 s".
func Secs(d time.Duration) string {
	if d < 10*time.Second {
		return fmt.Sprintf("%.1f s", d.Seconds())
	}
	return Ago(d)
}
