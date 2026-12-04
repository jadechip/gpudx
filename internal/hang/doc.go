package hang

import (
	"context"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"strings"

	"github.com/jadechip/gpudx/internal/insight"
	"github.com/jadechip/gpudx/internal/job"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/ui"
)

// Doc renders a hang report as a document: the five questions (live mode), the rank
// classes, then the evidence and next steps.
func Doc(rep *Report) *report.Doc {
	d := report.New("Hang")
	d.Command = "gpudx hang"
	if rep.Job != nil {
		d.Subtitle = job.Describe(rep.Job) + job.JobOf(rep.Job)
	} else if rep.PG != "" {
		d.Subtitle = "process group " + rep.PG
	}
	d.QA = rep.QA
	findings := &report.Section{ID: "verdict", Title: "Verdict"}
	for _, f := range rep.Findings {
		rf := report.Finding{Severity: report.FromLevel(f.Level), Area: "job", Title: f.Text, Detail: f.Detail, Next: f.Steps, Evidence: f.Evidence}
		if f.Hint != "" {
			rf.Next = append(rf.Next, report.Step{Text: f.Hint})
		}
		findings.Add(rf)
	}
	classes := classSection(rep)
	if rep.Job != nil {
		findings.Title = "Evidence"
		for _, a := range rep.Anoms {
			if rep.Odd != nil && a.Rank == rep.Odd.Rank {
				continue // already the culprit's evidence
			}
			findings.Add(report.Finding{Severity: report.Info, Area: "job", Title: a.Text, Evidence: []report.Evidence{a.Evidence}})
		}
		if lf := rep.Log; lf != nil {
			findings.Source(lf.Path)
		}
		findings.Source(rep.Sources...)
		findings.Notes = append(findings.Notes, notes(rep)...)
		d.Add(classes, findings)
	} else {
		findings.Source(rep.Sources...)
		findings.Notes = append(findings.Notes, notes(rep)...)
		d.Add(findings, classes)
	}
	if !soloRank(rep) {
		d.Footer = append(d.Footer, "next: `gpudx fr <dumps> --view grid` for the collective-by-collective grid; `gpudx logs timeline <logs>` for what happened when")
	} else {
		d.Footer = append(d.Footer, "next: `gpudx progress` for restarts and checkpoints; `gpudx around <time>` for what happened when")
	}
	return d
}

func notes(rep *Report) []string {
	var out []string
	for _, n := range rep.Notes {
		out = append(out, "note: "+n)
	}
	if len(rep.GPUs) > 0 {
		out = append(out, fmt.Sprintf("activity rule: util ≥ %.0f%% at < %.0f%% of the power limit = spin? (waiting, not computing)", insight.SpinUtilMin, insight.SpinPowerFrac*100))
	}
	return out
}

func classSection(rep *Report) *report.Section {
	s := &report.Section{ID: "classes", Title: "Rank classes (least progressed first)", Data: rep}
	live := rep.Job != nil
	hdr := []string{"CLASS", "RANKS"}
	if live {
		hdr = append(hdr, "STATE", "CPU")
	}
	hdr = append(hdr, "PROGRESS", "GPU", "ACTIVITY", "VERDICT")
	t := report.NewTable(hdr...)
	for _, c := range rep.Classes {
		row := []report.Cell{report.C(report.FromLevel(c.Level), c.ID), report.C(report.None, ui.Ranks(c.Ranks))}
		if live {
			row = append(row, stateCell(c.Rep), report.C(report.None, cpuText(c.Rep)))
		}
		gpu := gpuCellR(c.Rep, len(rep.GPUs) > 0)
		if g := classGPUs(rep, c); g != "" {
			gpu = report.C(report.None, g)
		}
		row = append(row, progressCellR(c.Rep), gpu, activityCellR(c.Rep), report.C(report.FromLevel(c.Level), c.Verdict))
		t.RowCells(row...)
	}
	s.AddTable(t)
	for _, c := range rep.Classes {
		if c.Explanation != "" {
			s.Notes = append(s.Notes, fmt.Sprintf("  %s %s", c.ID, c.Explanation))
		}
	}
	return s
}

// classGPUs lists the GPUs of a multi-rank class ("GPUs 0-1,3"); "" for one rank.
func classGPUs(rep *Report, c *Class) string {
	if len(c.Ranks) < 2 {
		return ""
	}
	var idx []int
	for _, s := range rep.Ranks {
		if s.GPU != nil && contains(c.Ranks, s.Rank) {
			idx = append(idx, s.GPU.Index)
		}
	}
	if len(idx) != len(c.Ranks) {
		return ""
	}
	return insight.GPUList(idx)
}

func stateCell(s RankSig) report.Cell {
	switch {
	case s.Missing:
		return report.C(report.Bad, "missing")
	case s.State == "":
		return report.C(report.None, "-")
	case s.State == "D" && s.InDriver:
		return report.C(report.Warn, "D in driver")
	}
	return job.StateCell(&job.Rank{Proc: job.Proc{State: s.State}})
}

func cpuText(s RankSig) string {
	if !s.Live || s.Missing || s.State == "" || math.IsNaN(s.CPU) {
		return "-"
	}
	return fmt.Sprintf("%.0f%%", s.CPU)
}

func progressCellR(s RankSig) report.Cell {
	if s.Role == "no-dump" {
		return report.C(report.Bad, "no dump")
	}
	var parts []string
	sev := report.None
	if s.LastCompleted >= 0 {
		parts = append(parts, fmt.Sprintf("done #%d", s.LastCompleted))
		if s.InFlight != nil {
			parts = append(parts, fmt.Sprintf("▶ #%d %s", s.InFlight.Seq, s.InFlight.Name))
			sev = report.Warn
		} else {
			parts = append(parts, "nothing pending")
		}
		if s.Queued > 0 {
			parts = append(parts, fmt.Sprintf("+%d queued", s.Queued))
		}
	}
	if s.Live {
		if s.LastStep >= 0 {
			parts = append(parts, fmt.Sprintf("step %d", s.LastStep))
		}
		if s.Phase != "" {
			parts = append(parts, s.Phase)
		}
		if s.Silent {
			parts = append(parts, s.Endpoint+" silent")
			sev = report.Bad
		}
	}
	if len(parts) == 0 {
		return report.C(report.None, "-")
	}
	return report.C(sev, strings.Join(parts, " · "))
}

func gpuCellR(s RankSig, live bool) report.Cell {
	switch {
	case s.GPU != nil:
		cell := fmt.Sprintf("GPU %d %s", s.GPU.Index, ui.Short(s.GPU.UUID))
		if s.MapSource == "assumed" {
			cell += " (assumed)"
		}
		return report.C(report.None, cell)
	case s.GPUUUID != "" && live:
		return report.C(report.None, ui.Short(s.GPUUUID)+" (not on this node)")
	case s.GPUUUID != "":
		return report.C(report.None, ui.Short(s.GPUUUID))
	case s.BusID != "":
		return report.C(report.None, "bus "+s.BusID)
	}
	return report.C(report.None, "-")
}

func activityCellR(s RankSig) report.Cell {
	if s.GPU == nil {
		return report.C(report.None, "-")
	}
	v := s.GPU.Verdict
	return report.C(report.FromLevel(v.Level), fmt.Sprintf("%s %s · %s", v.Activity, ui.Pct(s.GPU.UtilPct), fmtW(s.GPU.PowerW)))
}

// Probe is the hang investigation as one report section, for `gpudx report`. With no
// files it looks at the job running on this node (Skipped when there is none).
func Probe(ctx context.Context, in Inputs) *report.Section {
	s := &report.Section{ID: "hang", Title: "Hang"}
	if len(in.FRPaths) == 0 && len(in.LogPaths) == 0 && in.Job == nil {
		j, err := job.Discover(ctx)
		if err != nil {
			if errors.Is(err, job.ErrNoJob) {
				s.Skipped = "no running job on this node and no Flight Recorder dumps or logs given"
			} else {
				s.Skipped = err.Error()
			}
			return s
		}
		in = LiveInputs(j, in)
	}
	rep, err := Build(ctx, in)
	if err != nil {
		s.Skipped = err.Error()
		return s
	}
	d := Doc(rep)
	s.QA = d.QA
	if rep.Job != nil {
		s.Summary = job.Describe(rep.Job)
	}
	for _, sec := range d.Sections {
		s.Findings = append(s.Findings, sec.Findings...)
		s.Tables = append(s.Tables, sec.Tables...)
		s.Notes = append(s.Notes, sec.Notes...)
		s.Source(sec.Sources...)
	}
	s.Data = rep
	return s
}

// LiveInputs points the investigation at a discovered job: its log (found through its
// stdout) and its fresh Flight Recorder dumps, if any.
func LiveInputs(j *job.Job, in Inputs) Inputs {
	in.Job, in.Live = j, true
	for _, l := range j.Logs {
		in.LogPaths = append(in.LogPaths, runx.LocalPath(l))
	}
	if len(j.FRDumps) > 0 && !j.FRStale {
		for _, p := range j.FRDumps {
			in.FRPaths = append(in.FRPaths, runx.LocalPath(p))
		}
		if in.Prefix == "" && j.FRPrefix != "" {
			in.Prefix = filepath.Base(runx.LocalPath(j.FRPrefix + "0"))
			in.Prefix = strings.TrimSuffix(in.Prefix, "0")
		}
	}
	return in
}
