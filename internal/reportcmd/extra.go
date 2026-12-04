package reportcmd

import (
	"context"

	"fmt"
	"github.com/jadechip/gpudx/internal/comm"
	"os"
	"path/filepath"

	"github.com/jadechip/gpudx/internal/hang"
	"github.com/jadechip/gpudx/internal/job"
	"github.com/jadechip/gpudx/internal/progress"
	"github.com/jadechip/gpudx/internal/report"
)

// extraProbes are the probes from the investigation packages (links, job, hang, incident,
// bandwidth).
func extraProbes(o Options) []probe {
	frs, logs := splitPaths(o.Paths)
	var ps []probe
	ps = append(ps, probe{"links", func(ctx context.Context) *report.Section { return interconnect(ctx, o.Bench) }})
	ps = append(ps, probe{"job", func(ctx context.Context) *report.Section { return jobAndHang(ctx, frs, logs) }})
	ps = append(ps, probe{"progress", func(ctx context.Context) *report.Section { return progress.Probe(ctx, logs) }})
	return ps
}

// interconnect folds `gpudx comm` into one section: topology, links, P2P, NCCL settings
// and, with --bench, the benchmark and the experiments that explain it.
func interconnect(ctx context.Context, bench bool) *report.Section {
	d := comm.Investigate(ctx, comm.Options{NoBench: !bench})
	s := &report.Section{ID: "links", Title: "Interconnect", Summary: d.Subtitle}
	for _, q := range d.QA {
		if !bench && (q.Q == "Transport?" || q.Q == "Fix?") {
			continue // not measured without a benchmark; the bottleneck line says so
		}
		s.QA = append(s.QA, q)
	}
	for _, sec := range d.Sections {
		if sec.Skipped != "" {
			if bench {
				s.Notes = append(s.Notes, sec.Title+": skipped: "+sec.Skipped)
			}
			continue
		}
		s.Findings = append(s.Findings, sec.Findings...)
		for _, t := range sec.Tables {
			if t.Title == "" {
				t.Title = sec.Title
			}
			s.Tables = append(s.Tables, t)
		}
		s.Notes = append(s.Notes, sec.Notes...)
		s.Source(sec.Sources...)
	}
	if !bench {
		s.Notes = append(s.Notes, "bandwidth not measured: gpudx report --bench (or gpudx comm) runs NCCL and tests fixes")
	}
	s.Data = d
	return s
}

// jobAndHang discovers the job running here once. If a rank stands out (stopped, silent,
// idle while the others spin…) or dumps were given, the hang investigation joins in.
func jobAndHang(ctx context.Context, frs, logs []string) *report.Section {
	j, err := job.Discover(ctx)
	s := job.Section(j, err)
	s.ID = "job"
	s.Title = "Job"
	switch {
	case err != nil:
		s.QA = []report.QA{{Q: "Job?", A: "none running on this node", Severity: report.Info}}
	default:
		anoms := job.Anomalies(j)
		if odd := job.Odd(anoms); odd != nil && len(anoms) > 0 {
			s.QA = []report.QA{{Q: "Job?", A: fmt.Sprintf("%s · rank %d stands out: %s", job.Describe(j), anoms[0].Rank, anoms[0].Text), Severity: anoms[0].Severity}}
		} else {
			s.QA = []report.QA{{Q: "Job?", A: job.Describe(j) + " · no rank stands out", Severity: report.OK}}
		}
	}
	stuck := err == nil && s.Worst() == report.Bad
	if !stuck && len(frs) == 0 {
		return s
	}
	in := hang.Inputs{FRPaths: frs, LogPaths: logs}
	if err == nil {
		in = hang.LiveInputs(j, in)
	}
	h := hang.Probe(ctx, in)
	// One section: the hang verdict leads, the ranks table follows.
	h.ID, h.Title = "job", "Job and hang"
	h.Tables = append(h.Tables, s.Tables...)
	h.Notes = append(h.Notes, s.Notes...)
	h.Source(s.Sources...)
	return h
}

// splitPaths separates Flight Recorder dumps (pickles, or directories holding them) from
// logs, the same way `gpudx hang` does.
func splitPaths(paths []string) (frs, logs []string) {
	for _, p := range paths {
		if isFR(p) {
			frs = append(frs, p)
		} else {
			logs = append(logs, p)
		}
	}
	return frs, logs
}

func isFR(p string) bool {
	st, err := os.Stat(p)
	if err != nil {
		return false
	}
	if !st.IsDir() {
		return isPickle(p)
	}
	ents, _ := os.ReadDir(p)
	for _, e := range ents {
		if !e.IsDir() && isPickle(filepath.Join(p, e.Name())) {
			return true
		}
	}
	return false
}

func isPickle(p string) bool {
	f, err := os.Open(p)
	if err != nil {
		return false
	}
	defer f.Close()
	b := make([]byte, 2)
	if n, _ := f.Read(b); n < 2 {
		return false
	}
	return b[0] == 0x80 && b[1] >= 2 && b[1] <= 5
}
