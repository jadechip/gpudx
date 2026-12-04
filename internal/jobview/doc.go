package jobview

import (
	"fmt"
	"strconv"

	"github.com/jadechip/gpudx/internal/report"
)

// Doc is a view as a report: the header answers, the ranks table, where things are, and
// (when watching) what changed. The first section keeps the job as its data, like
// `gpudx rank --json` always did (.sections[0].data.ranks[]).
func Doc(v *View) *report.Doc {
	d := report.New("Job")
	d.Command = "gpudx job"
	switch {
	case v.Picker:
		d.Subtitle = fmt.Sprintf("%d jobs on %s", len(v.Scan.Jobs), orStr(v.Scan.Host, "this node"))
		s := &report.Section{ID: "jobs", Title: "Jobs on this node", Data: v.Scan}
		t := report.NewTable("#", "LAUNCHER", "RANKS", "WHERE")
		for i, j := range v.Scan.Jobs {
			t.Row(strconv.Itoa(i+1), j.Launcher, strconv.Itoa(len(j.Ranks)), whereText(j))
		}
		s.AddTable(t)
		s.Add(report.Finding{Severity: report.Info, Area: "job", Title: "several jobs run here: pick one",
			Next: []report.Step{{Text: "watch the first one", Cmd: "gpudx job 1"}}})
		return d.Add(s)
	case v.Waiting:
		s := &report.Section{ID: "ranks", Title: "Ranks on this node", Skipped: "no running job on this node (no process has a rank in its environment and no GPU process is visible from here)"}
		if v.Scan != nil {
			s.Notes = v.Scan.Notes
		}
		return d.Add(s)
	}
	j := v.Job
	d.Subtitle = describe(j)
	d.QA = append(d.QA, v.QA...)
	if v.Restarts != "" {
		d.QA = append(d.QA, report.QA{Q: "Restarts", A: v.Restarts})
	}
	if v.Ended != "" {
		e := endedRow(v)
		d.QA = append([]report.QA{{Q: e.q, A: e.a, Severity: e.sev}}, d.QA...)
	}

	ranks := &report.Section{ID: "ranks", Title: "Ranks on this node", Summary: describe(j), Data: j}
	if v.Rep != nil {
		for _, a := range v.Rep.Anoms {
			ranks.Add(report.Finding{Severity: a.Severity, Area: "job", Title: a.Text, Detail: a.Detail, Evidence: []report.Evidence{a.Evidence}})
		}
	}
	ranks.AddTable(ranksTable(v, 0))
	ranks.Notes = append(ranks.Notes, j.Notes...)
	ranks.Source(j.Sources...)
	d.Add(ranks)

	where := &report.Section{ID: "where", Title: "Where things are"}
	label := ""
	for _, f := range facts(v) {
		if f.Label != "" {
			label = f.Label
		}
		where.QA = append(where.QA, report.QA{Q: label, A: cleanText(stripANSI(f.Text)), Severity: f.Sev})
	}
	d.Add(where)

	if len(v.Events) > 0 {
		ch := &report.Section{ID: "changed", Title: "What changed while watching"}
		t := report.NewTable("TIME", "WHAT")
		for _, e := range v.Events {
			t.RowCells(report.C(report.None, e.At.UTC().Format("15:04:05")), report.C(e.Sev, e.Text))
		}
		ch.AddTable(t)
		ch.Data = v.Events
		d.Add(ch)
	}
	return d
}
