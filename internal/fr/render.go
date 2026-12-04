package fr

import (
	"fmt"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/jadechip/gpudx/internal/ui"
)

// View selects which part of the report to print.
type View string

const (
	ViewAll     View = ""
	ViewVerdict View = "verdict"
	ViewClasses View = "classes"
	ViewGrid    View = "grid"
	ViewEntries View = "entries"
)

// RenderOpts controls Render.
type RenderOpts struct {
	View       View
	Last       int   // collectives in the grid / entries per rank
	Ranks      []int // restrict grid columns and entries to these ranks (nil = all)
	MaxColumns int   // switch the grid from ranks to classes above this many ranks (default 16)
}

// Cell states used by the grid.
const (
	cellCompleted = "completed"
	cellStarted   = "started"
	cellScheduled = "scheduled"
	cellMissing   = "missing"     // never enqueued: the culprit collective
	cellNotYet    = "not-reached" // never enqueued, after the culprit collective
	cellEvicted   = "evicted"     // completed, but no longer in the ring buffer
	cellNoDump    = "no-dump"
	cellNone      = ""
)

// CellAt reports rank's state for collective seq in this process group, and the entry if
// it is still in the rank's ring buffer.
func (pr *PGReport) CellAt(rank int, seq int64) (string, *Entry) {
	p := pr.byRank[rank]
	if p == nil {
		return cellNone, nil
	}
	if p.NoDump {
		return cellNoDump, nil
	}
	if e := p.bySeq[seq]; e != nil {
		switch e.State {
		case "completed":
			return cellCompleted, e
		case "started":
			return cellStarted, e
		default:
			return cellScheduled, e
		}
	}
	switch {
	case seq <= p.LastCompleted:
		return cellEvicted, nil
	case seq > p.LastEnqueued:
		if pr.Desync != nil { // shifted sequence: they simply have not got there
			return cellNotYet, nil
		}
		if pr.Culprit != nil && seq == pr.Culprit.Seq {
			return cellMissing, nil
		}
		if pr.Culprit != nil && seq > pr.Culprit.Seq {
			return cellNotYet, nil
		}
		if seq <= pr.MaxSeq {
			return cellMissing, nil
		}
	}
	return cellNone, nil
}

func cellGlyph(state string) string {
	switch state {
	case cellCompleted:
		return ui.GoodS.Faint(true).Render("✓")
	case cellEvicted:
		return ui.Dim("✓")
	case cellStarted:
		return ui.C(ui.Warn, "▶")
	case cellScheduled:
		return ui.C(ui.Info, "…")
	case cellMissing:
		return ui.C(ui.Bad, "✗")
	case cellNotYet:
		return ui.Dim("·")
	case cellNoDump:
		return ui.C(ui.Warn, "?")
	}
	return ui.Dim(" ")
}

// Render prints the report for the terminal.
func Render(d *Dump, rep *Report, o RenderOpts) {
	if o.Last <= 0 {
		o.Last = 8
	}
	if o.MaxColumns <= 0 {
		o.MaxColumns = 16
	}
	if o.View == ViewAll || o.View == ViewVerdict {
		header(d, rep)
		renderFindings(rep.Findings)
	}
	// With several groups, hide the healthy ones in the default view (they are one line
	// in the findings) unless every group is healthy.
	unhealthy := 0
	for _, pr := range rep.PGs {
		if !healthy(pr) {
			unhealthy++
		}
	}
	shown := 0
	for _, pr := range rep.PGs {
		if o.View == ViewAll && len(rep.PGs) > 1 && healthy(pr) && (unhealthy > 0 || shown > 0) {
			continue
		}
		shown++
		if o.View == ViewAll || o.View == ViewClasses {
			renderClasses(pr, len(rep.PGs) > 1 || o.View == ViewClasses)
		}
		if o.View == ViewAll || o.View == ViewGrid {
			renderGrid(pr, o)
		}
		if o.View == ViewEntries {
			renderEntries(d, pr, o)
		}
	}
	if o.View == ViewAll || o.View == ViewVerdict {
		for _, w := range rep.Warnings {
			ui.Println(ui.Dim("note: " + w))
		}
	}
}

func healthy(pr *PGReport) bool {
	if pr.Culprit != nil || pr.Stuck != nil || pr.Desync != nil || len(pr.Mismatches) > 0 || len(pr.NoDump) > 0 {
		return false
	}
	for _, c := range pr.Classes {
		if c.Role != "ok" {
			return false
		}
	}
	return true
}

func header(d *Dump, rep *Report) {
	parts := []string{fmt.Sprintf("%d dumps (ranks %s)", len(rep.DumpRanks), ui.Ranks(rep.DumpRanks))}
	if rep.Version != "" {
		parts = append(parts, "FR "+rep.Version)
	}
	if rep.CommLib != "" {
		parts = append(parts, "NCCL "+rep.CommLib)
	}
	n := len(rep.PGs)
	parts = append(parts, fmt.Sprintf("%d process group%s", n, plural(n)))
	if d != nil && d.Prefix != "" {
		parts = append(parts, "prefix "+d.Prefix)
	}
	ui.Println(ui.Accent("Flight Recorder") + ui.Dim(" · "+strings.Join(parts, " · ")))
	ui.Println()
}

func renderFindings(fs []Finding) {
	var hints []string
	for _, f := range fs {
		ui.Finding(f.Level, "%s", emphasize(f))
		for _, line := range strings.Split(f.Detail, "\n") {
			if line != "" {
				ui.Println("  " + ui.Dim(line))
			}
		}
		if f.Hint != "" {
			hints = append(hints, f.Hint)
		}
	}
	seen := map[string]bool{}
	for _, h := range hints {
		if !seen[h] {
			seen[h] = true
			ui.Hint("%s", h)
		}
	}
}

// emphasize colours the "Culprit:"/"Victims:" lead word of a finding.
func emphasize(f Finding) string {
	if i := strings.Index(f.Text, ": "); i > 0 && i < 12 {
		return ui.Style(f.Level).Render(f.Text[:i+1]) + f.Text[i+1:]
	}
	return f.Text
}

func roleCell(role string) string {
	switch role {
	case "culprit":
		return ui.C(ui.Bad, "✗ culprit")
	case "suspect":
		return ui.C(ui.Bad, "? suspect")
	case "victim":
		return ui.C(ui.Warn, "⚠ victim")
	case "behind":
		return ui.C(ui.Warn, "⚠ victim (behind)")
	case "stuck":
		return ui.C(ui.Bad, "✗ stuck")
	case "waiting":
		return ui.C(ui.Warn, "⚠ waiting")
	case "no-dump":
		return ui.C(ui.Warn, "? no dump")
	case "p2p":
		return ui.C(ui.Warn, "⚠ p2p pending")
	}
	return ui.C(ui.Good, "✓ in sync")
}

func roleLevel(role string) ui.Level {
	switch role {
	case "culprit", "stuck", "suspect":
		return ui.Bad
	case "victim", "behind", "waiting", "no-dump", "p2p":
		return ui.Warn
	}
	return ui.Good
}

func seqText(n int64) string {
	if n < 0 {
		return ui.Dim("none")
	}
	return "#" + strconv.FormatInt(n, 10)
}

func renderClasses(pr *PGReport, withTitle bool) {
	ui.Section(fmt.Sprintf("Rank classes · pg %s", pr.Label()))
	t := ui.NewTable("CLASS", "RANKS", "N", "LAST DONE", "IN FLIGHT", "QUEUED", "ROLE").AlignRight(2, 5)
	for _, c := range pr.Classes {
		in := ui.Dim("-")
		if c.InFlight != nil {
			in = ui.C(ui.Warn, "▶ ") + fmt.Sprintf("#%d %s %s", c.InFlight.Seq, c.InFlight.Name, commas(c.InFlight.Numel))
		} else if c.Next != nil {
			in = ui.C(ui.Info, "… ") + fmt.Sprintf("#%d %s %s", c.Next.Seq, c.Next.Name, commas(c.Next.Numel))
		}
		q := strconv.Itoa(c.Queued)
		if c.InFlight == nil && c.Next != nil {
			q = strconv.Itoa(max(0, c.Queued-1))
		}
		if c.NoDump {
			in, q = ui.Dim("?"), ui.Dim("?")
		}
		done := seqText(c.LastCompleted)
		if c.NoDump {
			done = ui.Dim("?")
		}
		t.Row(ui.Style(roleLevel(c.Role)).Render(c.ID), truncRanks(c.Ranks, 48), strconv.Itoa(len(c.Ranks)), done, in, q, roleCell(c.Role))
	}
	t.Caption("ranks with the same progress share a class; least progressed first")
	t.Print()
}

// truncRanks prints ui.Ranks but caps very fragmented lists.
func truncRanks(rs []int, width int) string {
	s := ui.Ranks(rs)
	if len(s) <= width {
		return s
	}
	cut := strings.LastIndexByte(s[:width], ',')
	if cut <= 0 {
		cut = width
	}
	return s[:cut] + ui.Dim(fmt.Sprintf(",… (%d ranks)", len(rs)))
}

type gridCol struct {
	head  string
	ranks []int // members; the first is the representative
	role  string
}

func renderGrid(pr *PGReport, o RenderOpts) {
	if pr.MaxSeq < 0 {
		return
	}
	end := pr.MaxSeq
	start := max(pr.MinSeq, end-int64(o.Last)+1)
	// Keep the culprit row on screen even with a short window.
	if pr.Culprit != nil && pr.Culprit.Seq < start {
		start = pr.Culprit.Seq
		end = min(pr.MaxSeq, start+int64(o.Last)-1)
	}
	if start < 0 {
		start = 0
	}

	var cols []gridCol
	ranks := pr.Members
	if len(o.Ranks) > 0 {
		ranks = intersect(pr.Members, o.Ranks)
	}
	byClass := len(ranks) > o.MaxColumns
	var legend []string
	if byClass {
		for _, c := range pr.Classes {
			members := c.Ranks
			if len(o.Ranks) > 0 {
				members = intersect(members, o.Ranks)
				if len(members) == 0 {
					continue
				}
			}
			cols = append(cols, gridCol{head: c.ID, ranks: members, role: c.Role})
			legend = append(legend, fmt.Sprintf("%s = %s (%s)", c.ID, rankWord(members), c.Role))
		}
	} else {
		for _, r := range ranks {
			role := ""
			for _, c := range pr.Classes {
				if containsInt(c.Ranks, r) {
					role = c.Role
				}
			}
			cols = append(cols, gridCol{head: "r" + strconv.Itoa(r), ranks: []int{r}, role: role})
		}
	}
	if len(cols) == 0 {
		return
	}
	mism := map[int64]bool{}
	for _, m := range pr.Mismatches {
		mism[m.Seq] = true
	}
	headers := []string{"SEQ", "OP", "SIZE"}
	for _, c := range cols {
		h := c.head
		if c.role != "" && c.role != "ok" {
			h = ui.Style(roleLevel(c.role)).Render(c.head)
		}
		headers = append(headers, h)
	}
	headers = append(headers, "")
	t := ui.NewTable(headers...).AlignRight(0).Compact()
	var rows [][]string
	hasNote := false
	for s := start; s <= end; s++ {
		var rep *Entry
		cells := make([]string, 0, len(cols))
		for _, c := range cols {
			st, e := pr.CellAt(c.ranks[0], s)
			if e != nil && rep == nil {
				rep = e
			}
			g := cellGlyph(st)
			if e != nil && mism[s] {
				if m := mismatchAt(pr, s); m != nil && sigOf(e, true) != variantSig(m.Variants[0]) {
					g += " " + ui.C(ui.Bad, e.Op+" "+compact(e.Numel()))
				}
			}
			cells = append(cells, g)
		}
		op, size := ui.Dim("?"), ""
		if rep != nil {
			// Prefer the majority variant for the row label.
			if m := mismatchAt(pr, s); m != nil {
				op = ui.C(ui.Bad, "≠ "+m.Variants[0].Name)
				size = commas(m.Variants[0].Numel)
			} else {
				op = rep.Op
				size = commas(rep.Numel())
				if b := opOf(rep).Bytes(); b > 0 {
					size += " " + ui.Dim("("+ui.Bytes(b)+")")
				}
			}
		}
		seq := "#" + strconv.FormatInt(s, 10)
		note := ""
		switch {
		case pr.Culprit != nil && s == pr.Culprit.Seq:
			seq = ui.C(ui.Bad, seq)
			note = ui.C(ui.Bad, "◀ "+rankWord(pr.Culprit.Missing)+" missing")
		case pr.Desync != nil && s == pr.Desync.Seq:
			seq = ui.C(ui.Bad, seq)
			who := "ranks disagree"
			if len(pr.Desync.Culprits) > 0 {
				who = rankWord(pr.Desync.Culprits) + " differs"
			}
			note = ui.C(ui.Bad, "◀ desync starts: "+who)
		case pr.Desync != nil && s > pr.Desync.Seq && (mism[s] || pr.Desync.Consequence != nil && s >= pr.Desync.Consequence.Seq):
			note = ui.Dim("◀ shifted by the desync")
		case mism[s]:
			seq = ui.C(ui.Bad, seq)
			note = ui.C(ui.Bad, "◀ desync: ranks disagree")
		case pr.Stuck != nil && s == pr.Stuck.Seq:
			seq = ui.C(ui.Bad, seq)
			note = ui.C(ui.Bad, "◀ joined by all, never completed")
		}
		row := append([]string{seq, op, size}, cells...)
		row = append(row, note)
		if note != "" {
			hasNote = true
		}
		rows = append(rows, row)
	}
	if !hasNote {
		headers = headers[:len(headers)-1]
		t = ui.NewTable(headers...).AlignRight(0).Compact()
		for i := range rows {
			rows[i] = rows[i][:len(rows[i])-1]
		}
	}
	for _, r := range rows {
		t.Row(r...)
	}
	title := fmt.Sprintf("Last %d collectives · pg %s", end-start+1, pr.Label())
	if byClass {
		title += " · columns are rank classes"
	}
	ui.Section(title)
	caption := "✓ completed  ▶ started  … scheduled  ✗ never enqueued  · not reached"
	if pr.MinSeq > 0 && start <= pr.MinSeq {
		caption += "  (older entries were evicted from the ring buffer)"
	}
	if len(legend) > 0 {
		caption = strings.Join(legend, "\n") + "\n" + caption
	}
	t.Caption(caption)
	t.Print()
}

func variantSig(v Variant) string {
	e := Entry{Op: v.Name, InSizes: v.Sizes}
	if v.Dtype != "" {
		e.InDtypes = []string{v.Dtype}
	}
	return sigOf(&e, true)
}

func mismatchAt(pr *PGReport, s int64) *Mismatch {
	for _, m := range pr.Mismatches {
		if m.Seq == s {
			return m
		}
	}
	return nil
}

func renderEntries(d *Dump, pr *PGReport, o RenderOpts) {
	ranks := o.Ranks
	if len(ranks) == 0 {
		for _, c := range pr.Classes {
			if !c.NoDump {
				ranks = append(ranks, c.Ranks[0])
			}
		}
	}
	for _, r := range intersect(pr.Members, ranks) {
		rd := d.Ranks[r]
		if rd == nil {
			ui.Section(fmt.Sprintf("rank %d · pg %s", r, pr.Label()))
			ui.Println(ui.C(ui.Warn, "no dump for this rank"))
			continue
		}
		var es []*Entry
		for i := range rd.Entries {
			if rd.Entries[i].PGName == pr.Name {
				es = append(es, &rd.Entries[i])
			}
		}
		sort.SliceStable(es, func(i, j int) bool { return es[i].RecordID < es[j].RecordID })
		total := len(es)
		if len(es) > o.Last {
			es = es[len(es)-o.Last:]
		}
		role := ""
		for _, c := range pr.Classes {
			if containsInt(c.Ranks, r) {
				role = fmt.Sprintf("class %s, %s", c.ID, c.Role)
			}
		}
		ui.Section(fmt.Sprintf("rank %d (%s) · pg %s · last %d of %d entries", r, role, pr.Label(), len(es), total))
		t := ui.NewTable("REC", "SEQ", "OP", "INPUT", "DTYPE", "STATE", "ENQUEUED", "TOOK", "THREAD", "CALLER").AlignRight(0, 1, 7).Compact()
		for _, e := range es {
			seq := "#" + strconv.FormatInt(e.Seq, 10)
			if e.IsP2P {
				seq = "p2p " + strconv.FormatInt(e.P2PSeq, 10)
			}
			st := e.State
			switch st {
			case "completed":
				st = ui.C(ui.Good, "✓ completed")
			case "started":
				st = ui.C(ui.Warn, "▶ started")
			case "scheduled":
				st = ui.C(ui.Info, "… scheduled")
			}
			took := ui.Dim("-")
			if e.DurationMS > 0 {
				took = fmt.Sprintf("%.2f ms", e.DurationMS)
			}
			when := ui.Dim("-")
			if t := e.CreatedAt(); !t.IsZero() {
				when = t.Format("15:04:05.000")
			}
			t.Row(strconv.FormatInt(e.RecordID, 10), seq, e.Op, sizesText(e.InSizes), e.Dtype(), st, when, took, e.Thread, callerOf(e.Frames))
		}
		t.Caption(filepath.Base(rd.Path) + " · times are UTC")
		t.Print()
	}
}

// callerOf returns the first user-code frame ("trainer.py:283 main").
func callerOf(fs []Frame) string {
	for _, f := range fs {
		if strings.Contains(f.File, "site-packages") || strings.Contains(f.File, "/torch/") {
			continue
		}
		return fmt.Sprintf("%s:%d %s", filepath.Base(f.File), f.Line, f.Name)
	}
	if len(fs) > 0 {
		return ui.Dim(fmt.Sprintf("%s:%d %s", filepath.Base(fs[0].File), fs[0].Line, fs[0].Name))
	}
	return ui.Dim("-")
}

func sizesText(s [][]int64) string {
	if len(s) == 0 {
		return ui.Dim("-")
	}
	var parts []string
	for _, t := range s {
		var dims []string
		for _, d := range t {
			dims = append(dims, strconv.FormatInt(d, 10))
		}
		parts = append(parts, "["+strings.Join(dims, ", ")+"]")
	}
	out := strings.Join(parts, " ")
	if len(out) > 28 {
		out = out[:27] + "…"
	}
	return out
}

// compact formats an element count: 1049600 -> "1.0M".
func compact(n int64) string {
	switch {
	case n >= 1_000_000_000:
		return fmt.Sprintf("%.1fG", float64(n)/1e9)
	case n >= 1_000_000:
		return fmt.Sprintf("%.1fM", float64(n)/1e6)
	case n >= 10_000:
		return fmt.Sprintf("%.0fK", float64(n)/1e3)
	}
	return strconv.FormatInt(n, 10)
}

func plural(n int) string {
	if n == 1 {
		return ""
	}
	return "s"
}

func intersect(a, b []int) []int {
	set := map[int]bool{}
	for _, x := range b {
		set[x] = true
	}
	var out []int
	for _, x := range a {
		if set[x] {
			out = append(out, x)
		}
	}
	return out
}

func containsInt(s []int, x int) bool {
	i := sort.SearchInts(s, x)
	if i < len(s) && s[i] == x {
		return true
	}
	for _, v := range s { // s may be unsorted
		if v == x {
			return true
		}
	}
	return false
}

// ParseRanks parses "0,2-5,9" into a sorted, de-duplicated list.
func ParseRanks(s string) ([]int, error) {
	var out []int
	for _, part := range strings.Split(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		lo, hi, isRange := strings.Cut(part, "-")
		a, err := strconv.Atoi(strings.TrimSpace(lo))
		if err != nil || a < 0 {
			return nil, fmt.Errorf("bad rank %q (want e.g. 0,2-5)", part)
		}
		b := a
		if isRange {
			if b, err = strconv.Atoi(strings.TrimSpace(hi)); err != nil || b < a {
				return nil, fmt.Errorf("bad rank range %q", part)
			}
			if b-a > 1_000_000 {
				return nil, fmt.Errorf("rank range %q too large", part)
			}
		}
		for r := a; r <= b; r++ {
			out = append(out, r)
		}
	}
	return unionInts(out, nil), nil
}
