package jobview

import (
	"fmt"
	"math"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"

	"github.com/jadechip/gpudx/internal/insight"
	"github.com/jadechip/gpudx/internal/job"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/ui"
)

// layout says how much room a frame has.
type layout struct {
	Width    int           // columns (lines are cut to Width-1)
	Height   int           // rows; 0 = unlimited (snapshots)
	Live     bool          // a live screen: refresh rate, key hints
	Interval time.Duration // shown in the title when Live
	Events   bool          // show the Changed list
	Status   string        // a transient line (an error from the last refresh)
	NoCut    bool          // don't cut lines to the width (output to a file or a pipe)
}

// render lays out one frame. Everything is cut to the width; when the height is short,
// the Changed list shrinks first, then the facts, then the table.
func render(v *View, l layout) []string {
	if l.Width <= 0 {
		l.Width = 100
	}
	switch {
	case v.Picker:
		return fit(pickerLines(v.Scan, l), l)
	case v.Waiting:
		return fit(waitingLines(v, l), l)
	}
	maxLines := 3
	if l.NoCut {
		maxLines = 20
	}
	head := append([]string{titleLine(v, l), ""}, qaLines(v, l.Width, maxLines)...)
	if l.Height > 0 && len(head)+6 > l.Height { // a small window: one line per answer
		head = append([]string{titleLine(v, l), ""}, qaLines(v, l.Width, 1)...)
	}
	head = append(head, "")
	table := plainTable(tableFor(v, l))
	facts := factLines(v)
	var changed []string
	if l.Events {
		changed = eventLines(v)
	}
	foot := []string{}
	if l.Live {
		foot = append(foot, ui.Dim(hintLine(v)))
	}
	if l.Status != "" {
		foot = append([]string{ui.C(ui.Warn, l.Status)}, foot...)
	}

	if l.Height > 0 {
		// Changed: at least its title and 3 events; facts: at least Logs; table: header + 1.
		room := l.Height - len(head) - len(foot)
		need := len(table) + 1 + len(facts) + 1 + len(changed)
		if need > room && len(changed) > 4 {
			cut := min(need-room, len(changed)-4)
			changed = append(changed[:1], changed[1+cut:]...)
			need -= cut
		}
		if need > room && len(facts) > 1 {
			cut := min(need-room, len(facts)-1)
			facts = facts[:len(facts)-cut]
			need -= cut
		}
		if need > room && len(table) > 2 {
			cut := min(need-room+1, len(table)-2)
			hidden := cut
			table = append(table[:len(table)-cut], ui.Dim(fmt.Sprintf("  … %d more row(s): make the window taller, or gpudx rank", hidden)))
		}
	}
	out := append(head, table...)
	out = append(out, "")
	out = append(out, facts...)
	if len(changed) > 0 {
		out = append(out, "")
		out = append(out, changed...)
	}
	if len(foot) > 0 {
		out = append(out, "")
		out = append(out, foot...)
	}
	return fit(out, l)
}

// fit cuts every line to the width and the frame to the height.
func fit(lines []string, l layout) []string {
	w := max(20, l.Width-1)
	out := make([]string, 0, len(lines))
	for _, s := range lines {
		s = safeLine(s) // the draw boundary: no escapes but our colours
		if !l.NoCut {
			s = ansi.Truncate(s, w, "…")
		}
		out = append(out, s)
	}
	if l.Height > 0 && len(out) > l.Height {
		out = out[:l.Height]
	}
	return out
}

func titleLine(v *View, l layout) string {
	j := v.Job
	left := ui.Accent("gpudx job") + ui.Dim(" · ") + describe(j) + job.JobOf(j)
	if up := uptime(j, v.At); up > 0 {
		left += ui.Dim(" · ") + "up " + job.Ago(up)
	}
	if !l.Live {
		return left + ui.Dim(" · "+v.At.UTC().Format("15:04:05")+" UTC")
	}
	right := ui.Dim(fmt.Sprintf("every %s · %s UTC", l.Interval, v.At.UTC().Format("15:04:05")))
	if runx.Replaying() {
		right = ui.Dim("replaying fixtures · ") + right
	}
	gap := l.Width - 1 - lipgloss.Width(left) - lipgloss.Width(right)
	if gap < 2 {
		return left + "  " + right
	}
	return left + strings.Repeat(" ", gap) + right
}

func uptime(j *job.Job, now time.Time) time.Duration {
	start := time.Time{}
	if j.Agent != nil {
		start = j.Agent.Started
	}
	if start.IsZero() {
		for _, r := range j.Ranks {
			if !r.Started.IsZero() && (start.IsZero() || r.Started.Before(start)) {
				start = r.Started
			}
		}
	}
	if start.IsZero() || now.Before(start) {
		return 0
	}
	return now.Sub(start)
}

// qaLines prints the header answers (each on at most two lines) and the restarts line.
func qaLines(v *View, width, maxLines int) []string {
	type row struct {
		q, a string
		sev  report.Severity
	}
	var rows []row
	for _, q := range v.QA {
		rows = append(rows, row{q.Q, q.A, q.Severity})
	}
	if v.Restarts != "" {
		rows = append(rows, row{"Restarts", v.Restarts, report.None})
	}
	if v.Ended != "" {
		rows = append([]row{endedRow(v)}, rows...)
	}
	qw := 0
	for _, r := range rows {
		qw = max(qw, len([]rune(r.q)))
	}
	var out []string
	aw := max(30, width-1-4-qw)
	for _, r := range rows {
		parts := wrap(r.a, aw, maxLines)
		for i, p := range parts {
			if lvl := r.sev.Level(); lvl != ui.Unknown {
				p = ui.C(lvl, p)
			}
			q := strings.Repeat(" ", qw)
			if i == 0 {
				q = ui.Bold(r.q) + strings.Repeat(" ", qw-len([]rune(r.q)))
			}
			out = append(out, "  "+q+"  "+p)
		}
	}
	return out
}

// endedRow is the header line of a job that is gone: Finished (✓) or Ended.
func endedRow(v *View) struct {
	q, a string
	sev  report.Severity
} {
	r := struct {
		q, a string
		sev  report.Severity
	}{"Ended", v.Ended, v.EndedSev}
	switch {
	case v.Finished:
		r.q = "Finished"
	case v.EndedSev == report.Bad:
		r.q = "Failed"
	}
	if r.sev == report.None {
		r.sev = report.Bad
	}
	return r
}

// wrap breaks s into at most n lines of width w (the last one is cut with "…").
func wrap(s string, w, n int) []string {
	var lines []string
	cur := ""
	for _, word := range strings.Fields(s) {
		if cur != "" && lipgloss.Width(cur)+1+lipgloss.Width(word) > w {
			lines = append(lines, cur)
			cur = word
			continue
		}
		if cur == "" {
			cur = word
		} else {
			cur += " " + word
		}
	}
	if cur != "" {
		lines = append(lines, cur)
	}
	if len(lines) > n {
		last := strings.Join(lines[n-1:], " ")
		lines = append(lines[:n-1], ansi.Truncate(last, w, "…"))
	}
	return lines
}

// tableFor is one row per rank, or one per class of alike ranks when there are more
// ranks than fit.
func tableFor(v *View, l layout) *report.Table {
	rows := len(v.Job.Ranks) + len(v.Job.Missing)
	if l.Height > 0 && rows > max(8, l.Height-20) && v.Rep != nil && len(v.Rep.Classes) > 0 {
		return classTable(v)
	}
	spark := 0
	if l.Live {
		spark = sparkWidth(l.Width)
	}
	return ranksTable(v, spark)
}

func sparkWidth(width int) int {
	return max(6, min(20, width-112))
}

// ranksTable is RANK PID STATE CPU [WORKERS] RAM GPU ACTIVITY [POWER] GPU-MEM STEP.
func ranksTable(v *View, spark int) *report.Table {
	j := v.Job
	odd := -2
	if v.Rep != nil && v.Rep.Odd != nil {
		odd = v.Rep.Odd.Rank
	}
	workers := false
	for _, r := range j.Ranks {
		if len(r.Workers) > 0 {
			workers = true
		}
	}
	head := []string{"RANK", "PID", "STATE", "CPU"}
	if workers {
		head = append(head, "WORKERS")
	}
	head = append(head, "RAM", "GPU", "ACTIVITY")
	if spark > 0 {
		head = append(head, "POWER")
	}
	head = append(head, "GPU MEM", "STEP")
	t := report.NewTable(head...)
	t.AlignRight = []int{1, 3}
	orphans := map[int]int{} // rank → its data-loader workers that outlived it
	for _, o := range j.Orphans {
		orphans[o.Rank]++
	}
	behind := map[int]bool{}
	if v.Rep != nil && v.Rep.Progress != nil {
		for _, r := range v.Rep.Progress.Behind {
			behind[r] = true
		}
	}
	for _, r := range j.Ranks {
		rank := strconv.Itoa(r.Rank)
		if j.NoRankEnv {
			rank = "-"
		}
		if orphans[r.Rank] > 0 {
			rank += " †"
		}
		rc := report.C(report.None, rank)
		if r.Rank == odd {
			rc = report.C(report.Bad, rank+" ◀")
		}
		state, cpu := stateCell(r), report.C(report.None, cpuText(r.CPU))
		switch {
		case v.Ended != "":
			state, cpu = report.C(report.None, "exited"), report.C(report.None, "-")
		case v.Restarting != "":
			state, cpu = report.C(report.None, "replaced"), report.C(report.None, "-")
		}
		cells := []report.Cell{rc, report.C(report.None, strconv.Itoa(r.PID)), state, cpu}
		if workers {
			wc := "-"
			if n := len(r.Workers); n > 0 {
				wc = fmt.Sprintf("%d · %s", n, cpuText(r.WorkerCPU))
			}
			cells = append(cells, report.C(report.None, wc))
		}
		cells = append(cells, report.C(report.None, memText(r.RSSBytes)))
		gpu, act, pw, mem := "-", report.C(report.None, "-"), report.C(report.None, ""), report.C(report.None, "-")
		if g := r.GPU; g != nil {
			gpu = strconv.Itoa(g.Index)
			if r.GPUSource == "CUDA_VISIBLE_DEVICES" || r.GPUSource == "LOCAL_RANK" {
				gpu += "*"
			}
			text, lvl := activityText(g)
			act = report.C(report.FromLevel(lvl), text)
			if v.Ended != "" || v.Restarting != "" { // the last sample of a gone process is no activity
				act = report.C(report.None, "-")
			}
			if r.Rank == odd && (g.Activity.Activity == insight.Idle) {
				act.Severity = report.Bad
			}
			if h := v.Hist[g.Index]; len(h) > 0 && spark > 0 {
				pw = report.C(report.FromLevel(g.Activity.Level), sparkText(h, g.LimitW, spark))
			}
			mem = report.C(report.None, gpuMemText(r, g))
		}
		cells = append(cells, report.C(report.None, gpu), act)
		if spark > 0 {
			cells = append(cells, pw)
		}
		cells = append(cells, mem, stepCell(v, r, behind[r.Rank]))
		t.RowCells(cells...)
	}
	for _, m := range j.Missing {
		mark := " ◀"
		if orphans[m.Rank] > 0 {
			mark = " † ◀"
		}
		cells := []report.Cell{report.C(report.Bad, intOr(m.Rank)+mark), report.C(report.Bad, "-"), report.C(report.Bad, "missing"), report.C(report.None, "-")}
		if workers {
			cells = append(cells, report.C(report.None, "-"))
		}
		cells = append(cells, report.C(report.None, "-"), report.C(report.None, "-"), report.C(report.Bad, "no process: exited or crashed"))
		if spark > 0 {
			cells = append(cells, report.C(report.None, ""))
		}
		cells = append(cells, report.C(report.None, "-"), report.C(report.None, "-"))
		t.RowCells(cells...)
	}
	var cap []string
	for _, r := range j.Ranks {
		if r.GPUSource == "CUDA_VISIBLE_DEVICES" || r.GPUSource == "LOCAL_RANK" {
			cap = append(cap, "* GPU inferred from "+r.GPUSource)
			break
		}
	}
	if odd != -2 {
		cap = append(cap, "◀ the odd one out")
	}
	if len(orphans) > 0 {
		cap = append(cap, "† workers of an earlier process of this rank still run (Notes)")
	}
	spins := false // explain spin? when it is on screen (? has it otherwise)
	for _, r := range j.Ranks {
		if r.GPU != nil && r.GPU.Activity.Activity == insight.Spin && v.Ended == "" && v.Restarting == "" {
			spins = true
		}
	}
	switch {
	case spark > 0 && spins:
		cap = append(cap, "POWER: recent draw, scaled to the limit (spin? = busy at low power: waiting, not computing)")
	case spark > 0:
		cap = append(cap, "POWER: recent draw, scaled to the limit")
	case spins:
		cap = append(cap, "spin? = busy at low power: waiting (a collective, a spinning kernel), not computing")
	}
	if j.NoRankEnv {
		cap = append(cap, "no RANK in the environment: one row per GPU process")
	}
	t.Caption = strings.Join(cap, " · ")
	return t
}

// classTable groups alike ranks (as gpudx hang does) for jobs with many ranks here.
func classTable(v *View) *report.Table {
	t := report.NewTable("CLASS", "RANKS", "STATE", "CPU", "GPUS", "ACTIVITY", "STEP", "VERDICT")
	for _, c := range v.Rep.Classes {
		s := c.Rep
		state := s.State
		if s.Missing {
			state = "missing"
		}
		var gpus []int
		for _, rk := range c.Ranks {
			if r := v.Job.Rank(rk); r != nil && r.GPU != nil {
				gpus = append(gpus, r.GPU.Index)
			}
		}
		act := "-"
		lvl := ui.Unknown
		if s.GPU != nil {
			act = fmt.Sprintf("%s %s · %.0f W", s.GPU.Verdict.Activity, ui.Pct(s.GPU.UtilPct), s.GPU.PowerW)
			lvl = s.GPU.Verdict.Level
		}
		step := "-"
		if s.LastStep >= 0 {
			step = commas(s.LastStep)
		}
		t.RowCells(report.C(report.None, c.ID), report.C(report.None, ui.Ranks(c.Ranks)), report.C(report.None, state),
			report.C(report.None, job.CPUText(s.CPU)), report.C(report.None, ui.Ranks(uniqInts(gpus))),
			report.C(report.FromLevel(lvl), act), report.C(report.None, step), report.C(report.FromLevel(c.Level), c.Verdict))
	}
	t.Caption = fmt.Sprintf("%d ranks in %d classes of alike ranks (gpudx rank N shows one)", len(v.Job.Ranks), len(v.Rep.Classes))
	return t
}

func stepCell(v *View, r *job.Rank, behind bool) report.Cell {
	step := -1
	if e := r.Endpoint(); e != nil && e.Metrics != nil && !math.IsNaN(e.Metrics.LastStep) {
		step = int(e.Metrics.LastStep)
	}
	if v.Rep != nil && v.Rep.Log != nil {
		if rl := v.Rep.Log.Ranks[r.Rank]; rl != nil && rl.LastStep > step {
			step = rl.LastStep
		}
	}
	text := "-"
	if step >= 0 {
		text = commas(step)
	}
	sev := report.None
	if behind {
		sev = report.Warn
	}
	if e := r.Endpoint(); e != nil && e.Probed && !e.Answers() && v.Ended == "" && v.Restarting == "" {
		text += fmt.Sprintf(" · :%d ✗", e.Port)
		sev = report.Bad
	}
	return report.C(sev, text)
}

// cpuText is "98%", or "–" while unknown (the first refresh after a job switch).
func cpuText(v float64) string {
	if math.IsNaN(v) {
		return "–"
	}
	return job.CPUText(v)
}

// activityText is "spin? 100% · 73 W". The label is smoothed over three refreshes; while
// it catches up with a reading that says otherwise, it shows both, so the label and the
// numbers never disagree: "compute→idle 0% · 48 W".
func activityText(g *job.GPU) (string, ui.Level) {
	text, lvl := job.ActivityText(g), g.Activity.Level
	now := insight.Classify(insight.Reading{GPU: g.Index, Util: g.UtilPct, PowerW: g.PowerW, PowerLimit: g.LimitW, Procs: g.Procs})
	if a := g.Activity.Activity; a != "" && now.Activity != insight.Unknown && now.Activity != a {
		text = string(a) + "→" + string(now.Activity) + strings.TrimPrefix(text, string(a))
		lvl = now.Level
	}
	return text, lvl
}

// stateCell is the STATE column: a busy process's main thread flips between R and S
// from one sample to the next, so R or S at ≥ 50% CPU reads "busy"; D, T and Z stay
// exact (they are the story), as does S at low CPU (waiting: a data loader, a lock).
func stateCell(r *job.Rank) report.Cell {
	if (r.State == "R" || r.State == "S") && !math.IsNaN(r.CPU) && r.CPU >= 50 {
		return report.C(report.None, "busy")
	}
	return job.StateCell(r)
}

func memText(b float64) string {
	if b <= 0 || math.IsNaN(b) {
		return "-"
	}
	return strings.Replace(ui.Bytes(b), "iB", "B", 1)
}

// gpuMemText is what the process holds: "31.2/40 GB" (or the GPU's total use, marked ~).
func gpuMemText(r *job.Rank, g *job.GPU) string {
	used, mark := r.GPUMemMiB, ""
	if used <= 0 {
		used, mark = g.MemMiB, "~"
	}
	if used <= 0 || math.IsNaN(used) {
		return "-"
	}
	s := mark + fmt.Sprintf("%.1f", used/1024)
	if g.MemTotal > 0 {
		s += fmt.Sprintf("/%.0f", g.MemTotal/1024)
	}
	return s + " GB"
}

func sparkText(h []float64, limit float64, width int) string {
	if len(h) > width {
		h = h[len(h)-width:]
	}
	clean := make([]float64, len(h))
	for i, x := range h {
		if !math.IsNaN(x) {
			clean[i] = x
		}
	}
	if math.IsNaN(limit) {
		limit = 0
	}
	return ui.Spark(clean, limit)
}

func intOr(i int) string {
	if i < 0 {
		return "-"
	}
	return strconv.Itoa(i)
}

// plainTable renders a report table without borders: aligned columns, dim header.
func plainTable(t *report.Table) []string {
	n := len(t.Header)
	wid := make([]int, n)
	for i, h := range t.Header {
		wid[i] = lipgloss.Width(h)
	}
	for _, row := range t.Rows {
		for i := 0; i < n && i < len(row); i++ {
			wid[i] = max(wid[i], lipgloss.Width(row[i].Text))
		}
	}
	right := map[int]bool{}
	for _, c := range t.AlignRight {
		right[c] = true
	}
	pad := func(s string, i int, plain string) string {
		gap := strings.Repeat(" ", max(0, wid[i]-lipgloss.Width(plain)))
		if right[i] {
			return gap + s
		}
		return s + gap
	}
	var out []string
	var hb strings.Builder
	hb.WriteString("  ")
	for i, h := range t.Header {
		if i > 0 {
			hb.WriteString("  ")
		}
		hb.WriteString(pad(ui.Bold(h), i, h))
	}
	out = append(out, strings.TrimRight(hb.String(), " "))
	for _, row := range t.Rows {
		var b strings.Builder
		b.WriteString("  ")
		for i := 0; i < n; i++ {
			c := report.Cell{}
			if i < len(row) {
				c = row[i]
			}
			if i > 0 {
				b.WriteString("  ")
			}
			text := c.Text
			if lvl := c.Severity.Level(); lvl != ui.Unknown {
				text = ui.C(lvl, text)
			}
			b.WriteString(pad(text, i, c.Text))
		}
		out = append(out, strings.TrimRight(b.String(), " "))
	}
	if t.Caption != "" {
		out = append(out, "  "+ui.Dim(t.Caption))
	}
	return out
}

// fact is one "where things are" line under the table.
type fact struct {
	Label string
	Text  string
	Sev   report.Severity
}

func factLines(v *View) []string {
	fs := facts(v)
	w := 0
	for _, f := range fs {
		w = max(w, len([]rune(f.Label)))
	}
	var out []string
	for _, f := range fs {
		t := f.Text
		if lvl := f.Sev.Level(); lvl != ui.Unknown {
			t = ui.C(lvl, t)
		}
		out = append(out, "  "+ui.Dim(f.Label+strings.Repeat(" ", w-len([]rune(f.Label))))+"  "+t)
	}
	return out
}

// facts: where the logs, error files, dumps and metrics are, and the GPUs. A refresh
// reads them once (they stat files: drawing a frame must not wait on a slow disk).
func facts(v *View) []fact {
	if v.facts != nil {
		return v.facts
	}
	return readFacts(v)
}

func readFacts(v *View) []fact {
	j := v.Job
	var out []fact
	out = append(out, logFacts(v)...)
	if f, ok := errorFiles(v); ok {
		out = append(out, f)
	}
	out = append(out, dumpFact(v))
	if f, ok := metricsFact(j); ok {
		out = append(out, f)
	}
	out = append(out, gpuFact(v))
	if f, ok := othersFact(v); ok {
		out = append(out, f)
	}
	// What discovery noticed: stray CUDA contexts, workers that outlived their rank.
	for i, n := range j.Notes {
		if i == 3 {
			out = append(out, fact{"", fmt.Sprintf("+%d more (gpudx job --json | jq .sections[0].notes)", len(j.Notes)-3), report.None})
			break
		}
		label := ""
		if i == 0 {
			label = "Notes"
		}
		out = append(out, fact{label, cleanText(n), report.Info})
	}
	return out
}

func logFacts(v *View) []fact {
	j := v.Job
	byPath := map[string][]int{}
	var paths []string
	var noFile []string
	for _, r := range j.Ranks {
		if r.Log == nil {
			continue
		}
		if r.Log.Path == "" {
			noFile = append(noFile, fmt.Sprintf("rank %d's output goes to %s", r.Rank, r.Log.Via))
			continue
		}
		if _, ok := byPath[r.Log.Path]; !ok {
			paths = append(paths, r.Log.Path)
		}
		byPath[r.Log.Path] = append(byPath[r.Log.Path], r.Rank)
	}
	if len(paths) == 0 {
		t := "no log file found"
		sev := report.Warn
		if len(noFile) > 0 {
			t = noFile[0]
			if len(noFile) > 1 {
				t += fmt.Sprintf(" (+%d more ranks)", len(noFile)-1)
			}
		}
		return []fact{{"Logs", t, sev}}
	}
	var out []fact
	for i, p := range paths {
		if i == 3 {
			out = append(out, fact{"", fmt.Sprintf("+%d more log files (gpudx rank N shows each rank's)", len(paths)-3), report.None})
			break
		}
		who := "all ranks"
		if len(byPath[p]) < len(j.Ranks) {
			who = rankWord(byPath[p])
		}
		var via string
		for _, r := range j.Ranks {
			if r.Log != nil && r.Log.Path == p {
				via = r.Log.Via
				break
			}
		}
		t := p
		if size, mt, err := runx.ProcStat(p); err == nil {
			t += ui.Dim(fmt.Sprintf(" · %s", strings.Replace(ui.Bytes(float64(size)), "iB", "B", 1)))
			if age := v.At.Sub(mt); age >= 0 {
				t += ui.Dim(" · written " + job.Ago(age) + " ago")
			}
		}
		t += ui.Dim(" · " + who + ": " + via)
		label := ""
		if i == 0 {
			label = "Logs"
		}
		out = append(out, fact{label, t, report.None})
	}
	return out
}

// errorFiles: where torchrun's error handler writes a failing rank's exception, and the
// ones this run's attempts wrote (job.ReadErrorFiles, read once per refresh).
func errorFiles(v *View) (fact, bool) {
	e := v.errFiles
	if e == nil && v.facts == nil {
		e = job.ReadErrorFiles(v.Job)
	}
	if e == nil {
		return fact{}, false
	}
	var local []int
	for _, r := range v.Job.Ranks {
		local = append(local, r.LocalRank)
	}
	if n := len(e.Written); n > 0 {
		last := e.Written[n-1]
		t := e.Run + "/" + last.Path
		if last.Message != "" {
			t += ": " + cleanText(last.Message)
		}
		if n > 1 {
			t += fmt.Sprintf(" (+%d more)", n-1)
		}
		return fact{"Errors", t, report.Warn}, true
	}
	return fact{"Errors", e.Pattern(ui.Ranks(uniqInts(local))) + ui.Dim(" · none yet"), report.None}, true
}

func dumpFact(v *View) fact {
	j := v.Job
	if j.FRPrefix == "" {
		return fact{"Dumps", "Flight Recorder off: set TORCH_NCCL_TRACE_BUFFER_SIZE=2000 TORCH_NCCL_DUMP_ON_TIMEOUT=1 to get a dump on the next hang", report.None}
	}
	t := j.FRPrefix + "<rank>"
	switch {
	case len(j.FRDumps) == 0:
		return fact{"Dumps", t + ui.Dim(" · none yet (written when a collective times out)"), report.None}
	case j.FRStale:
		return fact{"Dumps", t + fmt.Sprintf(" · %d from an earlier attempt (gpudx fr %s)", len(j.FRDumps), filepath.Dir(j.FRPrefix)), report.None}
	}
	return fact{"Dumps", t + fmt.Sprintf(" · %d written by the Flight Recorder: gpudx hang reads them", len(j.FRDumps)), report.Warn}
}

func metricsFact(j *job.Job) (fact, bool) {
	var ports []int
	ok := 0
	for _, r := range j.Ranks {
		if e := r.Endpoint(); e != nil && e.Probed {
			ports = append(ports, e.Port)
			if e.Answers() {
				ok++
			}
		}
	}
	if len(ports) == 0 {
		return fact{}, false
	}
	sort.Ints(ports)
	t := fmt.Sprintf(":%s/metrics · %d of %d answer", ui.Ranks(ports), ok, len(ports))
	sev := report.None
	if ok < len(ports) {
		sev = report.Bad
	}
	return fact{"Metrics", t, sev}, true
}

func gpuFact(v *View) fact {
	j := v.Job
	gs := j.GPUs
	if v.Scan != nil && len(v.Scan.GPUs) > 0 {
		gs = v.Scan.GPUs // the node's, all of them
	}
	var mine []int
	for _, r := range j.Ranks {
		if r.GPU != nil {
			mine = append(mine, r.GPU.Index)
		}
	}
	mine = uniqInts(mine)
	names := map[string]int{}
	var order []string
	lo, hi := math.Inf(1), math.Inf(-1)
	for _, g := range gs {
		if _, ok := names[g.Name]; !ok {
			order = append(order, g.Name)
		}
		names[g.Name]++
		if g.TempC > 0 {
			lo, hi = math.Min(lo, g.TempC), math.Max(hi, g.TempC)
		}
	}
	var parts []string
	for _, n := range order {
		parts = append(parts, fmt.Sprintf("%d × %s", names[n], orStr(n, "GPU")))
	}
	if len(parts) == 0 {
		if v.Scan != nil && v.Scan.GPUTimeout > 0 {
			return fact{"GPUs", fmt.Sprintf("no GPU data: nvidia-smi did not answer within %s (the driver may be wedged)", job.Ago(v.Scan.GPUTimeout)), report.Bad}
		}
		return fact{"GPUs", "no GPU data", report.Warn}
	}
	t := strings.Join(parts, ", ")
	if len(mine) > 0 && len(mine) < len(gs) {
		t += " · this job uses " + gpuWordList(mine)
	}
	if j.Driver != "" {
		t += " · driver " + j.Driver
	}
	if !math.IsInf(lo, 1) {
		if lo == hi {
			t += fmt.Sprintf(" · %.0f °C", lo)
		} else {
			t += fmt.Sprintf(" · %.0f–%.0f °C", lo, hi)
		}
	}
	return fact{"GPUs", t, report.None}
}

func othersFact(v *View) (fact, bool) {
	if v.Scan == nil {
		return fact{}, false
	}
	var parts []string
	n := 0
	for i, o := range v.Scan.Jobs {
		if o.ID == v.Job.ID {
			continue
		}
		n++
		parts = append(parts, fmt.Sprintf("job %d: %s %s (gpudx job %d)", i+1, cleanText(o.Launcher), whereText(o), i+1))
	}
	byGPU := map[int][]int{}
	for _, o := range v.Scan.Others {
		byGPU[o.GPU] = append(byGPU[o.GPU], o.PID)
	}
	for _, g := range sortedKeys(byGPU) {
		parts = append(parts, fmt.Sprintf("GPU %d: PID %s (not readable from here)", g, ui.Ranks(byGPU[g])))
	}
	if len(parts) == 0 {
		return fact{}, false
	}
	return fact{"Also here", shortList(parts, 3), report.None}, true
}

func orStr(s, def string) string {
	if s == "" {
		return def
	}
	return s
}

// eventLines is the Changed list, newest last: the shown job's events and the node's
// (another job's exits and end are not this job's news; the Events tab has them all).
func eventLines(v *View) []string {
	out := []string{ui.Bold("Changed")}
	for _, e := range jobEvents(v) {
		out = append(out, "  "+eventText(e, true))
	}
	if len(out) == 1 {
		return append(out, ui.Dim("  nothing yet: what changes while you watch shows up here"))
	}
	return out
}

func jobEvents(v *View) []Event {
	if v.Job == nil {
		return v.Events
	}
	key := jobKey(v.Job)
	var out []Event
	for _, e := range v.Events {
		if e.Job == "" || e.Job == key {
			out = append(out, e)
		}
	}
	return out
}

func eventText(e Event, color bool) string {
	icon := ui.Icon(e.Sev.Level())
	text := e.Text
	if color {
		if lvl := e.Sev.Level(); lvl == ui.Bad || lvl == ui.Warn {
			text = ui.C(lvl, text)
		}
	}
	return ui.Dim(e.At.UTC().Format("15:04:05")) + " " + icon + " " + text
}

func hintLine(v *View) string {
	parts := []string{"q quit"}
	if v.Rep != nil && (v.Rep.Stuck == "yes" || v.Rep.Odd != nil) {
		parts = append(parts, "gpudx hang: the evidence and what to do")
	}
	if v.Rep != nil && v.Rep.Odd != nil {
		parts = append(parts, fmt.Sprintf("gpudx rank %d: its stack and last log lines", v.Rep.Odd.Rank))
	} else {
		parts = append(parts, "gpudx rank N: one rank in detail")
	}
	return strings.Join(parts, " · ")
}

// pickerLines lists the jobs on this node.
func pickerLines(s *job.Scan, l layout) []string {
	out := []string{ui.Accent("gpudx job") + ui.Dim(fmt.Sprintf(" · %d jobs on %s", len(s.Jobs), orStr(s.Host, "this node"))), ""}
	t := report.NewTable("#", "LAUNCHER", "RANKS", "GPUS", "PIDS", "UP")
	for i, j := range s.Jobs {
		var gpus, pids []int
		for _, r := range j.Ranks {
			pids = append(pids, r.PID)
			if r.GPU != nil {
				gpus = append(gpus, r.GPU.Index)
			}
		}
		ranks := fmt.Sprintf("%d", len(j.Ranks))
		if j.World > len(j.Ranks) {
			ranks += fmt.Sprintf(" of %d", j.World)
		}
		up := "-"
		if d := uptime(j, s.At); d > 0 {
			up = job.Ago(d)
		}
		t.Row(strconv.Itoa(i+1), j.Launcher, ranks, ui.Ranks(uniqInts(gpus)), ui.Ranks(pids), up)
	}
	out = append(out, plainTable(t)...)
	if len(s.Others) > 0 {
		out = append(out, "")
		for _, o := range s.Others {
			who := "another PID namespace"
			if o.Visible {
				who = fmt.Sprintf("uid %d, not readable", o.UID)
			}
			out = append(out, ui.Dim(fmt.Sprintf("  GPU %d also runs PID %d (%s)", o.GPU, o.PID, who)))
		}
	}
	out = append(out, "")
	if l.Live {
		out = append(out, ui.Dim(fmt.Sprintf("  press 1-%d to watch one · q quit", min(9, len(s.Jobs)))))
	} else {
		out = append(out, ui.Dim("  → gpudx job N"))
	}
	return out
}

func waitingLines(v *View, l layout) []string {
	host := "this node"
	if v.Scan != nil && v.Scan.Host != "" {
		host = v.Scan.Host
	}
	out := []string{ui.Accent("gpudx job") + ui.Dim(" · "+host+" · "+v.At.UTC().Format("15:04:05")+" UTC"), ""}
	out = append(out, "  no job on this node: no process has a rank in its environment, and no GPU process is visible from here")
	if v.Scan != nil {
		for _, o := range v.Scan.Others {
			out = append(out, ui.Dim(fmt.Sprintf("  GPU %d runs PID %d, which this view can't read (another user or PID namespace)", o.GPU, o.PID)))
		}
		for _, n := range v.Scan.Notes {
			out = append(out, ui.Dim("  "+n))
		}
	}
	if l.Live {
		out = append(out, "", ui.Dim("  watching for one to start · q quit"))
	}
	return out
}
