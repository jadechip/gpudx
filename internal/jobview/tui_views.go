package jobview

import (
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/charmbracelet/x/ansi"

	"github.com/jadechip/gpudx/internal/health"
	"github.com/jadechip/gpudx/internal/insight"
	"github.com/jadechip/gpudx/internal/job"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/smi"
	"github.com/jadechip/gpudx/internal/ui"
	"github.com/jadechip/gpudx/internal/viz"
)

// render draws the whole screen: header, body, status line. Exactly m.height lines,
// none wider than m.width.
func (m *model) render() string {
	w, h := max(1, m.width), max(1, m.height)
	var head, foot []string
	switch {
	case h >= 24:
		head = []string{m.nodeLine(w), m.tabBar(w), ui.Dim(strings.Repeat("─", w))}
	case h >= 6:
		head = []string{m.nodeLine(w), m.tabBar(w)}
	default:
		head = []string{m.tabBar(w)}
	}
	if h >= 3 {
		foot = []string{m.statusLine(w)}
	}
	bodyH := max(0, h-len(head)-len(foot))
	lines := append(head, m.body(w, bodyH)...)
	lines = append(lines, foot...)
	return strings.Join(block(lines, w, h), "\n")
}

// nodeLine: the node on the left, this view's keys on the right.
func (m *model) nodeLine(w int) string {
	s := m.v.NodeScan
	if s == nil {
		s = m.v.Scan
	}
	left := ui.Accent("gpudx")
	if s != nil {
		left += ui.Dim(" · ") + orStr(s.Host, "this node")
		if g := gpuModels(s.GPUs); g != "" {
			left += ui.Dim(" · ") + g
		}
		if s.Driver != "" {
			left += ui.Dim(" · driver ") + s.Driver
		}
	}
	// The node first: the keys shrink to what fits beside at least its name.
	pairs := m.hints()
	room := w - min(ansi.StringWidth(left), 34) - 2
	hints := keyHint(pairs...)
	for len(pairs) > 0 && ansi.StringWidth(hints) > room {
		pairs = pairs[:len(pairs)-2]
		hints = keyHint(pairs...)
	}
	return spread(left, hints, w)
}

// gpuModels is "4 × A100-PCIE-40GB" (or several models).
func gpuModels(gs []job.GPU) string {
	n := map[string]int{}
	var order []string
	for _, g := range gs {
		if _, ok := n[g.Name]; !ok {
			order = append(order, g.Name)
		}
		n[g.Name]++
	}
	var parts []string
	for _, name := range order {
		parts = append(parts, fmt.Sprintf("%d × %s", n[name], orStr(name, "GPU")))
	}
	return strings.Join(parts, ", ")
}

// hints are the keys that matter in the current view, as key/what pairs, most useful
// first (all of them: ?).
func (m *model) hints() []string {
	if m.helpOn {
		return []string{"↑↓", "scroll", "esc", "close"}
	}
	switch m.page {
	case pJobs:
		if len(m.filteredJobs()) > 0 {
			return []string{"⏎", "open", "↑↓", "select", "/", "filter"}
		}
	case pJob:
		if m.watching() {
			h := []string{"⏎", "describe rank", "↑↓", "select", "l", "log", "/", "filter"}
			if len(m.v.Jobs) > 1 || m.v.Ended != "" {
				h = append([]string{"1", "all jobs"}, h...)
			}
			return h
		}
	case pRank:
		return []string{"esc", "back", "l", "log", "↑↓", "scroll"}
	case pGPUs:
		return []string{"←→", "GPU", "⏎", "open", "t", "topology", "p", "power/state"}
	case pEvents:
		return []string{"↑↓", "scroll", "G", "latest", "/", "filter"}
	case pLog:
		return []string{"↑↓", "scroll", "G", "follow", "/", "filter"}
	}
	return []string{"?", "help"}
}

// tabBar: "1 Jobs(2) │ 2 Job 15548 │ 3 GPUs(4) │ 4 Events(12) │ 5 Log", the current one
// highlighted (in brackets without colour).
func (m *model) tabBar(w int) string {
	full := m.tabLabels(true)
	if s := m.joinTabs(full); ansi.StringWidth(s) <= w {
		return s
	}
	return cut(m.joinTabs(m.tabLabels(false)), w)
}

func (m *model) tabLabels(long bool) []string {
	v := m.v
	jobs := len(v.Jobs)
	gpus := 0
	if v.NodeScan != nil {
		gpus = len(v.NodeScan.GPUs)
	}
	job := "Job"
	if m.watching() {
		job = fmt.Sprintf("Job %d", v.Job.ID)
		switch {
		case v.Finished:
			job += " (finished)"
		case v.Ended != "" && v.EndedSev == report.Bad:
			job += " (failed)"
		case v.Ended != "":
			job += " (ended)"
		case v.Restarting != "":
			job += " (restarting)"
		}
	}
	if m.page == pRank {
		job += fmt.Sprintf(" › rank %d", m.rank)
	}
	logL := "Log"
	if m.page == pLog && m.log.who != "" && m.log.who != "the job" {
		logL += " · " + m.log.who
	}
	if !long {
		return []string{"1 Jobs", "2 " + job, "3 GPUs", "4 Events", "5 " + logL}
	}
	return []string{fmt.Sprintf("1 Jobs(%d)", jobs), "2 " + job, fmt.Sprintf("3 GPUs(%d)", gpus), fmt.Sprintf("4 Events(%d)", len(v.AllEvents)), "5 " + logL}
}

func (m *model) joinTabs(labels []string) string {
	cur := m.page
	if cur == pRank {
		cur = pJob
	}
	var parts []string
	for i, l := range labels {
		on := tabs[i] == cur
		switch {
		case on && noColor():
			parts = append(parts, "["+l+"]")
		case on:
			parts = append(parts, tabOnS.Render(" "+l+" "))
		default:
			parts = append(parts, tabOffS.Render(" "+l+" "))
		}
	}
	return strings.Join(parts, ui.Dim("│"))
}

// statusLine: when the data is from and how old, a refresh error, the filter, health.
func (m *model) statusLine(w int) string {
	if m.prompt != nil {
		return m.prompt.view(w)
	}
	age := time.Since(m.refreshed)
	stale := age > 3*m.w.o.Interval+time.Second
	dot := ui.C(ui.Good, "●")
	if stale || m.errText != "" {
		dot = ui.C(ui.Warn, "●")
	}
	clock := m.now().UTC().Format("15:04:05") + " UTC"
	left := dot + " " + clock + ui.Dim(" · updated "+agoWord(age))
	switch {
	case m.v.NodeScan != nil && m.v.NodeScan.GPUTimeout > 0: // the message below says what is stale
		left = ui.C(ui.Bad, "●") + " " + clock
	case stale:
		left = dot + " " + clock + ui.C(ui.Warn, " · updated "+agoWord(age))
	}
	switch {
	case m.errText != "":
		left += ui.Dim(" │ ") + ui.C(ui.Bad, "refresh failed: "+m.errText) + ui.Dim(" (showing the last data)")
		if m.flash != "" {
			left += ui.Dim(" │ ") + ui.C(ui.Info, m.flash)
		}
	case m.flash != "":
		left += ui.Dim(" │ ") + ui.C(ui.Info, m.flash)
	default:
		if f := m.filters[m.page]; f != "" {
			left += ui.Dim(" │ ") + "filter " + ui.C(ui.Info, "/"+f) + ui.Dim(" (esc clears)")
		}
		if s := m.v.NodeScan; s != nil && s.GPUTimeout > 0 {
			left += ui.Dim(" │ ") + ui.C(ui.Bad, gpuTimeoutText(s.GPUTimeout))
		} else {
			left += ui.Dim(" │ ") + ui.Dim(m.healthWord())
		}
	}
	right := keyHint("?", "help", "q", "quit")
	if runx.Replaying() && w >= 100 {
		right = ui.Dim("replay · ") + right
	}
	if w < 80 || m.errText != "" || (m.v.NodeScan != nil && m.v.NodeScan.GPUTimeout > 0) {
		right = keyHint("?", "help")
	}
	return spread(left, right, w)
}

func (m *model) healthWord() string {
	v := m.v
	switch {
	case m.w.o.NoHealth:
		return "health: off (--no-health)"
	case v.Health != nil:
		return "health checked " + agoWord(m.now().Sub(v.HealthAt)+time.Since(m.refreshed))
	case !m.watching():
		return "health: checked once a job is open"
	}
	return "health: checking…"
}

func agoWord(d time.Duration) string {
	if d < time.Second {
		return "just now"
	}
	return job.Ago(d) + " ago"
}

// body is the current view, exactly h lines.
func (m *model) body(w, h int) []string {
	if h <= 0 {
		return nil
	}
	var lines []string
	switch {
	case m.helpOn:
		lines = m.helpBody(w, h)
	case m.page == pJobs:
		lines = m.jobsBody(w, h)
	case m.page == pJob:
		lines = m.jobBody(w, h)
	case m.page == pRank:
		lines = m.rankBody(w, h)
	case m.page == pGPUs:
		lines = m.gpusBody(w, h)
	case m.page == pEvents:
		lines = m.eventsBody(w, h)
	case m.page == pLog:
		lines = m.logBody(w, h)
	}
	return block(lines, w, h)
}

// ---- Jobs ----

func (m *model) filteredJobs() []JobSummary {
	f := strings.ToLower(m.filters[pJobs])
	if f == "" {
		return m.v.Jobs
	}
	var out []JobSummary
	for _, s := range m.v.Jobs {
		if strings.Contains(strings.ToLower(jobRowText(s)), f) {
			out = append(out, s)
		}
	}
	return out
}

func jobRowText(s JobSummary) string {
	return strings.Join([]string{strconv.Itoa(s.N), strconv.Itoa(s.ID), s.Launcher, s.States, ui.Ranks(s.GPUs)}, " ")
}

func (m *model) jobsBody(w, h int) []string {
	v := m.v
	scan := v.NodeScan
	if len(v.Jobs) == 0 {
		return m.waitingBody(w)
	}
	// What tells two jobs apart at 3 am: the launcher PID (the ID), the rendezvous (port
	// or run), the log file, the uptime.
	t := report.NewTable("#", "ID", "LAUNCHER", "RDZV", "LOG", "RANKS", "GPUS", "STATE", "STEP", "UP")
	t.AlignRight = []int{1}
	var keys []string
	js := m.filteredJobs()
	for _, s := range js {
		ranks := strconv.Itoa(s.Ranks)
		if s.World > s.Ranks {
			ranks += " of " + strconv.Itoa(s.World)
		}
		state := s.States
		sev := report.FromLevel(s.Level)
		switch s.Stuck {
		case "yes", "probably":
			state, sev = "stuck · "+state, report.Bad
		case "slow":
			state, sev = "slow · "+state, report.Worst(sev, report.Warn)
		case "starting":
			state, sev = "starting · "+state, report.Info
		}
		step, up := "-", "-"
		if s.Step >= 0 {
			step = commas(s.Step)
		}
		if s.Rate > 0 {
			step += " · " + rateText(s.Rate) + "/s"
		}
		if s.Up > 0 {
			up = job.Ago(s.Up)
		}
		n := "-"
		if s.N > 0 {
			n = strconv.Itoa(s.N)
		}
		if s.Watched {
			n += " ●"
		}
		logName := s.Log
		if r, keep := []rune(logName), max(16, min(40, w-104)); len(r) > keep { // its end tells runs apart (dates, faults)
			logName = "…" + string(r[len(r)-keep+1:])
		}
		t.RowCells(report.C(report.None, n), report.C(report.None, strconv.Itoa(s.ID)), report.C(report.None, s.Launcher),
			report.C(report.None, orStr(s.Rdzv, "-")), report.C(report.None, orStr(logName, "-")),
			report.C(report.None, ranks), report.C(report.None, ui.Ranks(s.GPUs)), report.C(sev, state),
			report.C(report.None, step), report.C(report.None, up))
		keys = append(keys, strconv.Itoa(s.ID))
	}
	tb := layoutTable(t, keys, func(row, col int, text string) string {
		if col <= 1 && row < len(js) && js[row].N > 0 { // the job's number and ID in its colour, as on its GPU cards
			return viz.OwnerStyle(js[row].N - 1).Render(text)
		}
		return ""
	})
	var others []string
	if scan != nil && len(scan.Others) > 0 {
		others = append(others, "", ui.Bold("Also here")+ui.Dim(" (GPU processes outside these jobs)"))
		for _, o := range scan.Others {
			others = append(others, "  "+otherText(o))
		}
	}
	if scan != nil && len(scan.Notes) > 0 {
		others = append(others, "", ui.Bold("Notes"))
		for _, n := range scan.Notes {
			for _, l := range wrap(cleanText(n), max(20, w-4), 2) {
				others = append(others, "  "+ui.C(ui.Info, l))
			}
		}
	}
	foot := []string{"", ui.Dim("  ● the job the Job view shows · ⏎ opens the one under the cursor · 1 comes back here · ? explains every key")}
	if len(js) == 0 {
		foot = []string{"", ui.Dim("  no job matches /" + m.filters[pJobs] + " (esc clears the filter)")}
	}
	title := ui.Bold(fmt.Sprintf("%d jobs on %s", len(v.Jobs), orStr(hostOf(v), "this node")))
	if len(v.Jobs) == 1 {
		title = ui.Bold("1 job on " + orStr(hostOf(v), "this node"))
	}
	top := []string{title, "", "  " + tb.head}
	rowsH := max(1, h-len(top)-len(others)-len(foot))
	if rowsH < len(js) && len(others) > 0 { // rows first
		others = nil
		rowsH = max(1, h-len(top)-len(foot))
	}
	out := append(top, drawRows(tb.filter(""), &m.jobs, rowsH, w, tb.width)...)
	out = append(out, others...)
	return append(out, foot...)
}

func hostOf(v *View) string {
	if v.NodeScan != nil {
		return v.NodeScan.Host
	}
	if v.Scan != nil {
		return v.Scan.Host
	}
	return ""
}

func otherText(o job.OtherProc) string {
	who := "another PID namespace (a container's host PID): not readable from here"
	if o.Visible {
		who = fmt.Sprintf("uid %d: not readable from here", o.UID)
	}
	s := fmt.Sprintf("GPU %d runs PID %d", o.GPU, o.PID)
	if o.Name != "" {
		s += " (" + cleanText(o.Name)
		if o.MemMiB > 0 {
			s += fmt.Sprintf(", %.1f GB", o.MemMiB/1024)
		}
		s += ")"
	}
	return s + ui.Dim(" · "+who)
}

func (m *model) waitingBody(w int) []string {
	out := []string{ui.Bold("No job on " + orStr(hostOf(m.v), "this node") + " yet"), "",
		"  gpudx is watching for one: a process with a rank in its environment (torchrun,",
		"  DeepSpeed, accelerate, MPI, Slurm), or any GPU process. It shows up here by itself.",
	}
	if s := m.v.NodeScan; s != nil {
		if len(s.Others) > 0 {
			out = append(out, "", ui.Bold("Also here"))
			for _, o := range s.Others {
				out = append(out, "  "+otherText(o))
			}
		}
		for _, n := range s.Notes {
			out = append(out, ui.Dim("  "+cleanText(n)))
		}
	}
	return out
}

// ---- Job ----

// rankRows lays out the ranks table once per refresh and width.
func (m *model) rankRows(w int) *table {
	key := fmt.Sprintf("%p|%d", m.v, w)
	if m.cache.ranks != nil && m.cache.ranksKey == key {
		return m.cache.ranks
	}
	spark := 0 // the power sparkline column: when there is room (the GPUs view has the history)
	if w >= 120 {
		spark = sparkWidth(w)
	}
	t := ranksTable(m.v, spark)
	if w < 90 { // narrow: STEP (and its silent endpoint) matters more than memory
		t = dropColumn(t, "RAM")
	}
	if w < 76 {
		t = dropColumn(t, "GPU MEM")
	}
	var keys []string
	for _, r := range m.v.Job.Ranks {
		keys = append(keys, "r"+strconv.Itoa(r.Rank))
	}
	for _, x := range m.v.Job.Missing {
		keys = append(keys, "m"+strconv.Itoa(x.Rank))
	}
	var style func(int, int, string) string
	if m.v.Ended != "" || m.v.Restarting != "" { // these processes are gone: the table is history
		style = func(_, _ int, text string) string { return ui.Dim(text) }
	}
	tb := layoutTable(t, keys, style)
	m.cache.ranks, m.cache.ranksKey = &tb, key
	return &tb
}

// dropColumn removes a column from a table (by header).
func dropColumn(t *report.Table, name string) *report.Table {
	col := -1
	for i, h := range t.Header {
		if h == name {
			col = i
		}
	}
	if col < 0 {
		return t
	}
	out := *t
	out.Header = append(append([]string{}, t.Header[:col]...), t.Header[col+1:]...)
	out.Rows = nil
	for _, r := range t.Rows {
		if col < len(r) {
			r = append(append([]report.Cell{}, r[:col]...), r[col+1:]...)
		}
		out.Rows = append(out.Rows, r)
	}
	out.AlignRight = nil
	for _, c := range t.AlignRight {
		switch {
		case c < col:
			out.AlignRight = append(out.AlignRight, c)
		case c > col:
			out.AlignRight = append(out.AlignRight, c-1)
		}
	}
	return &out
}

// selectedRank is the rank number under the Job view's cursor (ok=false: none).
func (m *model) selectedRank() (int, bool) {
	if !m.watching() {
		return 0, false
	}
	rows := m.rankRows(m.width).filter(m.filters[pJob])
	if len(rows) == 0 {
		return 0, false
	}
	m.ranks.clamp(len(rows), 1)
	n, err := strconv.Atoi(rows[m.ranks.cur].key[1:])
	return n, err == nil
}

// pointAtOdd puts the cursor on the odd one out until the user moves it.
func (m *model) pointAtOdd(rows []tableRow) {
	if m.ranks.moved || m.v.Rep == nil || m.v.Rep.Odd == nil {
		return
	}
	k := "r" + strconv.Itoa(m.v.Rep.Odd.Rank)
	for i, r := range rows {
		if r.key == k || r.key == "m"+strconv.Itoa(m.v.Rep.Odd.Rank) {
			m.ranks.cur = i
			return
		}
	}
}

func (m *model) noJobBody() []string {
	if len(m.v.Jobs) == 0 {
		return m.waitingBody(m.width)
	}
	return []string{ui.Bold("No job open"), "", "  " + fmt.Sprintf("%d jobs run here: pick one in Jobs (press 1), then ⏎.", len(m.v.Jobs)),
		ui.Dim("  opening the first one…")}
}

func (m *model) jobBody(w, h int) []string {
	if !m.watching() {
		return m.noJobBody()
	}
	v := m.v
	j := v.Job
	desc := ui.Accent(describe(j) + job.JobOf(j))
	if up := uptime(j, v.At); up > 0 {
		desc += ui.Dim(" · ") + "up " + job.Ago(up)
	}
	tb := m.rankRows(w)
	rows := tb.filter(m.filters[pJob])
	m.pointAtOdd(rows)
	nrows := len(rows)

	// The answers: as many lines each as leave room for the table's first rows.
	tableFirst := 2 + min(nrows, 4)
	var qa, top []string
	for _, n := range []int{3, 2, 1} {
		qa = qaLines(v, w, n)
		top = append(append([]string{desc, ""}, qa...), "")
		if len(top)+tableFirst <= h {
			break
		}
	}
	if len(top)+tableFirst > h {
		top = append([]string{desc}, qa...)
	}
	if len(top)+tableFirst > h { // tiny: the answers and the table, nothing else
		top = qa[:min(len(qa), max(1, h-1-min(nrows, 3)))]
	}
	rem := h - len(top)

	// The table keeps a few rows; then the facts, then the latest changes; the table
	// takes what it needs of the rest (it scrolls), the changes what is left.
	facts := factLines(v)
	changed := eventLines(v)
	tableNeed := 2 + nrows // header, rows, caption or position
	tableMin := min(tableNeed, 2+max(3, min(nrows, rem/3)))
	rest := max(0, rem-tableMin)
	var factsL []string
	switch {
	case rest >= 1+len(facts):
		factsL = facts
	case rest >= 3:
		factsL = facts[:rest-1]
	}
	if len(factsL) > 0 {
		rest -= 1 + len(factsL)
	}
	changesMin := min(len(changed), 4)
	showChanged := rest >= 1+changesMin
	if showChanged {
		rest -= 1 + changesMin
	}
	extra := min(rest, tableNeed-tableMin)
	tableH := tableMin + extra
	rest -= extra
	var changedL []string
	if showChanged {
		n := min(len(changed)-1, changesMin-1+rest, 6) // short: the Events tab has them all
		rest -= n - (changesMin - 1)
		changedL = append([]string{changed[0]}, tail(changed[1:], n)...)
	}
	var heat []string
	if hl := m.jobHeat(w); len(hl) > 0 && rest >= len(hl)+8 { // only with room to spare: the GPUs tab has it
		heat = hl
	}

	out := append([]string{}, top...)
	if tableH >= 2 {
		out = append(out, "  "+tb.head)
		rowsH := tableH - 2
		if rowsH < 1 {
			rowsH = 1
		}
		out = append(out, drawRows(rows, &m.ranks, rowsH, w, tb.width)...)
		for len(out) < len(top)+1+rowsH {
			out = append(out, "")
		}
		out = append(out, "  "+ui.Dim(m.rankPosition(rows, len(tb.rows), rowsH, tb.caption)))
	}
	if len(factsL) > 0 {
		out = append(out, "")
		out = append(out, factsL...)
	}
	if len(changedL) > 0 {
		out = append(out, "")
		out = append(out, changedL...)
	}
	if len(heat) > 0 {
		out = append(out, "")
		out = append(out, heat...)
	}
	return out
}

// jobHeat is the job's GPUs' power over time, for a Job view with room to spare: one GPU
// going dark while the others stay lit is a hang you can see.
func (m *model) jobHeat(w int) []string {
	v := m.v
	var rows []viz.HeatRow
	byGPU := map[int]*job.Rank{}
	ranksOn := map[int][]int{}
	var idx []int
	for _, r := range v.Job.Ranks {
		if r.GPU == nil {
			continue
		}
		if byGPU[r.GPU.Index] == nil {
			byGPU[r.GPU.Index] = r
			idx = append(idx, r.GPU.Index)
		}
		ranksOn[r.GPU.Index] = append(ranksOn[r.GPU.Index], r.Rank)
	}
	if len(idx) == 0 || len(idx) > 16 {
		return nil
	}
	sort.Ints(idx)
	n := 0
	for _, i := range idx {
		r := byGPU[i]
		n = max(n, len(v.GPUHist[i].Power))
		rows = append(rows, m.heatRow(i, fmt.Sprintf("GPU %d r%s", i, ui.Ranks(ranksOn[i])), r.GPU.LimitW, m.ownerOf(v.Job.ID)))
	}
	title := m.heatTitle("the job's GPUs", rows, w)
	return append([]string{title}, viz.Heatmap(rows, w, m.w.o.Interval, m.now())...)
}

// rankPosition is the line under the table: its caption, or where the cursor is when
// the table scrolls or is filtered.
func (m *model) rankPosition(rows []tableRow, total, h int, caption string) string {
	f := m.filters[pJob]
	switch {
	case f != "" && len(rows) == 0:
		return fmt.Sprintf("no rank matches /%s (esc clears the filter)", f)
	case f != "":
		return fmt.Sprintf("%d of %d rows match /%s · row %d", len(rows), total, f, m.ranks.cur+1)
	case len(rows) > h:
		return fmt.Sprintf("row %d of %d · ↑↓ PgUp PgDn g G move · / filters (e.g. /stopped)", m.ranks.cur+1, len(rows))
	}
	return caption
}

// ---- Rank (describe) ----

func (m *model) rankBody(w, h int) []string {
	lines := m.rankLines(w)
	m.rankScroll = max(0, min(m.rankScroll, len(lines)-h))
	return lines[m.rankScroll:]
}

func (m *model) rankLines(w int) []string {
	if !m.watching() {
		return m.noJobBody()
	}
	v := m.v
	j := v.Job
	r := j.Rank(m.rank)
	if r == nil {
		for _, x := range j.Missing {
			if x.Rank == m.rank {
				out := []string{ui.C(ui.Bad, fmt.Sprintf("Rank %d has no process", m.rank)), "",
					fmt.Sprintf("  It should run here (local rank %d) but it exited or crashed.", x.LocalRank),
					"  Its last lines: gpudx logs search --rank " + strconv.Itoa(m.rank) + " " + strings.Join(j.Logs, " ")}
				var orphans []int
				for _, o := range j.Orphans {
					if o.Rank == m.rank {
						orphans = append(orphans, o.PID)
					}
				}
				if len(orphans) > 0 {
					out = append(out, "", ui.C(ui.Warn, fmt.Sprintf("  %d of its data-loader workers outlived it (PIDs %s): they hold memory until killed", len(orphans), ui.Ranks(orphans))))
				}
				return out
			}
		}
		return []string{fmt.Sprintf("Rank %d is not on this node any more.", m.rank), "", ui.Dim("  esc goes back to the job")}
	}
	var out []string
	kv := func(k, val string, lvl ui.Level) {
		if lvl != ui.Unknown {
			val = ui.C(lvl, val)
		}
		label := ui.Dim(pad(k, 12))
		for i, l := range wrap(val, max(20, w-16), 6) {
			if i == 0 {
				out = append(out, "  "+label+"  "+l)
			} else {
				out = append(out, "  "+strings.Repeat(" ", 12)+"  "+l)
			}
		}
	}
	title := fmt.Sprintf("Rank %d", r.Rank)
	if j.NoRankEnv {
		title = fmt.Sprintf("Process %d", r.PID)
	}
	world := "?"
	if r.World > 0 {
		world = strconv.Itoa(r.World)
	}
	out = append(out, ui.Bold(title)+ui.Dim(fmt.Sprintf(" · local rank %s of %s · job %d", intOr(r.LocalRank), world, j.ID)))
	if v.Rep != nil && v.Rep.Odd != nil && v.Rep.Odd.Rank == r.Rank && len(v.Rep.Odd.Reasons) > 0 {
		out = append(out, ui.C(ui.Bad, "  ◀ the odd one out: "+v.Rep.Odd.Reasons[0].Text))
	}
	out = append(out, "")

	pid := strconv.Itoa(r.PID)
	if len(r.NSpid) > 1 {
		pid += fmt.Sprintf(" (in its container: %d)", r.NSpid[len(r.NSpid)-1])
	}
	if r.HostPID > 0 && r.HostPID != r.PID {
		pid += fmt.Sprintf(" · nvidia-smi shows host PID %d", r.HostPID)
	}
	kv("PID", pid, ui.Unknown)
	kv("Command", cleanText(orStr(r.Cmd, "?")), ui.Unknown)
	st := job.StateCell(r)
	kv("State", r.State+" "+orStr(r.StateMeaning, ""), st.Severity.Level())
	if r.Wchan != "" {
		kv("Waits in", r.Wchan+waitMeaning(r), ui.Unknown)
	}
	kv("CPU", cpuText(r.CPU)+" of one core · "+job.ThreadSummary(r), ui.Unknown)
	if len(r.Workers) > 0 {
		kv("Workers", fmt.Sprintf("%d (PIDs %s) · %s", len(r.Workers), ui.Ranks(r.Workers), cpuText(r.WorkerCPU)), ui.Unknown)
	} else {
		kv("Workers", "none (no data-loader worker processes)", ui.Unknown)
	}
	var orphans []int // workers of an earlier process of this rank, still running
	for _, o := range j.Orphans {
		if o.Rank == r.Rank {
			orphans = append(orphans, o.PID)
		}
	}
	if len(orphans) > 0 {
		kv("Orphans", fmt.Sprintf("%d data-loader worker(s) of an earlier process of this rank still run (PIDs %s): they hold memory until killed", len(orphans), ui.Ranks(orphans)), ui.Warn)
	}
	if !r.Started.IsZero() {
		kv("Started", fmt.Sprintf("%s UTC (%s ago) · RSS %s", r.Started.UTC().Format("15:04:05"), job.Ago(j.At.Sub(r.Started)), memText(r.RSSBytes)), ui.Unknown)
	}
	if g := r.GPU; g != nil {
		act, _ := activityText(g)
		a := fmt.Sprintf("%d · %s · %s", g.Index, orStr(g.Name, "GPU"), act)
		if !math.IsNaN(g.LimitW) && g.LimitW > 0 {
			a += fmt.Sprintf(" of %.0f W", g.LimitW)
		}
		a += " · bus " + g.BusID + " · found by " + r.GPUSource
		kv("GPU", a, g.Activity.Level)
		kv("GPU memory", gpuMemText(r, g)+ui.Dim(" (~ = the whole GPU's use)"), ui.Unknown)
		if len(r.ExtraGPUs) > 0 {
			kv("Also on", gpuWordList(r.ExtraGPUs)+": a stray CUDA context (usually torch.cuda work before set_device), holding memory there", ui.Warn)
		}
	} else {
		kv("GPU", "unknown: no GPU mapped to this process", ui.Warn)
	}
	if e := r.Endpoint(); e != nil {
		sev := ui.Good
		text := fmt.Sprintf("%s:%d/metrics answers", e.Addr, e.Port)
		if !e.Answers() {
			sev = ui.Bad
			text = fmt.Sprintf("%s:%d/metrics ✗ %s", e.Addr, e.Port, e.Probe.Err)
		} else if mt := e.Metrics; mt != nil && !math.IsNaN(mt.LastStep) {
			text += fmt.Sprintf(" · step %.0f", mt.LastStep)
			if mt.Phase != "" {
				text += " · phase " + mt.Phase
			}
		}
		kv("Endpoint", text, sev)
	} else if len(r.Endpoints) > 0 {
		kv("Endpoint", fmt.Sprintf("%d listening port(s), none probed (NCCL bootstrap and the like)", len(r.Endpoints)), ui.Unknown)
	} else {
		kv("Endpoint", "none", ui.Unknown)
	}
	if ef := r.Env["TORCHELASTIC_ERROR_FILE"]; ef != "" {
		if v.errWritten[r.Rank] {
			msg := "torchrun saved this rank's exception"
			if e := v.errFiles; e != nil {
				for _, f := range e.Written {
					if e.Run+"/"+f.Path == ef && f.Message != "" {
						msg = cleanText(f.Message)
					}
				}
			}
			kv("Error file", ef+" · written: "+msg, ui.Bad)
		} else {
			kv("Error file", ef+ui.Dim(" · not written (torchrun writes it if the rank fails)"), ui.Unknown)
		}
	}
	if r.Log != nil {
		if r.Log.Path != "" {
			kv("Log", r.Log.Path+ui.Dim(" · "+r.Log.Via+" · l shows it"), ui.Unknown)
		} else {
			kv("Log", "no file: its output goes to "+r.Log.Via, ui.Unknown)
		}
	}
	if r.FRDump != "" {
		if r.FRDumpExists {
			kv("FR dump", r.FRDump+" · written: gpudx hang reads it", ui.Warn)
		} else {
			kv("FR dump", r.FRDump+ui.Dim(" · not written yet (on a collective timeout)"), ui.Unknown)
		}
	}
	if r.Pidfile != "" {
		kv("Pidfile", r.Pidfile, ui.Unknown)
	}
	sig := "no SIGUSR1 handler (kill -USR1 would kill it; use py-spy for a stack)"
	if r.SigUSR1 {
		sig = fmt.Sprintf("SIGUSR1 is handled: kill -USR1 %d dumps its Python stacks to its log", r.PID)
	}
	kv("Signals", sig, ui.Unknown)

	if v.Rep != nil && v.Rep.Log != nil {
		if rl := v.Rep.Log.Ranks[r.Rank]; rl != nil && len(rl.Tail) > 0 {
			out = append(out, "", ui.Bold("Last log lines")+ui.Dim(" (l shows the whole log)"))
			for _, l := range tail(rl.Tail, 8) {
				out = append(out, "  "+logStyle(cleanLine(l)))
			}
		}
	}
	if len(r.Env) > 0 {
		out = append(out, "", ui.Bold("Environment")+ui.Dim(" (only the variables gpudx may read: rank, rendezvous, NCCL, torchelastic)"))
		var ks []string
		for k := range r.Env {
			ks = append(ks, k)
		}
		sort.Strings(ks)
		for _, k := range ks {
			out = append(out, "  "+ui.Dim(cleanText(k)+"=")+cleanText(r.Env[k]))
		}
	}
	out = append(out, "", ui.Dim(fmt.Sprintf("  gpudx rank %d adds its Python stack (py-spy) · gpudx hang explains a hang", r.Rank)))
	return out
}

func waitMeaning(r *job.Rank) string {
	if r.WchanMeaning != "" {
		return ui.Dim(" (" + r.WchanMeaning + ")")
	}
	return ""
}

// ---- GPUs ----

// owner is who uses a GPU.
type owner struct {
	text  string
	color int
	jobID int
	rank  *job.Rank // the first of its ranks (⏎ describes it)
	ranks []int     // every rank of that job on the GPU
}

func (m *model) owners() map[int]owner {
	out := map[int]owner{}
	s := m.v.NodeScan
	if s == nil {
		return out
	}
	for i, j := range s.Jobs {
		for _, r := range j.Ranks {
			if r.GPU == nil {
				continue
			}
			o, dup := out[r.GPU.Index]
			switch {
			case dup && o.jobID != j.ID: // two jobs on one GPU (MPS, or a mistake)
				if !strings.Contains(o.text, fmt.Sprintf("+ job %d", i+1)) {
					o.text += fmt.Sprintf(" + job %d", i+1)
				}
			case dup:
				o.ranks = append(o.ranks, r.Rank)
			default:
				o = owner{color: i, jobID: j.ID, rank: r, ranks: []int{r.Rank}}
			}
			if o.jobID == j.ID && !strings.Contains(o.text, "+ job") {
				o.text = fmt.Sprintf("job %d · rank %d", i+1, o.ranks[0])
				if len(o.ranks) > 1 { // compact: a GPU card's owner line is short
					o.text = fmt.Sprintf("job %d · r%s", i+1, ui.Ranks(o.ranks))
				}
				if j.NoRankEnv {
					o.text = fmt.Sprintf("job %d · pid %d", i+1, o.rank.PID)
				}
			}
			out[r.GPU.Index] = o
		}
	}
	for _, o := range s.Others {
		if _, ok := out[o.GPU]; !ok {
			out[o.GPU] = owner{text: strings.TrimSpace(fmt.Sprintf("pid %d %s", o.PID, cleanText(o.Name))), color: viz.OwnerNone}
		}
	}
	// Stray CUDA contexts: ranks of another GPU that also hold this one.
	stray := map[int]int{}
	for _, j := range s.Jobs {
		for _, r := range j.Ranks {
			for _, g := range r.ExtraGPUs {
				stray[g]++
			}
		}
	}
	for g, n := range stray {
		o, ok := out[g]
		if !ok {
			o = owner{color: viz.OwnerNone}
		}
		o.text = strings.TrimSpace(o.text + fmt.Sprintf(" +%d stray", n))
		out[g] = o
	}
	return out
}

// stateNow is what a GPU does now: the newest sample of its state history (the same
// classification the heatmap shows), or classified on the spot before the first one.
func (m *model) stateNow(g job.GPU, own owner) viz.State {
	if st := m.v.GPUHist[g.Index].States; len(st) > 0 {
		return st[len(st)-1]
	}
	return gpuState(g, own.rank, []float64{g.UtilPct}, []float64{g.PowerW}, false)
}

func (m *model) nodeGPUs() []job.GPU {
	if m.v.NodeScan == nil {
		return nil
	}
	gs := append([]job.GPU(nil), m.v.NodeScan.GPUs...)
	if len(gs) == 0 && m.v.NodeScan.GPUTimeout > 0 { // nvidia-smi silent: the GPUs we know, no readings
		for _, g := range m.knownGPUs {
			gs = append(gs, job.GPU{Index: g.Index, UUID: g.UUID, BusID: g.BusID, Name: g.Name, UtilPct: math.NaN(),
				PowerW: math.NaN(), LimitW: g.LimitW, MemMiB: math.NaN(), MemTotal: g.MemTotal})
		}
	}
	sort.Slice(gs, func(a, b int) bool { return gs[a].Index < gs[b].Index })
	return gs
}

func nanIfZero(f float64) float64 {
	if f == 0 {
		return math.NaN()
	}
	return f
}

func zeroIfNaN(f float64) float64 {
	if math.IsNaN(f) || math.IsInf(f, 0) {
		return 0
	}
	return f
}

func (m *model) gpuCards() []viz.GPUCard {
	own := m.owners()
	hl := map[int]health.GPU{}
	if m.v.Health != nil {
		for _, g := range m.v.Health.GPUs {
			hl[g.Index] = g
		}
	}
	gs := m.nodeGPUs()
	m.gpus.clamp(len(gs), 1)
	var cards []viz.GPUCard
	for i, g := range gs {
		o, ok := own[g.Index]
		c := viz.GPUCard{Index: g.Index, Name: g.Name, Util: g.UtilPct, MemUsed: g.MemMiB, MemTotal: g.MemTotal, Power: g.PowerW,
			PowerLimit: zeroIfNaN(g.LimitW), TempC: nanIfZero(g.TempC), State: m.stateNow(g, o), OwnerColor: viz.OwnerNone,
			History: m.v.GPUHist[g.Index].Power, Selected: i == m.gpus.cur}
		if ok {
			c.Owner, c.OwnerColor = o.text, o.color
		}
		if hg, ok := hl[g.Index]; ok && hg.Verdict > health.OK {
			c.Health = hg.Verdict.String()
			if len(hg.Reasons) > 0 {
				c.Health = hg.Reasons[0]
			}
			c.Bad = hg.Verdict >= health.ResetGPU
		}
		cards = append(cards, c)
	}
	return cards
}

// section is a titled block of a view, dropped by priority when the window is short.
type section struct {
	title string
	lines []string
	prio  int // 0 = keep; higher goes first
}

// stack lays sections out top to bottom in h lines: the lowest-priority sections go
// first; the last one standing is cut.
func stack(secs []section, h int) []string {
	size := func(s section) int {
		n := len(s.lines)
		if s.title != "" {
			n++
		}
		return n + 1 // a blank line after
	}
	for {
		total := 0
		worst := -1
		for i, s := range secs {
			total += size(s)
			if s.prio > 0 && (worst < 0 || s.prio >= secs[worst].prio) {
				worst = i
			}
		}
		if total-1 <= h || worst < 0 {
			break
		}
		secs = append(secs[:worst], secs[worst+1:]...)
	}
	var out []string
	for i, s := range secs {
		if s.title != "" {
			out = append(out, s.title)
		}
		out = append(out, s.lines...)
		if i < len(secs)-1 {
			out = append(out, "")
		}
	}
	return out
}

func (m *model) gpusBody(w, h int) []string {
	gs := m.nodeGPUs()
	if len(gs) == 0 {
		out := []string{ui.Bold("No GPU data"), ""}
		if s := m.v.NodeScan; s != nil {
			for _, n := range s.Notes {
				out = append(out, "  "+cleanText(n))
			}
		}
		return out
	}
	cards := m.gpuCards()
	sel := cards[m.gpus.cur]
	var warn []string
	if s := m.v.NodeScan; s != nil && s.GPUTimeout > 0 {
		warn = []string{ui.C(ui.Bad, gpuTimeoutText(s.GPUTimeout)), ui.Dim("  no readings: the cards show what is known, the history a gap"), ""}
		h -= len(warn)
	}
	// The cards; one line per GPU when they would take more than half the screen.
	grid := viz.GPUGrid(cards, w)
	if len(grid) > max(7, h/2) {
		grid = viz.GPUList(cards, w)
	}
	secs := []section{{lines: grid, prio: 0}}

	if wr := worldRanks(m.v); len(wr) > 0 {
		j := m.v.Job
		secs = append(secs, section{title: ui.Bold("World") + ui.Dim(fmt.Sprintf(" · %d ranks, %d here (this node's coloured by state)", j.World, len(j.Ranks))),
			lines: viz.WorldMapMax(wr, w, max(1, min(8, h/4))), prio: 3})
	}
	if m.topoOn {
		var lines []string
		switch {
		case m.topo != nil:
			lines = viz.TopoView(vizTopo(m.topo), w)
		case m.topoErr != nil:
			lines = []string{ui.C(ui.Warn, "  can't read the topology (t tries again): "+cleanText(firstLine(m.topoErr.Error())))}
		default:
			lines = []string{ui.Dim("  reading nvidia-smi topo -m…")}
		}
		secs = append(secs, section{title: ui.Bold("Topology") + ui.Dim(" (t hides it)"), lines: lines, prio: 1})
	} else {
		own := m.owners()
		var rows []viz.HeatRow
		for _, g := range gs {
			o, ok := own[g.Index]
			label := fmt.Sprintf("GPU %d", g.Index)
			color := viz.OwnerNone
			if ok {
				color = o.color
				if o.rank != nil && o.jobID != 0 {
					if len(m.v.NodeScan.Jobs) > 1 { // several jobs: whose rank
						label += fmt.Sprintf(" j%d·r%s", o.color+1, ui.Ranks(o.ranks))
					} else {
						label += " r" + ui.Ranks(o.ranks)
					}
				}
			}
			rows = append(rows, m.heatRow(g.Index, label, g.LimitW, color))
		}
		secs = append(secs, section{title: m.heatTitle("one row per GPU", rows, w), lines: viz.Heatmap(rows, w, m.w.o.Interval, m.now()), prio: 2})

		used := 0
		for _, s := range secs {
			used += len(s.lines) + 2
			if s.title == "" {
				used--
			}
		}
		chartH := min(10, h-used-2) // a detail: the heatmap above is the picture
		if chartH >= 4 {
			hist := m.v.GPUHist[sel.Index]
			lim, tot := zeroIfNaN(sel.PowerLimit), sel.MemTotal
			ser := []viz.Series{
				{Name: fmt.Sprintf("power %% of %.0f W", lim), Values: pctOf(hist.Power, lim), Owner: 0},
				{Name: "util %", Values: hist.Util, Owner: 1},
				{Name: fmt.Sprintf("memory %% of %.0f GB", tot/1024), Values: pctOf(hist.Mem, tot), Owner: 2},
			}
			who := ""
			if sel.Owner != "" {
				who = " · " + sel.Owner
			}
			secs = append(secs, section{title: ui.Bold(fmt.Sprintf("GPU %d", sel.Index)) + ui.Dim(who+" · ←→ picks another GPU"),
				lines: viz.TimeChart(ser, w, chartH, 100, "%", m.w.o.Interval, m.now()), prio: 4})
		}
	}
	return append(warn, stack(secs, max(1, h))...)
}

// heatRow is one GPU's row in a heatmap: by state (what it did: compute, spin, idle,
// stopped), or by power draw after p.
func (m *model) heatRow(gpu int, label string, limit float64, owner int) viz.HeatRow {
	hist := m.v.GPUHist[gpu]
	r := viz.HeatRow{Label: label, Values: hist.Power, Max: zeroIfNaN(limit), Owner: owner, Unit: "W"}
	if !m.heatPower {
		r.States = hist.States
	}
	return r
}

// heatTitle says what the heatmap shows: its span is the samples that fit in the width
// (the history keeps ten minutes; a narrow terminal shows the end of it).
func (m *model) heatTitle(what string, rows []viz.HeatRow, w int) string {
	n := 0
	for _, r := range rows {
		n = max(n, len(r.Values))
	}
	span := time.Duration(min(n, viz.HeatmapColumns(rows, w))) * m.w.o.Interval
	if m.heatPower {
		return ui.Bold("Power") + ui.Dim(fmt.Sprintf(" · %s, the last %s: a row going dark while the others stay lit is a GPU that stopped · p shows states", what, job.Ago(span)))
	}
	return ui.Bold("What the GPUs did") + ui.Dim(fmt.Sprintf(" · %s, the last %s: green computes, yellow spins (waits, e.g. in a collective), red is a stopped rank · p shows power", what, job.Ago(span)))
}

func pctOf(xs []float64, of float64) []float64 {
	out := make([]float64, len(xs))
	for i, x := range xs {
		if of <= 0 || math.IsNaN(x) {
			out[i] = math.NaN()
			continue
		}
		out[i] = x / of * 100
	}
	return out
}

// worldRanks is every rank of the watched job's world, when it is larger than this node.
func worldRanks(v *View) []viz.WorldRank {
	if v.Job == nil || v.Picker {
		return nil
	}
	j := v.Job
	local := len(j.Ranks) + len(j.Missing)
	if j.World <= local || j.World > 1<<16 || j.NoRankEnv {
		return nil
	}
	per := j.LocalWorld
	if per <= 0 {
		per = local
	}
	here := map[int]*job.Rank{}
	for _, r := range j.Ranks {
		here[r.Rank] = r
	}
	gone := map[int]bool{}
	for _, x := range j.Missing {
		gone[x.Rank] = true
	}
	out := make([]viz.WorldRank, j.World)
	for r := range out {
		wr := viz.WorldRank{Rank: r, Node: r / max(1, per), GPU: -1}
		if x := here[r]; x != nil {
			wr.Here, wr.State = true, rankState(x)
			if x.GPU != nil {
				wr.GPU = x.GPU.Index
			}
		} else if gone[r] {
			wr.Here, wr.State = true, viz.StateExited
		}
		out[r] = wr
	}
	return out
}

func rankState(r *job.Rank) viz.State {
	switch r.State {
	case "T", "t", "D":
		return viz.StateStopped
	case "Z", "X":
		return viz.StateExited
	}
	if r.GPU == nil {
		return viz.StateUnknown
	}
	switch r.GPU.Activity.Activity {
	case insight.Compute:
		return viz.StateCompute
	case insight.Spin:
		return viz.StateSpin
	case insight.Idle:
		return viz.StateIdle
	}
	return viz.StateUnknown
}

// vizTopo turns nvidia-smi's matrix into the picture's input.
func vizTopo(t *smi.Topology) viz.Topo {
	gpus, nics := t.GPUs(), t.NICs()
	var vt viz.Topo
	for _, d := range gpus {
		vt.GPUs = append(vt.GPUs, smi.GPUIndex(d))
		vt.NUMA = append(vt.NUMA, t.Affinity[d].NUMA)
	}
	for _, n := range nics {
		vt.NICs = append(vt.NICs, orStr(t.NICNames[n], n))
	}
	for _, a := range gpus {
		var links, nl []string
		for _, b := range gpus {
			links = append(links, t.Conn(a, b))
		}
		for _, n := range nics {
			nl = append(nl, t.Conn(a, n))
		}
		vt.Link = append(vt.Link, links)
		vt.NICLink = append(vt.NICLink, nl)
	}
	return vt
}

// ---- Events ----

func (m *model) filteredEvents() []Event {
	f := strings.ToLower(m.filters[pEvents])
	if f == "" {
		return m.v.AllEvents
	}
	var out []Event
	for _, e := range m.v.AllEvents {
		if strings.Contains(strings.ToLower(e.Text+" "+e.Kind), f) {
			out = append(out, e)
		}
	}
	return out
}

// eventLines wraps the events to the width: newest at the bottom.
func (m *model) eventRows(w int) []string {
	var out []string
	jobs := map[string]bool{}
	for _, e := range m.v.AllEvents {
		if e.Job != "" {
			jobs[e.Job] = true
		}
	}
	for _, e := range m.filteredEvents() {
		lead := ui.Dim(e.At.UTC().Format("15:04:05")) + " " + ui.Icon(e.Sev.Level()) + " "
		if len(jobs) > 1 && e.JobID != 0 { // several jobs: which one
			lead += ui.Dim(fmt.Sprintf("job %d · ", e.JobID))
		}
		text := e.Text
		if e.Sev.Level() == ui.Bad || e.Sev.Level() == ui.Warn {
			text = ui.C(e.Sev.Level(), text)
		}
		for i, l := range wrap(text, max(20, w-13), 6) {
			if i == 0 {
				out = append(out, "  "+lead+l)
			} else {
				out = append(out, "  "+strings.Repeat(" ", 11)+l)
			}
		}
	}
	return out
}

func (m *model) eventsBody(w, h int) []string {
	f := m.filters[pEvents]
	title := ui.Bold(fmt.Sprintf("%d events", len(m.v.AllEvents))) + ui.Dim(" since gpudx started · newest at the bottom")
	if f != "" {
		title = ui.Bold(fmt.Sprintf("%d of %d events", len(m.filteredEvents()), len(m.v.AllEvents))) + ui.Dim(" match /"+f)
	}
	if !m.events.follow {
		title += ui.C(ui.Warn, " · paused") + ui.Dim(" (G follows)")
	}
	rows := m.eventRows(w)
	if len(rows) == 0 {
		msg := "  nothing yet: what changes while you watch shows up here (a rank stopping, a GPU going quiet, a restart, new errors in the log, a new Xid)"
		if f != "" {
			msg = "  no event matches /" + f + " (esc clears the filter)"
		}
		return append([]string{title, ""}, wrap(ui.Dim(msg), w-2, 4)...)
	}
	vh := max(1, h-2)
	maxOff := max(0, len(rows)-vh)
	if m.events.follow {
		m.events.off = maxOff
	}
	m.events.off = max(0, min(m.events.off, maxOff))
	if m.events.off == maxOff {
		m.events.follow = true
	}
	return append([]string{title, ""}, rows[m.events.off:min(len(rows), m.events.off+vh)]...)
}

// ---- Help ----

func helpLines() []string {
	k := func(keys, what string) string { return "  " + keyS.Render(pad(keys, 18)) + what }
	return []string{
		ui.Bold("gpudx job") + ui.Dim(" · what runs on this node, live"),
		"",
		ui.Bold("Views") + ui.Dim(" (the tabs at the top)"),
		k("1  Jobs", "every job on the node; ⏎ opens one"),
		k("2  Job", "the job: Stuck? Who? Where? Sick? Back?, its ranks, where its files are, what changed"),
		k("3  GPUs", "every GPU on the node coloured by owner, power history, topology"),
		k("4  Events", "everything that changed since gpudx started"),
		k("5  Log", "the job's log (or the rank's), following its end like tail -f"),
		"",
		ui.Bold("Moving around"),
		k("Tab  Shift-Tab", "next / previous view"),
		k("1 … 5", "go to a view"),
		k(":", "type a view: :jobs :job :gpus :events :log, :rank N, :job N (Tab completes)"),
		k("Esc", "back: closes this help, clears a filter, returns to the previous view"),
		k("?", "this help"),
		k("q  Ctrl-C", "quit (the last screen stays in your terminal); Ctrl-Z suspends"),
		"",
		ui.Bold("In lists"),
		k("↑ ↓  j k", "move"),
		k("PgUp PgDn", "a page"),
		k("g  G", "first / last (G also follows new lines)"),
		k("⏎", "open: a job, a rank's details, the rank on a GPU"),
		k("/", "filter what is listed (jobs, ranks, events, log lines); Esc clears"),
		"",
		ui.Bold("Job view"),
		k("⏎  d", "the rank under the cursor in detail: process, GPU, endpoint, files, environment"),
		k("l", "its log"),
		"",
		ui.Bold("GPUs view"),
		k("← → ↑ ↓", "pick a GPU: its power, utilisation and memory over time"),
		k("t", "the interconnect (nvidia-smi topo -m) instead of the history"),
		k("p", "the heatmap by power draw instead of by state (also in the Job view)"),
		"",
		ui.Bold("Log view"),
		k("↑ ↓ PgUp PgDn", "scroll (pauses following)"),
		k("G  End", "jump to the end and follow again"),
		k("← →", "scroll sideways"),
		"",
		ui.Bold("Colours"),
		"  " + ui.C(ui.Good, "green") + " healthy · " + ui.C(ui.Warn, "yellow") + " look at this · " + ui.C(ui.Bad, "red") + " act now · " + ui.C(ui.Info, "blue") + " worth knowing · " + ui.Dim("grey") + " context",
		"  spin? = a GPU busy at low power: waiting (a collective, a spinning kernel), not computing",
		"  compute→idle = the activity is changing (the label follows the last three readings)",
		"  busy = running at 50% CPU or more: a busy process's main thread flips between R and S; D, T, Z stay as they are",
		"  exited / replaced = the rows of a job that ended / of the attempt torchrun is replacing (last known step)",
		"  Errors: where torchrun saves a failing rank's exception · Dumps: Flight Recorder's, written when a collective times out",
		"  starting = no step logged yet in this attempt and ranks under 2 minutes old (CUDA init, rendezvous): not a hang",
		"  each job has its own colour (the GPU cards' borders, its number in Jobs)",
		"  ◀ = the odd one out (usually the rank the others wait for)",
		"",
		ui.Dim("Watching never touches the job: it reads /proc, nvidia-smi and the log, and asks the ranks' metrics endpoints."),
		ui.Dim("Not on a terminal, gpudx job prints one snapshot; --watch prints one line per change."),
	}
}

func (m *model) helpBody(w, h int) []string {
	lines := helpLines()
	m.helpScroll = max(0, min(m.helpScroll, len(lines)-h))
	return lines[m.helpScroll:]
}

// ---- Log ----

func (m *model) logBody(w, h int) []string {
	L := &m.log
	if L.path == "" {
		note := L.note
		if note == "" {
			note = "no log to show"
		}
		return []string{ui.Bold("Log"), "", "  " + note}
	}
	head := L.path
	switch { // what is shown, before size and age
	case L.rank >= 0 && L.prefixed:
		head += ui.Dim(fmt.Sprintf(" · %s's lines only (5 shows every rank's)", L.who))
	case L.rank >= 0 && len(L.lines) > 0:
		head += ui.Dim(" · this log has no per-rank prefix: all ranks")
	case L.who != "":
		head += ui.Dim(" · " + L.who)
	}
	if L.size > 0 {
		head += ui.Dim(" · " + strings.Replace(ui.Bytes(float64(L.size)), "iB", "B", 1))
	}
	if !L.mod.IsZero() {
		if age := m.v.At.Sub(L.mod); age >= 0 {
			head += ui.Dim(" · written " + agoWord(age))
		}
	}
	state := ui.C(ui.Good, "following")
	if !L.follow {
		state = ui.C(ui.Warn, "paused") + ui.Dim(" · G follows")
	}
	if f := m.filters[pLog]; f != "" {
		state = ui.Dim(fmt.Sprintf("%d lines match /%s · ", strings.Count(L.content, "\n"), f)) + state
	}
	out := []string{spread(head, state, w)}
	switch {
	case L.err != nil && len(L.lines) == 0:
		return append(out, "", "  "+ui.C(ui.Warn, "can't read it: "+firstLine(L.err.Error())))
	case L.reading && len(L.lines) == 0:
		return append(out, "", ui.Dim("  reading…"))
	}
	m.syncLog(w, h-1)
	return append(out, strings.Split(L.vp.View(), "\n")...)
}
