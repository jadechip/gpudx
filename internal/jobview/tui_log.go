package jobview

import (
	"bytes"
	"fmt"
	"regexp"
	"strconv"
	"strings"

	tea "github.com/charmbracelet/bubbletea"

	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/ui"
)

// The Log view: the last 256 KiB of the job's (or a rank's) log, re-read when the file
// changes, following its end like tail -f. Logs can be gigabytes: only the tail is read.

// setLogTarget picks the file: the rank's log (rank >= 0) or the job's.
func (m *model) setLogTarget(rank int) {
	L := &m.log
	path, who, note := "", "the job", ""
	switch {
	case !m.watching():
		note = "no job open: pick one in Jobs (press 1), then ⏎"
	case rank >= 0:
		r := m.v.Job.Rank(rank)
		who = fmt.Sprintf("rank %d", rank)
		switch {
		case r == nil:
			note = fmt.Sprintf("rank %d has no process here", rank)
		case r.Log == nil:
			note = fmt.Sprintf("no log found for rank %d", rank)
		case r.Log.Path == "":
			note = fmt.Sprintf("rank %d writes no file: its output goes to %s", rank, r.Log.Via)
		default:
			path = r.Log.Path
		}
	case len(m.v.Job.Logs) > 0:
		path = m.v.Job.Logs[0]
		if len(m.v.Job.Logs) > 1 {
			who = fmt.Sprintf("the job's first of %d logs (l on a rank shows its own)", len(m.v.Job.Logs))
		}
	default:
		note = "no log file found for this job (its output goes to a terminal or a pipe nobody saves)"
	}
	if path != L.path {
		L.path, L.key, L.lines, L.content, L.contentKey, L.err, L.size, L.cut = path, "", nil, "", "", nil, 0, false
		L.follow = true
		L.vp.SetContent("")
		L.vp.GotoTop()
	}
	L.who, L.note, L.rank = who, note, rank
}

// logCmd re-reads the log if it changed (one read at a time).
func (m *model) logCmd() tea.Cmd {
	L := &m.log
	if m.page != pLog || L.path == "" || L.reading {
		return nil
	}
	L.reading = true
	path, key, max := L.path, L.key, m.w.o.LogTail
	pids, locals := map[int]int{}, map[int]int{} // to tell whose a line is
	if m.watching() {
		for _, r := range m.v.Job.Ranks {
			pids[r.PID], locals[r.LocalRank] = r.Rank, r.Rank
			if r.HostPID > 0 {
				pids[r.HostPID] = r.Rank
			}
		}
	}
	return func() tea.Msg { return readLog(path, key, max, pids, locals) }
}

var (
	reTorchRank = regexp.MustCompile(`^\[rank(\d+)\]:`)                   // PyTorch's [rank1]:
	reRoleRank  = regexp.MustCompile(`^\[[A-Za-z_]+(\d+)\]:`)             // torchrun --tee: [default1]: (local rank)
	reNCCLPID   = regexp.MustCompile(`^[\w.-]+:(\d+):\d+ \[\d+\] NCCL `)  // host:pid:tid [dev] NCCL …
	reSaysRank  = regexp.MustCompile(`\[rank ?(\d+)\]|\brank[ =](\d+)\b`) // the trainer's own "[rank 2]"
)

// lineRanks says whose each line is: torchrun's prefixes ([rank1]:, [default1]:), an
// NCCL line's PID, or the rank the trainer prints. A line without one that is indented
// (a traceback, a stack) belongs to the line before. -1: it doesn't say.
func lineRanks(lines []string, pids, locals map[int]int) []int {
	out := make([]int, len(lines))
	last := -1
	for i, l := range lines {
		r := -1
		if m := reTorchRank.FindStringSubmatch(l); m != nil {
			r, _ = strconv.Atoi(m[1])
		} else if m := reRoleRank.FindStringSubmatch(l); m != nil {
			n, _ := strconv.Atoi(m[1])
			if g, ok := locals[n]; ok {
				r = g
			} else {
				r = n
			}
		} else if m := reNCCLPID.FindStringSubmatch(l); m != nil {
			pid, _ := strconv.Atoi(m[1])
			if g, ok := pids[pid]; ok {
				r = g
			}
		} else if m := reSaysRank.FindStringSubmatch(l); m != nil {
			r, _ = strconv.Atoi(m[1] + m[2])
		} else if last >= 0 && (strings.HasPrefix(l, " ") || strings.HasPrefix(l, "\t")) {
			r = last
		}
		out[i] = r
		if r >= 0 {
			last = r
		} else if strings.TrimSpace(l) != "" && !strings.HasPrefix(l, " ") {
			last = -1
		}
	}
	return out
}

func readLog(path, key string, max int64, pids, locals map[int]int) logMsg {
	size, mod, err := runx.ProcStat(path)
	if err != nil {
		return logMsg{path: path, err: err}
	}
	k := fmt.Sprintf("%d|%d", size, mod.UnixNano())
	if k == key {
		return logMsg{path: path, key: k, same: true}
	}
	data, err := runx.ProcReadTail(path, max)
	if err != nil {
		return logMsg{path: path, err: err}
	}
	cutTail := int64(len(data)) < size
	if cutTail { // cut mid-line: drop the partial first line
		if i := bytes.IndexByte(data, '\n'); i >= 0 {
			data = data[i+1:]
		}
	}
	raw := strings.Split(strings.TrimRight(string(data), "\n"), "\n")
	lines := make([]string, 0, len(raw))
	for _, l := range raw {
		lines = append(lines, cleanLine(l))
	}
	return logMsg{path: path, key: k, lines: lines, ranks: lineRanks(lines, pids, locals), size: size, mod: mod, cut: cutTail}
}

func (m *model) gotLog(msg logMsg) tea.Cmd {
	L := &m.log
	L.reading = false
	if msg.path != L.path {
		return m.logCmd() // an answer for a file we no longer show: read the one we do
	}
	switch {
	case msg.err != nil:
		L.err = msg.err
	case msg.same:
	default:
		L.err, L.key, L.lines, L.size, L.mod, L.cut = nil, msg.key, msg.lines, msg.size, msg.mod, msg.cut
		L.ranks, L.prefixed = msg.ranks, false
		for _, r := range msg.ranks {
			L.prefixed = L.prefixed || r >= 0
		}
		L.content, L.contentKey = "", "" // rebuilt by syncLog
	}
	return nil
}

// syncLog sizes the viewport and gives it the (filtered, highlighted) lines.
func (m *model) syncLog(w, h int) {
	L := &m.log
	L.vp.Width, L.vp.Height = max(1, w), max(1, h)
	// Colouring ~3,000 lines takes tens of milliseconds: only when the lines or the
	// filter changed, not on every key and every clock tick.
	if key := fmt.Sprintf("%s|%s|%v|%d|%d", L.key, m.filters[pLog], noColor(), len(L.lines), L.rank); key != L.contentKey {
		L.contentKey = key
		L.content = m.logContent()
		L.vp.SetContent(strings.TrimSuffix(L.content, "\n"))
	}
	if L.follow {
		L.vp.GotoBottom()
	}
}

func (m *model) logContent() string {
	L := &m.log
	f := strings.ToLower(m.filters[pLog])
	var b strings.Builder
	if L.cut && f == "" {
		b.WriteString(ui.Dim(fmt.Sprintf("… the first %s are not shown (gpudx logs search reads all of it)",
			strings.Replace(ui.Bytes(float64(L.size-m.w.o.LogTail)), "iB", "B", 1))) + "\n")
	}
	only := L.rank >= 0 && L.prefixed // a rank's log in a shared file: its lines
	for i, l := range L.lines {
		if only && i < len(L.ranks) && L.ranks[i] != L.rank {
			continue
		}
		if f != "" && !strings.Contains(strings.ToLower(l), f) {
			continue
		}
		b.WriteString(logStyle(l))
		b.WriteByte('\n')
	}
	return b.String()
}

// cleanLine makes a log line safe to draw: carriage-return progress bars keep their last
// state, tabs become spaces to the next stop of 4, then the shared sanitiser (safe.go)
// drops every escape sequence and control character.
func cleanLine(l string) string {
	l = strings.TrimRight(l, "\r")
	if i := strings.LastIndexByte(l, '\r'); i >= 0 {
		l = l[i+1:]
	}
	if strings.IndexByte(l, '\t') >= 0 {
		var b strings.Builder
		col := 0
		for _, r := range l {
			if r == '\t' {
				n := 4 - col%4
				b.WriteString(strings.Repeat(" ", n))
				col += n
				continue
			}
			b.WriteRune(r)
			col++
		}
		l = b.String()
	}
	return cleanText(l)
}

var (
	reLogBad  = regexp.MustCompile(`(?i)traceback|error|exception|fatal|\bxid\b|watchdog|timed? ?out|timeout|out of memory|\boom\b|sigkill|sigabrt|sigsegv|segmentation fault|root cause|core dumped`)
	reLogWarn = regexp.MustCompile(`(?i)\bwarn(ing)?\b`)
	reLogNCCL = regexp.MustCompile(`NCCL`)
)

// logStyle colours the lines that matter: errors, Xid, watchdog, Traceback (red),
// warnings (yellow), NCCL (blue).
func logStyle(l string) string {
	switch {
	case reLogBad.MatchString(l):
		return ui.C(ui.Bad, l)
	case reLogWarn.MatchString(l):
		return ui.C(ui.Warn, l)
	case reLogNCCL.MatchString(l):
		return ui.C(ui.Info, l)
	}
	return l
}
