package jobview

import (
	"sort"
	"strconv"
	"strings"

	tea "github.com/charmbracelet/bubbletea"

	"github.com/jadechip/gpudx/internal/ui"
)

// Keys. The whole map is in helpLines (tui_views.go): change both together.

func (m *model) key(k tea.KeyMsg) tea.Cmd {
	if k.Paste && m.prompt == nil {
		return nil // pasted text is not a string of commands
	}
	if k.Type == tea.KeyRunes && len(k.Runes) > 1 && !k.Paste {
		// Keys typed quickly arrive in one read and Bubble Tea hands them over together
		// ("2q"): each is a key.
		var cmds []tea.Cmd
		for _, r := range k.Runes {
			cmds = append(cmds, m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{r}, Alt: k.Alt}))
			k.Alt = false
		}
		return tea.Batch(cmds...)
	}
	if k.Alt && k.Type != tea.KeyEsc {
		// Esc then a key, typed (or pasted) quickly, arrives as alt+key: it is both.
		k.Alt = false
		c1 := m.key(tea.KeyMsg{Type: tea.KeyEsc})
		return tea.Batch(c1, m.key(k))
	}
	m.flash = ""
	switch k.Type {
	case tea.KeyCtrlC: // always, even in the prompt
		m.quitting = true
		return nil
	case tea.KeyCtrlZ:
		return tea.Suspend
	}
	if m.prompt != nil {
		return m.promptKey(k)
	}
	s := k.String()
	if s == "q" {
		m.quitting = true
		return nil
	}
	m.auto = false
	if m.helpOn {
		switch s {
		case "?", "esc", "enter":
			m.helpOn = false
		case "up", "k":
			m.helpScroll--
		case "down", "j":
			m.helpScroll++
		case "pgup":
			m.helpScroll -= m.height / 2
		case "pgdown", " ":
			m.helpScroll += m.height / 2
		case "g", "home":
			m.helpScroll = 0
		case "G", "end":
			m.helpScroll = 1 << 20
		case "tab", "shift+tab", "1", "2", "3", "4", "5", ":":
			m.helpOn = false
			return m.key(k)
		}
		return nil
	}
	switch s {
	case "?":
		m.helpOn, m.helpScroll = true, 0
		return nil
	case "esc":
		return m.back()
	case "tab", "shift+tab":
		cur := m.page
		if cur == pRank {
			cur = pJob
		}
		i := 0
		for n, p := range tabs {
			if p == cur {
				i = n
			}
		}
		if s == "tab" {
			i = (i + 1) % len(tabs)
		} else {
			i = (i + len(tabs) - 1) % len(tabs)
		}
		m.logRank = -1
		return m.open(tabs[i])
	case "1", "2", "3", "4", "5":
		n, _ := strconv.Atoi(s)
		m.logRank = -1
		return m.open(tabs[n-1])
	case ":":
		m.prompt = &prompt{kind: ':'}
		return nil
	case "/":
		switch m.page {
		case pJobs, pJob, pEvents, pLog:
			m.prompt = &prompt{kind: '/', text: m.filters[m.page], prev: m.filters[m.page], page: m.page}
		default:
			m.flash = "nothing to filter here: / works in Jobs, Job, Events and Log"
		}
		return nil
	}
	switch m.page {
	case pJobs:
		return m.jobsKey(s)
	case pJob:
		return m.jobKey(s)
	case pRank:
		return m.rankKey(s)
	case pGPUs:
		return m.gpusKey(s)
	case pEvents:
		m.eventsKey(s)
	case pLog:
		m.logKey(s)
	}
	return nil
}

// move is the list keys: ↑↓ jk, PgUp PgDn, g G (Home End).
func (l *list) move(s string, n, page int) bool {
	page = max(1, page)
	switch s {
	case "up", "k":
		l.cur--
	case "down", "j":
		l.cur++
	case "pgup", "ctrl+b", "ctrl+u":
		l.cur -= page
	case "pgdown", "ctrl+f", "ctrl+d", " ":
		l.cur += page
	case "g", "home":
		l.cur = 0
	case "G", "end":
		l.cur = n - 1
	default:
		return false
	}
	l.cur = max(0, min(l.cur, n-1))
	l.moved = true
	return true
}

// pageRows is roughly how many rows a list shows, for PgUp/PgDn.
func (m *model) pageRows() int { return max(1, m.height-12) }

func (m *model) jobsKey(s string) tea.Cmd {
	js := m.filteredJobs()
	if m.jobs.move(s, len(js), m.pageRows()) {
		return nil
	}
	if s == "enter" && len(js) > 0 {
		id := js[m.jobs.cur].ID
		var cmd tea.Cmd
		if !m.watching() || m.v.Job.ID != id || m.v.Ended != "" {
			cmd = m.watchJob(id)
		}
		return tea.Batch(cmd, m.open(pJob))
	}
	return nil
}

func (m *model) jobKey(s string) tea.Cmd {
	if !m.watching() {
		return nil
	}
	rows := m.rankRows(m.width).filter(m.filters[pJob])
	if m.ranks.move(s, len(rows), m.pageRows()) {
		return nil
	}
	switch s {
	case "enter", "d":
		if r, ok := m.selectedRank(); ok {
			m.rank, m.rankScroll = r, 0
			return m.open(pRank)
		}
	case "l":
		if r, ok := m.selectedRank(); ok {
			m.logRank = r
			return m.open(pLog)
		}
	case "p":
		m.heatPower = !m.heatPower
	}
	return nil
}

func (m *model) rankKey(s string) tea.Cmd {
	switch s {
	case "up", "k":
		m.rankScroll--
	case "down", "j":
		m.rankScroll++
	case "pgup":
		m.rankScroll -= m.pageRows()
	case "pgdown", " ":
		m.rankScroll += m.pageRows()
	case "g", "home":
		m.rankScroll = 0
	case "G", "end":
		m.rankScroll = 1 << 20
	case "l":
		m.logRank = m.rank
		return m.open(pLog)
	}
	return nil
}

func (m *model) gpusKey(s string) tea.Cmd {
	n := len(m.nodeGPUs())
	switch s {
	case "left", "h", "up", "k", "shift+tab":
		m.gpus.cur = max(0, m.gpus.cur-1)
	case "right", "l", "down", "j":
		m.gpus.cur = min(n-1, m.gpus.cur+1)
	case "g", "home":
		m.gpus.cur = 0
	case "G", "end":
		m.gpus.cur = n - 1
	case "p":
		m.heatPower = !m.heatPower
	case "t":
		if m.topoOn && m.topo == nil && m.topoErr != nil { // it failed: try again
			m.topoErr = nil
			return m.topoCmd()
		}
		m.topoOn = !m.topoOn
		if m.topoOn {
			return m.topoCmd()
		}
	case "enter":
		return m.openGPU()
	}
	return nil
}

// openGPU is ⏎ on a GPU: its rank's details, or the job that runs on it.
func (m *model) openGPU() tea.Cmd {
	gs := m.nodeGPUs()
	if len(gs) == 0 {
		return nil
	}
	m.gpus.clamp(len(gs), 1)
	g := gs[m.gpus.cur]
	o, ok := m.owners()[g.Index]
	switch {
	case !ok || o.jobID == 0:
		m.flash = "GPU " + strconv.Itoa(g.Index) + ": no job of this node runs on it"
		if ok {
			m.flash = "GPU " + strconv.Itoa(g.Index) + ": " + o.text + " is not readable from here"
		}
		return nil
	case m.watching() && m.v.Ended == "" && m.v.Job.ID == o.jobID && o.rank != nil:
		m.rank, m.rankScroll = o.rank.Rank, 0
		return m.open(pRank)
	}
	return tea.Batch(m.watchJob(o.jobID), m.open(pJob))
}

func (m *model) eventsKey(s string) {
	e := &m.events
	switch s {
	case "up", "k":
		e.off, e.follow = e.off-1, false
	case "down", "j":
		e.off++
	case "pgup", "ctrl+u", "ctrl+b":
		e.off, e.follow = e.off-m.pageRows(), false
	case "pgdown", "ctrl+d", "ctrl+f", " ":
		e.off += m.pageRows()
	case "g", "home":
		e.off, e.follow = 0, false
	case "G", "end":
		e.follow = true
	}
}

func (m *model) logKey(s string) {
	L := &m.log
	vp := &L.vp
	switch s {
	case "up", "k":
		vp.ScrollUp(1)
	case "down", "j":
		vp.ScrollDown(1)
	case "pgup", "ctrl+b":
		vp.PageUp()
	case "pgdown", "ctrl+f", " ":
		vp.PageDown()
	case "ctrl+u":
		vp.HalfPageUp()
	case "ctrl+d":
		vp.HalfPageDown()
	case "g", "home":
		vp.GotoTop()
	case "G", "end":
		vp.GotoBottom()
	case "left", "h":
		vp.ScrollLeft(8)
	case "right", "l":
		vp.ScrollRight(8)
	default:
		return
	}
	L.follow = vp.AtBottom()
}

// ---- the : and / prompt ----

type prompt struct {
	kind rune // ':' a view, '/' a filter
	text string
	prev string // the filter before (Esc puts it back)
	page page   // the page a filter applies to
}

// commands for ':' (a unique prefix is enough: :g is :gpus).
var commands = []string{"jobs", "job", "gpus", "events", "log", "rank", "help", "quit"}

func (p *prompt) matches() []string {
	word := strings.Fields(p.text + "x") // "x": a trailing space ends the word
	if len(word) != 1 {
		return nil
	}
	pre := strings.ToLower(strings.TrimSpace(p.text))
	var out []string
	for _, c := range commands {
		if strings.HasPrefix(c, pre) {
			out = append(out, c)
		}
	}
	return out
}

func (p *prompt) view(w int) string {
	cursor := "▏"
	if noColor() {
		cursor = "_"
	}
	left := string(p.kind) + p.text + cursor
	right := ""
	switch p.kind {
	case ':':
		if ms := p.matches(); len(ms) > 0 && p.text != "" {
			left = string(p.kind) + p.text + ui.Dim(strings.TrimPrefix(ms[0], strings.ToLower(p.text))) + cursor
			if len(ms) > 1 {
				left += ui.Dim("   " + strings.Join(ms, " "))
			}
		} else if p.text == "" {
			left += ui.Dim(" jobs job gpus events log rank N help quit")
		}
		right = keyHint("⏎", "go", "tab", "complete", "esc", "cancel")
	case '/':
		right = keyHint("⏎", "keep", "esc", "cancel")
	}
	return spread(ui.Accent(left[:1])+left[1:], right, w)
}

func (m *model) promptKey(k tea.KeyMsg) tea.Cmd {
	p := m.prompt
	switch k.Type {
	case tea.KeyEsc:
		if p.kind == '/' {
			m.filters[p.page] = p.prev
		}
		m.prompt = nil
		return nil
	case tea.KeyEnter:
		m.prompt = nil
		if p.kind == ':' {
			return m.run(p.text)
		}
		return nil
	case tea.KeyBackspace, tea.KeyCtrlH:
		if r := []rune(p.text); len(r) > 0 {
			p.text = string(r[:len(r)-1])
		} else if p.kind == ':' || p.prev == "" {
			m.prompt = nil
			return nil
		}
	case tea.KeyCtrlU:
		p.text = ""
	case tea.KeyTab:
		if p.kind == ':' {
			if ms := p.matches(); len(ms) == 1 {
				p.text = ms[0]
				if ms[0] == "rank" {
					p.text += " "
				}
			} else if len(ms) > 1 {
				p.text = commonPrefix(ms)
			}
		}
		return nil
	case tea.KeySpace:
		p.text += " "
	case tea.KeyRunes:
		for _, r := range k.Runes { // a paste can hold newlines and tabs
			if r >= 0x20 && r != 0x7f {
				p.text += string(r)
			}
		}
	default:
		return nil
	}
	if p.kind == '/' {
		m.filters[p.page] = p.text
		m.ranks.cur, m.jobs.cur, m.events.follow, m.log.follow = 0, 0, true, true
		m.ranks.moved = true
	}
	return nil
}

func commonPrefix(xs []string) string {
	sort.Strings(xs)
	a, b := xs[0], xs[len(xs)-1]
	i := 0
	for i < len(a) && i < len(b) && a[i] == b[i] {
		i++
	}
	return a[:i]
}

// run is a ':' command.
func (m *model) run(text string) tea.Cmd {
	f := strings.Fields(strings.ToLower(text))
	if len(f) == 0 {
		return nil
	}
	name := f[0]
	exact := false
	for _, c := range commands {
		if c == name {
			exact = true
		}
	}
	if !exact {
		p := prompt{text: name}
		ms := p.matches()
		if len(ms) != 1 {
			m.flash = "unknown view :" + name + " (try :jobs :job :gpus :events :log :rank N)"
			if len(ms) > 1 {
				m.flash = ":" + name + " could be " + strings.Join(ms, ", ")
			}
			return nil
		}
		name = ms[0]
	}
	arg := -1
	if len(f) > 1 {
		n, err := strconv.Atoi(f[1])
		if err != nil {
			m.flash = ":" + name + " takes a number, got " + f[1]
			return nil
		}
		arg = n
	}
	m.logRank = -1
	switch name {
	case "jobs":
		return m.open(pJobs)
	case "job":
		if arg < 0 {
			return m.open(pJob)
		}
		for _, s := range m.v.Jobs {
			if s.N == arg || s.ID == arg {
				return tea.Batch(m.watchJob(s.ID), m.open(pJob))
			}
		}
		m.flash = "no job " + f[1] + " here (a number from Jobs, or a launcher PID)"
	case "gpus":
		return m.open(pGPUs)
	case "events":
		return m.open(pEvents)
	case "log":
		return m.open(pLog)
	case "rank":
		if !m.watching() {
			m.flash = "no job open: pick one in Jobs first"
			return nil
		}
		if arg < 0 {
			m.flash = ":rank takes a rank number, e.g. :rank 3"
			return nil
		}
		if m.v.Job.Rank(arg) == nil {
			found := false
			for _, x := range m.v.Job.Missing {
				found = found || x.Rank == arg
			}
			if !found {
				m.flash = "rank " + f[1] + " is not on this node (ranks here: " + ui.Ranks(rankNums(m.v)) + ")"
				return nil
			}
		}
		m.rank, m.rankScroll = arg, 0
		return m.open(pRank)
	case "help":
		m.helpOn, m.helpScroll = true, 0
	case "quit":
		m.quitting = true
	}
	return nil
}

func rankNums(v *View) []int {
	var out []int
	for _, r := range v.Job.Ranks {
		out = append(out, r.Rank)
	}
	return out
}
