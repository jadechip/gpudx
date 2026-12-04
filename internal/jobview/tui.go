package jobview

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/charmbracelet/bubbles/viewport"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"github.com/jadechip/gpudx/internal/job"
	"github.com/jadechip/gpudx/internal/smi"
	"github.com/jadechip/gpudx/internal/viz"
)

// The live terminal app (`gpudx job` on a terminal): k9s's navigation model without its
// complexity. A header (the node, the keys for this view, a tab bar), one view, and a
// status line. Views: Jobs, Job (with a rank's describe page), GPUs, Events, Log.
//
// The watcher runs in a tea.Cmd, one refresh in flight at a time, so a slow nvidia-smi
// never blocks a key; the slow lane (health, the log's history) stays in its own
// goroutine as before. tui_views.go draws the views, tui_keys.go maps the keys,
// tui_draw.go has the layout helpers.

// page is what fills the body.
type page int

const (
	pJobs page = iota
	pJob
	pGPUs
	pEvents
	pLog
	pRank // a rank's describe page: below Job
)

var pageNames = map[page]string{pJobs: "jobs", pJob: "job", pGPUs: "gpus", pEvents: "events", pLog: "log", pRank: "rank"}

// tabs are the top-level views, in Tab order (number keys 1-5).
var tabs = []page{pJobs, pJob, pGPUs, pEvents, pLog}

// Messages.
type (
	tickMsg struct {
		v        *View
		err      error
		started  time.Time
		finished time.Time
	}
	nextTickMsg struct{ gen int }
	clockMsg    struct{}
	logMsg      struct {
		path  string
		key   string
		same  bool
		lines []string
		ranks []int // the rank each line belongs to (-1: none it says)
		size  int64
		mod   time.Time
		cut   bool // only the tail was read
		err   error
	}
	topoMsg struct {
		t   *smi.Topology
		err error
	}
)

// list is a cursor over rows, scrolled to keep the cursor in sight.
type list struct {
	cur, off int
	moved    bool // the user moved it (don't jump to the odd one out any more)
}

// clamp keeps the cursor within n rows and the window of h rows around it.
func (l *list) clamp(n, h int) {
	if n <= 0 {
		l.cur, l.off = 0, 0
		return
	}
	l.cur = max(0, min(l.cur, n-1))
	h = max(1, h)
	if l.cur < l.off {
		l.off = l.cur
	}
	if l.cur >= l.off+h {
		l.off = l.cur - h + 1
	}
	l.off = max(0, min(l.off, n-h))
}

// scroller is a scrolled text that can follow its end (Events).
type scroller struct {
	off    int
	follow bool
}

// logState is the Log view.
type logState struct {
	rank       int   // the rank whose lines to show (-1: all)
	ranks      []int // per line: its rank, -1 unknown (lineRanks)
	prefixed   bool  // the log says which rank wrote its lines
	vp         viewport.Model
	path       string // the file shown
	who        string // "the job" or "rank 2"
	note       string // why there is nothing to show
	key        string // size|mtime of what was read
	lines      []string
	size       int64
	mod        time.Time
	cut        bool
	err        error
	follow     bool
	reading    bool
	content    string // what the viewport holds
	contentKey string // what it was built from (lines read, filter): rebuilt only when that changes
}

type model struct {
	ctx context.Context
	w   *watcher

	width, height int
	v             *View
	refreshed     time.Time // wall clock of the last good refresh
	errText       string    // the last refresh failed: why (the data shown is older)
	errAt         time.Time

	ticking bool // a refresh is in flight
	again   bool // refresh again as soon as it lands (a job was just chosen)
	gen     int  // the timer that may start the next refresh
	want    int  // a job to switch to on the next refresh (its ID)

	page    page
	history []page
	auto    bool // the start page was picked automatically: follow the job count until a key is pressed

	jobs, ranks, gpus list
	rank              int // the rank the describe page shows
	logRank           int // the rank whose log the Log view shows (-1: the job's)
	rankScroll        int
	events            scroller
	helpOn            bool
	helpScroll        int
	topoOn            bool
	heatPower         bool      // heatmaps by power draw instead of by state (p)
	knownGPUs         []job.GPU // the node's GPUs when nvidia-smi last answered
	topo              *smi.Topology
	topoErr           error
	topoAsked         bool
	log               logState

	filters map[page]string
	prompt  *prompt
	flash   string // a one-off message in the status line, until the next key

	cache    tableCache
	final    string // the last frame, printed to the scrollback on exit
	quitting bool

	after func(time.Duration, func(time.Time) tea.Msg) tea.Cmd // tea.Tick (tests: at once)
}

func newModel(ctx context.Context, w *watcher, v *View) *model {
	m := &model{ctx: ctx, w: w, v: v, refreshed: time.Now(), width: 80, height: 24, filters: map[page]string{},
		events: scroller{follow: true}, logRank: -1, after: tea.Tick}
	m.log.follow = true
	m.log.vp = viewport.New(80, 10)
	m.log.vp.KeyMap = viewport.KeyMap{} // keys are ours (tui_keys.go)
	m.startPage()
	return m
}

// startPage: one job → its Job view; several or none → the Jobs view.
func (m *model) startPage() {
	m.auto = true
	m.page = pJobs
	if m.v != nil && m.v.Job != nil && !m.v.Picker {
		m.page = pJob
	}
}

// runLive is the full-screen app.
func runLive(ctx context.Context, o Options) error {
	w := newWatcher(o)
	v, err := w.tick(ctx) // before the screen switches: errors print normally
	if err != nil {
		return err
	}
	// Adaptive colours ask the terminal for its background (OSC 11) on first use and read
	// the reply from the terminal: do it now, before Bubble Tea's key reader owns the
	// input, or the reply races the keys and swallows one (it once ate a `q`).
	lipgloss.HasDarkBackground()

	m := newModel(ctx, w, v)
	p := tea.NewProgram(m, tea.WithAltScreen(), tea.WithoutSignalHandler())
	done := make(chan struct{})
	defer close(done)
	go func() {
		// SIGINT, SIGTERM, SIGHUP (the command's context): quit cleanly, restoring the
		// terminal; kill it if it does not stop.
		select {
		case <-done:
			return
		case <-ctx.Done():
		}
		p.Quit()
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			p.Kill()
		}
	}()
	final, err := p.Run()
	if fm, ok := final.(*model); ok && fm.final != "" {
		fmt.Fprintln(os.Stdout, strings.TrimRight(fm.final, "\n "))
	}
	return programErr(err)
}

// programErr maps how the program ended: a panic (Bubble Tea recovered it and restored
// the terminal) is an error, a signal a clean exit.
func programErr(err error) error {
	switch {
	case err == nil:
	case errors.Is(err, tea.ErrProgramPanic):
		return fmt.Errorf("gpudx job crashed (the terminal is restored; please report it): %w", err)
	case errors.Is(err, tea.ErrProgramKilled):
	default:
		return err
	}
	return nil
}

func (m *model) Init() tea.Cmd {
	return tea.Batch(m.scheduleTick(m.w.o.Interval), m.clockCmd(), m.logCmd())
}

// clockCmd redraws every second, so "updated 3s ago" moves even while a refresh is slow.
func (m *model) clockCmd() tea.Cmd {
	return m.after(time.Second, func(time.Time) tea.Msg { return clockMsg{} })
}

// scheduleTick starts a timer for the next refresh; older timers are void.
func (m *model) scheduleTick(d time.Duration) tea.Cmd {
	m.gen++
	gen := m.gen
	return m.after(d, func(time.Time) tea.Msg { return nextTickMsg{gen: gen} })
}

// tickCmd refreshes in the background (one at a time).
func (m *model) tickCmd() tea.Cmd {
	if m.ticking {
		m.again = true
		return nil
	}
	m.ticking = true
	w, ctx, want := m.w, m.ctx, m.want
	m.want = 0
	return func() tea.Msg { return doTick(ctx, w, want) }
}

func doTick(ctx context.Context, w *watcher, want int) tickMsg {
	started := time.Now()
	if want != 0 {
		w.choose(want)
	}
	v, err := w.tick(ctx)
	return tickMsg{v: v, err: err, started: started, finished: time.Now()}
}

func (m *model) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	var cmds []tea.Cmd
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width, m.height = msg.Width, msg.Height
	case tea.KeyMsg:
		if cmd := m.key(msg); cmd != nil {
			cmds = append(cmds, cmd)
		}
	case nextTickMsg:
		if msg.gen == m.gen {
			cmds = append(cmds, m.tickCmd())
		}
	case tickMsg:
		cmds = append(cmds, m.gotTick(msg)...)
	case clockMsg:
		cmds = append(cmds, m.clockCmd())
	case logMsg:
		cmds = append(cmds, m.gotLog(msg))
	case topoMsg:
		m.topo, m.topoErr = msg.t, msg.err
		if msg.err != nil {
			m.topoAsked = false // t asks again
		}
	}
	if m.quitting {
		return m, tea.Quit
	}
	m.final = m.render()
	return m, tea.Batch(cmds...)
}

// gotTick takes a refresh in: new data, or an error shown over the last good data.
func (m *model) gotTick(t tickMsg) []tea.Cmd {
	m.ticking = false
	var cmds []tea.Cmd
	switch {
	case t.err != nil && errors.Is(t.err, context.Canceled):
	case t.err != nil && !errors.Is(t.err, job.ErrNoJob):
		m.errText, m.errAt = firstLine(t.err.Error()), t.finished
	case t.v != nil:
		hadJob := m.v != nil && m.v.Job != nil && !m.v.Picker
		m.v, m.errText, m.refreshed = t.v, "", t.finished
		if s := m.v.NodeScan; s != nil && len(s.GPUs) > 0 {
			m.knownGPUs = s.GPUs
		}
		hasJob := m.v.Job != nil && !m.v.Picker
		if m.auto && m.page == pJobs && hasJob && !hadJob && len(m.v.Jobs) == 1 {
			m.page = pJob // a job appeared while we waited for one
		}
		m.cache = tableCache{}
	}
	// The next refresh: an interval after this one started (not after it ended), so the
	// history stays evenly spaced; at once if a job was just chosen.
	if m.again {
		m.again = false
		cmds = append(cmds, m.tickCmd())
	} else {
		d := m.w.o.Interval - t.finished.Sub(t.started)
		cmds = append(cmds, m.scheduleTick(max(d, 100*time.Millisecond)))
	}
	if m.page == pLog {
		m.setLogTarget(m.logRank) // a restart or another job can change the file
		cmds = append(cmds, m.logCmd())
	}
	return cmds
}

// open switches to a page, remembering where we were (Esc goes back).
func (m *model) open(p page) tea.Cmd {
	if p == m.page {
		if p == pLog { // 5 in a rank's log: the job's log (or l: another rank's)
			return m.enter(p)
		}
		return nil
	}
	m.auto = false
	m.history = append(m.history, m.page)
	if len(m.history) > 32 {
		m.history = m.history[1:]
	}
	return m.enter(p)
}

// enter shows a page without touching the history.
func (m *model) enter(p page) tea.Cmd {
	m.page = p
	var cmds []tea.Cmd
	switch p {
	case pJob, pRank:
		if m.v.Job == nil || m.v.Picker {
			if id := m.selectedJobID(); id != 0 {
				cmds = append(cmds, m.watchJob(id))
			}
		}
	case pLog:
		m.setLogTarget(m.logRank)
		cmds = append(cmds, m.logCmd())
	case pGPUs:
		if m.topoOn {
			cmds = append(cmds, m.topoCmd())
		}
	}
	return tea.Batch(cmds...)
}

// back is Esc: close the describe page, clear the filter, then go back.
func (m *model) back() tea.Cmd {
	if m.filters[m.page] != "" {
		m.filters[m.page] = ""
		m.cache = tableCache{}
		return nil
	}
	if n := len(m.history); n > 0 {
		p := m.history[n-1]
		m.history = m.history[:n-1]
		return m.enter(p)
	}
	if m.page == pRank {
		return m.enter(pJob)
	}
	m.flash = "nothing to go back to · q quits"
	return nil
}

// watchJob makes the watcher follow job id, refreshing now.
func (m *model) watchJob(id int) tea.Cmd {
	m.want = id
	m.ranks = list{}
	m.cache = tableCache{}
	return m.tickCmd()
}

// selectedJobID is the job under the Jobs cursor (0 if none).
func (m *model) selectedJobID() int {
	js := m.filteredJobs()
	if len(js) == 0 {
		return 0
	}
	m.jobs.clamp(len(js), 1)
	return js[m.jobs.cur].ID
}

// topoCmd reads the topology once.
func (m *model) topoCmd() tea.Cmd {
	if m.topoAsked {
		return nil
	}
	m.topoAsked = true
	w, ctx := m.w, m.ctx
	return func() tea.Msg {
		t, err := w.topology(ctx)
		return topoMsg{t: t, err: err}
	}
}

// now is when the latest refresh looked (the job's frame can be older: an ended job).
func (m *model) now() time.Time {
	if s := m.v.NodeScan; s != nil && !s.At.IsZero() {
		return s.At
	}
	return m.v.At
}

// ownerOf is a job's colour: its position in the node's job list (viz.OwnerStyle).
func (m *model) ownerOf(id int) int {
	if s := m.v.NodeScan; s != nil {
		for i, j := range s.Jobs {
			if j.ID == id {
				return i
			}
		}
	}
	return viz.OwnerNone
}

// watching reports whether the Job view has a job to show.
func (m *model) watching() bool { return m.v != nil && m.v.Job != nil && !m.v.Picker }

func (m *model) View() string {
	if m.final == "" {
		m.final = m.render()
	}
	return m.final
}
