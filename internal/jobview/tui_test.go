package jobview

import (
	"context"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"

	"github.com/jadechip/gpudx/internal/job"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/testfx"
	"github.com/jadechip/gpudx/internal/viz"
)

// harness drives the terminal app's model the way Bubble Tea does, synchronously: every
// command it returns runs at once (refreshes, log reads), except the timers, which the
// test fires itself with refresh().
type harness struct {
	t    *testing.T
	m    *model
	quit bool
}

func newHarness(t *testing.T, dir string, w, h int) *harness {
	t.Helper()
	t.Setenv("GPUDX_FIXTURES", dir)
	wt := newTestWatcher()
	v, err := wt.tick(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	m := newModel(context.Background(), wt, v)
	m.after = func(time.Duration, func(time.Time) tea.Msg) tea.Cmd {
		return func() tea.Msg { return timerFired{} }
	}
	hs := &harness{t: t, m: m}
	hs.send(tea.WindowSizeMsg{Width: w, Height: h})
	hs.drain(m.Init())
	return hs
}

type timerFired struct{}

func (h *harness) send(msg tea.Msg) {
	h.t.Helper()
	_, cmd := h.m.Update(msg)
	h.drain(cmd)
}

func (h *harness) drain(cmd tea.Cmd) {
	if cmd == nil {
		return
	}
	switch msg := cmd().(type) {
	case nil, timerFired:
	case tea.BatchMsg:
		for _, c := range msg {
			h.drain(c)
		}
	case tea.QuitMsg:
		h.quit = true
	default:
		h.send(msg)
	}
}

// refresh is the refresh timer firing (switch fixtures with t.Setenv before).
func (h *harness) refresh() { h.send(nextTickMsg{gen: h.m.gen}) }

var keyNames = map[string]tea.KeyType{
	"enter": tea.KeyEnter, "esc": tea.KeyEsc, "tab": tea.KeyTab, "shift+tab": tea.KeyShiftTab, "up": tea.KeyUp,
	"down": tea.KeyDown, "left": tea.KeyLeft, "right": tea.KeyRight, "pgup": tea.KeyPgUp, "pgdown": tea.KeyPgDown,
	"backspace": tea.KeyBackspace, "end": tea.KeyEnd, "home": tea.KeyHome, "ctrl+c": tea.KeyCtrlC, "space": tea.KeySpace,
}

// keys presses keys: names from keyNames, anything else is typed rune by rune.
func (h *harness) keys(ks ...string) {
	h.t.Helper()
	for _, k := range ks {
		if t, ok := keyNames[k]; ok {
			h.send(tea.KeyMsg{Type: t})
			continue
		}
		for _, r := range k {
			h.send(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{r}})
		}
	}
}

func (h *harness) frame() string { return ansi.Strip(h.m.View()) }

// fits checks the screen contract: exactly the height, nothing wider than the width.
func (h *harness) fits(what string) {
	h.t.Helper()
	lines := strings.Split(h.m.View(), "\n")
	if len(lines) != h.m.height {
		h.t.Errorf("%s at %dx%d: %d lines, want %d", what, h.m.width, h.m.height, len(lines), h.m.height)
	}
	for i, l := range lines {
		if wd := ansi.StringWidth(l); wd > h.m.width {
			h.t.Errorf("%s at %dx%d: line %d is %d wide: %q", what, h.m.width, h.m.height, i, wd, ansi.Strip(l))
		}
	}
}

func (h *harness) want(what string, subs ...string) {
	h.t.Helper()
	f := h.frame()
	for _, s := range subs {
		if !strings.Contains(f, s) {
			h.t.Errorf("%s: frame lacks %q:\n%s", what, s, f)
		}
	}
}

func (h *harness) page(want page) {
	h.t.Helper()
	if h.m.page != want {
		h.t.Fatalf("page %s, want %s:\n%s", pageNames[h.m.page], pageNames[want], h.frame())
	}
}

func TestTUIStartsOnTheJob(t *testing.T) {
	h := newHarness(t, sigstop, 120, 40)
	h.page(pJob)
	h.want("job view", "38af56512508", "4 × A100-PCIE-40GB", "driver 595.91.07", "[2 Job 15548]", "Stuck?", "Who?",
		"RANK", "T stopped", "Logs", "Changed", "? help")
	// The cursor starts on the odd one out, so ⏎ describes the culprit.
	h.want("cursor", "▶ 2 ◀")
	if r, ok := h.m.selectedRank(); !ok || r != 2 {
		t.Errorf("cursor on rank %d %v, want 2", r, ok)
	}
}

func TestTUINavigation(t *testing.T) {
	h := newHarness(t, sigstop, 120, 40)
	// Cursor.
	h.keys("down")
	if r, _ := h.m.selectedRank(); r != 3 {
		t.Errorf("down: rank %d, want 3", r)
	}
	h.keys("g")
	if r, _ := h.m.selectedRank(); r != 0 {
		t.Errorf("g: rank %d, want 0", r)
	}
	h.keys("G", "k")
	if r, _ := h.m.selectedRank(); r != 2 {
		t.Errorf("G k: rank %d, want 2", r)
	}
	// Enter describes the rank; Esc goes back.
	h.keys("enter")
	h.page(pRank)
	h.want("rank page", "Rank 2", "15627", "do_signal_stop", "Endpoint", ":8002", "error.json", "20261120-112430-sigstop.log",
		"Environment", "LOCAL_RANK=2", "› rank 2")
	h.keys("esc")
	h.page(pJob)
	// Tab cycles, Shift-Tab goes back, numbers jump.
	h.keys("tab")
	h.page(pGPUs)
	h.want("gpus", "GPU 0", "GPU 3", "job 1 · rank 2")
	h.keys("shift+tab")
	h.page(pJob)
	h.keys("4")
	h.page(pEvents)
	h.keys("1")
	h.page(pJobs)
	h.want("jobs", "1 job on 38af56512508", "torchrun", "stuck · 1 stopped · 3 running", "●", "run d5644446", "…430-sigstop.log", "199 · 8.3/s", "1m32s")
	// The : prompt, with completion.
	h.keys(":", "gpus", "enter")
	h.page(pGPUs)
	h.keys(":", "ev", "tab")
	if h.m.prompt == nil || h.m.prompt.text != "events" {
		t.Fatalf("tab completes :ev to events: %+v", h.m.prompt)
	}
	h.keys("enter")
	h.page(pEvents)
	h.keys(":", "rank 3", "enter")
	h.page(pRank)
	h.want(":rank 3", "Rank 3", "15628")
	h.keys(":", "nope", "enter")
	h.want("unknown command", "unknown view :nope")
	// Esc walks back through where we were.
	h.keys("esc")
	h.page(pEvents)
	// ? opens the help over any view; Esc closes it.
	h.keys("?")
	h.want("help", "Moving around", "Tab  Shift-Tab", "/", "filter")
	h.fits("help")
	h.keys("esc")
	if h.m.helpOn {
		t.Error("esc closes the help")
	}
	h.page(pEvents)
}

func TestTUIFilterRanks(t *testing.T) {
	h := newHarness(t, sigstop, 120, 40)
	h.keys("/", "stopped")
	if h.m.prompt == nil {
		t.Fatal("/ opens the filter prompt")
	}
	h.want("typing", "/stopped")
	h.keys("enter")
	f := h.frame()
	if !strings.Contains(f, "15627") || strings.Contains(f, "15625") {
		t.Errorf("/stopped keeps rank 2 only:\n%s", f)
	}
	h.want("status", "filter /stopped")
	h.keys("enter")
	h.page(pRank)
	h.want("filtered enter", "Rank 2")
	h.keys("esc", "esc") // back to the job, then clear the filter
	h.page(pJob)
	if h.m.filters[pJob] != "" || !strings.Contains(h.frame(), "15625") {
		t.Errorf("esc clears the filter: %q", h.m.filters[pJob])
	}
}

func TestTUILog(t *testing.T) {
	h := newHarness(t, sigstop, 120, 40)
	h.keys("l") // the selected rank's log: its lines only (the file is the whole job's)
	h.page(pLog)
	h.want("rank log", "Log · rank 2", "20261120-112430-sigstop.log", "rank 2's lines only", "following", "[rank 2] FAULT sigstop at step 200")
	if f := h.frame(); strings.Contains(f, "[rank 1] FAULT") || strings.Contains(f, "15626:15626 [1] NCCL") {
		t.Errorf("rank 2's log shows other ranks' lines:\n%s", f)
	}
	h.fits("rank log")
	h.keys("5") // the job's log: everything
	h.want("job log", "the job", `trainer.py", line 320 in <module>`)
	h.fits("log")
	h.keys("up")
	if h.m.log.follow {
		t.Error("scrolling up pauses following")
	}
	h.want("paused", "paused")
	h.keys("G")
	if !h.m.log.follow {
		t.Error("G follows again")
	}
	h.keys("/", "fault", "enter")
	h.want("log filter", "lines match /fault", "FAULT sigstop at step 200")
	if strings.Contains(h.frame(), "step 150 loss") {
		t.Error("the filter hides other lines")
	}
	h.keys("esc")
	// The file grows: re-read on the next refresh, still following.
	dir := testfx.Copy(t, sigstop)
	f := filepath.Join(dir, "files")
	log := "tmp-gpudx-test-lab-logs-20261120-112430-sigstop.log"
	testfx.Edit(t, f, log, func(s string) string { return s + "[rank0]: NCCL WARN a brand new line\n" })
	h.keys("G")
	testfx.Write(t, f, log+".stat", fmt.Sprintf("%d %d\n", 99999, time.Date(2026, 11, 20, 11, 26, 3, 0, time.UTC).UnixNano()))
	t.Setenv("GPUDX_FIXTURES", dir)
	h.refresh()
	h.want("grown log", "a brand new line")
}

func TestTUIWideLogLinesAreCut(t *testing.T) {
	if got := cleanLine("a\tb\r50%\r100% done\x1b[31m red\x1b[0m"); got != "100% done red" {
		t.Errorf("cleanLine: %q", got)
	}
	if got := cleanLine("x\ty"); got != "x   y" {
		t.Errorf("tabs: %q", got)
	}
}

func TestTUITwoJobs(t *testing.T) {
	dir := testfx.TwoJobs(t, sigstop)
	h := newHarness(t, dir, 120, 40)
	h.page(pJobs) // several jobs: start with the list (it replaces the picker)
	h.want("jobs", "2 jobs on 38af56512508", "15548", "16548", "⏎ opens")
	h.fits("two jobs")
	h.keys("down", "enter")
	h.page(pJob)
	if !h.m.watching() || h.m.v.Job.ID != 16548 {
		t.Fatalf("enter opens the second job, got %+v", h.m.v.Job)
	}
	h.want("second job", "Job 16548", "Stuck?", "16627")
	h.keys("esc")
	h.page(pJobs)
	h.want("open mark", "2 ●  16548")
	// GPUs: every GPU of the node, coloured by owner.
	h.keys("3")
	h.want("gpus", "job 1 · rank 0 + job 2") // the copied job claims the same GPUs
}

func TestTUIJobEndsAndReturns(t *testing.T) {
	h := newHarness(t, sigstop, 120, 40)
	empty := testfx.Copy(t, sigstop)
	testfx.Write(t, filepath.Join(empty, "files"), "proc.dir", "1\n")
	t.Setenv("GPUDX_FIXTURES", empty)
	h.refresh()
	h.page(pJob)
	h.want("ended", "Job 15548 (ended)", "Ended", "the job ended")
	for _, p := range []string{"1", "3", "4", "5", "2"} {
		h.keys(p)
		h.fits("ended " + p)
	}
	h.keys("1")
	h.want("no job", "No job on 38af56512508 yet")
	// A job comes back (torchrun again): it shows up in the list, ⏎ opens it.
	t.Setenv("GPUDX_FIXTURES", sigstop)
	h.refresh()
	h.want("back", "1 job on", "15548")
	h.keys("enter")
	h.page(pJob)
	if !h.m.watching() || h.m.v.Ended != "" {
		t.Errorf("enter opens the job again: ended %q", h.m.v.Ended)
	}
}

func TestTUIWaitsForAJob(t *testing.T) {
	empty := testfx.Copy(t, sigstop)
	testfx.Write(t, filepath.Join(empty, "files"), "proc.dir", "1\n")
	h := newHarness(t, empty, 80, 24)
	h.page(pJobs)
	h.want("waiting", "No job on 38af56512508 yet", "watching for one")
	h.fits("waiting")
	h.keys("2")
	h.want("job view without a job", "No job on")
	h.keys("1")
	h.m.auto = true // as at start: no key pressed yet
	t.Setenv("GPUDX_FIXTURES", sigstop)
	h.refresh()
	h.page(pJob) // the job that appeared opens by itself
	h.want("appeared", "Stuck?")
}

func TestTUIRefreshErrorKeepsData(t *testing.T) {
	h := newHarness(t, sigstop, 120, 40)
	h.send(tickMsg{err: errors.New("nvidia-smi: timed out"), started: time.Now(), finished: time.Now()})
	h.want("error", "refresh failed: nvidia-smi: timed out", "showing the last data", "Stuck?", "T stopped")
	h.fits("error")
	h.refresh()
	if strings.Contains(h.frame(), "refresh failed") {
		t.Error("a good refresh clears the error")
	}
}

func TestTUIFitsEverySize(t *testing.T) {
	sizes := [][2]int{{60, 15}, {80, 24}, {120, 40}, {200, 60}, {40, 10}, {20, 5}, {10, 2}}
	for _, dir := range []string{sigstop, testfx.TwoJobs(t, sigstop)} {
		h := newHarness(t, dir, 80, 24)
		for _, sz := range sizes {
			h.send(tea.WindowSizeMsg{Width: sz[0], Height: sz[1]})
			for _, k := range []string{"1", "2", "enter", "3", "t", "4", "5", "?"} {
				h.keys(k)
				h.fits(fmt.Sprintf("%s after %q", pageNames[h.m.page], k))
				if h.m.helpOn {
					h.keys("esc")
				}
				if k == "t" {
					h.keys("t")
				}
			}
			h.keys(":", "gp")
			h.fits("prompt")
			h.keys("esc")
		}
	}
}

func TestTUISmallKeepsTheEssentials(t *testing.T) {
	h := newHarness(t, sigstop, 60, 15)
	h.want("60x15", "Stuck?", "RANK", "Job 15548")
	h.keys("3")
	h.want("gpus 60x15", "GPU 0")
	h.keys("1")
	h.want("jobs 60x15", "torchrun")
}

func TestTUIKeysAreNeverSwallowed(t *testing.T) {
	h := newHarness(t, sigstop, 120, 40)
	// Two keys in one read arrive as one message.
	h.send(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("3q")})
	h.page(pGPUs)
	if !h.quit {
		t.Error("q after 3 in one read quits")
	}
	// Esc then : typed quickly arrives as alt+:.
	h = newHarness(t, sigstop, 120, 40)
	h.send(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(":"), Alt: true})
	if h.m.prompt == nil {
		t.Error("alt+: is esc then : (the prompt opens)")
	}
}

func TestTUIQuitKeepsTheFrame(t *testing.T) {
	h := newHarness(t, sigstop, 100, 30)
	h.keys("q")
	if !h.quit {
		t.Fatal("q quits")
	}
	if f := ansi.Strip(h.m.final); !strings.Contains(f, "Stuck?") || !strings.Contains(f, "15627") {
		t.Errorf("the last frame is kept for the scrollback:\n%s", f)
	}
	h = newHarness(t, sigstop, 100, 30)
	h.keys("ctrl+c")
	if !h.quit {
		t.Error("ctrl+c quits")
	}
}

func TestTUIGPUs(t *testing.T) {
	h := newHarness(t, sigstop, 160, 45)
	for i := 0; i < 5; i++ {
		h.refresh()
	}
	h.keys("3")
	h.want("gpus", "What the GPUs did", "GPU 0 r0", "GPU 2 r2", "stopped", "spin")
	h.keys("p")
	h.want("power heatmap", "Power", "250 W")
	h.keys("p")
	h.keys("right", "right")
	if h.m.gpus.cur != 2 {
		t.Errorf("right right: GPU %d", h.m.gpus.cur)
	}
	h.want("chart", "GPU 2 · job 1 · rank 2")
	h.keys("enter")
	h.page(pRank)
	h.want("enter on a GPU", "Rank 2")
	h.keys("esc", "t")
	h.page(pGPUs)
	h.want("topology", "Topology")
	if !h.m.topoAsked {
		t.Error("t reads the topology")
	}
	h.fits("topology")
}

// A job much larger than the node: the world map shows where this node's ranks are.
func TestTUIWorld(t *testing.T) {
	h := newHarness(t, sigstop, 160, 45)
	v := *h.m.v
	j := *v.Job
	j.World = 16
	v.Job = &j
	if wr := worldRanks(&v); len(wr) != 16 || !wr[2].Here || wr[5].Here || wr[2].Node != 0 || wr[15].Node != 3 {
		t.Errorf("world ranks: %+v", wr)
	}
	h.m.v = &v
	h.keys("3")
	h.want("world", "World")
	h.fits("world")
}

// 512 ranks: one frame and one key stay fast; the cursor scrolls.
func TestTUIManyRanks(t *testing.T) {
	h := newHarness(t, sigstop, 120, 40)
	v := *h.m.v
	j := *v.Job
	base := j.Ranks[0]
	j.Ranks = nil
	for i := 0; i < 512; i++ {
		r := *base
		r.Rank, r.PID = i, 20000+i
		j.Ranks = append(j.Ranks, &r)
	}
	v.Job = &j
	h.m.v, h.m.cache = &v, tableCache{}
	start := time.Now()
	h.keys("G")
	h.keys("pgup", "up", "down")
	d := time.Since(start)
	if r, _ := h.m.selectedRank(); r < 470 || r > 500 {
		t.Errorf("G then PgUp: rank %d", r)
	}
	h.want("scrolled", "of 512")
	h.fits("512 ranks")
	if d > 500*time.Millisecond {
		t.Errorf("4 keys with 512 ranks took %s", d)
	}
	for _, sz := range [][2]int{{60, 15}, {200, 60}} {
		h.send(tea.WindowSizeMsg{Width: sz[0], Height: sz[1]})
		h.fits("512 ranks")
	}
}

func TestNodeHistory(t *testing.T) {
	h := newNodeHist(2 * time.Second)
	if h.size != 300 {
		t.Errorf("10 minutes at 2 s: %d samples", h.size)
	}
	at := time.Date(2026, 11, 20, 12, 0, 0, 0, time.UTC)
	g := &job.Scan{GPUs: []job.GPU{{Index: 0, PowerW: 100, UtilPct: 50, MemMiB: 1000, LimitW: 400, Procs: 1}}}
	h.record(g, at, 2*time.Second, nil)
	h.record(g, at.Add(2*time.Second), 2*time.Second, nil)
	h.record(g, at.Add(10*time.Second), 2*time.Second, nil) // three refreshes missed
	s := h.snapshot()[0]
	if len(s.Power) != 6 || !math.IsNaN(s.Power[2]) || !math.IsNaN(s.Power[4]) || s.Power[5] != 100 {
		t.Errorf("gaps are NaN: %v", s.Power)
	}
	if s.States[0] != viz.StateIdle && s.States[0] != viz.StateCompute || s.States[2] != viz.StateUnknown {
		t.Errorf("states, with gaps unknown: %v", s.States)
	}
	for i := 0; i < 400; i++ {
		h.record(g, at.Add(time.Duration(12+2*i)*time.Second), 2*time.Second, nil)
	}
	if s := h.snapshot()[0]; len(s.Power) != 300 || math.IsNaN(s.Power[0]) {
		t.Errorf("the ring keeps the last 300: %d", len(s.Power))
	}
}

// The state history tells the hang story: every GPU computing, then rank 2's GPU
// stopped while the others spin.
func TestGPUStateHistory(t *testing.T) {
	w := newTestWatcher()
	healthyDir := healthy(t)
	for i := 0; i < 3; i++ {
		tick(t, w, healthyDir)
	}
	var v *View
	for i := 0; i < 3; i++ {
		v = tick(t, w, sigstop)
	}
	g0, g2 := v.GPUHist[0].States, v.GPUHist[2].States
	if len(g0) != 6 || g0[0] != viz.StateCompute || g0[5] != viz.StateSpin {
		t.Errorf("GPU 0: compute, then spin (smoothed): %v", g0)
	}
	if g2[0] != viz.StateCompute || g2[3] != viz.StateStopped {
		t.Errorf("GPU 2: compute, then stopped at once (its rank is in state T): %v", g2)
	}
}

func TestJobSummaries(t *testing.T) {
	w := newTestWatcher()
	v := tick(t, w, testfx.TwoJobs(t, sigstop))
	if len(v.Jobs) != 2 || v.Jobs[0].N != 1 || v.Jobs[1].ID != 16548 {
		t.Fatalf("jobs: %+v", v.Jobs)
	}
	s := v.Jobs[0]
	if s.States != "1 stopped · 3 running" || s.Ranks != 4 || len(s.GPUs) == 0 || s.Up <= 0 || s.Watched {
		t.Errorf("summary: %+v", s)
	}
	w.choose(16548)
	v = tick(t, w, testfx.TwoJobs(t, sigstop))
	if v.Job == nil || v.Job.ID != 16548 || !v.Jobs[1].Watched || v.Jobs[1].Stuck != "yes" {
		t.Errorf("choose: job %v, summaries %+v", v.Job, v.Jobs)
	}
	if !strings.Contains(texts(v.AllEvents), "watching torchrun") {
		t.Errorf("choosing a job is an event:\n%s", texts(v.AllEvents))
	}
}

// The freeze, as the Events view and the Job view's Changed list show it.
func TestTUIEvents(t *testing.T) {
	h := newHarness(t, healthy(t), 120, 40)
	t.Setenv("GPUDX_FIXTURES", sigstop)
	h.refresh()
	h.want("changed", "rank 2: running → stopped (state T)", "Events(3)")
	h.keys("4")
	h.want("events", "3 events", "rank 2: running → stopped", "endpoint :8002 stopped answering", "training stopped stepping")
	h.keys("/", "endpoint", "enter")
	h.want("filtered", "1 of 3 events", "endpoint :8002")
	if strings.Contains(h.frame(), "training stopped") {
		t.Error("/endpoint hides the other events")
	}
	h.keys("esc")
	h.want("unfiltered", "3 events")
	h.fits("events")
}

// 1000 events (the most the watcher keeps): scrolling stays fast.
func TestTUIManyEvents(t *testing.T) {
	h := newHarness(t, sigstop, 120, 40)
	v := *h.m.v
	at := v.At
	for i := 0; i < maxEvents; i++ {
		v.AllEvents = append(v.AllEvents, Event{At: at, Sev: report.Warn, Kind: "gpu", Text: fmt.Sprintf("event %d: GPUs 0-1,3 (ranks 0-1,3): compute → spin? (100%%, ~72 W): busy but not computing, waiting in a collective", i)})
	}
	h.m.v = &v
	h.keys("4")
	start := time.Now()
	for i := 0; i < 10; i++ {
		h.keys("up")
	}
	h.keys("g", "G")
	if d := time.Since(start); d > time.Second {
		t.Errorf("12 keys over 1000 events took %s", d)
	}
	h.want("latest", "event 999")
	h.fits("1000 events")
}

// The real program: refreshes in their own goroutines every 20 ms, the slow lane in the
// background, keys from another goroutine (run with -race).
func TestTUIProgram(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", sigstop)
	ctx := context.Background()
	w := newWatcher(Options{Interval: 20 * time.Millisecond, SlowEvery: 50 * time.Millisecond})
	v, err := w.tick(ctx)
	if err != nil {
		t.Fatal(err)
	}
	var out strings.Builder
	p := tea.NewProgram(newModel(ctx, w, v), tea.WithInput(nil), tea.WithOutput(&out), tea.WithoutSignalHandler())
	go func() {
		p.Send(tea.WindowSizeMsg{Width: 100, Height: 30})
		for _, k := range []string{"3", "t", "p", "4", "5", "l", "2", "enter", "l", "1", "/", "x", "?"} {
			time.Sleep(15 * time.Millisecond)
			p.Send(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(k)})
		}
		time.Sleep(100 * time.Millisecond)
		p.Send(tea.KeyMsg{Type: tea.KeyCtrlC})
	}()
	done := make(chan struct{})
	var final tea.Model
	go func() {
		final, err = p.Run()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		p.Kill()
		t.Fatal("the program did not quit")
	}
	if err != nil {
		t.Fatal(err)
	}
	m := final.(*model)
	if !strings.Contains(ansi.Strip(m.final), "gpudx") || m.v.Health == nil {
		t.Errorf("final frame / health after the slow lane ran: health %v\n%s", m.v.Health != nil, ansi.Strip(m.final))
	}
}

// The field test's restart gap and clean finish, as the app shows them.
func TestTUIRestartingAndFinished(t *testing.T) {
	h := newHarness(t, sigstop, 120, 40)
	gap := testfx.Copy(t, sigstop)
	withoutPIDs(t, gap, "15625", "15626", "15627", "15628")
	t.Setenv("GPUDX_FIXTURES", gap)
	h.refresh()
	h.page(pJob)
	h.want("restarting", "Job 15548 (restarting)", "restarting: torchrun (PID 15548) is starting new ranks")
	if strings.Contains(h.frame(), "Ended") || strings.Contains(h.frame(), "Who?") {
		t.Errorf("a restart gap is not an end, and not a hang:\n%s", h.frame())
	}
	h.keys("1")
	h.want("jobs while restarting", "restarting", "15548")
	h.fits("restarting")

	fin := testfx.Copy(t, sigstop)
	f := filepath.Join(fin, "files")
	log := "tmp-gpudx-test-lab-logs-20261120-112430-sigstop.log"
	testfx.Edit(t, f, log, func(s string) string { return s + "11:26:01 [rank 0] training finished\n" })
	testfx.Write(t, f, log+".stat", "99999 1795173961000000000\n")
	t.Setenv("GPUDX_FIXTURES", fin)
	h.refresh()
	gone := testfx.Copy(t, fin)
	testfx.Write(t, filepath.Join(gone, "files"), "proc.dir", "1\n")
	t.Setenv("GPUDX_FIXTURES", gone)
	h.refresh()
	h.keys("2")
	h.want("finished", "Job 15548 (finished)", "Finished", "✓ finished at", "1 all jobs")
	if f := h.frame(); strings.Contains(f, "Stuck?") || strings.Contains(f, "checking") {
		t.Errorf("a finished job drops the live answers:\n%s", f)
	}
	h.fits("finished")
}

// The field recordings (after the data-layer fixes): every view fits at 80×24 and
// 160×45, and the 8-ranks-on-4-GPUs job shows each rank on its own GPU.
func TestTUIFieldRecordings(t *testing.T) {
	for _, name := range []string{"job-eight-ranks", "job-rankless", "job-dataloader-stall", "job-crash-down", "job-two-jobs"} {
		dir := filepath.Join("../../testdata/vast-a100x4", name)
		for _, sz := range [][2]int{{80, 24}, {160, 45}} {
			h := newHarness(t, dir, sz[0], sz[1])
			h.fits(name + " start")
			for _, k := range []string{"1", "2", "enter", "esc", "3", "t", "p", "4", "5", "?"} {
				h.keys(k)
				h.fits(fmt.Sprintf("%s %s after %q", name, pageNames[h.m.page], k))
			}
		}
	}
	h := newHarness(t, "../../testdata/vast-a100x4/job-eight-ranks", 160, 45)
	h.page(pJob)
	tb := h.m.rankRows(160)
	head := []rune(ansi.Strip(tb.head))
	col := strings.Index(string(head), " GPU ") + 1
	if col <= 0 || len(tb.rows) != 8 {
		t.Fatalf("eight-ranks table: %d rows, header %q", len(tb.rows), string(head))
	}
	col = len([]rune(string(head)[:col]))
	for i, r := range tb.rows {
		cells := strings.Fields(string([]rune(r.plain)[col:]))
		if want := strconv.Itoa(i % 4); len(cells) == 0 || cells[0] != want {
			t.Errorf("rank %d's row shows GPU %v, want %s (no * guess): %q", i, cells[:1], want, r.plain)
		}
	}
}
