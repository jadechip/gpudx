package jobview

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/charmbracelet/lipgloss"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/health"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/testfx"
	"github.com/jadechip/gpudx/internal/ui"
	"github.com/jadechip/gpudx/internal/xid"
)

const sigstop = "../../testdata/vast-a100x4/live-sigstop"

func init() { ui.Init(true) }

// healthy turns a copy of the sigstop recording into the same job two seconds after
// its last step, before rank 2 was frozen: rank 2 running like rank 1, its endpoint
// answering, every GPU computing at 240 W.
func healthy(t *testing.T) string {
	t.Helper()
	dir := testfx.Copy(t, sigstop)
	f := filepath.Join(dir, "files")
	testfx.Write(t, f, "gpudx-clock", "2026-11-20T11:25:03Z\n")
	for _, n := range []string{"stat", "stat-2", "wchan"} {
		b, err := os.ReadFile(filepath.Join(f, "proc-15626-"+n))
		if err != nil {
			t.Fatal(err)
		}
		testfx.Write(t, f, "proc-15627-"+n, strings.Replace(string(b), "15626 ", "15627 ", 1))
	}
	b, _ := os.ReadFile(filepath.Join(f, "http-http-127.0.0.1-8001-metrics"))
	testfx.Write(t, f, "http-http-127.0.0.1-8002-metrics", strings.ReplaceAll(string(b), `rank="1"`, `rank="2"`))
	testfx.Edit(t, dir, "nvidia-smi__-q_-x.txt", func(s string) string {
		s = regexp.MustCompile(`<gpu_util>\d+ %</gpu_util>`).ReplaceAllString(s, "<gpu_util>100 %</gpu_util>")
		return regexp.MustCompile(`<instant_power_draw>[\d.]+ W</instant_power_draw>`).ReplaceAllString(s, "<instant_power_draw>240.00 W</instant_power_draw>")
	})
	return dir
}

func newTestWatcher() *watcher {
	return newWatcher(Options{Sync: true, SlowEvery: time.Nanosecond, Interval: 2 * time.Second})
}

func tick(t *testing.T, w *watcher, dir string) *View {
	t.Helper()
	t.Setenv("GPUDX_FIXTURES", dir)
	v, err := w.tick(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func texts(es []Event) string {
	var b strings.Builder
	for _, e := range es {
		fmt.Fprintf(&b, "[%s %s] %s\n", e.Sev, e.Kind, e.Text)
	}
	return b.String()
}

func TestHealthyJob(t *testing.T) {
	w := newTestWatcher()
	v := tick(t, w, healthy(t))
	if v.Job == nil || v.Rep.Stuck != "no" || v.Rep.Odd != nil {
		t.Fatalf("healthy: job %v stuck %q odd %+v", v.Job != nil, v.Rep.Stuck, v.Rep.Odd)
	}
	if len(v.QA) != 2 || v.QA[0].Q != "Stuck?" || v.QA[1].Q != "Sick?" {
		t.Fatalf("a healthy job shows Stuck? and Sick? only: %+v", v.QA)
	}
	if !strings.HasPrefix(v.QA[0].A, "no: step 199") || v.QA[1].Severity != report.OK {
		t.Errorf("answers: %q / %q", v.QA[0].A, v.QA[1].A)
	}
	if len(v.Events) != 0 {
		t.Errorf("the first refresh reports no changes, got:\n%s", texts(v.Events))
	}
}

// The core promise: the moment a rank freezes, the screen says what changed.
func TestFreezeEvents(t *testing.T) {
	w := newTestWatcher()
	tick(t, w, healthy(t))
	v := tick(t, w, sigstop)
	got := texts(v.Events)
	for _, want := range []string{
		"[bad state] rank 2: running → stopped (state T)",
		"[bad endpoint] endpoint :8002 stopped answering (rank 2)",
		"[bad progress] training stopped stepping: no step for 1m01s (normally every 6.0 s); last step 199",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("missing %q in:\n%s", want, got)
		}
	}
	if len(v.QA) != 5 || v.QA[1].Q != "Who?" || !strings.Contains(v.QA[1].A, "rank 2") {
		t.Errorf("trouble shows hang's five questions: %+v", v.QA)
	}
	// GPU activity changes are smoothed and must hold for two refreshes: they show up a
	// few refreshes later, once.
	for i := 0; i < 6; i++ {
		v = tick(t, w, sigstop)
	}
	got = texts(v.Events)
	for _, want := range []string{
		"GPUs 0-1,3 (ranks 0-1,3): compute → spin? (100%, ~72 W)",
		"GPU 2 (rank 2): compute → idle (0%, 42 W)",
	} {
		if strings.Count(got, want) != 1 {
			t.Errorf("want %q exactly once in:\n%s", want, got)
		}
	}
	if strings.Count(got, "stopped (state T)") != 1 {
		t.Errorf("a steady state must not repeat events:\n%s", got)
	}
	// And back: rank 2 resumed.
	v = tick(t, w, healthy(t))
	if got := texts(v.Events); !strings.Contains(got, "[ok state] rank 2: stopped → running (state R)") || !strings.Contains(got, "endpoint :8002 answers again") {
		t.Errorf("resume events missing:\n%s", got)
	}
}

func TestLogEvents(t *testing.T) {
	dir := testfx.Copy(t, sigstop)
	w := newTestWatcher()
	tick(t, w, dir)
	log := "tmp-gpudx-test-lab-logs-20261120-112430-sigstop.log"
	line := "[rank0]:[E1120 11:26:01.445271319 ProcessGroupNCCL.cpp:741] [PG GUID 0(default_pg) Rank 0] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=400, OpType=ALLREDUCE, NumelIn=1049600, NumelOut=1049600, Timeout(ms)=600000) ran for 600021 milliseconds before timing out.\n"
	f := filepath.Join(dir, "files")
	testfx.Edit(t, f, log, func(s string) string { return s + line })
	st, _ := os.Stat(filepath.Join(f, log))
	testfx.Write(t, f, log+".stat", fmt.Sprintf("%d %d\n", st.Size(), time.Date(2026, 11, 20, 11, 26, 1, 0, time.UTC).UnixNano()))
	v := tick(t, w, dir)
	got := texts(v.Events)
	if !strings.Contains(got, "log] log: ") || !strings.Contains(strings.ToLower(got), "timeout") {
		t.Errorf("a new watchdog timeout in the log should be an event:\n%s", got)
	}
	// Nothing new: nothing reported again.
	n := v.EventsTotal
	if v = tick(t, w, dir); v.EventsTotal != n {
		t.Errorf("log events repeated:\n%s", texts(v.Events))
	}
}

func TestHealthEvents(t *testing.T) {
	w := newTestWatcher()
	at := time.Date(2026, 11, 20, 12, 0, 0, 0, time.UTC)
	before := &health.Report{GPUs: []health.GPU{{Index: 2, PCI: "0000:41:00", Verdict: health.OK}}}
	if es := w.healthEvents(nil, before, at, []int{2}); len(es) != 0 {
		t.Errorf("first check: no events, got %s", texts(es))
	}
	after := &health.Report{
		GPUs:      []health.GPU{{Index: 2, PCI: "0000:41:00", Verdict: health.DrainNode, Reasons: []string{"Xid 79"}}},
		XidEvents: []xid.Event{{PCI: "0000:41:00", Code: 79, Time: "12:00:00"}},
	}
	got := texts(w.healthEvents(before, after, at, []int{2}))
	if !strings.Contains(got, "GPU 2: Xid 79") || !strings.Contains(got, "GPU 2 health: OK → DRAIN NODE (Xid 79)") {
		t.Errorf("health events:\n%s", got)
	}
	if es := w.healthEvents(after, after, at, []int{2}); len(es) != 0 {
		t.Errorf("same Xid twice: %s", texts(es))
	}
}

func TestDebounce(t *testing.T) {
	d := newDebouncer()
	if _, _, ok := d.see("k", "compute", false); ok {
		t.Error("first value is the baseline")
	}
	if _, _, ok := d.see("k", "spin?", false); ok {
		t.Error("one refresh is not enough")
	}
	if _, _, ok := d.see("k", "compute", false); ok {
		t.Error("a blip back is no change")
	}
	d.see("k", "idle", false)
	if old, nw, ok := d.see("k", "idle", false); !ok || old != "compute" || nw != "idle" {
		t.Errorf("held for two refreshes: %q→%q %v", old, nw, ok)
	}
	if _, nw, ok := d.see("k", "stopped", true); !ok || nw != "stopped" {
		t.Error("immediate changes report at once")
	}
}

func TestRenderFits(t *testing.T) {
	w := newTestWatcher()
	v := tick(t, w, sigstop)
	for _, size := range [][2]int{{80, 24}, {120, 40}, {200, 60}, {60, 14}} {
		lines := render(v, layout{Width: size[0], Height: size[1], Live: true, Interval: 2 * time.Second, Events: true})
		if len(lines) > size[1] {
			t.Errorf("%dx%d: %d lines", size[0], size[1], len(lines))
		}
		for _, l := range lines {
			if lipgloss.Width(l) > size[0]-1 {
				t.Errorf("%dx%d: line wider than the screen: %q", size[0], size[1], l)
			}
		}
		if !strings.Contains(strings.Join(lines, "\n"), "RANK") {
			t.Errorf("%dx%d: the table header must survive", size[0], size[1])
		}
	}
	all := strings.Join(render(v, layout{Width: 140, Live: true, Interval: 2 * time.Second, Events: true}), "\n")
	for _, want := range []string{"gpudx job · torchrun · 4 of 4 ranks", "Stuck?", "Who?", "2 ◀", "T stopped", ":8002 ✗",
		"20261120-112430-sigstop.log", "nccl_trace_rank_<rank>", "attempt_0/{0-3}/error.json", ":8000-8003/metrics · 3 of 4 answer",
		"4 × A100-PCIE-40GB", "Changed", "q quit"} {
		if !strings.Contains(all, want) {
			t.Errorf("frame lacks %q:\n%s", want, all)
		}
	}
}

func TestPicker(t *testing.T) {
	dir := testfx.TwoJobs(t, sigstop)
	w := newTestWatcher()
	v := tick(t, w, dir)
	if !v.Picker || v.Job != nil {
		t.Fatal("two jobs and none named: list them")
	}
	out := strings.Join(render(v, layout{Width: 120}), "\n")
	if !strings.Contains(out, "2 jobs on 38af56512508") || !strings.Contains(out, "gpudx job N") {
		t.Errorf("picker:\n%s", out)
	}
	w = newWatcher(Options{Sync: true, Pick: 2, NoHealth: true})
	v = tick(t, w, dir)
	if v.Job == nil || v.Job.ID != 16548 {
		t.Fatalf("gpudx job 2 watches the second job")
	}
	if f := strings.Join(render(v, layout{Width: 200}), "\n"); !strings.Contains(f, "job 1: torchrun on GPUs 0-3, launcher PID 15548 (gpudx job 1)") {
		t.Errorf("the other job is mentioned:\n%s", f)
	}
}

func TestJobEnds(t *testing.T) {
	w := newTestWatcher()
	tick(t, w, sigstop)
	empty := testfx.Copy(t, sigstop)
	testfx.Write(t, filepath.Join(empty, "files"), "proc.dir", "1\n")
	v := tick(t, w, empty)
	if v.Ended == "" || v.Job == nil || !strings.Contains(texts(v.Events), "the job ended") {
		t.Errorf("an ended job keeps its last frame, marked: ended %q, events:\n%s", v.Ended, texts(v.Events))
	}
	v = tick(t, w, empty)
	if strings.Count(texts(v.Events), "the job ended") != 1 {
		t.Error("ended is reported once")
	}
}

func TestSnapshotJSON(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", sigstop)
	var b bytes.Buffer
	old := ui.Out
	ui.Out = &b
	app.Opts.JSON = true
	defer func() { ui.Out, app.Opts.JSON = old, false }()
	if err := Snapshot(context.Background(), Options{NoHealth: true}, report.Output{}); err != nil {
		t.Fatal(err)
	}
	var d struct {
		QA       []report.QA `json:"qa"`
		Sections []struct {
			ID   string `json:"id"`
			Data struct {
				Ranks []struct {
					Rank  int    `json:"rank"`
					State string `json:"state"`
				} `json:"ranks"`
			} `json:"data"`
		} `json:"sections"`
	}
	if err := json.Unmarshal(b.Bytes(), &d); err != nil {
		t.Fatalf("%v\n%s", err, b.String())
	}
	if len(d.QA) == 0 || d.QA[0].Q != "Stuck?" || !strings.HasPrefix(d.QA[0].A, "yes") {
		t.Errorf("qa: %+v", d.QA)
	}
	if len(d.Sections) == 0 || d.Sections[0].ID != "ranks" || len(d.Sections[0].Data.Ranks) != 4 || d.Sections[0].Data.Ranks[2].State != "T" {
		t.Errorf(".sections[0].data.ranks[] (as gpudx rank --json always gave): %+v", d.Sections)
	}
}

// Live mode runs the health check and the log analysis in the background; the screen
// says "checking" until the first result lands.
func TestSlowLaneAsync(t *testing.T) {
	w := newWatcher(Options{SlowEvery: time.Nanosecond, Interval: 10 * time.Millisecond})
	t.Setenv("GPUDX_FIXTURES", sigstop)
	deadline := time.Now().Add(10 * time.Second)
	for {
		v, err := w.tick(context.Background())
		if err != nil {
			t.Fatal(err)
		}
		if v.Health != nil {
			if q := v.QA[3]; q.Q != "Sick?" || !strings.HasPrefix(q.A, "no:") {
				t.Errorf("Sick? once checked: %+v", q)
			}
			return
		}
		if !strings.HasPrefix(v.QA[3].A, "checking") {
			t.Errorf("before the first check: %q", v.QA[3].A)
		}
		if time.Now().After(deadline) {
			t.Fatal("health never arrived")
		}
		time.Sleep(20 * time.Millisecond)
	}
}
