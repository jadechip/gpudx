package job

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/smi"
	"github.com/jadechip/gpudx/internal/testfx"
)

// Fixes from an independent review of the data layer.

// pid1Torchrun is the crash-down recording as if torchrun were PID 1 of its container:
// the ranks' parent is 1, no launcher is visible. gone: rank PIDs that have exited.
func pid1Torchrun(t *testing.T, gone ...string) string {
	t.Helper()
	dir := testfx.Copy(t, fx+"job-crash-down")
	f := filepath.Join(dir, "files")
	drop := append([]string{"18780"}, gone...)
	testfx.Edit(t, f, "proc.dir", func(s string) string {
		for _, p := range drop {
			s = regexp.MustCompile(`(?m)^`+p+`\n`).ReplaceAllString(s, "")
		}
		return s
	})
	re := regexp.MustCompile(`^(\d+ \([^)]*\) \w) 18780 `)
	for _, p := range []string{"19381", "19383", "19384", "19385"} {
		for _, n := range []string{"stat", "stat-2"} {
			testfx.Edit(t, f, "proc-"+p+"-"+n, func(s string) string { return re.ReplaceAllString(s, "$1 1 ") })
		}
	}
	return dir
}

// #3: a job with no visible launcher keeps its Key when rank 0 (whose PID was its ID)
// exits; a PID it had still finds it.
func TestKeyStableWithoutLauncher(t *testing.T) {
	s := list(t, pid1Torchrun(t))
	if len(s.Jobs) != 1 || s.Jobs[0].Agent != nil || s.Jobs[0].ID != 19381 {
		t.Fatalf("jobs %d, agent %+v", len(s.Jobs), s.Jobs[0].Agent)
	}
	key := s.Jobs[0].Key
	if key != "rendezvous 127.0.0.1:29551" {
		t.Errorf("key %q", key)
	}
	s = list(t, pid1Torchrun(t, "19381"))
	j := s.Jobs[0]
	if len(s.Jobs) != 1 || j.Key != key || j.ID != 19383 || len(j.Ranks) != 3 {
		t.Fatalf("after rank 0 exited: %d jobs, key %q, ID %d, %d ranks", len(s.Jobs), j.Key, j.ID, len(j.Ranks))
	}
	if p, err := s.Pick(19381); err != nil || p != j {
		t.Errorf("gpudx job <rank 0's PID> after it exited: %v", err)
	}
	if s.ByKey(key) != j || s.ByKey("") != nil {
		t.Error("ByKey")
	}
	if got, err := DiscoverWith(context.Background(), Options{Key: key, CPUSample: -1}); err != nil || got.Key != key {
		t.Errorf("DiscoverWith Key: %v", err)
	}
	if _, err := DiscoverWith(context.Background(), Options{Key: "launcher 1", CPUSample: -1}); !errors.Is(err, ErrNoJob) {
		t.Errorf("a Key that is gone: %v", err)
	}
	// With a launcher, the Key is the launcher.
	if s := list(t, fx+"live-sigstop"); s.Jobs[0].Key != "launcher 15548" {
		t.Errorf("sigstop key %q", s.Jobs[0].Key)
	}
}

// #4: rank-less processes are numbered by GPU: the one on GPU 1 exiting leaves the others
// their numbers (rows and events are keyed by rank).
func TestRanklessNumberedByGPU(t *testing.T) {
	dir := noRankEnv(t)
	testfx.Edit(t, filepath.Join(dir, "files"), "proc.dir", func(s string) string { return strings.Replace(s, "15626\n", "", 1) })
	testfx.Edit(t, dir, "nvidia-smi__-q_-x.txt", func(s string) string {
		i := strings.Index(s, "<pid>15626</pid>")
		a := strings.LastIndex(s[:i], "<process_info>")
		b := i + strings.Index(s[i:], "</process_info>") + len("</process_info>")
		return s[:a] + s[b:]
	})
	s := list(t, dir)
	if len(s.Jobs) != 1 {
		t.Fatalf("jobs %d", len(s.Jobs))
	}
	var got []string
	for _, r := range s.Jobs[0].Ranks {
		got = append(got, fmt.Sprintf("%d:%d", r.Rank, r.PID))
	}
	if strings.Join(got, " ") != "0:15625 2:15627 3:15628" {
		t.Errorf("ranks %v", got)
	}
	if s.Jobs[0].Key != "launcher 15548" {
		t.Errorf("key %q", s.Jobs[0].Key)
	}
}

// #5: nvidia-smi hung in the driver: List returns the /proc results without GPU data,
// says so, and does not wait.
func TestGPUTimeout(t *testing.T) {
	release := make(chan struct{})
	defer close(release)
	t.Setenv("GPUDX_FIXTURES", fx+"live-sigstop")
	start := time.Now()
	s, err := List(context.Background(), Options{GPUWait: 200 * time.Millisecond, CPUSample: -1, NoProbe: true,
		Node: func(ctx context.Context) (*smi.Node, error) { <-release; return nil, errors.New("released") }})
	if err != nil {
		t.Fatal(err)
	}
	if el := time.Since(start); el > 2*time.Second {
		t.Errorf("List took %s", el)
	}
	if s.GPUTimeout < 200*time.Millisecond || len(s.GPUs) != 0 || len(s.Jobs) != 1 || len(s.Jobs[0].Ranks) != 4 {
		t.Fatalf("timeout %s, %d GPUs, %d jobs", s.GPUTimeout, len(s.GPUs), len(s.Jobs))
	}
	want := "nvidia-smi not answering ("
	if !strings.HasPrefix(strings.Join(s.Notes, "\n"), want) || !strings.Contains(strings.Join(s.Jobs[0].Notes, "\n"), "the driver may be wedged") {
		t.Errorf("notes %q / %q", s.Notes, s.Jobs[0].Notes)
	}
}

// One call in flight: a stuck nvidia-smi is not started again every refresh, and its
// late answer serves the next List.
func TestOneNvidiaSmiInFlight(t *testing.T) {
	var c smiCaller
	var calls atomic.Int32
	release := make(chan struct{})
	fetch := func(ctx context.Context) (*smi.Node, error) {
		calls.Add(1)
		<-release
		return &smi.Node{DriverVersion: "595"}, nil
	}
	for i := 0; i < 2; i++ {
		var late errGPUTimeout
		if _, err := c.call(context.Background(), 30*time.Millisecond, fetch); !errors.As(err, &late) {
			t.Fatalf("call %d: %v", i, err)
		}
	}
	if calls.Load() != 1 {
		t.Errorf("%d calls in flight", calls.Load())
	}
	close(release)
	for i := 0; i < 100 && func() bool { c.mu.Lock(); defer c.mu.Unlock(); return c.done != nil }(); i++ {
		time.Sleep(10 * time.Millisecond)
	}
	if n, err := c.call(context.Background(), time.Second, fetch); err != nil || n.DriverVersion != "595" || calls.Load() != 1 {
		t.Errorf("the late answer: %v %v, %d calls", n, err, calls.Load())
	}
	if _, err := c.call(context.Background(), time.Second, fetch); err != nil || calls.Load() != 2 {
		t.Errorf("then a new call: %v, %d calls", err, calls.Load())
	}
}

// fakeTool puts an executable script named name first on PATH.
func fakeTool(t *testing.T, name, script string) {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, name), []byte("#!/bin/sh\n"+script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", dir+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("GPUDX_FIXTURES", "")
	t.Setenv("GPUDX_RECORD", "")
}

// The real path: a fake nvidia-smi that hangs (and a child that keeps its stdout open).
// The abandoned call ends on its own a moment later; nothing waits for it.
func TestHungNvidiaSmi(t *testing.T) {
	fakeTool(t, "nvidia-smi", "sleep 2 &\nsleep 2\n")
	start := time.Now()
	_, err := new(smiCaller).call(context.Background(), 300*time.Millisecond, smi.Snapshot)
	var late errGPUTimeout
	if !errors.As(err, &late) || time.Since(start) > 2*time.Second {
		t.Errorf("after %s: %v", time.Since(start), err)
	}
}

// #9: a panic while probing an endpoint is an endpoint error, not a crash.
func TestProbePanicIsAnError(t *testing.T) {
	old := parseMetrics
	parseMetrics = func(string) *Metrics { panic("boom") }
	defer func() { parseMetrics = old }()
	s := list(t, fx+"live-sigstop")
	r := s.Jobs[0].Rank(0)
	if e := r.Endpoint(); e == nil || e.Probe == nil || e.Probe.Err != "probe failed: boom" {
		t.Errorf("endpoint %+v", e)
	}
}

// #11: a live view records every refresh over the last; a refresh that read a file fewer
// times must not leave an earlier refresh's later reads, and the clock is the last one's.
func TestRecordingKeepsTheLastRefresh(t *testing.T) {
	rec := t.TempDir()
	src := filepath.Join(t.TempDir(), "stat")
	t.Setenv("GPUDX_FIXTURES", "")
	t.Setenv("GPUDX_RECORD", rec)
	refresh := func(at time.Time, states ...string) {
		r := newProcReader()
		for _, st := range states {
			_ = os.WriteFile(src, []byte(st), 0o644)
			if _, err := r.read(src); err != nil {
				t.Fatal(err)
			}
		}
		r.flush(nil, nil, map[string]bool{src: true})
		runx.ProcRecordClock(at)
	}
	t1 := time.Date(2026, 11, 24, 6, 0, 0, 0, time.UTC)
	refresh(t1, "D", "R", "S")          // with a CPU sample
	refresh(t1.Add(2*time.Second), "T") // a live refresh: one read
	t.Setenv("GPUDX_RECORD", "")
	t.Setenv("GPUDX_FIXTURES", rec)
	r := newProcReader()
	var got []string
	for i := 0; i < 3; i++ {
		b, _ := r.read(src)
		got = append(got, string(b))
	}
	if strings.Join(got, "") != "TTT" {
		t.Errorf("replayed %q: reads of two refreshes mixed", got)
	}
	if now := runx.ProcNow(); !now.Equal(t1.Add(2 * time.Second)) {
		t.Errorf("clock %s", now)
	}
}
