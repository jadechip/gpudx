package job

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/jadechip/gpudx/internal/insight"
	"github.com/jadechip/gpudx/internal/report"
)

const fx = "../../testdata/vast-a100x4/"

func TestFilterEnvKeepsOnlyAllowlisted(t *testing.T) {
	env := FilterEnv(strings.Join([]string{
		"RANK=2", "LOCAL_RANK=2", "WORLD_SIZE=4", "NCCL_DEBUG=INFO", "TORCH_NCCL_DUMP_ON_TIMEOUT=1",
		"TORCHELASTIC_RUN_ID=abc", "HOME=/root", "SECRET_TOKEN=hunter2", "AWS_SECRET_ACCESS_KEY=x",
		"NCCL_IB_AUTH_KEY=y", "JUPYTER_TOKEN=z", "PATH=/usr/bin", "CUDA_VISIBLE_DEVICES=0,1",
	}, "\x00"))
	for _, k := range []string{"RANK", "LOCAL_RANK", "WORLD_SIZE", "NCCL_DEBUG", "TORCH_NCCL_DUMP_ON_TIMEOUT", "TORCHELASTIC_RUN_ID", "CUDA_VISIBLE_DEVICES"} {
		if _, ok := env[k]; !ok {
			t.Errorf("%s should be kept", k)
		}
	}
	for _, k := range []string{"HOME", "SECRET_TOKEN", "AWS_SECRET_ACCESS_KEY", "NCCL_IB_AUTH_KEY", "JUPYTER_TOKEN", "PATH"} {
		if _, ok := env[k]; ok {
			t.Errorf("%s must be dropped", k)
		}
	}
}

func TestRedactArgs(t *testing.T) {
	got := RedactArgs([]string{"jupyter", "--NotebookApp.token=abc123", "--port=8888", "--gui-apikey", "s3cr3t", "train.py", "--password=pw"})
	want := []string{"jupyter", "--NotebookApp.token=***", "--port=8888", "--gui-apikey", "***", "train.py", "--password=***"}
	if strings.Join(got, " ") != strings.Join(want, " ") {
		t.Fatalf("got %q", got)
	}
}

func TestParseStatOddComm(t *testing.T) {
	st, ok := parseStat([]byte("15627 (pt (main) 1) T 15548 15535 15535 0 -1 4194304 1 0 0 0 1234 56 0 0 20 0 14 0 72583012 100 333 18446744073709551615"))
	if !ok || st.Comm != "pt (main) 1" || st.State != "T" || st.PPID != 15548 || st.PGID != 15535 || st.Ticks != 1290 || st.Threads != 14 || st.StartTick != 72583012 || st.RSSPages != 333 {
		t.Fatalf("%+v ok=%v", st, ok)
	}
}

func TestParseTCPAndStatus(t *testing.T) {
	b := []byte("  sl  local_address rem_address   st\n  29: 00000000:1F40 00000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 91368717 1\n  30: 030011AC:9AB3 0100007F:1F40 01 0 0 0 0 0 91251535 1\n")
	ls := parseTCP(b)
	if len(ls) != 1 || ls[0].Port != 8000 || ls[0].Addr != "0.0.0.0" || ls[0].Inode != "91368717" {
		t.Fatalf("%+v", ls)
	}
	if hexAddr("030011AC") != "172.17.0.3" || hexAddr("00000000000000000000000001000000") != "::1" {
		t.Errorf("hexAddr: %s %s", hexAddr("030011AC"), hexAddr("00000000000000000000000001000000"))
	}
	s := parseStatus([]byte("Name:\tpython\nThreads:\t14\nSigBlk:\t0000000000000000\nSigCgt:\t0000000180004a02\nVmRSS:\t 1363068 kB\nNSpid:\t15627\n"))
	if s.SigCgt&sigBit(sigUSR1) == 0 || s.Threads != 14 || s.VmRSSKiB != 1363068 {
		t.Fatalf("%+v", s)
	}
}

func TestWchanMeaning(t *testing.T) {
	cases := map[string]string{
		"do_signal_stop":        "stopped by a signal",
		"hrtimer_nanosleep":     "sleeping, e.g. time.sleep",
		"futex_wait_queue":      "waiting on a lock or condition variable",
		"ep_poll":               "waiting in an event loop (epoll)",
		"do_poll.constprop.0":   "waiting in poll()",
		"folio_wait_bit_common": "waiting on disk or network storage I/O",
		"pipe_read":             "reading a pipe",
	}
	for w, want := range cases {
		if got := WchanMeaning(w, "S"); got != want {
			t.Errorf("%s: %q, want %q", w, got, want)
		}
	}
	if WchanMeaning("0", "R") != "on a CPU" {
		t.Error("running thread")
	}
}

func discover(t *testing.T, dir string) *Job {
	t.Helper()
	t.Setenv("GPUDX_FIXTURES", fx+dir)
	j, err := Discover(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	return j
}

// Recorded live on 4x A100 while rank 2 was frozen by SIGSTOP at step 200.
func TestDiscoverSigstop(t *testing.T) {
	j := discover(t, "live-sigstop")
	if len(j.Ranks) != 4 || j.World != 4 || j.LocalWorld != 4 || len(j.Missing) != 0 {
		t.Fatalf("ranks=%d world=%d local=%d missing=%v", len(j.Ranks), j.World, j.LocalWorld, j.Missing)
	}
	if j.Launcher != "torchrun" || j.Agent == nil || j.Agent.PID != 15548 || !strings.Contains(j.Agent.Cmd, "torchrun") || j.RestartCount != 0 || j.MaxRestarts != 3 {
		t.Errorf("launcher=%s agent=%+v restarts=%d/%d", j.Launcher, j.Agent, j.RestartCount, j.MaxRestarts)
	}
	if j.FRPrefix != "/tmp/gpudx-test/lab/state/fr/nccl_trace_rank_" || len(j.FRDumps) != 0 {
		t.Errorf("fr prefix=%q dumps=%v", j.FRPrefix, j.FRDumps)
	}
	for _, r := range j.Ranks {
		// Every rank holds all four /dev/nvidiaN (NCCL peers) but its own one 23 times.
		if r.GPU == nil || r.GPU.Index != r.LocalRank || !strings.HasPrefix(r.GPUSource, "/dev/nvidia") || r.HostPID == 0 {
			t.Errorf("rank %d: gpu=%+v source=%s hostpid=%d", r.Rank, r.GPU, r.GPUSource, r.HostPID)
		}
		if r.Log == nil || r.Log.Path != "/tmp/gpudx-test/lab/logs/20261120-112430-sigstop.log" || !strings.Contains(r.Log.Via, "tee (PID 15549)") {
			t.Errorf("rank %d log = %+v", r.Rank, r.Log)
		}
		if r.Pidfile != "/tmp/trainer-"+itoa(r.LocalRank)+".pid" || !r.SigUSR1 {
			t.Errorf("rank %d pidfile=%q sigusr1=%v", r.Rank, r.Pidfile, r.SigUSR1)
		}
	}
	r2 := j.Rank(2)
	if r2.State != "T" || r2.Wchan != "do_signal_stop" || r2.CPU != 0 || r2.ThreadStates["T"] != r2.Threads {
		t.Errorf("rank 2: state=%s wchan=%s cpu=%v threads=%v", r2.State, r2.Wchan, r2.CPU, r2.ThreadStates)
	}
	if e := r2.Endpoint(); e == nil || e.Port != 8002 || e.Answers() {
		t.Errorf("rank 2's metrics endpoint should be silent: %+v", e)
	}
	if e := j.Rank(0).Endpoint(); e == nil || !e.Answers() || e.Metrics == nil || e.Metrics.LastStep != 199 || e.Metrics.Phase != "backward_allreduce" || e.Metrics.CheckpointStep != 200 {
		t.Errorf("rank 0 endpoint = %+v metrics=%+v", e, e.Metrics)
	}
	if c := j.Rank(0).CPU; math.IsNaN(c) || c < 50 {
		t.Errorf("rank 0 spins on the CPU, got %v", c)
	}
	for _, e := range r2.Endpoints {
		if e.Port == 28028 && (e.Probed || e.Name != "NCCL RAS") {
			t.Errorf("NCCL RAS must not be probed: %+v", e)
		}
	}
	odd := Odd(Anomalies(j))
	if odd == nil || odd.Rank != 2 || odd.Reasons[0].Kind != "stopped" {
		t.Fatalf("odd one out = %+v", odd)
	}
	kinds := map[string]bool{}
	for _, a := range odd.Reasons {
		kinds[a.Kind] = true
	}
	if !kinds["no-answer"] || !kinds["gpu-idle"] || !kinds["cpu-idle"] {
		t.Errorf("reasons = %+v", odd.Reasons)
	}
}

func itoa(i int) string { return string(rune('0' + i)) }

func TestDiscoverDataloaderHang(t *testing.T) {
	j := discover(t, "live-hang_dataloader")
	r2 := j.Rank(2)
	if r2.State != "S" || r2.Wchan != "hrtimer_nanosleep" || r2.GPU == nil || r2.GPU.Activity.Activity != insight.Idle {
		t.Errorf("rank 2: state=%s wchan=%s gpu=%+v", r2.State, r2.Wchan, r2.GPU)
	}
	odd := Odd(Anomalies(j))
	if odd == nil || odd.Rank != 2 || odd.Reasons[0].Kind != "phase" {
		t.Fatalf("odd one out = %+v", odd)
	}
}

func TestNoJob(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", fx+"idle")
	j, err := Discover(context.Background())
	if !errors.Is(err, ErrNoJob) {
		t.Fatalf("err = %v", err)
	}
	if s := Section(j, err); s.Skipped == "" {
		t.Error("section should be skipped")
	}
}

func TestProbeTable(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", fx+"live-sigstop")
	s := Probe(context.Background())
	if s.Skipped != "" || len(s.Tables) != 1 || len(s.Tables[0].Rows) != 4 {
		t.Fatalf("section = %+v", s)
	}
	row := s.Tables[0].Rows[2]
	if row[0].Text != "2 ◀" || row[3].Text != "T stopped" || row[3].Severity != report.Bad || row[7].Severity != report.Bad {
		t.Errorf("rank 2 row = %+v", row)
	}
	if s.Findings[0].Severity != report.Bad || !strings.Contains(s.Findings[0].Title, "rank 2 (PID 15627) is stopped") {
		t.Errorf("first finding = %+v", s.Findings[0])
	}
}

func TestRankDoc(t *testing.T) {
	j := discover(t, "live-sigstop")
	d, err := RankDoc(context.Background(), j, 2, false)
	if err != nil {
		t.Fatal(err)
	}
	out := d.String()
	for _, want := range []string{"rank 2 (PID 15627) is stopped (state T)", "do_signal_stop", "/tmp/trainer-2.pid",
		"fd 1 → pipe → tee (PID 15549) → file", "nccl_trace_rank_2 (not written yet", "step 150 at 11:24:55 UTC",
		"logged every 6.0 s, every 50 steps", "10m00s", "FAULT sigstop at step 200", "stopped: it can't run its SIGUSR1 handler", "kill -CONT 15627"} {
		if !strings.Contains(out, want) {
			t.Errorf("missing %q in:\n%s", want, out)
		}
	}
	if _, err := RankDoc(context.Background(), j, 7, false); err == nil {
		t.Error("rank 7 is not on this node")
	}
}

// --stack in replay reads the recorded faulthandler dump instead of signalling.
func TestStackFromFaulthandler(t *testing.T) {
	j := discover(t, "live-hang_dataloader")
	st := GetStack(context.Background(), j.Rank(2), StackOptions{Signal: true})
	if st.Source != "faulthandler (SIGUSR1)" || st.Summary != "get_batch (trainer.py:166)" || !st.Signal {
		t.Fatalf("stack = %+v", st)
	}
	st0 := GetStack(context.Background(), j.Rank(0), StackOptions{Signal: true})
	if st0.Summary != "synchronize (__init__.py:1281) ← main (trainer.py:295)" {
		t.Errorf("rank 0 stack = %q", st0.Summary)
	}
	// Without --stack nothing is sent.
	if st := GetStack(context.Background(), j.Rank(2), StackOptions{}); st.Source != "" || st.Signal || !strings.Contains(st.Why, "--stack sends it") {
		t.Errorf("no-signal stack = %+v", st)
	}
	// A process without a handler is never signalled.
	r := *j.Rank(2)
	r.SigUSR1 = false
	if st := GetStack(context.Background(), &r, StackOptions{Signal: true}); st.Signal || !strings.Contains(st.Why, "would kill it") {
		t.Errorf("no-handler stack = %+v", st)
	}
}

func TestParsePySpy(t *testing.T) {
	th := ParsePySpy("Process 12092: python -u trainer.py\nPython v3.12.3 (/usr/bin/python3.12)\n\nThread 12092 (idle): \"MainThread\"\n    sleep (time.py:1)\n    get_batch (trainer.py:166)\n    main (trainer.py:269)\nThread 12100 (idle): \"Thread-1\"\n    select (selectors.py:415)\n")
	if len(th) != 2 || th[0].Name != "MainThread" || len(th[0].Frames) != 3 || Summarize(th) != "sleep (time.py:1)" {
		t.Fatalf("%+v %q", th, Summarize(th))
	}
}

func TestReadLog(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", fx+"live-sigstop")
	lf, err := ReadLog("/tmp/gpudx-test/lab/logs/20261120-112430-sigstop.log")
	if err != nil {
		t.Fatal(err)
	}
	r2 := lf.Ranks[2]
	if r2 == nil || r2.LastStep != 150 || r2.Interval != 6*time.Second || r2.StepsPer != 50 || lf.Timeout != 10*time.Minute {
		t.Fatalf("rank 2 = %+v timeout=%v", r2, lf.Timeout)
	}
	if !strings.Contains(r2.Tail[len(r2.Tail)-1], "FAULT sigstop") {
		t.Errorf("tail = %q", r2.Tail)
	}
	if got := r2.LastStepAt.UTC().Format("2006-01-02 15:04:05"); got != time.Now().UTC().Format("2006")+"-11-20 11:24:55" {
		t.Errorf("last step at %s", got)
	}
}

func TestAnchorTime(t *testing.T) {
	ref := time.Date(2026, 11, 20, 0, 5, 0, 0, time.UTC)
	if got := anchorTime(time.Date(0, 1, 1, 23, 59, 0, 0, time.UTC), ref); !got.Equal(time.Date(2026, 11, 19, 23, 59, 0, 0, time.UTC)) {
		t.Errorf("before midnight: %v", got)
	}
	if got := anchorTime(time.Date(0, 1, 1, 0, 4, 0, 0, time.UTC), ref); !got.Equal(time.Date(2026, 11, 20, 0, 4, 0, 0, time.UTC)) {
		t.Errorf("same day: %v", got)
	}
}

// The recorded fixtures must never contain secrets or unrelated processes' environments.
func TestFixturesArePrivate(t *testing.T) {
	for _, d := range []string{"live-sigstop", "live-hang_dataloader", "live-mismatch_collective"} {
		files, _ := filepath.Glob(filepath.Join(fx+d, "files", "proc-*-environ"))
		if len(files) == 0 {
			t.Fatalf("%s: no environ fixtures", d)
		}
		for _, f := range files {
			b, _ := os.ReadFile(f)
			for _, kv := range strings.Split(strings.TrimRight(string(b), "\x00"), "\x00") {
				if k, _, _ := strings.Cut(kv, "="); kv != "" && !AllowedEnv(k) {
					t.Errorf("%s: %s is not allowlisted", f, k)
				}
			}
		}
	}
}
