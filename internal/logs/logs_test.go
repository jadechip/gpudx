package logs

import (
	"bytes"
	"fmt"
	"math/rand"
	"strings"
	"testing"
	"time"

	"github.com/jadechip/gpudx/internal/ui"
)

const fx = "../../testdata/vast-a100x2/logs/"

func mustRead(t *testing.T, paths ...string) []*Log {
	t.Helper()
	ls, err := Read(paths, nil)
	if err != nil {
		t.Fatal(err)
	}
	return ls
}

func events(run *Run, k Kind) []Event {
	var out []Event
	for _, e := range run.Raw {
		if e.Kind == k {
			out = append(out, e)
		}
	}
	return out
}

func rows(run *Run, k Kind) []Event {
	var out []Event
	for _, e := range run.Events {
		if e.Kind == k {
			out = append(out, e)
		}
	}
	return out
}

func hasFinding(run *Run, l ui.Level, sub string) bool {
	for _, f := range run.Findings {
		if f.Level == l && strings.Contains(f.Text+"\n"+f.Detail, sub) {
			return true
		}
	}
	return false
}

func TestTimelineRestartsLog(t *testing.T) {
	inc := Analyze(mustRead(t, fx+"hang-timeout-restarts.log"))
	if len(inc.Runs) != 1 {
		t.Fatalf("runs = %d", len(inc.Runs))
	}
	run := inc.Runs[0]
	if run.World != 2 || len(run.Attempts) != 4 {
		t.Fatalf("world=%d attempts=%d", run.World, len(run.Attempts))
	}
	to := events(run, KindTimeout)
	if len(to) != 1 {
		t.Fatalf("timeouts = %d", len(to))
	}
	if e := to[0]; e.Rank != 0 || e.Seq != 757 || e.Op != "ALLREDUCE" || e.Numel != 1049600 || e.DurMS != 1800005 || e.TimeoutMS != 1800000 ||
		e.Time.Format("15:04:05.000") != "03:52:30.916" || e.LastDone != 756 {
		t.Errorf("timeout = %+v", e)
	}
	ds := events(run, KindDesync)
	if len(ds) != 1 || ds[0].Culprit == nil || *ds[0].Culprit != 1 || ds[0].Seq != 757 || ds[0].LastDone != 756 {
		t.Errorf("desync = %+v", ds)
	}
	if f := events(run, KindFault); len(f) != 1 || f[0].Rank != 1 || f[0].Time.Format("15:04:05") != "03:22:30" {
		t.Errorf("fault = %+v", f)
	}
	var restarts []int
	for _, e := range events(run, KindRestart) {
		restarts = append(restarts, e.Attempt)
	}
	if len(restarts) != 3 || restarts[0] != 1 || restarts[2] != 3 {
		t.Errorf("restarts = %v", restarts)
	}
	stale := rows(run, KindStaleDump)
	if len(stale) != 3 {
		t.Errorf("stale rows = %d", len(stale))
	}
	for _, s := range stale {
		if len(s.Ranks) != 2 || s.Attempt < 1 {
			t.Errorf("stale row = %+v", s)
		}
	}
	hb := events(run, KindHeartbeat)
	if len(hb) < 2 || hb[0].Attempt != 2 || hb[0].Time.Format("15:04:05") != "04:02:37" || hb[len(hb)-1].Time.Format("15:04:05") != "04:10:40" {
		t.Errorf("heartbeat = %+v", hb)
	}
	if f := events(run, KindInitFail); len(f) != 1 || f[0].Rank != 1 || f[0].Attempt != 1 || !strings.Contains(f[0].Detail, "Connection refused") {
		t.Errorf("init fail = %+v", f)
	}
	var resumes []int
	for _, e := range rows(run, KindResume) {
		resumes = append(resumes, *e.Step)
	}
	if fmt.Sprint(resumes) != "[0 200 4800]" {
		t.Errorf("resumes = %v", resumes)
	}
	ex := events(run, KindExit)
	if len(ex) != 4 || ex[0].Rank != 0 || ex[0].Signal != "SIGABRT" || *ex[0].ExitCode != -6 || ex[1].Rank != 1 || *ex[1].ExitCode != 1 {
		t.Errorf("exits = %+v", ex)
	}
	if run.Blamed == nil || run.Blamed.Rank != 0 || run.Blamed.Signal != "SIGABRT" {
		t.Errorf("blamed = %+v", run.Blamed)
	}
	if run.Culprit == nil || *run.Culprit != 1 {
		t.Errorf("culprit = %v", run.Culprit)
	}
	// Transport rows: one per attempt that initialised NCCL fully.
	if tr := rows(run, KindTransport); len(tr) != 3 || !strings.Contains(tr[0].Detail, "ranks 0↔1, 24 channels") {
		t.Errorf("transport rows = %+v", tr)
	}
	// No noise rows.
	for _, e := range run.Events {
		if e.Kind == KindError || (e.Kind == KindNCCLError && len(e.Ranks) == 0) {
			t.Errorf("noise row: %+v", e)
		}
	}
	// Attempt summaries.
	a := run.Attempts
	if !strings.Contains(a[0].Outcome, "watchdog timeout in #757") || !strings.Contains(a[1].Outcome, "NCCL init failed") ||
		!strings.Contains(a[2].Outcome, "heartbeat") || !strings.Contains(a[3].Outcome, "heartbeat") {
		t.Errorf("outcomes: %q | %q | %q | %q", a[0].Outcome, a[1].Outcome, a[2].Outcome, a[3].Outcome)
	}
	if *a[2].Resume != 200 || *a[2].LastStep != 4800 || *a[3].Resume != 4800 || *a[3].LastStep != 9400 || *a[0].LastStep != 250 {
		t.Errorf("steps: %+v", a)
	}
	// Findings.
	if run.Findings[0].Level != ui.Bad || !strings.HasPrefix(run.Findings[0].Text, "Culprit: rank 1 finished #756 but never joined #757") {
		t.Errorf("first finding = %q", run.Findings[0].Text)
	}
	for _, want := range []struct {
		l   ui.Level
		sub string
	}{
		{ui.Warn, "torchrun blamed rank 0 (SIGABRT)"},
		{ui.Warn, "that is the victim, not the culprit"},
		{ui.Warn, "Hang: collective #757 began ≈03:22:30"},
		{ui.Warn, "step 200 at 03:22:25"},
		{ui.Bad, "killed by a stale dump signal"},
		{ui.Bad, "8m00s after its stale signal"},
		{ui.Bad, "restarted the workers 3 times; outcome: job FAILED at 04:10:40"},
		{ui.Warn, "Steps redone after restarts: 50"},
		{ui.Good, "NCCL transport: P2P/CUMEM/read"},
	} {
		if !hasFinding(run, want.l, want.sub) {
			t.Errorf("missing %s finding %q", want.l, want.sub)
		}
	}
	out := capture(func() { RenderIncident(inc, TimelineOpts{Attempt: -1}) })
	for _, want := range []string{"NCCL watchdog timeout", "Restart: attempt 3", "Job FAILED", "Findings"} {
		if !strings.Contains(out, want) {
			t.Errorf("render missing %q", want)
		}
	}
}

func TestStackDumpsLog(t *testing.T) {
	run := Analyze(mustRead(t, fx+"hang-with-stackdumps.log")).Runs[0]
	if len(events(run, KindStack)) != 7 {
		t.Errorf("stack events = %d", len(events(run, KindStack)))
	}
	if !hasFinding(run, ui.Warn, "in application code: thread 0x00007fb463827080 in get_batch (trainer.py:158)") {
		t.Errorf("findings: %+v", run.Findings)
	}
	if run.Culprit == nil || *run.Culprit != 1 {
		t.Errorf("culprit = %v", run.Culprit)
	}
}

func TestRunsAreSplitByAgent(t *testing.T) {
	inc := Analyze(mustRead(t, fx))
	if len(inc.Runs) != 5 {
		var names []string
		for _, r := range inc.Runs {
			names = append(names, strings.Join(r.Files, "+"))
		}
		t.Errorf("runs = %d: %v", len(inc.Runs), names)
	}
}

func TestTransportReports(t *testing.T) {
	cases := []struct {
		file string
		lvl  ui.Level
		sub  string
		fam  string
	}{
		{"transport-p2p.log", ui.Good, "P2P between ranks 0↔1 (24 channels)", "P2P"},
		{"transport-shm.log", ui.Warn, "NCCL_P2P_DISABLE=1", "SHM"},
		{"transport-socket.log", ui.Bad, "TCP sockets between GPUs on the same host", "NET/Socket"},
	}
	for _, c := range cases {
		run := Analyze(mustRead(t, fx+c.file)).Runs[0]
		tr := run.Transport
		if len(tr.Pairs) != 2 || tr.Pairs[0].Family != c.fam || !tr.Pairs[0].SameHost {
			t.Errorf("%s pairs = %+v", c.file, tr.Pairs)
		}
		found := false
		for _, f := range tr.Findings {
			if f.Level == c.lvl && strings.Contains(f.Text+f.Detail, c.sub) {
				found = true
			}
		}
		if !found {
			t.Errorf("%s: no %s finding %q in %+v", c.file, c.lvl, c.sub, tr.Findings)
		}
		_ = capture(func() { RenderTransport(tr) })
	}
}

func TestRanksPlacement(t *testing.T) {
	run := Analyze(mustRead(t, fx+"hang-timeout-restarts.log")).Runs[0]
	rep := Placements(run.Identities)
	if len(rep.Ranks) != 2 {
		t.Fatalf("placements = %+v", rep.Ranks)
	}
	r1 := rep.Ranks[1]
	if r1.Rank != 1 || r1.Host != "d78894b6904f" || !strings.HasPrefix(r1.GPU, "GPU-6161e0f3") || busText(r1.BusID) != "57:00.0" ||
		r1.CudaDev != 1 || len(r1.Attempts) != 4 || len(r1.PIDs) != 4 {
		t.Errorf("rank 1 = %+v", r1)
	}
	if len(rep.Findings) != 1 || rep.Findings[0].Level != ui.Good {
		t.Errorf("findings = %+v", rep.Findings)
	}
	// Two ranks on one GPU is flagged.
	bad := Placements([]Identity{{Rank: 0, Host: "h", BusID: "51000", CudaDev: 0, LocalRank: 0}, {Rank: 1, Host: "h", BusID: "51000", CudaDev: 0, LocalRank: 1}})
	if bad.Findings[0].Level != ui.Bad || !strings.Contains(bad.Findings[0].Text, "share one GPU") {
		t.Errorf("shared GPU findings = %+v", bad.Findings)
	}
}

func TestParseGluedLinesAndPrefixes(t *testing.T) {
	text := strings.Join([]string{
		"host-a:100:100 [0] NCCL INFO [Rank 0] ncclCommInitRankConfig comm 0x1 rank 0 nranks 2 cudaDev 0 nvmlDev 0 busId 51000 commId 0x9 - Init START",
		"host-a:101:101 [1] NCCL INFO [Rank 1] ncclCommInitRankConfig comm 0x2 rank 1 nranks 2 cudaDev 1 nvmlDev 1 busId 57000 commId 0x9 - Init START",
		"03:22:03 [rank 0] process group up (collective timeout 1800s)03:22:03 [rank 1] process group up (collective timeout 1800s)",
		"host-a:101:101 [1] NCCL INFO Trees [0] -1/-1/-1->1->0 [4] -1/-1host-a:100:100 [0] NCCL INFO Channel 11/24 : 0 1",
		"03:22:05 [rank 1] step 200 loss 0.4 step_time 102 ms03:22:05 [rank 0] step 200 loss 0.4 step_time 102 ms",
		"[rank0]:[E1119 03:52:30.916986804 ProcessGroupNCCL.cpp:730] [Rank 0] Watchdog caught collective operation timeout",
		"host-a:101:999 [0] NCCL INFO [Proxy Service] Device 1 CPU core 1",
		"[2026-11-19 03:54:33] host-a:101:101 [1] os/linux.cc:222 NCCL WARN connect returned Connection refused",
		"E1119 03:53:31.749000 1691 torch/distributed/elastic/multiprocessing/api.py:1002] failed (exitcode: -6) local_rank: 0 (pid: 100) of binary: python",
		"23:59:59 [rank 0] late",
		"00:00:01 [rank 0] early next day",
	}, "\n")
	l, err := Parse("t.log", strings.NewReader(text))
	if err != nil {
		t.Fatal(err)
	}
	type want struct {
		prefix string
		rank   int
	}
	var got []want
	for _, ln := range l.Lines {
		p := ln.Raw
		if len(p) > 24 {
			p = p[:24]
		}
		got = append(got, want{p, ln.Rank})
	}
	expect := []want{
		{"host-a:100:100 [0] NCCL ", 0}, {"host-a:101:101 [1] NCCL ", 1},
		{"03:22:03 [rank 0] proces", 0}, {"03:22:03 [rank 1] proces", 1},
		{"host-a:101:101 [1] NCCL ", 1}, {"host-a:100:100 [0] NCCL ", 0},
		{"03:22:05 [rank 1] step 2", 1}, {"03:22:05 [rank 0] step 2", 0},
		{"[rank0]:[E1119 03:52:30.", 0},
		{"host-a:101:999 [0] NCCL ", 1}, // device [0] but pid 101 is rank 1
		{"[2026-11-19 03:54:33] ho", 1},
		{"E1119 03:53:31.749000 16", -1},
		{"23:59:59 [rank 0] late", 0}, {"00:00:01 [rank 0] early ", 0},
	}
	if len(got) != len(expect) {
		t.Fatalf("lines = %d, want %d: %+v", len(got), len(expect), got)
	}
	for i := range expect {
		if got[i] != expect[i] {
			t.Errorf("line %d = %+v, want %+v", i, got[i], expect[i])
		}
	}
	if ln := l.Lines[8]; ln.Level != 'E' || ln.Time.Format("01-02 15:04:05.000") != "11-19 03:52:30.916" {
		t.Errorf("c10 line: level %c time %v", ln.Level, ln.Time)
	}
	if ln := l.Lines[10]; ln.Time.Year() != 2026 || !ln.NCCL || ln.PID != 101 {
		t.Errorf("NCCL WARN line: %+v", ln)
	}
	if !l.Lines[11].Agent {
		t.Error("torchrun line not recognised as agent")
	}
	if a, b := l.Lines[12].Time, l.Lines[13].Time; b.Sub(a) != 2*time.Second {
		t.Errorf("midnight rollover: %v -> %v", a, b)
	}
}

// A generic job: no application markers, a quiet rank 2, torchrun INFO-level restart
// messages and new worker PIDs.
const genericLog = `I1120 10:00:00.000000 500 torch/distributed/run.py:874] starting
h:10:10 [0] NCCL INFO ncclCommInitRankConfig comm 0x1 rank 0 nranks 3 cudaDev 0 nvmlDev 0 busId 1b000 commId 0x1 - Init COMPLETE
h:11:11 [1] NCCL INFO ncclCommInitRankConfig comm 0x2 rank 1 nranks 3 cudaDev 1 nvmlDev 1 busId 1c000 commId 0x1 - Init COMPLETE
h:12:12 [2] NCCL INFO ncclCommInitRankConfig comm 0x3 rank 2 nranks 3 cudaDev 2 nvmlDev 2 busId 1d000 commId 0x1 - Init COMPLETE
[rank0]:[E1120 10:10:00.100000000 ProcessGroupNCCL.cpp:730] [Rank 0] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=42, OpType=ALLGATHER, NumelIn=8, NumelOut=24, Timeout(ms)=600000) ran for 600010 milliseconds before timing out.
[rank1]:[E1120 10:10:00.200000000 ProcessGroupNCCL.cpp:730] [Rank 1] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=42, OpType=ALLGATHER, NumelIn=8, NumelOut=24, Timeout(ms)=600000) ran for 600012 milliseconds before timing out.
E1120 10:11:00.000000 500 torch/distributed/elastic/multiprocessing/api.py:1002] failed (exitcode: -6) local_rank: 1 (pid: 11) of binary: python
I1120 10:11:01.000000 500 torch/distributed/elastic/agent/server/api.py:700] [default] Worker group FAILED. 2/3 attempts left; will restart worker group
h:20:20 [0] NCCL INFO ncclCommInitRankConfig comm 0x4 rank 0 nranks 3 cudaDev 0 nvmlDev 0 busId 1b000 commId 0x2 - Init COMPLETE
h:21:21 [1] NCCL INFO ncclCommInitRankConfig comm 0x5 rank 1 nranks 3 cudaDev 1 nvmlDev 1 busId 1c000 commId 0x2 - Init COMPLETE
h:22:22 [2] NCCL INFO ncclCommInitRankConfig comm 0x6 rank 2 nranks 3 cudaDev 2 nvmlDev 2 busId 1d000 commId 0x2 - Init COMPLETE
I1120 10:30:00.000000 500 torch/distributed/elastic/agent/server/api.py:900] [default] worker group successfully finished. Waiting 300 seconds for other agents to finish.
`

func TestGenericLogQuietCulpritAndRestart(t *testing.T) {
	l, err := Parse("generic.log", strings.NewReader(genericLog))
	if err != nil {
		t.Fatal(err)
	}
	run := Analyze([]*Log{l}).Runs[0]
	if run.World != 3 || len(run.Attempts) != 2 {
		t.Fatalf("world=%d attempts=%d", run.World, len(run.Attempts))
	}
	if run.Culprit == nil || *run.Culprit != 2 {
		t.Errorf("culprit = %v (findings %+v)", run.Culprit, run.Findings)
	}
	if r := rows(run, KindTimeout); len(r) != 1 || len(r[0].Ranks) != 2 {
		t.Errorf("timeout rows = %+v", r)
	}
	rs := events(run, KindRestart)
	if len(rs) != 1 || !strings.Contains(rs[0].Detail, "2/3 attempts left") {
		t.Errorf("restart = %+v", rs)
	}
	if ex := events(run, KindExit); len(ex) != 1 || ex[0].Rank != 1 {
		t.Errorf("exit = %+v", ex)
	}
	if run.Attempts[1].Level != ui.Good || !hasFinding(run, ui.Warn, "outcome: job succeeded") {
		t.Errorf("attempt 1 = %+v, findings %+v", run.Attempts[1], run.Findings)
	}
}

func TestSearchPresetsRanksCounts(t *testing.T) {
	for _, p := range Presets {
		if _, err := BuildPattern("", false, false, []string{p.Name}); err != nil {
			t.Errorf("preset %s: %v", p.Name, err)
		}
	}
	if _, err := BuildPattern("", false, false, []string{"nope"}); err == nil {
		t.Error("unknown preset should fail")
	}
	if _, err := BuildPattern("a(b", false, false, nil); err == nil {
		t.Error("bad regex should fail")
	}
	re, _ := BuildPattern("a(b", true, false, nil)
	if !re.MatchString("xa(b") {
		t.Error("-F should match literally")
	}
	ls := mustRead(t, fx+"hang-timeout-restarts.log")
	re, _ = BuildPattern("", false, false, []string{"stale-signal"})
	hits := Search(ls, SearchOpts{Re: re, Ranks: map[int]bool{1: true}})
	if len(hits[0].Matches) != 8 { // 4 "Observed", 3 "-1", 1 heartbeat kill
		t.Errorf("rank 1 stale-signal matches = %d", len(hits[0].Matches))
	}
	for _, i := range hits[0].Matches {
		if ls[0].Lines[i].Rank != 1 {
			t.Errorf("line %d has rank %d", ls[0].Lines[i].No, ls[0].Lines[i].Rank)
		}
	}
	re, _ = BuildPattern("", false, false, []string{"culprit"})
	hits = Search(ls, SearchOpts{Re: re})
	c := Counts(hits)
	if len(c) != 2 {
		t.Errorf("counts = %+v", c)
	}
	out := capture(func() { RenderMatches(hits, SearchOpts{Re: re, Before: 1}) })
	if !strings.Contains(out, "didn't join collective #757") || !strings.Contains(out, "--") {
		t.Errorf("render:\n%s", out)
	}
	// stdin
	got, err := Read(nil, strings.NewReader("03:00:00 [rank 3] hello\n"))
	if err != nil || got[0].Lines[0].Rank != 3 || got[0].Name != "-" {
		t.Errorf("stdin: %v %+v", err, got)
	}
}

func TestExpand(t *testing.T) {
	files, err := Expand([]string{fx})
	if err != nil || len(files) != 5 {
		t.Errorf("dir: %v %v", files, err)
	}
	files, err = Expand([]string{fx + "transport-*.log"})
	if err != nil || len(files) != 3 {
		t.Errorf("glob: %v %v", files, err)
	}
	if _, err := Expand([]string{fx + "nothing-*.log"}); err == nil {
		t.Error("empty glob should fail")
	}
}

func TestGarbageDoesNotPanic(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	for i := 0; i < 50; i++ {
		b := make([]byte, rng.Intn(4000))
		rng.Read(b)
		l, err := Parse("g", bytes.NewReader(b))
		if err != nil {
			continue
		}
		inc := Analyze([]*Log{l})
		_ = capture(func() { RenderIncident(inc, TimelineOpts{Attempt: -1}) })
	}
	weird := strings.Join([]string{
		strings.Repeat("x", 200000),
		"[rank999999999999999999]: overflow",
		"Channel 00/0 : 0[0] -> ",
		"WorkNCCL(SeqNum=, OpType=",
		"trainer.py FAILED",
		"Root Cause (first observed failure):",
		"  rank      : 3 (local_rank: 3)",
		"  exitcode  : -9 (pid: 1)",
		"Current thread 0xdead (most recent call first):",
		"  File \"x.py\", line 1 in f",
	}, "\n")
	l, err := Parse("w", strings.NewReader(weird))
	if err != nil {
		t.Fatal(err)
	}
	inc := Analyze([]*Log{l})
	if inc.Runs[0].Blamed == nil || inc.Runs[0].Blamed.Rank != 3 || inc.Runs[0].Blamed.Signal != "SIGKILL" {
		t.Errorf("blame = %+v", inc.Runs[0].Blamed)
	}
}

func capture(f func()) string {
	var b bytes.Buffer
	old := ui.Out
	ui.Out = &b
	defer func() { ui.Out = old }()
	f()
	return b.String()
}

func TestScale2048RanksLog(t *testing.T) {
	const world = 2048
	var b strings.Builder
	b.WriteString("I1120 10:00:00.000000 500 torch/distributed/run.py:874] starting\n")
	for r := 0; r < world; r++ {
		host := fmt.Sprintf("node%03d", r/8)
		fmt.Fprintf(&b, "%s:%d:%d [%d] NCCL INFO ncclCommInitRankConfig comm 0x%x rank %d nranks %d cudaDev %d nvmlDev %d busId %x000 commId 0x1 - Init START\n",
			host, 10000+r, 10000+r, r%8, r, r, world, r%8, r%8, 0x18+r%8)
		fmt.Fprintf(&b, "%s:%d:%d [%d] NCCL INFO Channel 00/0 : %d[%d] -> %d[%d] via P2P/CUMEM/read\n", host, 10000+r, 10000+r, r%8, r, r%8, (r+1)%world, (r+1)%8)
	}
	for r := 0; r < world; r++ {
		if r == 7 {
			continue
		}
		fmt.Fprintf(&b, "[rank%d]:[E1120 10:10:%02d.%06d000 ProcessGroupNCCL.cpp:730] [Rank %d] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=99, OpType=ALLREDUCE, NumelIn=1024, NumelOut=1024, Timeout(ms)=600000) ran for 60%04d milliseconds before timing out.\n",
			r, r%20/10, r, r, r%10000)
	}
	start := time.Now()
	l, err := Parse("big.log", strings.NewReader(b.String()))
	if err != nil {
		t.Fatal(err)
	}
	inc := Analyze([]*Log{l})
	if el := time.Since(start); el > 5*time.Second {
		t.Errorf("parse+analyze took %s", el)
	}
	run := inc.Runs[0]
	if run.World != world {
		t.Errorf("world = %d", run.World)
	}
	if r := rows(run, KindTimeout); len(r) != 1 || len(r[0].Ranks) != world-1 {
		t.Errorf("timeout rows = %d", len(r))
	}
	if run.Culprit == nil || *run.Culprit != 7 {
		t.Errorf("culprit = %v", run.Culprit)
	}
	out := capture(func() { RenderIncident(inc, TimelineOpts{Attempt: -1}) })
	if n := strings.Count(out, "\n"); n > 40 {
		t.Errorf("timeline for %d ranks is %d lines:\n%s", world, n, out)
	}
	rep := Placements(run.Identities)
	if len(rep.Ranks) != world || rep.Findings[0].Level != ui.Good {
		t.Errorf("placements = %d, findings %+v", len(rep.Ranks), rep.Findings)
	}
	if out := capture(func() { RenderRanks(rep) }); !strings.Contains(out, "Nodes") || strings.Count(out, "\n") > 300 {
		t.Errorf("ranks output not grouped by node")
	}
	if out := capture(func() { RenderTransport(run.Transport) }); strings.Count(out, "\n") > 40 {
		t.Errorf("transport output not grouped: %d lines", strings.Count(out, "\n"))
	}
}
