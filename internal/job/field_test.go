package job

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/testfx"
)

// Regression tests from a field test of gpudx job on 4× A100-PCIE-40GB in a Vast
// container (testdata/vast-a100x4/job-*: recorded with GPUDX_RECORD, edited copies where
// the recording lacks what the test needs).

func list(t *testing.T, dir string) *Scan {
	t.Helper()
	t.Setenv("GPUDX_FIXTURES", dir)
	s, err := List(context.Background(), Options{})
	if err != nil {
		t.Fatalf("List: %v (notes %v)", err, s.Notes)
	}
	return s
}

// #8: 8 ranks on 4 GPUs (gloo), every rank also holds 416 MiB on GPU 0 (torch.cuda work
// before set_device), and each holds both its device files 23 times. nvidia-smi's
// memory says which GPU is whose; nothing is inferred, nothing is "not readable".
func TestEightRanksStrayContext(t *testing.T) {
	s := list(t, fx+"job-eight-ranks")
	if len(s.Jobs) != 1 || len(s.Jobs[0].Ranks) != 8 {
		t.Fatalf("jobs %d", len(s.Jobs))
	}
	j := s.Jobs[0]
	for _, r := range j.Ranks {
		if r.GPU == nil || r.GPU.Index != r.Rank%4 {
			t.Errorf("rank %d: GPU %v (%s), want %d", r.Rank, r.GPU, r.GPUSource, r.Rank%4)
			continue
		}
		if r.GPUSource == "LOCAL_RANK" || r.GPUSource == "CUDA_VISIBLE_DEVICES" {
			t.Errorf("rank %d: GPU inferred from %s though nvidia-smi's memory decides", r.Rank, r.GPUSource)
		}
		want := "[0]"
		if r.Rank%4 == 0 {
			want = "[]"
		}
		if got := fmt.Sprint(r.ExtraGPUs); got != want {
			t.Errorf("rank %d: extra GPUs %s, want %s", r.Rank, got, want)
		}
	}
	if len(s.Others) != 0 {
		t.Errorf("the job's own (host) PIDs are listed as other processes: %+v", s.Others)
	}
	notes := strings.Join(j.Notes, "\n")
	if want := "ranks 1-3,5-7 also hold a small context on GPU 0 (416 MiB each): usually torch.cuda work before set_device"; !strings.Contains(notes, want) {
		t.Errorf("notes %q\n  want %q", notes, want)
	}
	if n := j.Rank(5).GPUNote; !strings.Contains(n, "1530 MiB, against 416 MiB on GPU 0") {
		t.Errorf("rank 5's GPU note: %q", n)
	}
	if c := RanksTable(j, nil).Caption; strings.Contains(c, "inferred") {
		t.Errorf("caption %q", c)
	}
}

// rankless adds the process the field test ran to a copy of its recording: a plain
// `python train.py` (PID 31088 in the container) holding /dev/nvidia1 (GPU 0) 20 times;
// nvidia-smi lists it as host PID 217989.
func rankless(t *testing.T, extra ...string) string {
	t.Helper()
	dir := testfx.Copy(t, fx+"job-rankless")
	f := filepath.Join(dir, "files")
	add := func(pid int, comm string, ppid int, devs map[string]int) {
		p := fmt.Sprintf("proc-%d-", pid)
		testfx.Write(t, f, p+"stat", fmt.Sprintf("%d (%s) S %d %d %d 0 -1 4194560 1000 0 0 0 5000 300 0 0 20 0 12 0 105330000 9000000000 300000 18446744073709551615\n", pid, comm, ppid, pid, ppid))
		testfx.Write(t, f, p+"cmdline", comm+"\x00train.py\x00")
		testfx.Write(t, f, p+"environ", "CUDA_VISIBLE_DEVICES=0\x00")
		testfx.Write(t, f, p+"status", "Name:\t"+comm+"\nState:\tS (sleeping)\nUid:\t0\t0\t0\t0\nThreads:\t12\n")
		testfx.Write(t, f, p+"wchan", "do_epoll_wait\n")
		var fds []string
		n := 0
		link := func(target string) {
			testfx.Write(t, f, fmt.Sprintf("%sfd-%d.link", p, n), target+"\n")
			fds = append(fds, fmt.Sprint(n))
			n++
		}
		for _, l := range []string{"/dev/pts/0", "/dev/pts/0", "/dev/pts/0", "/dev/nvidiactl", "/dev/nvidia-uvm"} {
			link(l)
		}
		for dev, c := range devs {
			for i := 0; i < c; i++ {
				link(dev)
			}
		}
		testfx.Write(t, f, p+"fd.dir", strings.Join(fds, "\n")+"\n")
		testfx.Edit(t, f, "proc.dir", func(s string) string { return strings.TrimSpace(s+"\n"+fmt.Sprint(pid)) + "\n" })
	}
	add(31088, "python", 30990, map[string]int{"/dev/nvidia1": 20})
	for _, e := range extra {
		switch e {
		case "nvml": // a monitoring daemon: NVML holds every GPU a few times, no CUDA context
			add(30500, "nv-hostengine", 1, map[string]int{"/dev/nvidia0": 2, "/dev/nvidia1": 2, "/dev/nvidia2": 2, "/dev/nvidia3": 2})
		case "surplus": // another container's process on GPU 2 (minor 0)
			testfx.Edit(t, dir, "nvidia-smi__-q_-x.txt", func(s string) string {
				i := strings.Index(s, `<gpu id="00000000:41:00.0">`)
				j := i + strings.Index(s[i:], "<processes>")
				return s[:j] + "<processes>\n\t\t\t<process_info>\n\t\t\t\t<gpu_instance_id>N/A</gpu_instance_id>\n\t\t\t\t<compute_instance_id>N/A</compute_instance_id>\n\t\t\t\t<pid>299001</pid>\n\t\t\t\t<type>C</type>\n\t\t\t\t<process_name></process_name>\n\t\t\t\t<used_memory>900 MiB</used_memory>\n\t\t\t</process_info>" + strings.Replace(s[j:], "<processes>", "", 1)
			})
		}
	}
	return dir
}

// #4: inside a container nvidia-smi shows host PIDs. The rank-less GPU process is found
// by the device file it holds; its host PID is not "another PID namespace".
func TestRanklessInContainer(t *testing.T) {
	s := list(t, rankless(t))
	if len(s.Jobs) != 1 {
		t.Fatalf("jobs %d, others %+v", len(s.Jobs), s.Others)
	}
	j := s.Jobs[0]
	r := j.Ranks[0]
	if !j.NoRankEnv || len(j.Ranks) != 1 || r.PID != 31088 || r.GPU == nil || r.GPU.Index != 0 || r.GPUSource != "/dev/nvidia1" {
		t.Fatalf("job: norank %v, %d ranks, PID %d, GPU %+v via %s", j.NoRankEnv, len(j.Ranks), r.PID, r.GPU, r.GPUSource)
	}
	if r.HostPID != 217989 || r.GPUMemMiB != 2322 {
		t.Errorf("host PID %d, %v MiB", r.HostPID, r.GPUMemMiB)
	}
	if len(s.Others) != 0 {
		t.Errorf("others %+v", s.Others)
	}
	if p, err := s.Pick(31088); err != nil || p != j {
		t.Errorf("gpudx job 31088: %v", err)
	}
	if p, err := s.Pick(217989); err != nil || p != j {
		t.Errorf("gpudx job <host PID>: %v", err)
	}
}

// Only the surplus of host PIDs is another namespace's; an NVML daemon holding every GPU
// a few times is not a GPU job.
func TestRanklessSurplusAndNVML(t *testing.T) {
	s := list(t, rankless(t, "nvml", "surplus"))
	if len(s.Jobs) != 1 || s.Jobs[0].Ranks[0].PID != 31088 {
		t.Fatalf("jobs: %d", len(s.Jobs))
	}
	if len(s.Others) != 1 || s.Others[0].PID != 299001 || s.Others[0].GPU != 2 || s.Others[0].Visible {
		t.Errorf("others %+v", s.Others)
	}
}

// stall copies the data-loader stall recording (ranks 0-3: 24163-24166, two
// pt_data_worker processes each) with some processes gone and some workers reparented.
func stall(t *testing.T, gone []string, orphans []string, rename bool) string {
	t.Helper()
	dir := testfx.Copy(t, fx+"job-dataloader-stall")
	f := filepath.Join(dir, "files")
	testfx.Edit(t, f, "proc.dir", func(s string) string {
		for _, p := range gone {
			s = regexp.MustCompile(`(?m)^`+p+`\n`).ReplaceAllString(s, "")
		}
		return s
	})
	re := regexp.MustCompile(`^(\d+ \(pt_data_worker\) \w) \d+ `)
	for _, p := range orphans {
		for _, n := range []string{"stat", "stat-2"} {
			if _, err := os.Stat(filepath.Join(f, "proc-"+p+"-"+n)); err == nil {
				testfx.Edit(t, f, "proc-"+p+"-"+n, func(s string) string {
					s = re.ReplaceAllString(s, "$1 1 ")
					if rename {
						s = strings.Replace(s, "(pt_data_worker)", "(python)", 1)
					}
					return s
				})
			}
		}
	}
	return dir
}

// #7: rank 2 died; its two data-loader workers were reparented to PID 1. They are not
// ranks ("6 of 4 ranks"): they are filed under the job, and rank 2 is gone.
func TestOrphanedWorkers(t *testing.T) {
	for _, rename := range []bool{false, true} { // true: an older PyTorch, no pt_data_worker name
		s := list(t, stall(t, []string{"24165"}, []string{"24358", "24366"}, rename))
		if len(s.Jobs) != 1 {
			t.Fatalf("rename %v: %d jobs (a phantom job of workers?)", rename, len(s.Jobs))
		}
		j := s.Jobs[0]
		var ranks []int
		for _, r := range j.Ranks {
			ranks = append(ranks, r.Rank)
		}
		if fmt.Sprint(ranks) != "[0 1 3]" || len(j.Orphans) != 2 || j.Orphans[0].Rank != 2 || j.Orphans[0].PPID != 1 {
			t.Fatalf("rename %v: ranks %v, orphans %+v", rename, ranks, j.Orphans)
		}
		if len(j.Missing) != 1 || j.Missing[0].Rank != 2 {
			t.Errorf("rename %v: missing %+v", rename, j.Missing)
		}
		if notes := strings.Join(j.Notes, "\n"); !strings.Contains(notes, "2 data-loader workers of rank 2 outlived it (PIDs 24358,24366): they hold memory until killed") {
			t.Errorf("rename %v: notes %q", rename, notes)
		}
		if a := Anomalies(j); len(a) == 0 || a[0].Kind != "missing" || a[0].Rank != 2 || !strings.Contains(a[0].Detail, "LOCAL_WORLD_SIZE=4 but only 3") {
			t.Errorf("rename %v: anomalies %+v", rename, a)
		}
		if s.ByPID(24366) != j {
			t.Errorf("rename %v: a worker's PID picks its job", rename)
		}
	}
}

// Every rank and the launcher are gone: what is left is no running job.
func TestLeftoverWorkersAreNoJob(t *testing.T) {
	ranks := []string{"24070", "24163", "24164", "24165", "24166"}
	workers := []string{"24356", "24357", "24358", "24359", "24360", "24361", "24366", "24367"}
	t.Setenv("GPUDX_FIXTURES", stall(t, ranks, workers, false))
	s, err := List(context.Background(), Options{})
	if err != ErrNoJob || len(s.Jobs) != 0 {
		t.Fatalf("err %v, %d jobs", err, len(s.Jobs))
	}
	if len(s.Leftovers) != 8 {
		t.Errorf("leftovers %+v", s.Leftovers)
	}
	if notes := strings.Join(s.Notes, "\n"); !strings.Contains(notes, "8 data-loader workers of a job that no longer runs are left (ranks 0-3, PIDs 24356-24361,24366-24367): they hold memory until killed") {
		t.Errorf("notes %q", notes)
	}
}

// inDriver puts a rank of a recording in D state inside the NVIDIA driver, as seen
// during CUDA init (both CPU-sample reads of its stat, its status and wchan).
func inDriver(t *testing.T, dir, pid string) {
	t.Helper()
	f := filepath.Join(dir, "files")
	re := regexp.MustCompile(`^(` + pid + ` \([^)]*\)) [RSD] `)
	for _, n := range []string{"stat", "stat-2", "task-" + pid + "-stat"} {
		if _, err := os.Stat(filepath.Join(f, "proc-"+pid+"-"+n)); err == nil {
			testfx.Edit(t, f, "proc-"+pid+"-"+n, func(s string) string { return re.ReplaceAllString(s, "$1 D ") })
		}
	}
	testfx.Write(t, f, "proc-"+pid+"-wchan", "os_acquire_rwlock_read\n")
}

// #1 (job side): just after a torchrun restart, rank 2 is in D state inside the driver.
// That is CUDA starting, not storage I/O, and not the odd one out.
func TestDStateInDriverWhileStarting(t *testing.T) {
	dir := testfx.Copy(t, fx+"job-crash-down")
	inDriver(t, dir, "19384")
	s := list(t, dir)
	j := s.Jobs[0]
	r := j.Rank(2)
	if r.State != "D" || !r.InDriver() || !r.Young(j.At) || !r.Blocked() {
		t.Fatalf("rank 2: state %q end %q wchan %q young %v", r.State, r.StateEnd, r.Wchan, r.Young(j.At))
	}
	if c := StateCell(r); c.Text != "D in driver" || c.Severity == report.Bad {
		t.Errorf("state cell %+v", c)
	}
	if !strings.Contains(r.StateMeaning, "inside the NVIDIA driver") || strings.Contains(r.StateMeaning, "storage") {
		t.Errorf("meaning %q", r.StateMeaning)
	}
	anoms := Anomalies(j)
	if odd := Odd(anoms); odd != nil {
		t.Errorf("odd one out while starting: %+v", odd)
	}
	found := false
	for _, a := range anoms {
		found = found || (a.Kind == "starting" && a.Rank == 2 && strings.Contains(a.Text, "CUDA is initialising its GPU"))
	}
	if !found {
		t.Errorf("anomalies %+v", anoms)
	}
}

// #12: the recording kept rank 0's D state only in its first stat read; by the end of the
// CPU sample it ran again. A D state gone within the sample is a moment in the kernel.
func TestDStateGoneWithinTheSample(t *testing.T) {
	dir := testfx.Copy(t, fx+"job-crash-down")
	f := filepath.Join(dir, "files")
	testfx.Edit(t, f, "proc-19381-stat", func(s string) string { return strings.Replace(s, "(python) R ", "(python) D ", 1) })
	s := list(t, dir)
	r := s.Jobs[0].Rank(0)
	if r.State != "D" || r.StateEnd != "R" || r.Blocked() {
		t.Fatalf("rank 0: %q then %q", r.State, r.StateEnd)
	}
	for _, a := range Anomalies(s.Jobs[0]) {
		if a.Rank == 0 && (a.Kind == "io" || a.Kind == "starting") {
			t.Errorf("anomaly for a passing D state: %+v", a)
		}
	}
}

// #9: two jobs; whichever is taken says so.
func TestTwoJobsSayWhich(t *testing.T) {
	dir := testfx.Copy(t, fx+"job-two-jobs")
	f := filepath.Join(dir, "files")
	b, _ := os.ReadFile(filepath.Join(f, "tmp-gpudx-test-logs-jobB.log"))
	testfx.Write(t, f, "tmp-gpudx-test-logs-jobA.log", string(b)) // the recording kept job 2's log only
	t.Setenv("GPUDX_FIXTURES", dir)
	for pick, want := range map[int]string{
		0: "2 jobs run on this node; this is job 1, the one on GPUs 0-1 (launcher PID 6231); gpudx job lists them (--job N picks another)",
		2: "2 jobs run on this node; this is job 2, the one on GPUs 2-3 (launcher PID 6233)",
	} {
		j, err := DiscoverWith(context.Background(), Options{Pick: pick, CPUSample: -1, NoProbe: true})
		if err != nil {
			t.Fatal(err)
		}
		if len(j.Notes) == 0 || !strings.HasPrefix(j.Notes[0], want) {
			t.Errorf("pick %d: notes %q", pick, j.Notes)
		}
		if JobOf(j) == "" {
			t.Errorf("pick %d: no 'job N of 2' in the subtitle", pick)
		}
		doc, err := RankDoc(context.Background(), j, 1, false)
		if err != nil {
			t.Fatal(err)
		}
		var buf bytes.Buffer
		if err := doc.Render("json", &buf); err != nil || !strings.Contains(buf.String(), "2 jobs run on this node") {
			t.Errorf("pick %d: gpudx rank 1 --json does not say which job (%v)", pick, err)
		}
	}
	j, _ := DiscoverWith(context.Background(), Options{CPUSample: -1, NoProbe: true})
	if _, err := RankDoc(context.Background(), j, 3, false); err == nil || !strings.Contains(err.Error(), "--job N") {
		t.Errorf("rank 3 of job 1: %v", err)
	}
}

// #10: a stopped rank's endpoint is not probed (it can't answer; waiting for it slowed
// every refresh by a second).
func TestStoppedRankNotProbed(t *testing.T) {
	s := list(t, fx+"live-sigstop")
	for _, r := range s.Jobs[0].Ranks {
		e := r.Endpoint()
		if e == nil || e.Probe == nil {
			t.Fatalf("rank %d: no endpoint", r.Rank)
		}
		switch {
		case r.State == "T" && e.Probe.Err != "not answering (process stopped)":
			t.Errorf("stopped rank %d: %q", r.Rank, e.Probe.Err)
		case r.State != "T" && !e.Answers():
			t.Errorf("rank %d: %q", r.Rank, e.Probe.Err)
		}
	}
	if ProbeTimeout > 500*1e6 {
		t.Errorf("probe timeout %s", ProbeTimeout)
	}
}

// #2: --json failed with "unsupported value: NaN" (unknown CPU, a metric the trainer
// does not export). Every float of a job, NaN, still encodes; unknown is null.
func TestJSONWithNaN(t *testing.T) {
	var s Scan
	testfx.NaNs(&s)
	b, err := json.Marshal(&s)
	if err != nil {
		t.Fatal(err)
	}
	for _, k := range []string{`"cpu_pct":null`, `"checkpoint_step":null`, `"util_pct":null`, `"power_w":null`} {
		if !bytes.Contains(b, []byte(k)) {
			t.Errorf("no %s in %s", k, b)
		}
	}
	// The real thing: a job whose checkpoint metric is missing, through every renderer.
	t.Setenv("GPUDX_FIXTURES", fx+"job-crash-down")
	j, err := DiscoverWith(context.Background(), Options{})
	if err != nil {
		t.Fatal(err)
	}
	j.Ranks[0].CPU = math.NaN()
	doc := report.New("Ranks")
	doc.Add(Section(j, nil))
	for _, f := range []string{"json", "md", "html", "text"} {
		var buf bytes.Buffer
		if err := doc.Render(f, &buf); err != nil {
			t.Errorf("%s: %v", f, err)
		}
	}
}

// #12: a file read several times in one run is recorded once per read and replayed in
// order (the CPU sample read stat twice; the recording kept the last read, and the D
// state the screen showed was lost).
func TestRecordedReadsReplayInOrder(t *testing.T) {
	rec := t.TempDir()
	src := filepath.Join(t.TempDir(), "stat")
	t.Setenv("GPUDX_FIXTURES", "")
	t.Setenv("GPUDX_RECORD", rec)
	r := newProcReader()
	for _, st := range []string{"D", "R", "S"} {
		if err := os.WriteFile(src, []byte(st), 0o644); err != nil {
			t.Fatal(err)
		}
		if b, err := r.read(src); err != nil || string(b) != st {
			t.Fatalf("live read: %q %v", b, err)
		}
	}
	r.flush(nil, nil, map[string]bool{src: true})
	if !runx.ProcRecording() {
		t.Fatal("not recording")
	}
	t.Setenv("GPUDX_RECORD", "")
	t.Setenv("GPUDX_FIXTURES", rec)
	if runx.ProcLegacyReads() {
		t.Error("a new recording is not a legacy one")
	}
	r = newProcReader()
	var got []string
	for i := 0; i < 4; i++ {
		b, err := r.read(src)
		if err != nil {
			t.Fatal(err)
		}
		got = append(got, string(b))
	}
	if strings.Join(got, "") != "DRSS" { // a fourth read keeps the last value
		t.Errorf("replayed %q", got)
	}
}

// ReadErrorFiles reads torchrun's error files through runx: recorded, then replayed.
func TestErrorFilesRecorded(t *testing.T) {
	run := filepath.Join(t.TempDir(), "torchelastic_x", "none_y")
	for _, d := range []string{"attempt_0/0", "attempt_0/1", "attempt_1/0", "attempt_1/1"} {
		if err := os.MkdirAll(filepath.Join(run, d), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	msg := `{"message": {"message": "RuntimeError: FAULT crash at step 200: simulated application error\nmore", "extraInfo": {"py_callstack": "Traceback ... /home/someone/train.py", "timestamp": "1764000000"}}}`
	if err := os.WriteFile(filepath.Join(run, "attempt_0/1/error.json"), []byte(msg), 0o644); err != nil {
		t.Fatal(err)
	}
	j := &Job{}
	for lr := 0; lr < 2; lr++ {
		j.Ranks = append(j.Ranks, &Rank{Rank: lr, LocalRank: lr, Env: map[string]string{"TORCHELASTIC_ERROR_FILE": filepath.Join(run, "attempt_1", fmt.Sprint(lr), "error.json")}})
	}
	rec := t.TempDir()
	t.Setenv("GPUDX_FIXTURES", "")
	t.Setenv("GPUDX_RECORD", rec)
	check := func(how string) {
		e := ReadErrorFiles(j)
		if e == nil || e.Run != run || e.Attempt != filepath.Join(run, "attempt_1") || len(e.Written) != 1 || len(e.Ranks) != 0 {
			t.Fatalf("%s: %+v", how, e)
		}
		if w := e.Written[0]; w.Path != "attempt_0/1/error.json" || w.Message != "RuntimeError: FAULT crash at step 200: simulated application error" {
			t.Errorf("%s: %+v", how, w)
		}
		if p := e.Pattern("0-1"); p != filepath.Join(run, "attempt_1")+"/{0-1}/error.json" {
			t.Errorf("%s: pattern %s", how, p)
		}
	}
	check("live")
	t.Setenv("GPUDX_RECORD", "")
	t.Setenv("GPUDX_FIXTURES", rec)
	check("replay")
	b, _ := os.ReadFile(runx.LocalPath(filepath.Join(run, "attempt_0/1/error.json")))
	if strings.Contains(string(b), "py_callstack") || strings.Contains(string(b), "someone") {
		t.Errorf("the recording keeps the call stack: %s", b)
	}
}
