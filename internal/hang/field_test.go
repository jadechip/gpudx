package hang

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/jadechip/gpudx/internal/job"
	"github.com/jadechip/gpudx/internal/testfx"
)

// Regression tests from a field test of gpudx job on 4× A100 (testdata/vast-a100x4/job-*).

// inDriver puts a rank of a recording in D state inside the NVIDIA driver, as CUDA init
// does (the recording of that moment lost it: the recorder kept a later read).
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

func build(t *testing.T, dir string, o job.Options) *Report {
	t.Helper()
	t.Setenv("GPUDX_FIXTURES", dir)
	j, err := job.DiscoverWith(context.Background(), o)
	if err != nil {
		t.Fatal(err)
	}
	rep, err := Build(context.Background(), LiveInputs(j, Inputs{NoHealth: true}))
	if err != nil {
		t.Fatal(err)
	}
	return rep
}

// #1: 3 s after a torchrun restart, rank 2 is in D state inside the NVIDIA driver (CUDA
// init). Not a hang, not storage, no "may never come back; restart the job".
func TestStartingIsNotAHang(t *testing.T) {
	dir := testfx.Copy(t, filepath.Join(a100x4, "job-crash-down"))
	inDriver(t, dir, "19384")
	rep := build(t, dir, job.Options{})
	a := qa(t, rep)
	if !rep.Starting || rep.Stuck != "starting" || rep.Odd != nil {
		t.Fatalf("starting %v, stuck %q, odd %+v", rep.Starting, rep.Stuck, rep.Odd)
	}
	must(t, a["Stuck?"], "starting for 3s (counts as stuck after 2m): CUDA is initialising the GPUs (inside the NVIDIA driver); restart 1, no step logged yet in this attempt")
	must(t, a["Who?"], "nobody")
	must(t, a["Back?"], "nothing to do yet")
	all := strings.Join([]string{a["Stuck?"], a["Who?"], a["Where?"], a["Back?"]}, "\n")
	for _, bad := range []string{"never come back", "storage", "restart the job", "I/O"} {
		if strings.Contains(all, bad) {
			t.Errorf("%q in:\n%s", bad, all)
		}
	}
	if rep.QA[0].Severity == "bad" || rep.QA[1].Severity == "bad" {
		t.Errorf("severities %q %q", rep.QA[0].Severity, rep.QA[1].Severity)
	}
	// As recorded (the D state lost): still starting, no step in this attempt yet.
	rep = build(t, filepath.Join(a100x4, "job-crash-down"), job.Options{})
	if a := qa(t, rep); !rep.Starting || !strings.HasPrefix(a["Stuck?"], "starting for 3s (counts as stuck after 2m): restart 1, no step logged yet") {
		t.Errorf("as recorded: %q", a["Stuck?"])
	}
}

// A rank of a job that steps in this attempt, stuck in D inside the driver: wedged.
func TestStuckInsideTheDriver(t *testing.T) {
	dir := testfx.Copy(t, filepath.Join(a100x4, "job-eight-ranks"))
	inDriver(t, dir, "21168") // rank 3
	rep := build(t, dir, job.Options{})
	a := qa(t, rep)
	if rep.Starting || rep.Odd == nil || rep.Odd.Rank != 3 {
		t.Fatalf("starting %v, odd %+v", rep.Starting, rep.Odd)
	}
	must(t, a["Who?"], "rank 3 (PID 21168, GPU 3): stuck inside the NVIDIA driver (state D)")
	if want := "inside the NVIDIA driver: the GPU or driver is wedged (check gpudx xid / dmesg)"; a["Where?"] != want {
		t.Errorf("Where? %q", a["Where?"])
	}
	must(t, a["Back?"], "check gpudx xid and dmesg first")
	if c := rep.Classes[0]; c.Verdict != "CULPRIT, stuck in the driver" {
		t.Errorf("class %+v", c)
	}
}

// #2: hang --json failed on NaN (unknown CPU, missing metrics).
func TestHangJSONWithNaN(t *testing.T) {
	rep := build(t, filepath.Join(a100x4, "job-crash-down"), job.Options{})
	if _, err := json.Marshal(rep); err != nil {
		t.Fatal(err)
	}
	for _, f := range []string{"json", "md", "html"} {
		var buf bytes.Buffer
		if err := Doc(rep).Render(f, &buf); err != nil {
			t.Errorf("%s: %v", f, err)
		}
	}
	var r Report
	testfx.NaNs(&r)
	r.Job = nil
	if _, err := json.Marshal(&r); err != nil {
		t.Errorf("every float NaN: %v", err)
	}
}

// #9: with two jobs, hang says which one it took.
func TestHangTwoJobsSaysWhich(t *testing.T) {
	dir := testfx.Copy(t, filepath.Join(a100x4, "job-two-jobs"))
	f := filepath.Join(dir, "files")
	b, _ := os.ReadFile(filepath.Join(f, "tmp-gpudx-test-logs-jobB.log"))
	testfx.Write(t, f, "tmp-gpudx-test-logs-jobA.log", string(b)) // the recording kept job 2's log only
	for pick, want := range map[int]string{0: "this is job 1, the one on GPUs 0-1 (launcher PID 6231)", 2: "this is job 2, the one on GPUs 2-3 (launcher PID 6233)"} {
		rep := build(t, dir, job.Options{Pick: pick, CPUSample: -1})
		d := Doc(rep)
		if !strings.Contains(d.Subtitle, " of 2") {
			t.Errorf("pick %d: subtitle %q", pick, d.Subtitle)
		}
		var buf bytes.Buffer
		if err := d.Render("json", &buf); err != nil || !strings.Contains(buf.String(), want) {
			t.Errorf("pick %d: JSON does not say %q (%v)", pick, want, err)
		}
		if out := d.String(); !strings.Contains(out, want) {
			t.Errorf("pick %d: text does not say %q", pick, want)
		}
	}
}
