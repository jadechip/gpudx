package hang

import (
	"fmt"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/jadechip/gpudx/internal/job"
	"github.com/jadechip/gpudx/internal/testfx"
)

// Field test, round 2.

// N2: attempt 1 hung in NCCL connect: ranks 1 and 3 idle in S while 0 and 2 spin. That
// is no start-up noise: Who? names them while the job is still "starting".
func TestIdleRanksWhileStarting(t *testing.T) {
	dir := testfx.Copy(t, filepath.Join(a100x4, "job-crash-down"))
	f := filepath.Join(dir, "files")
	for _, p := range []string{"19383", "19385"} {
		b := testfx.Read(t, f, "proc-"+p+"-stat")
		b = strings.Replace(b, "(python) R ", "(python) S ", 1)
		testfx.Write(t, f, "proc-"+p+"-stat", b)
		testfx.Write(t, f, "proc-"+p+"-stat-2", b) // no CPU ticks in the sample: 0%
	}
	rep := build(t, dir, job.Options{})
	a := qa(t, rep)
	if !rep.Starting || rep.Odd == nil || fmt.Sprint(rep.Odd.Ranks()) != "[1 3]" {
		t.Fatalf("starting %v, odd %+v", rep.Starting, rep.Odd)
	}
	must(t, a["Stuck?"], "probably: rank 1 uses 0% CPU (state S) while ranks 0,2 use ~")
	must(t, a["Stuck?"], "(starting for 3s (counts as stuck after 2m))")
	must(t, a["Who?"], "ranks 1,3: idle: 0% CPU (state S) while ranks 0,2 use ~")
	must(t, a["Who?"], "ranks 0,2 waiting")
	if rep.QA[1].Severity != "warn" {
		t.Errorf("Who? severity %q", rep.QA[1].Severity)
	}
}

// N2: past the start-up window it is never "starting": an attempt that has not stepped
// in two minutes counts as stuck.
func TestStartingEnds(t *testing.T) {
	dir := testfx.Copy(t, filepath.Join(a100x4, "job-crash-down"))
	f := filepath.Join(dir, "files")
	testfx.Write(t, f, "gpudx-clock", "2026-11-24T06:11:36Z\n") // 3 minutes later...
	olderRanks(t, dir, 3*time.Minute)                           // ...on the same boot
	rep := build(t, dir, job.Options{})
	if a := qa(t, rep); rep.Starting || rep.Stuck != "yes" || !strings.HasPrefix(a["Stuck?"], "yes: no step for 3m") {
		t.Errorf("starting %v, stuck %q: %q", rep.Starting, rep.Stuck, a["Stuck?"])
	}
}

// Round 1 #6: rank 2 stopped (T); the watchdog then ended ranks 0, 1 and 3. The stopped
// survivor is the culprit, and nobody is left waiting.
func TestTeardownKeepsTheStoppedCulprit(t *testing.T) {
	dir := testfx.Copy(t, filepath.Join(a100x4, "live-sigstop"))
	testfx.Edit(t, filepath.Join(dir, "files"), "proc.dir", func(s string) string {
		return regexp.MustCompile(`(?m)^(15625|15626|15628)\n`).ReplaceAllString(s, "")
	})
	rep := build(t, dir, job.Options{})
	a := qa(t, rep)
	if rep.Odd == nil || rep.Odd.Rank != 2 {
		t.Fatalf("odd %+v", rep.Odd)
	}
	must(t, a["Who?"], "rank 2 (PID 15627, GPU 2): process stopped (state T); ranks 0-1,3 already exited")
	if strings.Contains(a["Who?"], "waiting") {
		t.Errorf("Who? says waiting: %q", a["Who?"])
	}
	must(t, a["Back?"], "ranks 0-1,3 already exited, so resuming rank 2 (kill -CONT 15627) won't bring the job back")
	for _, st := range Doc(rep).Steps() {
		if st.Cmd == "gpudx hang --resume" {
			t.Error("suggests --resume with nobody left to resume with")
		}
	}
	for _, an := range rep.Anoms {
		if an.Kind == "missing" && strings.Contains(an.Detail, "will wait") {
			t.Errorf("missing rank detail: %q", an.Detail)
		}
	}
}

// untimedLog replaces a recording's log with a trainer's that prints "step N loss X", no
// timestamp, no rank, last written at written.
func untimedLog(t *testing.T, dir, name string, last int, written time.Time) {
	t.Helper()
	var b strings.Builder
	for i := 0; i <= last; i += 10 {
		fmt.Fprintf(&b, "step %d loss %.1f\n", i, 8191.9/float64(i+1))
	}
	f := filepath.Join(dir, "files")
	testfx.Write(t, f, name, b.String())
	testfx.Write(t, f, name+".stat", fmt.Sprintf("%d %d\n", b.Len(), written.UnixNano()))
}

// olderRanks makes a recording's processes started d earlier (the same boot, a longer
// uptime).
func olderRanks(t *testing.T, dir string, d time.Duration) {
	t.Helper()
	f := filepath.Join(dir, "files")
	up := strings.Fields(testfx.Read(t, f, "proc-uptime"))
	sec, _ := strconv.ParseFloat(up[0], 64)
	testfx.Write(t, f, "proc-uptime", strconv.FormatFloat(sec+d.Seconds(), 'f', 2, 64)+" "+up[1]+"\n")
}

// N1: steps without timestamps count: dated by the log's last write, stuck after two
// minutes without a new one (no cadence to compare with).
func TestStepsWithoutTimestamps(t *testing.T) {
	clock := time.Date(2026, 11, 24, 6, 10, 38, 0, time.UTC)
	for since, want := range map[time.Duration]string{
		time.Second:     "no: last step 230 1s ago",
		3 * time.Minute: "yes: no step for 3m00s; last step 230 at 06:07:38",
	} {
		dir := testfx.Copy(t, filepath.Join(a100x4, "job-eight-ranks"))
		olderRanks(t, dir, 5*time.Minute)
		untimedLog(t, dir, "tmp-gpudx-test-logs-eight.log", 230, clock.Add(-since))
		rep := build(t, dir, job.Options{NoProbe: true}) // the log decides, not the metrics endpoints
		a := qa(t, rep)
		if rep.Starting || !strings.HasPrefix(a["Stuck?"], want) {
			t.Errorf("last write %s ago: starting %v, %q, want %q", since, rep.Starting, a["Stuck?"], want)
		}
		if rep.Progress == nil || !rep.Progress.Estimated || rep.Progress.LastStep != 230 {
			t.Errorf("progress %+v", rep.Progress)
		}
	}
}
