package job

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/jadechip/gpudx/internal/testfx"
)

// Field test, round 2.

// setStart sets a process's start time (clock ticks since boot) in a recording.
func setStart(t *testing.T, files, pid, tick string) {
	t.Helper()
	for _, n := range []string{"stat", "stat-2"} {
		name := "proc-" + pid + "-" + n
		raw, err := os.ReadFile(filepath.Join(files, name))
		if err != nil {
			continue
		}
		b := string(raw)
		i := strings.LastIndexByte(b, ')')
		f := strings.Fields(b[i+1:])
		f[19] = tick // field 22: starttime
		testfx.Write(t, files, name, b[:i+1]+" "+strings.Join(f, " ")+"\n")
	}
}

// N5: jobs are numbered by start time, oldest first, not by GPU: job B (GPUs 2-3) started
// first, so it is job 1, and a job that appears later never takes its number.
func TestJobsNumberedByStartTime(t *testing.T) {
	dir := testfx.Copy(t, fx+"job-two-jobs")
	f := filepath.Join(dir, "files")
	setStart(t, f, "6233", "105255000") // B's launcher started before A's (105255946)
	s := list(t, dir)
	if len(s.Jobs) != 2 || s.Jobs[0].ID != 6233 || s.Jobs[1].ID != 6231 || s.Jobs[0].Index != 1 {
		t.Fatalf("order: %d jobs, %d then %d", len(s.Jobs), s.Jobs[0].ID, s.Jobs[1].ID)
	}
	if !strings.Contains(WhichJob(s.Jobs[0]), "this is job 1, the one on GPUs 2-3 (launcher PID 6233)") {
		t.Errorf("%s", WhichJob(s.Jobs[0]))
	}
	if j, _ := s.Pick(2); j == nil || j.ID != 6231 {
		t.Error("gpudx job 2 is A")
	}
}

// N1: in a live view an untimed step ages from the refresh that first saw it, even when
// a later line (a watchdog report) moves the log's modification time; a new step, or a
// rewritten log, starts over.
func TestUntimedStepFirstSeen(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", "")
	t0 := time.Date(2026, 11, 24, 6, 0, 0, 0, time.UTC)
	p := filepath.Join(t.TempDir(), "train.log")
	steps := []struct {
		size int64
		step int
		est  time.Time
		want time.Time
	}{
		{100, 50, t0, t0},
		{180, 50, t0.Add(40 * time.Second), t0},                       // more lines, no new step
		{200, 60, t0.Add(45 * time.Second), t0.Add(45 * time.Second)}, // a new step
		{20, 60, t0.Add(50 * time.Second), t0.Add(50 * time.Second)},  // rewritten (smaller)
		{40, 60, t0.Add(55 * time.Second), t0.Add(50 * time.Second)},
	}
	for i, s := range steps {
		if got := firstSeen(p, s.size, 0, -1, s.step, s.est); !got.Equal(s.want) {
			t.Errorf("read %d: %s, want %s", i, got.Format("15:04:05"), s.want.Format("15:04:05"))
		}
	}
}

// Round 1 #13: the rate after a stall does not include the stall (2.9 steps/s instead of
// 10 after a minute's freeze).
func TestRecentRateSkipsTheStall(t *testing.T) {
	t0 := time.Date(2026, 11, 24, 6, 0, 0, 0, time.UTC)
	var marks []StepMark
	for i := 0; i < 20; i++ {
		marks = append(marks, StepMark{t0.Add(time.Duration(i) * time.Second), i * 10})
	}
	resumed := t0.Add(80 * time.Second) // a minute without a step
	for i := 0; i < 5; i++ {
		marks = append(marks, StepMark{resumed.Add(time.Duration(i) * time.Second), 200 + i*10})
	}
	if r := RecentRate(marks); r < 9.9 || r > 10.1 {
		t.Errorf("rate %.2f, want 10 (the stall excluded)", r)
	}
	if r := RecentRate(marks[:22]); r != 0 {
		t.Errorf("two marks after the stall: %.2f, want 0 (too early)", r)
	}
	restart := append(append([]StepMark(nil), marks[:10]...), StepMark{t0.Add(11 * time.Second), 0}, StepMark{t0.Add(12 * time.Second), 10}, StepMark{t0.Add(13 * time.Second), 20})
	if r := RecentRate(restart); r < 9.9 || r > 10.1 {
		t.Errorf("after a restart: %.2f", r)
	}
}
