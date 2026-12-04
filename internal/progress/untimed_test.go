package progress

import (
	"context"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/jadechip/gpudx/internal/logs"
)

// N1 (field test round 2): a trainer that prints "step 0 loss 8191.9", no timestamp and
// no rank. Its steps count, dated by the log's last write; with no cadence to compare
// with, two minutes without a new line is a stall.
func TestStepsWithoutTimestamps(t *testing.T) {
	p := filepath.Join(t.TempDir(), "plain.log")
	var b strings.Builder
	b.WriteString("world=4 backend=nccl\n")
	for i := 0; i <= 50; i += 10 {
		b.WriteString("step " + strconv.Itoa(i) + " loss 8191.9\n")
	}
	if err := os.WriteFile(p, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	written := time.Date(2026, 11, 24, 6, 0, 0, 0, time.UTC)
	if err := os.Chtimes(p, written, written); err != nil {
		t.Fatal(err)
	}
	t.Setenv("GPUDX_FIXTURES", "")
	for now, want := range map[time.Time]string{
		written.Add(5 * time.Second):  "progressing: step 50 at 06:00:00",
		written.Add(10 * time.Minute): "stalled: no step for 10m00s (last: step 50 at 06:00:00, dated by the log's last write",
	} {
		ls, err := logs.Read([]string{p}, nil)
		if err != nil {
			t.Fatal(err)
		}
		rep := Analyze(context.Background(), ls, Options{Now: now})
		if !strings.HasPrefix(rep.VerdictText, want) {
			t.Errorf("now %s: %q, want %q", now.Format("15:04:05"), rep.VerdictText, want)
		}
		if last := rep.Attempts[len(rep.Attempts)-1].Last; last == nil || !last.Estimated || last.Step != 50 {
			t.Errorf("last point %+v", last)
		}
	}
}
