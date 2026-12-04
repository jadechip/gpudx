package jobview

import (
	"math"
	"testing"
	"time"
)

// The live steps/s after a freeze is the rate since the freeze, not averaged with it.
func TestRateAfterStall(t *testing.T) {
	t0 := time.Date(2026, 11, 24, 8, 0, 0, 0, time.UTC)
	var marks []stepMark
	at, step := t0, 0
	for i := 0; i < 10; i++ { // 10 steps/s, one mark per refresh of 1 s
		marks = append(marks, stepMark{at: at, step: step})
		at, step = at.Add(time.Second), step+10
	}
	at = at.Add(time.Minute) // frozen for a minute
	for i := 0; i < 5; i++ {
		marks = append(marks, stepMark{at: at, step: step})
		at, step = at.Add(time.Second), step+10
	}
	if r := recentRate(marks); math.Abs(r-10) > 0.5 {
		t.Errorf("rate after a stall = %.2f steps/s, want ~10 (not averaged with the stall)", r)
	}
	if r := recentRate(marks[:11]); r != 0 {
		t.Errorf("one mark after the stall: rate = %.2f, want 0 (too early to tell)", r)
	}
}
