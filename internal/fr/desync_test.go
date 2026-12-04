package fr

import (
	"fmt"
	"path/filepath"
	"strings"
	"testing"
)

// The real mismatch_collective drill on 4x A100: rank 1 issued an extra 7-element
// all_reduce at #3157, shifting its sequence by one. Rank 1 is the culprit; "ranks 0,2,3
// never joined #3160" is a consequence, not the verdict.
func TestRealMismatchDesync(t *testing.T) {
	_, rep := load(t, "../../testdata/vast-a100x4/fr-mismatch")
	pg := rep.PGs[0]
	d := pg.Desync
	if d == nil {
		t.Fatalf("no desync; culprit=%+v", pg.Culprit)
	}
	if d.Seq != 3157 || !equalInts(d.Culprits, []int{1}) || !equalInts(d.Others, []int{0, 2, 3}) || d.Ambiguous {
		t.Fatalf("desync = %+v", d)
	}
	if d.Odd.Numel != 7 || d.Majority.Numel != 1049600 || d.Shift != 1 {
		t.Errorf("odd=%d majority=%d shift=%d", d.Odd.Numel, d.Majority.Numel, d.Shift)
	}
	if pg.Culprit != nil || d.Consequence == nil || d.Consequence.Seq != 3160 || !equalInts(d.Consequence.Missing, []int{0, 2, 3}) {
		t.Errorf("the missing-at-#3160 analysis should be a consequence: culprit=%+v consequence=%+v", pg.Culprit, d.Consequence)
	}
	if pg.Classes[0].Role != "culprit" || !equalInts(pg.Classes[0].Ranks, []int{1}) || pg.Classes[1].Role != "victim" {
		t.Errorf("classes = %+v %+v", pg.Classes[0], pg.Classes[1])
	}
	h := rep.Findings[0].Text
	want := "rank 1 called all_reduce of 7 elems (28 B); the others all_reduce of 1,049,600 elems (4.0 MiB)"
	if !strings.HasPrefix(h, "Desync: collective #3157") || !strings.Contains(h, want) {
		t.Errorf("headline = %q", h)
	}
	var hints, desyncs int
	for _, f := range rep.Findings {
		if strings.Contains(f.Text, "never joined") || strings.HasPrefix(f.Text, "Culprit: 3 ranks") {
			t.Errorf("backwards verdict still present: %q", f.Text)
		}
		if strings.HasPrefix(f.Text, "Desync") {
			desyncs++
		}
		if f.Hint != "" {
			hints++
		}
	}
	if desyncs != 1 || hints != 1 {
		t.Errorf("want one desync finding and one hint, got %d and %d: %+v", desyncs, hints, rep.Findings)
	}
	if !strings.Contains(rep.Findings[1].Text, "Victims: 3 ranks (0,2-3) started #3157") {
		t.Errorf("victims = %q", rep.Findings[1].Text)
	}
	if c, _ := pg.CellAt(0, 3160); c != cellNotYet {
		t.Errorf("rank 0 at #3160 should be 'not reached' (shifted), got %q", c)
	}
}

// With two ranks there is no majority: say so instead of guessing.
func TestTwoRankDesyncIsAmbiguous(t *testing.T) {
	dir := t.TempDir()
	for r := 0; r < 2; r++ {
		var es []synthEntry
		for s := int64(1); s <= 10; s++ {
			es = append(es, synthEntry{seq: s, op: "all_reduce", numel: 1024, state: "completed"})
		}
		if r == 1 {
			es = append(es, synthEntry{seq: 11, op: "all_gather", numel: 512, state: "started"})
		} else {
			es = append(es, synthEntry{seq: 11, op: "all_reduce", numel: 1024, state: "started"})
		}
		writeDump(t, filepath.Join(dir, fmt.Sprintf("nccl_trace_rank_%d", r)), []synthPG{{"0", "default_pg", []int{0, 1}, [3]int64{11, 11, 10}}}, es, false)
	}
	_, rep := load(t, dir)
	d := rep.PGs[0].Desync
	if d == nil || !d.Ambiguous || !equalInts(d.Suspects, []int{0, 1}) || len(d.Culprits) != 0 {
		t.Fatalf("desync = %+v", d)
	}
	if !strings.Contains(rep.Findings[0].Text, "rank 0 all_reduce of 1,024 elems (4.0 KiB) vs rank 1 all_gather of 512 elems (2.0 KiB)") ||
		!strings.Contains(rep.Findings[0].Detail, "can't tell which side") {
		t.Errorf("finding = %+v", rep.Findings[0])
	}
	for _, c := range rep.PGs[0].Classes {
		if c.Role != "suspect" {
			t.Errorf("class %v role = %q, want suspect", c.Ranks, c.Role)
		}
	}
}

// A mismatch that completed everywhere did not stop progress: warn, don't blame.
func TestCompletedMismatchIsNotTheCulprit(t *testing.T) {
	dir := t.TempDir()
	for r := 0; r < 4; r++ {
		var es []synthEntry
		for s := int64(1); s <= 10; s++ {
			n := int64(1024)
			if s == 5 && r == 3 {
				n = 1000
			}
			es = append(es, synthEntry{seq: s, op: "all_reduce", numel: n, state: "completed"})
		}
		writeDump(t, filepath.Join(dir, fmt.Sprintf("nccl_trace_rank_%d", r)), []synthPG{{"0", "default_pg", []int{0, 1, 2, 3}, [3]int64{10, 10, 10}}}, es, false)
	}
	_, rep := load(t, dir)
	pg := rep.PGs[0]
	if pg.Desync != nil || !pg.InSync {
		t.Fatalf("desync=%+v insync=%v", pg.Desync, pg.InSync)
	}
	if !strings.Contains(rep.Findings[0].Text, "Collective #5 differed across ranks but completed: rank 3") {
		t.Errorf("findings = %+v", rep.Findings)
	}
}
