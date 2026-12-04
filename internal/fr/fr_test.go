package fr

import (
	"bytes"
	"math/rand"
	"strings"
	"testing"
	"time"

	"github.com/jadechip/gpudx/internal/ui"
)

const realDir = "../../testdata/vast-a100x2/fr"

func load(t *testing.T, paths ...string) (*Dump, *Report) {
	t.Helper()
	d, err := Load(paths, "")
	if err != nil {
		t.Fatal(err)
	}
	return d, Analyze(d)
}

func TestRealHangVerdict(t *testing.T) {
	d, rep := load(t, realDir)
	if len(d.Ranks) != 2 || d.Prefix != "nccl_trace_rank_" {
		t.Fatalf("ranks=%d prefix=%q", len(d.Ranks), d.Prefix)
	}
	if rep.Version != "2.10" || rep.CommLib != "2.29.7" {
		t.Errorf("version=%q nccl=%q", rep.Version, rep.CommLib)
	}
	if len(rep.PGs) != 1 {
		t.Fatalf("pgs=%d", len(rep.PGs))
	}
	pg := rep.PGs[0]
	if pg.Name != "0" || pg.Desc != "default_pg" || len(pg.Members) != 2 {
		t.Errorf("pg=%+v", pg)
	}
	c := pg.Culprit
	if c == nil {
		t.Fatal("no culprit")
	}
	if c.Seq != 757 || c.Name != "all_reduce" || c.Numel != 1049600 || c.Dtype != "Float" {
		t.Errorf("culprit op = %+v", c.Op)
	}
	if !equalInts(c.Missing, []int{1}) || !equalInts(c.Joined, []int{0}) || !equalInts(c.Started, []int{0}) {
		t.Errorf("missing=%v joined=%v started=%v", c.Missing, c.Joined, c.Started)
	}
	if len(c.Lag) != 1 || c.Lag[0].LastCompleted != 756 || c.Lag[0].StuckIn != nil {
		t.Errorf("lag=%+v", c.Lag)
	}
	if len(c.QueuedBehind) != 2 || c.QueuedBehind[0].Seq != 758 || c.QueuedBehind[0].Numel != 7347200 ||
		c.QueuedBehind[1].Seq != 759 || c.QueuedBehind[1].Numel != 1049600 {
		t.Errorf("queued behind = %+v", c.QueuedBehind)
	}
	if want := time.Date(2026, 11, 19, 3, 22, 30, 0, time.UTC); c.WaitingSince.Truncate(time.Second) != want {
		t.Errorf("waiting since %v", c.WaitingSince)
	}
	if len(pg.Mismatches) != 0 || pg.Stuck != nil {
		t.Errorf("unexpected mismatches/stuck: %+v %+v", pg.Mismatches, pg.Stuck)
	}
	if len(pg.Classes) != 2 || pg.Classes[0].Role != "culprit" || pg.Classes[1].Role != "victim" || pg.Classes[1].Queued != 2 {
		t.Errorf("classes=%+v %+v", pg.Classes[0], pg.Classes[1])
	}
	if rep.Findings[0].Level != ui.Bad || !strings.Contains(rep.Findings[0].Text, "rank 1 never joined collective #757") {
		t.Errorf("headline = %q", rep.Findings[0].Text)
	}
	// Grid states.
	cases := map[[2]int64]string{{0, 757}: cellStarted, {1, 757}: cellMissing, {0, 758}: cellScheduled, {1, 758}: cellNotYet, {1, 756}: cellCompleted}
	for k, want := range cases {
		if got, _ := pg.CellAt(int(k[0]), k[1]); got != want {
			t.Errorf("cell rank %d seq %d = %q, want %q", k[0], k[1], got, want)
		}
	}
}

func TestRenderReal(t *testing.T) {
	d, rep := load(t, realDir)
	out := capture(func() { Render(d, rep, RenderOpts{}) })
	for _, want := range []string{"Culprit", "#757", "◀ rank 1 missing", "#758", "7,347,200", "culprit", "victim"} {
		if !strings.Contains(out, want) {
			t.Errorf("output missing %q:\n%s", want, out)
		}
	}
	ent := capture(func() { Render(d, rep, RenderOpts{View: ViewEntries, Ranks: []int{0}, Last: 4}) })
	if !strings.Contains(ent, "scheduled") || !strings.Contains(ent, "last 4 of 759 entries") {
		t.Errorf("entries view:\n%s", ent)
	}
}

func TestReprValuesAndDesync(t *testing.T) {
	_, rep := load(t, synthDesync(t))
	pg := rep.PGs[0]
	if !equalInts(pg.Members, []int{0, 1, 2, 3}) {
		t.Errorf("members from repr pg_config = %v", pg.Members)
	}
	if len(pg.Mismatches) != 1 || pg.Mismatches[0].Seq != 11 {
		t.Fatalf("mismatches = %+v", pg.Mismatches)
	}
	odd := pg.Mismatches[0].Variants[1]
	if !equalInts(odd.Ranks, []int{2}) || odd.Name != "all_gather" || odd.Numel != 512 {
		t.Errorf("odd variant = %+v", odd)
	}
	if pg.Stuck == nil || pg.Stuck.Seq != 11 {
		t.Errorf("stuck = %+v", pg.Stuck)
	}
	if !strings.HasPrefix(rep.Findings[0].Text, "Desync: collective #11") {
		t.Errorf("headline = %q", rep.Findings[0].Text)
	}
}

func TestNoDumpIsLikelyCulprit(t *testing.T) {
	_, rep := load(t, synthNoDump(t))
	pg := rep.PGs[0]
	if !equalInts(pg.NoDump, []int{2}) {
		t.Fatalf("no dump = %v", pg.NoDump)
	}
	if !strings.Contains(rep.Findings[0].Text, "Likely culprit: rank 2 wrote no dump") {
		t.Errorf("headline = %q", rep.Findings[0].Text)
	}
}

func TestMultiPG(t *testing.T) {
	_, rep := load(t, synthMultiPG(t))
	if len(rep.PGs) != 3 {
		t.Fatalf("pgs = %d", len(rep.PGs))
	}
	var bad *PGReport
	for _, pg := range rep.PGs {
		if pg.Culprit != nil {
			bad = pg
		} else if !pg.InSync {
			t.Errorf("pg %s should be in sync", pg.Label())
		}
	}
	if bad == nil || bad.Desc != "tp_group_1" || !equalInts(bad.Culprit.Missing, []int{3}) || bad.Culprit.Seq != 49 {
		t.Fatalf("culprit pg = %+v", bad)
	}
	if len(bad.Culprit.QueuedBehind) != 1 || bad.Culprit.QueuedBehind[0].Name != "reduce_scatter" {
		t.Errorf("queued = %+v", bad.Culprit.QueuedBehind)
	}
	f := FilterPG(rep, "tp_group_1")
	if len(f.PGs) != 1 || len(f.Findings) != 2 {
		t.Errorf("filter: %d pgs %d findings", len(f.PGs), len(f.Findings))
	}
}

// synthetic builds an in-memory job: lag maps a rank to (last enqueued, last completed);
// every other rank enqueued n and completed comp.
func synthetic(world, n int, comp0 int64, lag map[int][2]int64) *Dump {
	d := &Dump{Ranks: map[int]*RankDump{}}
	ranks := make([]int, world)
	for i := range ranks {
		ranks[i] = i
	}
	for r := 0; r < world; r++ {
		enq, comp := int64(n), comp0
		if l, ok := lag[r]; ok {
			enq, comp = l[0], l[1]
		}
		rd := &RankDump{Rank: r, Version: "2.10", PGs: map[string]PG{"0": {Name: "0", Desc: "default_pg", Ranks: ranks}},
			Status: map[string]PGStatus{"0": {LastEnqueued: enq, LastStarted: comp + 1, LastCompleted: comp}}}
		first := int64(n - 200)
		rd.Entries = make([]Entry, 0, 210)
		for s := first; s <= enq; s++ {
			st := "completed"
			switch {
			case s == comp+1:
				st = "started"
			case s > comp+1:
				st = "scheduled"
			}
			size := int64(1 << 20)
			if s%3 == 0 {
				size = 7 << 20
			}
			rd.Entries = append(rd.Entries, Entry{RecordID: s, PGName: "0", PGDesc: "default_pg", Seq: s, Op: "all_reduce",
				InSizes: [][]int64{{size}}, InDtypes: []string{"BFloat16"}, State: st, Created: 1_795_000_000_000_000_000 + s*1000})
		}
		d.Ranks[r] = rd
	}
	return d
}

func TestScale2048Ranks(t *testing.T) {
	const world, n = 2048, 1000
	d := synthetic(world, n, 996, map[int][2]int64{7: {996, 996}, 1500: {998, 996}})
	start := time.Now()
	rep := Analyze(d)
	if el := time.Since(start); el > 3*time.Second {
		t.Errorf("Analyze took %s for %d ranks", el, world)
	}
	pg := rep.PGs[0]
	if pg.Culprit == nil || pg.Culprit.Seq != 997 || !equalInts(pg.Culprit.Missing, []int{7}) {
		t.Fatalf("culprit = %+v", pg.Culprit)
	}
	if !equalInts(pg.Culprit.Behind, []int{1500}) {
		t.Errorf("behind = %v", pg.Culprit.Behind)
	}
	if len(pg.Classes) != 3 || pg.Classes[0].Role != "culprit" || pg.Classes[1].Role != "behind" || len(pg.Classes[2].Ranks) != 2046 {
		t.Errorf("classes: %d", len(pg.Classes))
	}
	if len(pg.Culprit.Started) != 2047 || len(pg.Culprit.QueuedBehind) != 3 {
		t.Errorf("started=%d queued=%d", len(pg.Culprit.Started), len(pg.Culprit.QueuedBehind))
	}
	start = time.Now()
	out := capture(func() { Render(d, rep, RenderOpts{}) })
	if el := time.Since(start); el > 2*time.Second {
		t.Errorf("Render took %s", el)
	}
	lines := strings.Count(out, "\n")
	if lines > 60 {
		t.Errorf("output for 2048 ranks is %d lines (want a compact report):\n%s", lines, out)
	}
	for _, want := range []string{"0-6,8-1499,1501-2047", "columns are rank classes", "rank 7 never joined collective #997"} {
		if !strings.Contains(out, want) {
			t.Errorf("missing %q in:\n%s", want, out)
		}
	}
}

func TestPyLiteral(t *testing.T) {
	cases := map[string]any{
		"'nccl:all_reduce'": "nccl:all_reduce",
		`"a\'b"`:            "a'b",
		"756":               int64(756),
		"-1":                int64(-1),
		"2.5":               2.5,
		"True":              true,
		"None":              nil,
	}
	for in, want := range cases {
		got, err := parsePyLiteral(in)
		if err != nil || got != want {
			t.Errorf("%s -> %#v, %v (want %#v)", in, got, err, want)
		}
	}
	v, err := parsePyLiteral("[[1049600], (2, 3), {'a': [True, None]}]")
	if err != nil {
		t.Fatal(err)
	}
	l := v.([]any)
	if len(l) != 3 || l[0].([]any)[0] != int64(1049600) || l[2].(map[string]any)["a"].([]any)[0] != true {
		t.Errorf("nested = %#v", v)
	}
	for _, bad := range []string{"nccl:all_reduce", "[1, 2", "'open", "{1 2}", strings.Repeat("[", 200)} {
		if _, err := parsePyLiteral(bad); err == nil {
			t.Errorf("%q should fail", bad)
		}
	}
	m := map[string]any{"v": "2.10", "q": "'completed'", "n": "'756'", "s": "[[3, 4]]"}
	if getStr(m, "v") != "2.10" || getStr(m, "q") != "completed" {
		t.Errorf("getStr: %q %q", getStr(m, "v"), getStr(m, "q"))
	}
	if getInt(m, "n", 0) != 756 || numel(getSizes(m, "s")) != 12 {
		t.Errorf("getInt/getSizes: %d %v", getInt(m, "n", 0), getSizes(m, "s"))
	}
}

func TestGarbageDoesNotPanic(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for i := 0; i < 300; i++ {
		b := make([]byte, rng.Intn(400))
		rng.Read(b)
		if i%3 == 0 && len(b) > 2 {
			b[0], b[1] = 0x80, 0x02 // looks like a pickle header
		}
		_, _ = Parse(bytes.NewReader(b))
	}
	if _, err := Parse(strings.NewReader(`{"entries": [{"collective_seq_id": "x", "input_sizes": 5}], "pg_status": 3}`)); err != nil {
		t.Errorf("odd JSON should still parse: %v", err)
	}
	Analyze(&Dump{Ranks: map[int]*RankDump{0: {Rank: 0}}})
}

func TestLoadPrefixAndErrors(t *testing.T) {
	d, err := Load([]string{realDir + "/nccl_trace_rank_1"}, "nccl_trace_rank_")
	if err != nil || d.Ranks[1] == nil {
		t.Fatalf("load one file: %v", err)
	}
	if _, err := Load([]string{"../../testdata/vast-a100x2/logs"}, ""); err == nil {
		t.Error("log dir should not load as FR dumps")
	}
	if _, err := Load([]string{"/does/not/exist"}, ""); err == nil {
		t.Error("missing path should fail")
	}
}

func TestParseRanks(t *testing.T) {
	got, err := ParseRanks("3, 0-2,2")
	if err != nil || !equalInts(got, []int{0, 1, 2, 3}) {
		t.Errorf("got %v %v", got, err)
	}
	for _, bad := range []string{"a", "5-2", "-1"} {
		if _, err := ParseRanks(bad); err == nil {
			t.Errorf("%q should fail", bad)
		}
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

func equalInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
