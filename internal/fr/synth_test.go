package fr

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// A tiny pickle (protocol 2) writer so tests can build Flight Recorder dumps on the fly,
// the same way testdata/synthetic/fr/gen.py does with Python.

type kv struct {
	k string
	v any
}

type pdict []kv   // ordered dict
type ptuple []any // tuple

func pickleBytes(v any) []byte {
	var b bytes.Buffer
	b.Write([]byte{0x80, 0x02})
	writePickle(&b, v)
	b.WriteByte('.')
	return b.Bytes()
}

func writePickle(b *bytes.Buffer, v any) {
	switch x := v.(type) {
	case nil:
		b.WriteByte('N')
	case bool:
		if x {
			b.WriteByte(0x88)
		} else {
			b.WriteByte(0x89)
		}
	case int:
		writePickle(b, int64(x))
	case int64:
		if x >= math.MinInt32 && x <= math.MaxInt32 {
			b.WriteByte('J')
			_ = binary.Write(b, binary.LittleEndian, int32(x))
			return
		}
		// LONG1: 8-byte little-endian two's complement.
		n := make([]byte, 8)
		binary.LittleEndian.PutUint64(n, uint64(x))
		b.WriteByte(0x8a)
		b.WriteByte(8)
		b.Write(n)
	case float64:
		b.WriteByte('G')
		_ = binary.Write(b, binary.BigEndian, x)
	case string:
		b.WriteByte('X')
		_ = binary.Write(b, binary.LittleEndian, uint32(len(x)))
		b.WriteString(x)
	case []any:
		b.WriteByte(']')
		if len(x) > 0 {
			b.WriteByte('(')
			for _, e := range x {
				writePickle(b, e)
			}
			b.WriteByte('e')
		}
	case ptuple:
		b.WriteByte('(')
		for _, e := range x {
			writePickle(b, e)
		}
		b.WriteByte('t')
	case pdict:
		b.WriteByte('}')
		if len(x) > 0 {
			b.WriteByte('(')
			for _, e := range x {
				writePickle(b, e.k)
				writePickle(b, e.v)
			}
			b.WriteByte('u')
		}
	default:
		panic(fmt.Sprintf("writePickle: %T", v))
	}
}

// pyRepr renders v like Python's repr(), for dumps that store values as strings.
func pyRepr(v any) string {
	switch x := v.(type) {
	case nil:
		return "None"
	case bool:
		if x {
			return "True"
		}
		return "False"
	case int, int64:
		return fmt.Sprint(x)
	case float64:
		return fmt.Sprint(x)
	case string:
		return "'" + x + "'"
	case []any:
		s := "["
		for i, e := range x {
			if i > 0 {
				s += ", "
			}
			s += pyRepr(e)
		}
		return s + "]"
	case ptuple:
		s := "("
		for i, e := range x {
			if i > 0 {
				s += ", "
			}
			s += pyRepr(e)
		}
		return s + ")"
	case pdict:
		s := "{"
		for i, e := range x {
			if i > 0 {
				s += ", "
			}
			s += pyRepr(e.k) + ": " + pyRepr(e.v)
		}
		return s + "}"
	}
	return fmt.Sprint(v)
}

const t0 = int64(1_795_000_000_000_000_000)

type synthEntry struct {
	seq    int64
	op     string
	numel  int64
	state  string
	pgName string
	pgDesc string
	dtype  string
	rec    int64
}

func (e synthEntry) dict(repr bool) pdict {
	started := any(nil)
	if e.state != "scheduled" {
		started = t0 + e.seq*1_000_000 + 10
	}
	completed := any(nil)
	if e.state == "completed" {
		completed = t0 + e.seq*1_000_000 + 500
	}
	d := pdict{
		{"record_id", e.rec}, {"pg_id", int64(0)}, {"process_group", ptuple{e.pgName, e.pgDesc}},
		{"collective_seq_id", e.seq}, {"p2p_seq_id", int64(0)}, {"op_id", e.seq},
		{"profiling_name", "nccl:" + e.op}, {"time_created_ns", t0 + e.seq*1_000_000},
		{"input_sizes", []any{[]any{e.numel}}}, {"input_dtypes", []any{e.dtype}},
		{"output_sizes", []any{[]any{e.numel}}}, {"output_dtypes", []any{e.dtype}},
		{"state", e.state}, {"time_discovered_started_ns", started}, {"time_discovered_completed_ns", completed},
		{"retired", e.state == "completed"}, {"timeout_ms", int64(600000)}, {"is_p2p", false},
		{"frames", []any{pdict{{"name", "train_step"}, {"filename", "/work/train.py"}, {"line", int64(120)}}}},
		{"thread_name", "pt_autograd_0"}, {"thread_id", "1407"},
	}
	if repr {
		for i := range d {
			d[i].v = pyRepr(d[i].v)
		}
	}
	return d
}

type synthPG struct {
	name, desc string
	ranks      []int
	status     [3]int64
}

func writeDump(t *testing.T, path string, pgs []synthPG, entries []synthEntry, repr bool) {
	t.Helper()
	cfg, st := pdict{}, pdict{}
	for _, pg := range pgs {
		var rs any
		l := []any{}
		for _, r := range pg.ranks {
			l = append(l, int64(r))
		}
		rs = l
		if repr {
			rs = pyRepr(l)
		}
		cfg = append(cfg, kv{pg.name, pdict{{"name", pg.name}, {"desc", pg.desc}, {"ranks", rs}}})
		st = append(st, kv{pg.name, pdict{{"last_enqueued_collective", pg.status[0]}, {"last_started_collective", pg.status[1]}, {"last_completed_collective", pg.status[2]}}})
	}
	es := []any{}
	for _, e := range entries {
		if e.dtype == "" {
			e.dtype = "Float"
		}
		if e.pgName == "" {
			e.pgName, e.pgDesc = "0", "default_pg"
		}
		if e.rec == 0 {
			e.rec = e.seq - 1
		}
		es = append(es, e.dict(repr))
	}
	top := pdict{{"version", "2.10"}, {"pg_config", cfg}, {"comm_lib_version", "2.21.5"}, {"pg_status", st}, {"entries", es}}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, pickleBytes(top), 0o644); err != nil {
		t.Fatal(err)
	}
}

// synthDesync: 4 ranks, repr-string values; at #11 rank 2 calls all_gather, others all_reduce.
func synthDesync(t *testing.T) string {
	dir := t.TempDir()
	for r := 0; r < 4; r++ {
		var es []synthEntry
		for s := int64(1); s <= 10; s++ {
			es = append(es, synthEntry{seq: s, op: "all_reduce", numel: 1024, state: "completed"})
		}
		if r == 2 {
			es = append(es, synthEntry{seq: 11, op: "all_gather", numel: 512, state: "started"})
		} else {
			es = append(es, synthEntry{seq: 11, op: "all_reduce", numel: 1024, state: "started"})
		}
		writeDump(t, filepath.Join(dir, fmt.Sprintf("nccl_trace_rank_%d", r)), []synthPG{{"0", "default_pg", []int{0, 1, 2, 3}, [3]int64{11, 11, 10}}}, es, true)
	}
	return dir
}

// synthNoDump: pg_config lists 0-3 but rank 2 wrote no dump; the others are stuck in #20.
func synthNoDump(t *testing.T) string {
	dir := t.TempDir()
	for _, r := range []int{0, 1, 3} {
		var es []synthEntry
		for s := int64(1); s < 20; s++ {
			es = append(es, synthEntry{seq: s, op: "all_reduce", numel: 4096, state: "completed"})
		}
		es = append(es, synthEntry{seq: 20, op: "all_reduce", numel: 4096, state: "started"})
		writeDump(t, filepath.Join(dir, fmt.Sprintf("nccl_trace_rank_%d", r)), []synthPG{{"0", "default_pg", []int{0, 1, 2, 3}, [3]int64{20, 20, 19}}}, es, false)
	}
	return dir
}

// synthMultiPG: default_pg and tp_group_0 in sync; in tp_group_1 rank 3 never joined #49.
func synthMultiPG(t *testing.T) string {
	dir := t.TempDir()
	for r := 0; r < 4; r++ {
		var es []synthEntry
		rec := int64(1)
		add := func(e synthEntry) {
			e.rec = rec
			rec++
			es = append(es, e)
		}
		for s := int64(1); s <= 30; s++ {
			add(synthEntry{seq: s, op: "broadcast", numel: 8, state: "completed", dtype: "Long"})
		}
		pgs := []synthPG{{"0", "default_pg", []int{0, 1, 2, 3}, [3]int64{30, 30, 30}}}
		if r < 2 {
			for s := int64(1); s <= 50; s++ {
				add(synthEntry{seq: s, op: "all_reduce", numel: 65536, state: "completed", pgName: "1", pgDesc: "tp_group_0", dtype: "BFloat16"})
			}
			pgs = append(pgs, synthPG{"1", "tp_group_0", []int{0, 1}, [3]int64{50, 50, 50}}, synthPG{"2", "tp_group_1", []int{2, 3}, [3]int64{-1, -1, -1}})
		} else {
			last := int64(49)
			if r == 3 {
				last = 48
			}
			for s := int64(1); s <= last; s++ {
				st := "completed"
				if r == 2 && s == 49 {
					st = "started"
				}
				add(synthEntry{seq: s, op: "all_reduce", numel: 65536, state: st, pgName: "2", pgDesc: "tp_group_1", dtype: "BFloat16"})
			}
			status := [3]int64{48, 48, 48}
			if r == 2 {
				add(synthEntry{seq: 50, op: "reduce_scatter", numel: 131072, state: "scheduled", pgName: "2", pgDesc: "tp_group_1", dtype: "BFloat16"})
				status = [3]int64{50, 49, 48}
			}
			pgs = append(pgs, synthPG{"1", "tp_group_0", []int{0, 1}, [3]int64{-1, -1, -1}}, synthPG{"2", "tp_group_1", []int{2, 3}, status})
		}
		// pg_status only for groups the rank belongs to.
		var mine []synthPG
		for _, pg := range pgs {
			for _, m := range pg.ranks {
				if m == r {
					mine = append(mine, pg)
				}
			}
		}
		writeDump(t, filepath.Join(dir, fmt.Sprintf("nccl_trace_rank_%d", r)), mine, es, false)
	}
	return dir
}

func TestPickleWriterRoundTrip(t *testing.T) {
	p := filepath.Join(t.TempDir(), "x_0")
	writeDump(t, p, []synthPG{{"0", "default_pg", []int{0, 1}, [3]int64{3, 3, 2}}}, []synthEntry{{seq: 1, op: "all_reduce", numel: 10, state: "completed"}, {seq: 3, op: "broadcast", numel: 5, state: "started"}}, false)
	rd, err := LoadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	if len(rd.Entries) != 2 || rd.Entries[1].Op != "broadcast" || rd.Entries[1].Created != t0+3_000_000 || rd.Status["0"].LastCompleted != 2 {
		t.Errorf("round trip: %+v %+v", rd.Entries, rd.Status)
	}
}
