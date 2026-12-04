// Package fr reads PyTorch Flight Recorder (FR) dumps and answers the hang question:
// which rank never joined which collective (the culprit), who is waiting on it (the
// victims) and what is queued behind them.
//
// Library use (e.g. from a command that fuses logs and dumps):
//
//	d, err := fr.Load([]string{"/tmp/fr"}, "")   // dir or files; prefix inferred
//	rep := fr.Analyze(d)
//	for _, pg := range rep.PGs { if pg.Culprit != nil { ... pg.Culprit.Missing ... } }
package fr

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/nlpodyssey/gopickle/pickle"
	"github.com/nlpodyssey/gopickle/types"
)

// Dump is every rank's Flight Recorder dump for one job.
type Dump struct {
	Ranks    map[int]*RankDump // by global rank
	Prefix   string            // file-name prefix the ranks were inferred from
	Warnings []string          // files skipped, duplicate ranks, ...
}

// RankDump is one rank's dump file.
type RankDump struct {
	Rank     int
	Path     string
	Version  string // FR format version, e.g. "2.10"
	CommLib  string // NCCL version, e.g. "2.29.7"
	PGs      map[string]PG
	Status   map[string]PGStatus // per process group, as recorded by the rank itself
	Entries  []Entry
	HasStack bool
}

// PG is a process group from pg_config.
type PG struct {
	Name  string `json:"name"`
	Desc  string `json:"desc"`
	Ranks []int  `json:"ranks"`
}

// Label is "0 default_pg" style text for a process group.
func (p PG) Label() string {
	if p.Desc != "" && p.Desc != p.Name {
		return p.Name + " " + p.Desc
	}
	return p.Name
}

// PGStatus is pg_status: what the rank's watchdog last saw (-1 = nothing).
type PGStatus struct {
	LastEnqueued  int64 `json:"last_enqueued"`
	LastStarted   int64 `json:"last_started"`
	LastCompleted int64 `json:"last_completed"`
}

// Entry is one recorded collective / p2p operation.
type Entry struct {
	RecordID   int64     `json:"record_id"`
	PGName     string    `json:"pg"`
	PGDesc     string    `json:"pg_desc,omitempty"`
	Seq        int64     `json:"seq"`
	P2PSeq     int64     `json:"p2p_seq,omitempty"`
	Op         string    `json:"op"` // "all_reduce" (profiling name without "nccl:")
	Profiling  string    `json:"-"`  // raw profiling_name
	InSizes    [][]int64 `json:"input_sizes,omitempty"`
	OutSizes   [][]int64 `json:"output_sizes,omitempty"`
	InDtypes   []string  `json:"input_dtypes,omitempty"`
	OutDtypes  []string  `json:"output_dtypes,omitempty"`
	State      string    `json:"state"` // scheduled | started | completed
	IsP2P      bool      `json:"is_p2p,omitempty"`
	Retired    bool      `json:"retired,omitempty"`
	Created    int64     `json:"time_created_ns,omitempty"`
	Started    int64     `json:"time_started_ns,omitempty"`
	Completed  int64     `json:"time_completed_ns,omitempty"`
	DurationMS float64   `json:"duration_ms,omitempty"`
	TimeoutMS  int64     `json:"timeout_ms,omitempty"`
	Thread     string    `json:"thread,omitempty"`
	Frames     []Frame   `json:"frames,omitempty"`
}

// Frame is one Python stack frame recorded with an entry.
type Frame struct {
	Name string `json:"name"`
	File string `json:"file"`
	Line int    `json:"line"`
}

// Numel is the element count of the first input tensor (what NCCL's watchdog calls NumelIn).
func (e *Entry) Numel() int64 { return numel(e.InSizes) }

// Dtype is the first input dtype ("Float").
func (e *Entry) Dtype() string {
	if len(e.InDtypes) > 0 {
		return e.InDtypes[0]
	}
	if len(e.OutDtypes) > 0 {
		return e.OutDtypes[0]
	}
	return ""
}

// CreatedAt is when the op was enqueued (zero if unknown).
func (e *Entry) CreatedAt() time.Time { return nsTime(e.Created) }

func nsTime(ns int64) time.Time {
	if ns <= 0 {
		return time.Time{}
	}
	return time.Unix(0, ns).UTC()
}

func numel(sizes [][]int64) int64 {
	var total int64
	for _, t := range sizes {
		n := int64(1)
		for _, d := range t {
			n *= d
		}
		total += n
	}
	return total
}

// rankFromName matches torchfrtrace's prefix logic: the rank is the trailing number.
var rankFromName = regexp.MustCompile(`^(.*?)(\d+)(\.(?:pkl|pickle|json))?$`)

// DefaultPrefix is PyTorch's default dump file prefix (TORCH_FR_DUMP_TEMP_FILE).
const DefaultPrefix = "nccl_trace_rank_"

// Load reads every rank's dump from paths (directories are scanned, not recursively
// beyond one level of sub-directories; files are taken as given). The rank is the number
// at the end of each file name after prefix ("" = infer the common prefix like
// torchfrtrace does). Unreadable files become warnings; Load fails only if no dump loads.
func Load(paths []string, prefix string) (*Dump, error) {
	type cand struct {
		path   string
		pfx    string
		rank   int
		hasNum bool
	}
	var cands []cand
	explicit := map[string]bool{}
	d := &Dump{Ranks: map[int]*RankDump{}}
	add := func(p string, fromDir bool) {
		base := filepath.Base(p)
		if strings.HasPrefix(base, ".") {
			return
		}
		if prefix != "" {
			if !strings.HasPrefix(base, prefix) {
				if !fromDir {
					d.Warnings = append(d.Warnings, fmt.Sprintf("%s: name does not start with prefix %q", p, prefix))
				}
				return
			}
			rest := strings.TrimSuffix(strings.TrimSuffix(strings.TrimSuffix(base[len(prefix):], ".pkl"), ".pickle"), ".json")
			if n, err := strconv.Atoi(rest); err == nil {
				cands = append(cands, cand{p, prefix, n, true})
			} else if !fromDir {
				cands = append(cands, cand{p, prefix, -1, false})
			}
			return
		}
		if m := rankFromName.FindStringSubmatch(base); m != nil {
			n, _ := strconv.Atoi(m[2])
			cands = append(cands, cand{p, m[1], n, true})
		} else if !fromDir {
			cands = append(cands, cand{p, "", -1, false})
		}
	}
	for _, p := range paths {
		matches := []string{p}
		if strings.ContainsAny(p, "*?[") {
			if m, err := filepath.Glob(p); err == nil && len(m) > 0 {
				matches = m
			}
		}
		for _, p := range matches {
			st, err := os.Stat(p)
			if err != nil {
				return nil, err
			}
			if !st.IsDir() {
				explicit[p] = true
				add(p, false)
				continue
			}
			_ = filepath.WalkDir(p, func(fp string, de os.DirEntry, err error) error {
				if err != nil {
					return nil
				}
				if de.IsDir() {
					if fp != p && strings.Count(strings.TrimPrefix(fp, p), string(os.PathSeparator)) > 1 {
						return filepath.SkipDir
					}
					return nil
				}
				if de.Type().IsRegular() {
					add(fp, true)
				}
				return nil
			})
		}
	}
	// Infer the common prefix among directory files: keep the most common one.
	if prefix == "" {
		count := map[string]int{}
		for _, c := range cands {
			if c.hasNum && !explicit[c.path] {
				count[c.pfx]++
			}
		}
		best, bestN := "", 0
		for p, n := range count {
			if n > bestN || (n == bestN && p < best) {
				best, bestN = p, n
			}
		}
		if len(count) > 1 {
			d.Warnings = append(d.Warnings, fmt.Sprintf("several file prefixes found; using %q (pass -p to choose)", best))
		}
		kept := cands[:0]
		for _, c := range cands {
			if explicit[c.path] || (c.hasNum && c.pfx == best) {
				kept = append(kept, c)
			}
		}
		cands = kept
		d.Prefix = best
	} else {
		d.Prefix = prefix
	}
	if len(cands) == 0 {
		return nil, fmt.Errorf("no Flight Recorder dumps found in %s (expected files like %s0, %s1, ...)", strings.Join(paths, " "), DefaultPrefix, DefaultPrefix)
	}

	// Load in parallel: thousands of ranks should not take thousands of seconds.
	type result struct {
		c   cand
		rd  *RankDump
		err error
	}
	results := make([]result, len(cands))
	var wg sync.WaitGroup
	sem := make(chan struct{}, max(2, runtime.NumCPU()))
	for i, c := range cands {
		wg.Add(1)
		go func(i int, c cand) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			rd, err := LoadFile(c.path)
			results[i] = result{c, rd, err}
		}(i, c)
	}
	wg.Wait()
	sort.Slice(results, func(i, j int) bool { return results[i].c.path < results[j].c.path })
	next := 0
	for _, r := range results {
		if r.err != nil {
			d.Warnings = append(d.Warnings, fmt.Sprintf("%s: %v", r.c.path, r.err))
			continue
		}
		rank := r.c.rank
		if rank < 0 {
			for d.Ranks[next] != nil {
				next++
			}
			rank = next
			d.Warnings = append(d.Warnings, fmt.Sprintf("%s: no rank number in the file name; assuming rank %d", r.c.path, rank))
		}
		if prev, dup := d.Ranks[rank]; dup {
			d.Warnings = append(d.Warnings, fmt.Sprintf("%s: rank %d already loaded from %s; skipped", r.c.path, rank, prev.Path))
			continue
		}
		r.rd.Rank = rank
		r.rd.Path = r.c.path
		d.Ranks[rank] = r.rd
	}
	if len(d.Ranks) == 0 {
		return nil, fmt.Errorf("could not read any dump: %s", strings.Join(d.Warnings, "; "))
	}
	return d, nil
}

// LoadFile reads one dump (pickle as written by PyTorch, or the JSON variant).
func LoadFile(path string) (rd *RankDump, err error) {
	defer func() {
		if r := recover(); r != nil {
			rd, err = nil, fmt.Errorf("not a Flight Recorder dump (%v)", r)
		}
	}()
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	rd, err = Parse(bufio.NewReaderSize(f, 1<<20))
	if rd != nil {
		rd.Path = path
	}
	return rd, err
}

// Parse decodes one dump from r. Both pickle and JSON encodings are accepted, and both
// "real" values and Python-repr strings inside entries.
func Parse(r io.Reader) (rd *RankDump, err error) {
	defer func() {
		if p := recover(); p != nil {
			rd, err = nil, fmt.Errorf("not a Flight Recorder dump (%v)", p)
		}
	}()
	br, ok := r.(*bufio.Reader)
	if !ok {
		br = bufio.NewReader(r)
	}
	head, _ := br.Peek(1)
	var raw any
	if len(head) == 1 && (head[0] == '{' || head[0] == ' ' || head[0] == '\n') {
		b, err := io.ReadAll(br)
		if err != nil {
			return nil, err
		}
		dec := json.NewDecoder(bytes.NewReader(b))
		dec.UseNumber()
		var v any
		if err := dec.Decode(&v); err != nil {
			return nil, fmt.Errorf("not a Flight Recorder dump (bad JSON: %v)", err)
		}
		raw = fromJSON(v)
	} else {
		u := pickle.NewUnpickler(br)
		u.FindClass = func(module, name string) (any, error) {
			return types.NewGenericClass(module, name), nil
		}
		v, err := u.Load()
		if err != nil {
			return nil, fmt.Errorf("not a Flight Recorder dump (unpickle: %v)", err)
		}
		raw = v
	}
	top, ok := norm(raw, 0).(map[string]any)
	if !ok {
		return nil, fmt.Errorf("not a Flight Recorder dump (top level is %T, want dict)", raw)
	}
	if _, ok := top["entries"]; !ok {
		if _, ok2 := top["pg_config"]; !ok2 {
			return nil, fmt.Errorf("not a Flight Recorder dump (no entries / pg_config keys)")
		}
	}
	return fromTop(top), nil
}

func fromJSON(v any) any {
	switch x := v.(type) {
	case map[string]any:
		for k, e := range x {
			x[k] = fromJSON(e)
		}
		return x
	case []any:
		for i, e := range x {
			x[i] = fromJSON(e)
		}
		return x
	case json.Number:
		if n, err := x.Int64(); err == nil {
			return n
		}
		f, _ := x.Float64()
		return f
	}
	return v
}

func fromTop(top map[string]any) *RankDump {
	rd := &RankDump{
		Version: getStr(top, "version"),
		CommLib: getStr(top, "comm_lib_version"),
		PGs:     map[string]PG{},
		Status:  map[string]PGStatus{},
	}
	if rd.CommLib == "" {
		rd.CommLib = getStr(top, "nccl_version")
	}
	for name, v := range getMap(top, "pg_config") {
		m, _ := v.(map[string]any)
		if m == nil {
			continue
		}
		pg := PG{Name: getStr(m, "name"), Desc: getStr(m, "desc"), Ranks: getIntList(m["ranks"])}
		if pg.Name == "" {
			pg.Name = name
		}
		rd.PGs[name] = pg
	}
	for name, v := range getMap(top, "pg_status") {
		m, _ := v.(map[string]any)
		if m == nil {
			continue
		}
		rd.Status[name] = PGStatus{
			LastEnqueued:  getInt(m, "last_enqueued_collective", -1),
			LastStarted:   getInt(m, "last_started_collective", -1),
			LastCompleted: getInt(m, "last_completed_collective", -1),
		}
	}
	for _, v := range toList(top["entries"]) {
		m, _ := v.(map[string]any)
		if m == nil {
			continue
		}
		rd.Entries = append(rd.Entries, entryFrom(m, rd))
	}
	return rd
}

func entryFrom(m map[string]any, rd *RankDump) Entry {
	e := Entry{
		RecordID:   getInt(m, "record_id", -1),
		Seq:        getInt(m, "collective_seq_id", -1),
		P2PSeq:     getInt(m, "p2p_seq_id", 0),
		Profiling:  getStr(m, "profiling_name"),
		InSizes:    getSizes(m, "input_sizes"),
		OutSizes:   getSizes(m, "output_sizes"),
		InDtypes:   getStrList(m, "input_dtypes"),
		OutDtypes:  getStrList(m, "output_dtypes"),
		State:      strings.ToLower(getStr(m, "state")),
		IsP2P:      getBool(m, "is_p2p"),
		Retired:    getBool(m, "retired"),
		Created:    getInt(m, "time_created_ns", 0),
		Started:    getInt(m, "time_discovered_started_ns", 0),
		Completed:  getInt(m, "time_discovered_completed_ns", 0),
		DurationMS: getFloat(m, "duration_ms", 0),
		TimeoutMS:  getInt(m, "timeout_ms", 0),
		Thread:     getStr(m, "thread_name"),
	}
	if e.Seq < 0 {
		e.Seq = getInt(m, "seq_id", -1) // very old dumps
	}
	e.Op = e.Profiling
	if i := strings.IndexByte(e.Op, ':'); i >= 0 {
		e.Op = e.Op[i+1:]
	}
	if e.Op == "" {
		e.Op = "?"
	}
	if pg := toList(m["process_group"]); len(pg) > 0 {
		e.PGName = fmt.Sprint(pg[0])
		if len(pg) > 1 {
			e.PGDesc = fmt.Sprint(pg[1])
		}
	} else if s, ok := m["process_group"].(string); ok {
		e.PGName = s
	}
	if e.PGName == "" {
		if id, ok := toInt(m["pg_id"]); ok {
			e.PGName = strconv.FormatInt(id, 10)
		}
	}
	for _, f := range toList(m["frames"]) {
		fm, _ := f.(map[string]any)
		if fm == nil {
			continue
		}
		e.Frames = append(e.Frames, Frame{Name: getStr(fm, "name"), File: getStr(fm, "filename"), Line: int(getInt(fm, "line", 0))})
	}
	if len(e.Frames) > 0 {
		rd.HasStack = true
	}
	return e
}
