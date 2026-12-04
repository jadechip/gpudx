package job

import (
	"bytes"
	"fmt"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/jadechip/gpudx/internal/logs"
	"github.com/jadechip/gpudx/internal/runx"
)

// LogFacts is what a job's log says about progress, read from its tail.
type LogFacts struct {
	Path        string           `json:"path"`
	Size        int64            `json:"size_bytes"`
	ModTime     time.Time        `json:"modified,omitzero"`
	Ranks       map[int]*RankLog `json:"ranks"`
	Timeout     time.Duration    `json:"collective_timeout_ns,omitempty"` // from "collective timeout 600s" or Timeout(ms)=
	TimeoutSrc  string           `json:"collective_timeout_source,omitempty"`
	ResumedFrom int              `json:"resumed_from_step"` // latest "resumed from checkpoint step N"; -1 if none
	Attempt     int              `json:"attempt"`           // latest attempt seen in the tail
	Lines       []logs.Line      `json:"-"`
	Detected    *logs.Detected   `json:"-"`
}

// RankLog is one rank's progress in the log. Steps whose lines name no rank ("step 10
// loss 2.31") are under rank -1.
type RankLog struct {
	Rank int `json:"rank"`
	// Estimated: the last step's line has no timestamp; LastStepAt is when it appeared:
	// the next timestamped line or the log's last write, or, in a live view, the refresh
	// that first saw it if that was earlier.
	Estimated  bool          `json:"estimated,omitempty"`
	LastStep   int           `json:"last_step"` // -1 if none
	LastStepAt time.Time     `json:"last_step_at,omitzero"`
	LastLine   int           `json:"last_step_line,omitempty"`
	Interval   time.Duration `json:"interval_ns,omitempty"` // median time between logged steps
	LastGap    time.Duration `json:"last_gap_ns,omitempty"` // time between the last two logged steps
	StepsPer   int           `json:"steps_per_line,omitempty"`
	Tail       []string      `json:"tail,omitempty"` // last lines attributed to this rank
}

// MaxLogTail is how much of a log ReadLog reads (and records) from the end.
const MaxLogTail = 4 << 20

var (
	reTimeoutS  = regexp.MustCompile(`(?i)collective timeout (\d+(?:\.\d+)?)\s*s\b`)
	reTimeoutMS = regexp.MustCompile(`Timeout\(ms\)=(\d+)`)
)

// ReadLog reads the tail of a job log and extracts per-rank progress. now anchors
// clock-only timestamps (HH:MM:SS) to a date: the log's modification time.
func ReadLog(path string) (*LogFacts, error) { return ReadLogTail(path, MaxLogTail) }

// ReadLogTail is ReadLog reading at most the last max bytes (live views read less, every
// refresh: parsing 4 MiB takes about half a second).
func ReadLogTail(path string, max int64) (*LogFacts, error) {
	size, mt, err := runx.ProcStat(path)
	if err != nil {
		return nil, err
	}
	data, err := runx.ProcReadTail(path, max)
	if err != nil {
		return nil, err
	}
	runx.ProcRecord(path, data)
	runx.ProcRecordStat(path, size, mt)
	if int64(len(data)) < size { // cut mid-line: drop the partial first line
		if i := bytes.IndexByte(data, '\n'); i >= 0 {
			data = data[i+1:]
		}
	}
	return parseLog(path, data, size, mt)
}

func parseLog(path string, data []byte, size int64, mt time.Time) (*LogFacts, error) {
	l, err := logs.Parse(filepath.Base(path), bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	l.ModTime = mt // dates the last step when its line has no timestamp
	det := logs.Detect(l)
	f := &LogFacts{Path: path, Size: size, ModTime: mt, Ranks: map[int]*RankLog{}, ResumedFrom: -1, Lines: l.Lines, Detected: det}
	anchor := func(t time.Time) time.Time { return anchorTime(t, mt) }

	// Steps: the latest attempt that has any.
	for _, s := range det.Steps {
		f.Attempt = max(f.Attempt, s.Attempt)
	}
	byRank := map[int][]logs.Step{}
	for _, s := range det.Steps {
		if s.Attempt == f.Attempt {
			byRank[s.Rank] = append(byRank[s.Rank], s)
		}
	}
	for r, ss := range byRank {
		rl := &RankLog{Rank: r, LastStep: -1}
		last := ss[len(ss)-1]
		rl.LastStep, rl.LastStepAt, rl.LastLine = last.Step, anchor(last.Time), last.Line
		if last.Estimated {
			rl.Estimated = true
			rl.LastStepAt = firstSeen(path, size, f.Attempt, r, last.Step, rl.LastStepAt)
		}
		var gaps []time.Duration
		var per []int
		for i := 1; i < len(ss); i++ {
			if !ss[i].Exact || !ss[i-1].Exact {
				continue // an inherited or estimated time says nothing about the cadence
			}
			if d := ss[i].Time.Sub(ss[i-1].Time); d > 0 && ss[i].Step > ss[i-1].Step {
				gaps = append(gaps, d)
				per = append(per, ss[i].Step-ss[i-1].Step)
			}
		}
		rl.Interval = medianDur(gaps)
		if len(gaps) > 0 {
			rl.LastGap = gaps[len(gaps)-1]
		}
		if len(per) > 0 {
			sort.Ints(per)
			rl.StepsPer = per[len(per)/2]
		}
		f.Ranks[r] = rl
	}
	for _, e := range det.Events {
		if e.Kind == logs.KindResume && e.Step != nil && e.Attempt >= f.Attempt {
			f.ResumedFrom = *e.Step
		}
	}
	// Last lines per rank (application and NCCL lines attributed to it).
	tails := map[int][]string{}
	for _, ln := range l.Lines {
		if ln.Rank < 0 || strings.TrimSpace(ln.Raw) == "" {
			continue
		}
		t := tails[ln.Rank]
		if len(t) >= 10 {
			t = t[1:]
		}
		tails[ln.Rank] = append(t, ln.Raw)
	}
	for r, t := range tails {
		rl := f.Ranks[r]
		if rl == nil {
			rl = &RankLog{Rank: r, LastStep: -1}
			f.Ranks[r] = rl
		}
		rl.Tail = t
	}
	// Collective timeout: the latest mention wins.
	s := string(data)
	if m := reTimeoutS.FindAllStringSubmatch(s, -1); len(m) > 0 {
		v, _ := strconv.ParseFloat(m[len(m)-1][1], 64)
		f.Timeout, f.TimeoutSrc = time.Duration(v*float64(time.Second)), "log: \""+m[len(m)-1][0]+"\""
	} else if m := reTimeoutMS.FindAllStringSubmatch(s, -1); len(m) > 0 {
		v, _ := strconv.Atoi(m[len(m)-1][1])
		f.Timeout, f.TimeoutSrc = time.Duration(v)*time.Millisecond, "log: NCCL watchdog Timeout(ms)="+m[len(m)-1][1]
	}
	return f, nil
}

// seen remembers when a live view first saw a log's latest untimed step, so that a step
// line with no timestamp ages from the refresh that saw it appear, even when later lines
// (a watchdog's report) move the file's modification time.
var seen = struct {
	sync.Mutex
	m map[string]seenStep
}{m: map[string]seenStep{}}

type seenStep struct {
	size int64 // the log's size then (a smaller one: it was rewritten)
	step int
	at   time.Time
}

// firstSeen is est, or the time an earlier read of the same log saw this step if earlier.
func firstSeen(path string, size int64, attempt, rank, step int, est time.Time) time.Time {
	if runx.Replaying() {
		return est
	}
	k := fmt.Sprintf("%s|%d|%d", path, attempt, rank)
	seen.Lock()
	defer seen.Unlock()
	if p, ok := seen.m[k]; ok && p.step == step && size >= p.size && p.at.Before(est) {
		return p.at
	}
	if len(seen.m) > 1024 {
		seen.m = map[string]seenStep{}
	}
	seen.m[k] = seenStep{size: size, step: step, at: est}
	return est
}

// anchorTime gives clock-only times (parsed as year 0 / Jan 1) the date of ref, the
// latest such moment not after ref (plus a minute of slack).
func anchorTime(t, ref time.Time) time.Time {
	if t.IsZero() || t.Year() >= 2000 || ref.IsZero() {
		return t
	}
	ref = ref.UTC()
	a := time.Date(ref.Year(), ref.Month(), ref.Day(), t.Hour(), t.Minute(), t.Second(), t.Nanosecond(), time.UTC)
	if a.After(ref.Add(time.Minute)) {
		a = a.Add(-24 * time.Hour)
	}
	return a
}

func medianDur(ds []time.Duration) time.Duration {
	if len(ds) == 0 {
		return 0
	}
	s := append([]time.Duration(nil), ds...)
	sort.Slice(s, func(i, j int) bool { return s[i] < s[j] })
	return s[len(s)/2]
}

// Progress is the job-wide answer to "is it still stepping?".
type Progress struct {
	LastStep   int           `json:"last_step"` // the most advanced rank's last step; -1 if unknown
	LastStepAt time.Time     `json:"last_step_at,omitzero"`
	Since      time.Duration `json:"since_ns"`
	Interval   time.Duration `json:"interval_ns,omitempty"`  // normal time between logged steps
	LastGap    time.Duration `json:"last_gap_ns,omitempty"`  // the most recent gap (slow-down detection)
	Source     string        `json:"source"`                 // "metrics" or the log file
	Behind     []int         `json:"behind_ranks,omitempty"` // last logged step below the others'
	PerRank    map[int]int   `json:"per_rank,omitempty"`     // last logged step per rank
	// Estimated: the log's step lines have no timestamps; LastStepAt is when the last one
	// appeared (see RankLog.Estimated).
	Estimated bool `json:"estimated,omitempty"`
}

// StepProgress combines the ranks' metrics endpoints (exact, every step) with the log
// (every N steps) into the latest step and how long ago it was.
func StepProgress(j *Job, lf *LogFacts, now time.Time) Progress {
	p := Progress{LastStep: -1, PerRank: map[int]int{}}
	if lf != nil {
		for r, rl := range lf.Ranks {
			if rl.LastStep < 0 {
				continue
			}
			if r >= 0 { // lines with no rank count for the job, not for one rank
				p.PerRank[r] = rl.LastStep
			}
			if rl.LastStepAt.After(p.LastStepAt) {
				p.LastStep, p.LastStepAt, p.Source, p.Estimated = rl.LastStep, rl.LastStepAt, "log "+filepath.Base(lf.Path), rl.Estimated
			}
			if rl.Interval > p.Interval {
				p.Interval = rl.Interval
			}
			if rl.LastGap > p.LastGap {
				p.LastGap = rl.LastGap
			}
		}
	}
	if j != nil {
		for _, r := range j.Ranks {
			e := r.Endpoint()
			if e == nil || e.Metrics == nil || e.Metrics.LastStep != e.Metrics.LastStep || e.Metrics.LastStepAt != e.Metrics.LastStepAt {
				continue
			}
			at := time.Unix(0, int64(e.Metrics.LastStepAt*1e9)).UTC()
			if at.After(p.LastStepAt) {
				p.LastStep, p.LastStepAt, p.Source, p.Estimated = int(e.Metrics.LastStep), at, "metrics endpoints", false
			}
		}
	}
	if !p.LastStepAt.IsZero() {
		p.Since = now.Sub(p.LastStepAt)
		if p.Since < 0 {
			p.Since = 0
		}
	}
	top := -1
	for _, s := range p.PerRank {
		top = max(top, s)
	}
	for r, s := range p.PerRank {
		if s < top {
			p.Behind = append(p.Behind, r)
		}
	}
	sort.Ints(p.Behind)
	return p
}

// StepMark is a step seen at a time (a live view's observations).
type StepMark struct {
	At   time.Time
	Step int
}

// RecentRate is steps per second since the last stall: the window starts after the last
// gap more than 5× the usual gap between marks, or a step going backwards (a restart), so
// the rate after a stall does not include the stall. 0 when that window has fewer than
// three marks (too early to tell).
func RecentRate(marks []StepMark) float64 {
	var gaps []time.Duration
	for i := 1; i < len(marks); i++ {
		if d := marks[i].At.Sub(marks[i-1].At); d > 0 {
			gaps = append(gaps, d)
		}
	}
	usual := medianDur(gaps)
	from := 0
	for i := 1; i < len(marks); i++ {
		if marks[i].Step < marks[i-1].Step || (usual > 0 && marks[i].At.Sub(marks[i-1].At) > 5*usual) {
			from = i
		}
	}
	w := marks[from:]
	if len(w) < 3 {
		return 0
	}
	a, b := w[0], w[len(w)-1]
	d := b.At.Sub(a.At).Seconds()
	if d <= 0 || b.Step <= a.Step {
		return 0
	}
	return float64(b.Step-a.Step) / d
}
