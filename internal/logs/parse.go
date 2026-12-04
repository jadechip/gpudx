package logs

import (
	"bufio"
	"encoding/json"
	"io"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// Log is one parsed log stream.
type Log struct {
	Name     string      // display name
	Path     string      // file path ("" for stdin)
	Lines    []Line      // logical lines (concatenated lines are split apart)
	PIDRank  map[int]int // NCCL process id → global rank (from communicator init lines)
	Hosts    []string    // host names seen in NCCL line prefixes
	HasDate  bool        // a full calendar date was found, so times are absolute
	Physical int         // number of physical lines read
	// ModTime is when the file was last written (zero for stdin): the latest its last
	// lines can be when they carry no timestamp of their own.
	ModTime time.Time
}

// Line is one logical log line with what could be recognised about it.
type Line struct {
	File  string    `json:"file"`
	No    int       `json:"line"`           // 1-based physical line number
	Raw   string    `json:"text"`           // the logical line as written
	Msg   string    `json:"-"`              // Raw without the rank prefix and leading timestamp
	Time  time.Time `json:"time,omitzero"`  // zero when unknown
	Exact bool      `json:"-"`              // the line carried its own timestamp (vs inherited)
	Rank  int       `json:"rank"`           // global rank, -1 when unknown
	Dev   int       `json:"-"`              // NCCL "[N]" device index, -1 when absent
	Host  string    `json:"host,omitempty"` // from NCCL prefixes
	PID   int       `json:"pid,omitempty"`  // from NCCL prefixes
	Level byte      `json:"-"`              // glog level E/W/I/F, 0 when absent
	Src   string    `json:"-"`              // glog source ("ProcessGroupNCCL.cpp:730", "torch/distributed/...")
	Agent bool      `json:"-"`              // written by the torchrun agent (glog line with torch/distributed/elastic or run.py)
	NCCL  bool      `json:"-"`              // an NCCL debug line ("host:pid:tid [dev] NCCL ...")
}

var (
	reRankPrefix  = regexp.MustCompile(`^\[[Rr]ank ?(\d+)\]:\s?`)
	reC10         = regexp.MustCompile(`^\[([EWIFD])(\d\d)(\d\d) (\d\d):(\d\d):(\d\d)(?:\.(\d+))? ([^\]]*)\]\s?`)
	reGlog        = regexp.MustCompile(`^([EWIFD])(\d\d)(\d\d) (\d\d):(\d\d):(\d\d)(?:\.(\d+))? +(\d+) ([^\]]*)\]\s?`)
	reApp         = regexp.MustCompile(`^(\d\d):(\d\d):(\d\d)(?:[.,](\d+))? \[[Rr]ank ?(\d+)\]\s?`)
	reAppNoRank   = regexp.MustCompile(`^(\d\d):(\d\d):(\d\d)(?:[.,](\d+))?\s`)
	reBracketDate = regexp.MustCompile(`^\[(\d{4})-(\d\d)-(\d\d)[ T](\d\d):(\d\d):(\d\d)(?:[.,](\d+))?\]\s?`)
	reISO         = regexp.MustCompile(`^(\d{4})-(\d\d)-(\d\d)[ T_](\d\d):(\d\d):(\d\d)(?:[.,](\d+))?(?:Z|[+-]\d\d:?\d\d)?\s?`)
	reSyslog      = regexp.MustCompile(`^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) +(\d{1,2}) (\d\d):(\d\d):(\d\d)\s`)
	reFieldTime   = regexp.MustCompile(`^\s*time\s*:\s*(\d{4})-(\d\d)-(\d\d)[_ T](\d\d):(\d\d):(\d\d)`)
	reNCCLPrefix  = regexp.MustCompile(`^([A-Za-z0-9][\w.-]*):(\d+):(\d+) \[(\d+)\] `)
	reRankInline  = regexp.MustCompile(`\[[Rr]ank ?(\d+)\]|\bRank (\d+)\]`)
	reDateAny     = regexp.MustCompile(`\b(20\d\d)-(\d\d)-(\d\d)[ T_]\d\d:\d\d:\d\d`)
	reGlogMD      = regexp.MustCompile(`^\[?[EWIF](\d\d)(\d\d) \d\d:\d\d:\d\d`)
	reInitRank    = regexp.MustCompile(`^([A-Za-z0-9][\w.-]*):(\d+):\d+ \[\d+\] NCCL INFO .*?\brank (\d+) n[Rr]anks (\d+)\b`)
	reANSI        = regexp.MustCompile("\x1b\\[[0-9;?]*[A-Za-z]")
	reFileRank    = regexp.MustCompile(`(?i)(?:rank|worker)[_-]?(\d+)`)
	// A second line glued onto the end of another one starts with one of these.
	reSplitBase    = `\d\d:\d\d:\d\d \[[Rr]ank ?\d+\]|\[rank\d+\]:|[EWIF]\d{4} \d\d:\d\d:\d\d\.\d{3,9} +\d+ |\[[EWIF]\d{4} \d\d:\d\d:\d\d\.\d+ `
	reOnlyPrefix   = regexp.MustCompile(`^(?:\[[Rr]ank ?\d+\]:\s?|\[\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(?:[.,]\d+)?\]\s?|\s*)$`)
	reSplitGeneric = regexp.MustCompile(reSplitBase + `|[A-Za-z][\w.-]*:\d+:\d+ \[\d+\] NCCL`)
)

var months = map[string]time.Month{"Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6, "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12}

// Parse reads a whole log and recognises timestamps, ranks and NCCL prefixes.
func Parse(name string, r io.Reader) (*Log, error) {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 256*1024), 64<<20)
	var phys []string
	for sc.Scan() {
		phys = append(phys, sc.Text())
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	l := &Log{Name: name, PIDRank: map[int]int{}, Physical: len(phys)}
	ps := prescan(l, phys)

	split := reSplitGeneric
	if len(l.Hosts) > 0 {
		var hs []string
		for _, h := range l.Hosts {
			hs = append(hs, regexp.QuoteMeta(h))
		}
		split = regexp.MustCompile(reSplitBase + `|(?:` + strings.Join(hs, "|") + `):\d+:\d+ \[\d+\] `)
	}
	st := &parseState{log: l, year: ps.year, month: ps.month, day: ps.day, fileRank: ps.fileRank, lastRank: -1}
	l.Lines = make([]Line, 0, len(phys))
	for i, p := range phys {
		if strings.IndexByte(p, '\r') >= 0 {
			p = strings.ReplaceAll(p, "\r", "")
		}
		if strings.IndexByte(p, 0x1b) >= 0 {
			p = reANSI.ReplaceAllString(p, "")
		}
		for _, seg := range splitGlued(p, split) {
			l.Lines = append(l.Lines, st.parse(seg, i+1))
		}
	}
	return l, nil
}

type prescanResult struct {
	year, day int
	month     time.Month
	fileRank  int
}

// prescan finds the calendar date, the NCCL hosts and the pid → rank map before parsing,
// because lines that need them can come first.
func prescan(l *Log, phys []string) prescanResult {
	res := prescanResult{fileRank: -1}
	hosts := map[string]bool{}
	nranks := map[int]int{}
	explicitRanks := false
	for _, p := range phys {
		if len(p) < 8 {
			continue
		}
		if res.year == 0 {
			if m := reDateAny.FindStringSubmatch(p); m != nil {
				res.year, _ = strconv.Atoi(m[1])
				mo, _ := strconv.Atoi(m[2])
				res.month = time.Month(mo)
				res.day, _ = strconv.Atoi(m[3])
			}
		}
		if res.month == 0 {
			if m := reGlogMD.FindStringSubmatch(strings.TrimPrefix(p, "[rank")); m != nil {
				mo, _ := strconv.Atoi(m[1])
				res.month = time.Month(mo)
				res.day, _ = strconv.Atoi(m[2])
			}
		}
		if !explicitRanks && (strings.Contains(p, "[rank") || strings.Contains(p, "[Rank") || strings.Contains(p, " Rank ")) {
			explicitRanks = true
		}
		if strings.Contains(p, " NCCL ") {
			if m := reNCCLPrefix.FindStringSubmatch(p); m != nil {
				hosts[m[1]] = true
			}
			if m := reInitRank.FindStringSubmatch(p); m != nil {
				pid, _ := strconv.Atoi(m[2])
				rank, _ := strconv.Atoi(m[3])
				n, _ := strconv.Atoi(m[4])
				// Sub-communicators renumber ranks; the biggest communicator is the world.
				if n >= nranks[pid] {
					nranks[pid] = n
					l.PIDRank[pid] = rank
				}
			}
		}
	}
	for h := range hosts {
		l.Hosts = append(l.Hosts, h)
	}
	if res.year != 0 {
		l.HasDate = true
	} else if res.month != 0 {
		res.year = time.Now().Year()
	}
	if !explicitRanks && len(l.PIDRank) == 0 {
		if m := reFileRank.FindStringSubmatch(filepath.Base(l.Name)); m != nil {
			res.fileRank, _ = strconv.Atoi(m[1])
		}
	}
	return res
}

// splitGlued cuts a physical line where a second log line was glued onto it (two ranks
// writing to the same stream without a newline in between).
func splitGlued(p string, re *regexp.Regexp) []string {
	if len(p) < 24 {
		return []string{p}
	}
	locs := re.FindAllStringIndex(p, -1)
	if len(locs) == 0 || (len(locs) == 1 && locs[0][0] == 0) {
		return []string{p}
	}
	var out []string
	last := 0
	for _, loc := range locs {
		at := loc[0]
		if at == 0 || at <= last {
			continue
		}
		if reOnlyPrefix.MatchString(p[last:at]) {
			continue
		}
		out = append(out, p[last:at])
		last = at
	}
	out = append(out, p[last:])
	return out
}

type parseState struct {
	log       *Log
	year, day int
	month     time.Month
	last      time.Time
	lastRank  int
	haveLast  bool
	fileRank  int
}

func atoi(s string) int { n, _ := strconv.Atoi(s); return n }

func nanos(frac string) int {
	if frac == "" {
		return 0
	}
	if len(frac) > 9 {
		frac = frac[:9]
	}
	n := atoi(frac)
	for i := len(frac); i < 9; i++ {
		n *= 10
	}
	return n
}

func (st *parseState) date(hh, mm, ss int, ns int) time.Time {
	y, mo, d := st.year, st.month, st.day
	if mo == 0 {
		mo, d = 1, 1
	}
	t := time.Date(y, mo, d, hh, mm, ss, ns, time.UTC)
	// Clock-only lines: roll over midnight when time jumps backwards by > 12h.
	if st.haveLast && t.Before(st.last.Add(-12*time.Hour)) {
		t = t.Add(24 * time.Hour)
		st.year, st.month, st.day = t.Year(), t.Month(), t.Day()
	}
	return t
}

func (st *parseState) parse(raw string, no int) Line {
	ln := Line{File: st.log.Name, No: no, Raw: raw, Rank: -1, Dev: -1}
	s := raw
	if m := reRankPrefix.FindStringSubmatch(s); m != nil {
		ln.Rank = atoi(m[1])
		s = s[len(m[0]):]
	}
	msg := s
	var t time.Time
	switch {
	case strings.HasPrefix(s, "[") && reC10.MatchString(s):
		m := reC10.FindStringSubmatch(s)
		st.month, st.day = time.Month(atoi(m[2])), atoi(m[3])
		t = time.Date(st.year, st.month, st.day, atoi(m[4]), atoi(m[5]), atoi(m[6]), nanos(m[7]), time.UTC)
		ln.Level, ln.Src = m[1][0], m[8]
		msg = "[" + m[1] + " " + m[8] + "] " + s[len(m[0]):]
	case len(s) > 20 && reGlog.MatchString(s):
		m := reGlog.FindStringSubmatch(s)
		st.month, st.day = time.Month(atoi(m[2])), atoi(m[3])
		t = time.Date(st.year, st.month, st.day, atoi(m[4]), atoi(m[5]), atoi(m[6]), nanos(m[7]), time.UTC)
		ln.Level, ln.Src = m[1][0], m[9]
		ln.Agent = strings.Contains(m[9], "distributed/elastic") || strings.Contains(m[9], "distributed/run.py") || strings.Contains(m[9], "launcher")
		msg = "[" + m[1] + " " + m[9] + "] " + s[len(m[0]):]
	case reApp.MatchString(s):
		m := reApp.FindStringSubmatch(s)
		t = st.date(atoi(m[1]), atoi(m[2]), atoi(m[3]), nanos(m[4]))
		ln.Rank = atoi(m[5])
		msg = s[len(m[0]):]
	case strings.HasPrefix(s, "[") && reBracketDate.MatchString(s):
		m := reBracketDate.FindStringSubmatch(s)
		st.year, st.month, st.day = atoi(m[1]), time.Month(atoi(m[2])), atoi(m[3])
		t = time.Date(st.year, st.month, st.day, atoi(m[4]), atoi(m[5]), atoi(m[6]), nanos(m[7]), time.UTC)
		s = s[len(m[0]):]
		msg = s
	case reISO.MatchString(s):
		m := reISO.FindStringSubmatch(s)
		st.year, st.month, st.day = atoi(m[1]), time.Month(atoi(m[2])), atoi(m[3])
		t = time.Date(st.year, st.month, st.day, atoi(m[4]), atoi(m[5]), atoi(m[6]), nanos(m[7]), time.UTC)
		msg = s[len(m[0]):]
	case reSyslog.MatchString(s):
		m := reSyslog.FindStringSubmatch(s)
		st.month, st.day = months[m[1]], atoi(m[2])
		t = time.Date(st.year, st.month, st.day, atoi(m[3]), atoi(m[4]), atoi(m[5]), 0, time.UTC)
	case reAppNoRank.MatchString(s):
		m := reAppNoRank.FindStringSubmatch(s)
		t = st.date(atoi(m[1]), atoi(m[2]), atoi(m[3]), nanos(m[4]))
		msg = s[len(m[0]):]
	case strings.HasPrefix(s, "{"):
		if j, ok := parseJSONLine(s); ok {
			t, ln.Level = j.time, j.level
			if !t.IsZero() {
				st.year, st.month, st.day = t.Year(), t.Month(), t.Day()
			}
			if ln.Rank < 0 {
				ln.Rank = j.rank
			}
			if j.msg != "" {
				msg, s = j.msg, j.msg
			}
		}
	default:
		if m := reFieldTime.FindStringSubmatch(s); m != nil {
			st.year, st.month, st.day = atoi(m[1]), time.Month(atoi(m[2])), atoi(m[3])
			t = time.Date(st.year, st.month, st.day, atoi(m[4]), atoi(m[5]), atoi(m[6]), 0, time.UTC)
		}
	}
	if m := reNCCLPrefix.FindStringSubmatch(s); m != nil && strings.Contains(s[len(m[0]):min(len(s), len(m[0])+48)], "NCCL") {
		ln.NCCL = true
		ln.Host, ln.PID, ln.Dev = m[1], atoi(m[2]), atoi(m[4])
		if r, ok := st.log.PIDRank[ln.PID]; ok && ln.Rank < 0 {
			ln.Rank = r
		}
	}
	if ln.Rank < 0 {
		if m := reRankInline.FindStringSubmatch(s); m != nil {
			if m[1] != "" {
				ln.Rank = atoi(m[1])
			} else {
				ln.Rank = atoi(m[2])
			}
		}
	}
	// Indented continuation lines (tracebacks, multi-line reports) belong to the line above.
	cont := len(s) > 0 && (s[0] == ' ' || s[0] == '\t') || strings.HasPrefix(s, "frame #") || strings.HasPrefix(s, "Exception raised from")
	if t.IsZero() {
		if st.haveLast {
			t = st.last
		}
	} else {
		ln.Exact = true
		st.last, st.haveLast = t, true
	}
	ln.Time = t
	if ln.Rank < 0 && cont && ln.Agent == false {
		ln.Rank = st.lastRank
	}
	if ln.Rank < 0 && st.fileRank >= 0 && !ln.Agent {
		ln.Rank = st.fileRank
	}
	if ln.Rank >= 0 || !cont {
		st.lastRank = ln.Rank
	}
	ln.Msg = msg
	return ln
}

// jsonLine is what a structured (JSON) log line says about itself.
type jsonLine struct {
	time  time.Time
	level byte // 'E', 'W', 'I', 'F', 'D' or 0
	rank  int  // -1 if none
	msg   string
}

// parseJSONLine reads one JSON log record ({"ts": "2026-11-25T07:47:06.758Z", "level":
// "info", "rank": 0, "msg": "step 20 loss 2.3", ...}) by the usual key names. The message
// becomes the line's text, so steps, exceptions and faults are recognised as in plain logs.
func parseJSONLine(s string) (jsonLine, bool) {
	out := jsonLine{rank: -1}
	s = strings.TrimSpace(s)
	if !strings.HasSuffix(s, "}") {
		return out, false
	}
	var m map[string]any
	if json.Unmarshal([]byte(s), &m) != nil {
		return out, false
	}
	out.time = jsonTime(m)
	if v := jsonString(m, "level", "levelname", "severity", "lvl"); v != "" {
		switch strings.ToUpper(v)[0] {
		case 'E':
			out.level = 'E'
		case 'W':
			out.level = 'W'
		case 'I', 'N':
			out.level = 'I'
		case 'F', 'C', 'P':
			out.level = 'F'
		case 'D', 'T':
			out.level = 'D'
		}
	}
	for _, k := range []string{"rank", "global_rank", "RANK"} {
		switch v := m[k].(type) {
		case float64:
			out.rank = int(v)
		case string:
			if n, err := strconv.Atoi(v); err == nil {
				out.rank = n
			}
		}
		if out.rank >= 0 {
			break
		}
	}
	out.msg = jsonString(m, "msg", "message", "event")
	return out, true
}

func jsonString(m map[string]any, keys ...string) string {
	for _, k := range keys {
		if v, ok := m[k].(string); ok && v != "" {
			return v
		}
	}
	return ""
}

var jsonTimeLayouts = []string{time.RFC3339Nano, "2006-01-02T15:04:05.999999999", "2006-01-02 15:04:05.999999999",
	"2006-01-02 15:04:05.999999999Z07:00", "2006-01-02 15:04:05,999"}

// jsonTime is the record's time (UTC): an ISO string (no zone = UTC) or Unix seconds.
func jsonTime(m map[string]any) time.Time {
	for _, k := range []string{"ts", "time", "timestamp", "@timestamp", "asctime", "t"} {
		switch v := m[k].(type) {
		case string:
			for _, layout := range jsonTimeLayouts {
				if t, err := time.Parse(layout, v); err == nil {
					return t.UTC()
				}
			}
		case float64:
			if v > 1e9 && v < 1e11 {
				return time.Unix(0, int64(v*1e9)).UTC()
			}
		}
	}
	return time.Time{}
}
