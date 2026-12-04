package xid

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/jadechip/gpudx/internal/runx"
)

// Event is one Xid line found in a log.
type Event struct {
	Time    string `json:"time,omitempty"` // as printed by the log ("1234.567", "Nov 19 08:00:01", ISO)
	PCI     string `json:"pci"`            // normalised "0000:51:00"
	Code    int    `json:"code"`
	PID     int    `json:"pid,omitempty"`
	Process string `json:"process,omitempty"`
	Detail  string `json:"detail,omitempty"`
	Source  string `json:"source,omitempty"` // file name or "dmesg"
	Line    int    `json:"line,omitempty"`
}

var (
	xidRe  = regexp.MustCompile(`NVRM: Xid \((?:PCI:)?([0-9A-Fa-f]{2,8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}(?:\.[0-7])?)\):\s*(\d+),?\s*(.*)$`)
	pidRe  = regexp.MustCompile(`pid=('?<unknown>'?|\d+)`)
	nameRe = regexp.MustCompile(`name=([^,]*)`)
	// time prefixes: "[ 1234.567890]", "[Thu Nov 19 08:00:01 2026]", "2026-11-19T08:00:01+00:00", "Nov 19 08:00:01"
	bracketTime = regexp.MustCompile(`^\s*\[\s*([^\]]+?)\s*\]`)
	isoTime     = regexp.MustCompile(`^(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?)`)
	syslogTime  = regexp.MustCompile(`^([A-Z][a-z]{2}\s+\d{1,2} \d{2}:\d{2}:\d{2})`)
)

// Parse finds every Xid line in text (dmesg, journalctl -k, kern.log, or a job log that
// captured them). source labels the events.
func Parse(text, source string) []Event {
	var evs []Event
	for i, line := range strings.Split(text, "\n") {
		m := xidRe.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		code, err := strconv.Atoi(m[2])
		if err != nil {
			continue
		}
		e := Event{PCI: NormalizePCI(m[1]), Code: code, Source: source, Line: i + 1}
		rest := m[3]
		if p := pidRe.FindStringSubmatch(rest); p != nil {
			e.PID, _ = strconv.Atoi(p[1])
		}
		if n := nameRe.FindStringSubmatch(rest); n != nil {
			e.Process = strings.TrimSpace(n[1])
		}
		e.Detail = cleanDetail(rest)
		e.Time = timeOf(line[:strings.Index(line, "NVRM:")])
		evs = append(evs, e)
	}
	return evs
}

func cleanDetail(rest string) string {
	rest = pidRe.ReplaceAllString(rest, "")
	rest = nameRe.ReplaceAllString(rest, "")
	parts := strings.Split(rest, ",")
	var keep []string
	for _, p := range parts {
		if p = strings.TrimSpace(p); p != "" {
			keep = append(keep, p)
		}
	}
	return strings.Join(keep, ", ")
}

func timeOf(prefix string) string {
	prefix = strings.TrimSpace(prefix)
	if m := isoTime.FindStringSubmatch(prefix); m != nil {
		return m[1]
	}
	if m := syslogTime.FindStringSubmatch(prefix); m != nil {
		return m[1]
	}
	if m := bracketTime.FindStringSubmatch(prefix); m != nil {
		return m[1]
	}
	// "... kernel: [1234.5] " after a syslog prefix we did not recognise
	if i := strings.LastIndex(prefix, "["); i >= 0 {
		if j := strings.Index(prefix[i:], "]"); j > 0 {
			return strings.TrimSpace(prefix[i+1 : i+j])
		}
	}
	return ""
}

// GPURef maps a GPU's PCI address to its index and UUID.
type GPURef struct {
	Index int    `json:"index"`
	UUID  string `json:"uuid"`
	PCI   string `json:"pci"`
}

// GPUMap asks nvidia-smi for index, PCI bus id and UUID of every GPU.
func GPUMap(ctx context.Context) ([]GPURef, error) {
	res, err := runx.Run(ctx, "nvidia-smi", "--query-gpu=index,pci.bus_id,uuid", "--format=csv,noheader")
	if err != nil {
		return nil, err
	}
	var out []GPURef
	for _, line := range strings.Split(res.Stdout, "\n") {
		f := strings.Split(line, ",")
		if len(f) != 3 {
			continue
		}
		idx, err := strconv.Atoi(strings.TrimSpace(f[0]))
		if err != nil {
			continue
		}
		out = append(out, GPURef{Index: idx, PCI: NormalizePCI(f[1]), UUID: strings.TrimSpace(f[2])})
	}
	return out, nil
}

// NormalizePCI turns any PCI address spelling into "0000:51:00" (domain:bus:device, lower
// case, no function), so nvidia-smi's "00000000:51:00.0" and the kernel's "PCI:0000:51:00"
// compare equal.
func NormalizePCI(s string) string {
	s = strings.ToLower(strings.TrimSpace(s))
	s = strings.TrimPrefix(s, "pci:")
	if i := strings.LastIndexByte(s, '.'); i >= 0 {
		s = s[:i]
	}
	parts := strings.Split(s, ":")
	pad := func(x string, n int) string {
		x = strings.TrimLeft(x, "0")
		for len(x) < n {
			x = "0" + x
		}
		return x
	}
	switch len(parts) {
	case 2:
		return "0000:" + pad(parts[0], 2) + ":" + pad(parts[1], 2)
	case 3:
		return pad(parts[0], 4) + ":" + pad(parts[1], 2) + ":" + pad(parts[2], 2)
	}
	return s
}

// ReadKernelLog returns the live kernel log, trying dmesg, journalctl -k and the syslog
// files in turn. Containers usually cannot read any of them; the error then says why for
// each source.
func ReadKernelLog(ctx context.Context) (text, source string, err error) {
	var why, missing []string
	try := func(name string, args ...string) bool {
		res, e := runx.Run(ctx, name, args...)
		out := strings.TrimSpace(res.Stdout)
		switch {
		case e != nil:
			msg := firstLine(res.Stderr)
			if msg == "" {
				msg = e.Error()
				if errors.Is(e, runx.ErrNotFound) {
					msg = "not installed"
				}
			}
			if !strings.HasPrefix(msg, name+":") {
				msg = name + ": " + msg
			}
			why = append(why, strings.TrimSuffix(msg, "."))
		case out == "" || strings.HasPrefix(out, "-- No entries --"):
			why = append(why, name+": no entries")
		default:
			text, source = res.Stdout, strings.TrimSpace(name+" "+strings.Join(args, " "))
			return true
		}
		return false
	}
	if try("dmesg", "-T") || try("journalctl", "-k", "--no-pager", "-q", "-o", "short-iso") {
		return text, source, nil
	}
	for _, p := range []string{"/var/log/kern.log", "/var/log/messages", "/var/log/syslog"} {
		b, e := runx.ReadFile(p)
		if e == nil && len(b) > 0 {
			return string(b), p, nil
		}
		switch {
		case e != nil && errors.Is(e, fs.ErrNotExist):
			missing = append(missing, p)
		case e != nil:
			why = append(why, p+": "+shortErr(e))
		}
	}
	if len(missing) > 0 {
		why = append(why, "no "+strings.Join(missing, ", "))
	}
	return "", "", fmt.Errorf("kernel log not readable (%s)", strings.Join(why, "; "))
}

func shortErr(e error) string {
	s := e.Error()
	if i := strings.LastIndex(s, ": "); i >= 0 {
		return s[i+2:]
	}
	return s
}

func firstLine(s string) string {
	s = strings.TrimSpace(s)
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		return s[:i]
	}
	return s
}

// CodeCount is how often one Xid code appeared.
type CodeCount struct {
	Code   int    `json:"code"`
	Name   string `json:"name"`
	Count  int    `json:"count"`
	First  string `json:"first,omitempty"`
	Last   string `json:"last,omitempty"`
	Action Action `json:"action"`
}

// GPUSummary groups a GPU's Xids.
type GPUSummary struct {
	GPU    *int        `json:"gpu,omitempty"` // nil when the PCI address is not a GPU on this node
	UUID   string      `json:"uuid,omitempty"`
	PCI    string      `json:"pci"`
	Total  int         `json:"total"`
	Codes  []CodeCount `json:"codes"`
	Worst  Action      `json:"worst_action"`
	Procs  []string    `json:"processes,omitempty"`
	Events []Event     `json:"-"`
}

// Summarize groups events per GPU (by PCI address), most serious GPU first.
func Summarize(evs []Event, gpus []GPURef) []GPUSummary {
	byPCI := map[string]*GPUSummary{}
	var order []string
	for _, e := range evs {
		s, ok := byPCI[e.PCI]
		if !ok {
			s = &GPUSummary{PCI: e.PCI}
			for _, g := range gpus {
				if g.PCI == e.PCI {
					idx := g.Index
					s.GPU, s.UUID = &idx, g.UUID
				}
			}
			byPCI[e.PCI] = s
			order = append(order, e.PCI)
		}
		s.Total++
		s.Events = append(s.Events, e)
		a := ActionFor(e.Code, e.Detail)
		if a > s.Worst {
			s.Worst = a
		}
		found := false
		for i := range s.Codes {
			if s.Codes[i].Code == e.Code {
				c := &s.Codes[i]
				c.Count++
				if e.Time != "" {
					c.Last = e.Time
				}
				if a > c.Action {
					c.Action = a
				}
				found = true
			}
		}
		if !found {
			s.Codes = append(s.Codes, CodeCount{Code: e.Code, Name: Get(e.Code).Name, Count: 1, First: e.Time, Last: e.Time, Action: a})
		}
		if e.Process != "" && !contains(s.Procs, e.Process) {
			s.Procs = append(s.Procs, e.Process)
		}
	}
	out := make([]GPUSummary, 0, len(order))
	for _, k := range order {
		s := byPCI[k]
		sort.SliceStable(s.Codes, func(i, j int) bool { return s.Codes[i].Action > s.Codes[j].Action })
		out = append(out, *s)
	}
	sort.SliceStable(out, func(i, j int) bool {
		if out[i].Worst != out[j].Worst {
			return out[i].Worst > out[j].Worst
		}
		return gpuIdx(out[i]) < gpuIdx(out[j])
	})
	return out
}

func gpuIdx(s GPUSummary) int {
	if s.GPU == nil {
		return 1 << 20
	}
	return *s.GPU
}

func contains(ss []string, s string) bool {
	for _, x := range ss {
		if x == s {
			return true
		}
	}
	return false
}
