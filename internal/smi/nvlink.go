package smi

import (
	"context"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/jadechip/gpudx/internal/runx"
)

// NVLinkGPU is one GPU's NVLinks, merged from `nvidia-smi nvlink -s` (state, speed),
// `nvlink -gt d` (data counters) and `nvlink -e` (error counters).
type NVLinkGPU struct {
	Index int    `json:"index"`
	Name  string `json:"name"`
	UUID  string `json:"uuid"`
	Links []Link `json:"links"`
}

// Link is one NVLink of one GPU.
type Link struct {
	ID       int              `json:"link"`
	State    string           `json:"state,omitempty"` // raw status text: "25 GB/s", "<inactive>"
	Active   bool             `json:"active"`
	SpeedGBs Value            `json:"speed_gbs"` // per direction, as nvidia-smi reports it
	TxKiB    Value            `json:"tx_kib"`    // cumulative data transmitted
	RxKiB    Value            `json:"rx_kib"`    // cumulative data received
	Errors   map[string]Value `json:"errors,omitempty"`
}

// ErrorTotal sums the link's error counters (keys containing "Error"; BER ratios and
// packet counts are not errors).
func (l Link) ErrorTotal() float64 {
	t := 0.0
	for k, v := range l.Errors {
		if v.OK() && strings.Contains(strings.ToLower(k), "error") {
			t += v.F()
		}
	}
	return t
}

// Error returns one named counter ("Replay", "Recovery", "CRC"), matching loosely.
func (l Link) Error(name string) Value {
	name = strings.ToLower(name)
	for k, v := range l.Errors {
		if strings.HasPrefix(strings.ToLower(k), name) {
			return v
		}
	}
	return NA
}

// ActiveLinks counts active links; Supported reports whether nvidia-smi listed any.
func (g NVLinkGPU) ActiveLinks() (active, total int) {
	for _, l := range g.Links {
		if l.State != "" {
			total++
			if l.Active {
				active++
			}
		}
	}
	return
}

// Bandwidth is the sum of active link speeds (GB/s per direction).
func (g NVLinkGPU) Bandwidth() float64 {
	t := 0.0
	for _, l := range g.Links {
		if l.Active && l.SpeedGBs.OK() {
			t += l.SpeedGBs.F()
		}
	}
	return t
}

// Traffic sums Tx and Rx counters (KiB) over all links; ok=false if not reported.
func (g NVLinkGPU) Traffic() (tx, rx float64, ok bool) {
	for _, l := range g.Links {
		if l.TxKiB.OK() {
			tx += l.TxKiB.F()
			ok = true
		}
		if l.RxKiB.OK() {
			rx += l.RxKiB.F()
			ok = true
		}
	}
	return
}

// NVLinkStatus runs `nvidia-smi nvlink -s` (link state and speed).
func NVLinkStatus(ctx context.Context) ([]NVLinkGPU, error) { return nvlinkRun(ctx, "-s") }

// NVLinkCounters runs `nvidia-smi nvlink -gt d` (cumulative Tx/Rx data per link).
func NVLinkCounters(ctx context.Context) ([]NVLinkGPU, error) { return nvlinkRun(ctx, "-gt", "d") }

// NVLinkErrors runs `nvidia-smi nvlink -e` (replay / recovery / CRC error counters).
func NVLinkErrors(ctx context.Context) ([]NVLinkGPU, error) { return nvlinkRun(ctx, "-e") }

func nvlinkRun(ctx context.Context, args ...string) ([]NVLinkGPU, error) {
	res, err := runx.Run(ctx, "nvidia-smi", append([]string{"nvlink"}, args...)...)
	if err != nil {
		return nil, Explain(err, res)
	}
	return ParseNVLink(res.Stdout), nil
}

// NVLinks returns state, counters and errors merged. Only `nvlink -s` is required;
// the counters and errors are filled in when the driver supports them.
func NVLinks(ctx context.Context) ([]NVLinkGPU, error) {
	type res struct {
		g   []NVLinkGPU
		err error
	}
	cnt, errs := make(chan res, 1), make(chan res, 1)
	go func() { g, err := NVLinkCounters(ctx); cnt <- res{g, err} }()
	go func() { g, err := NVLinkErrors(ctx); errs <- res{g, err} }()
	st, err := NVLinkStatus(ctx)
	c, e := <-cnt, <-errs
	if err != nil {
		return nil, err
	}
	if c.err == nil {
		st = MergeNVLink(st, c.g)
	}
	if e.err == nil {
		st = MergeNVLink(st, e.g)
	}
	return st, nil
}

var (
	nvGPURE     = regexp.MustCompile(`^GPU (\d+): (.*?)\s*\(UUID: ([^)]+)\)`)
	nvLinkRE    = regexp.MustCompile(`^\s*Link (\d+):\s*(.*)$`)
	nvDataRE    = regexp.MustCompile(`^(?:Data |Raw )?(Tx|Rx)\s*:\s*(\d+)\s*KiB`)
	nvLegacyRE  = regexp.MustCompile(`(Tx|Rx)\d*:\s*(\d+)\s*KBytes`)
	nvCounterRE = regexp.MustCompile(`^([A-Za-z][A-Za-z0-9 _-]*?):\s*(\S+)`)
)

// ParseNVLink parses the output of `nvidia-smi nvlink -s`, `-gt d`, `-e` (or several of
// them concatenated). GPUs without NVLink appear with no links.
func ParseNVLink(out string) []NVLinkGPU {
	var gpus []NVLinkGPU
	var cur *NVLinkGPU
	linkOf := func(id int) *Link {
		for i := range cur.Links {
			if cur.Links[i].ID == id {
				return &cur.Links[i]
			}
		}
		cur.Links = append(cur.Links, Link{ID: id, SpeedGBs: NA, TxKiB: NA, RxKiB: NA})
		return &cur.Links[len(cur.Links)-1]
	}
	for _, line := range strings.Split(out, "\n") {
		if m := nvGPURE.FindStringSubmatch(line); m != nil {
			idx, _ := strconv.Atoi(m[1])
			gpus = append(gpus, NVLinkGPU{Index: idx, Name: m[2], UUID: m[3]})
			cur = &gpus[len(gpus)-1]
			continue
		}
		m := nvLinkRE.FindStringSubmatch(line)
		if m == nil || cur == nil {
			continue
		}
		id, _ := strconv.Atoi(m[1])
		rest := strings.TrimSpace(m[2])
		l := linkOf(id)
		switch {
		case nvDataRE.MatchString(rest):
			d := nvDataRE.FindStringSubmatch(rest)
			setTxRx(l, d[1], d[2])
		case nvLegacyRE.MatchString(rest):
			for _, d := range nvLegacyRE.FindAllStringSubmatch(rest, -1) {
				setTxRx(l, d[1], d[2])
			}
		case strings.Contains(rest, "GB/s"):
			l.State, l.Active, l.SpeedGBs = rest, true, ParseValue(rest)
		case strings.Contains(strings.ToLower(rest), "inactive"), strings.Contains(strings.ToLower(rest), "not supported"):
			l.State, l.Active = rest, false
		case nvCounterRE.MatchString(rest):
			c := nvCounterRE.FindStringSubmatch(rest)
			if l.Errors == nil {
				l.Errors = map[string]Value{}
			}
			l.Errors[strings.TrimSpace(c[1])] = ParseValue(c[2])
		}
	}
	for i := range gpus {
		sort.Slice(gpus[i].Links, func(a, b int) bool { return gpus[i].Links[a].ID < gpus[i].Links[b].ID })
	}
	return gpus
}

func setTxRx(l *Link, dir, n string) {
	v := ParseValue(n)
	if dir == "Tx" {
		l.TxKiB = v
	} else {
		l.RxKiB = v
	}
}

// MergeNVLink overlays src onto dst by GPU index and link ID (fields src knows win).
func MergeNVLink(dst, src []NVLinkGPU) []NVLinkGPU {
	for _, sg := range src {
		gi := -1
		for i := range dst {
			if dst[i].Index == sg.Index {
				gi = i
				break
			}
		}
		if gi < 0 {
			dst = append(dst, sg)
			continue
		}
		g := &dst[gi]
		for _, sl := range sg.Links {
			li := -1
			for i := range g.Links {
				if g.Links[i].ID == sl.ID {
					li = i
					break
				}
			}
			if li < 0 {
				g.Links = append(g.Links, sl)
				continue
			}
			l := &g.Links[li]
			if sl.State != "" {
				l.State, l.Active, l.SpeedGBs = sl.State, sl.Active, sl.SpeedGBs
			}
			if sl.TxKiB.OK() {
				l.TxKiB = sl.TxKiB
			}
			if sl.RxKiB.OK() {
				l.RxKiB = sl.RxKiB
			}
			for k, v := range sl.Errors {
				if l.Errors == nil {
					l.Errors = map[string]Value{}
				}
				l.Errors[k] = v
			}
		}
		sort.Slice(g.Links, func(a, b int) bool { return g.Links[a].ID < g.Links[b].ID })
	}
	return dst
}
