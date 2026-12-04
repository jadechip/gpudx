package around

import (
	"context"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/jadechip/gpudx/internal/prom"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/ui"
	"github.com/jadechip/gpudx/internal/xid"
)

type kind int

const (
	gauge kind = iota
	counter
	xidCode
)

// metricDef says how to read and judge one metric.
type metricDef struct {
	Name   string
	Label  string
	Unit   string // %, W, MiB, MHz, °C, ratio, B/s, "" (count)
	Kind   kind
	Abs    float64 // a change bigger than this is notable...
	Rel    float64 // ...or bigger than this fraction of the normal level
	Zero   bool    // sparkline scaled from 0
	Always bool    // always shown in the panel, even when steady
}

var dcgmDefs = []metricDef{
	{Name: "DCGM_FI_DEV_GPU_UTIL", Label: "util", Unit: "%", Abs: 25, Zero: true, Always: true},
	{Name: "DCGM_FI_DEV_POWER_USAGE", Label: "power", Unit: "W", Abs: 50, Rel: 0.45, Zero: true, Always: true},
	{Name: "DCGM_FI_DEV_FB_USED", Label: "memory used", Unit: "MiB", Abs: 1024, Rel: 0.25, Zero: true},
	{Name: "DCGM_FI_DEV_SM_CLOCK", Label: "SM clock", Unit: "MHz", Abs: 250},
	{Name: "DCGM_FI_DEV_GPU_TEMP", Label: "temp", Unit: "°C", Abs: 10},
	{Name: "DCGM_FI_DEV_XID_ERRORS", Label: "Xid", Kind: xidCode},
	{Name: "DCGM_FI_DEV_PCIE_REPLAY_COUNTER", Label: "PCIe replays", Kind: counter},
	{Name: "DCGM_FI_DEV_ECC_DBE_VOL_TOTAL", Label: "ECC double-bit errors", Kind: counter},
}

func profDef(name string) metricDef {
	label := strings.ToLower(strings.ReplaceAll(strings.TrimPrefix(name, "DCGM_FI_PROF_"), "_", " "))
	d := metricDef{Name: name, Label: label, Unit: "ratio", Abs: 0.25, Zero: true}
	if strings.Contains(name, "BYTES") {
		d.Unit, d.Abs, d.Rel = "B/s", 0, 0.5
	}
	return d
}

func fmtV(v float64, unit string) string {
	if math.IsNaN(v) {
		return "?"
	}
	switch unit {
	case "%":
		return fmt.Sprintf("%.0f%%", v)
	case "ratio":
		return fmt.Sprintf("%.0f%%", 100*v)
	case "W":
		return fmt.Sprintf("%.0f W", v)
	case "MiB":
		return ui.Bytes(v * 1024 * 1024)
	case "MHz":
		return fmt.Sprintf("%.0f MHz", v)
	case "°C":
		return fmt.Sprintf("%.0f °C", v)
	case "B/s":
		return ui.Bytes(v) + "/s"
	case "/s":
		return humanRate(v) + "/s"
	case "steps/s":
		return fmt.Sprintf("%.1f", v)
	}
	if v == math.Trunc(v) && math.Abs(v) < 1e15 {
		return strconv.FormatFloat(v, 'f', 0, 64)
	}
	return strconv.FormatFloat(v, 'g', 4, 64)
}

func humanRate(v float64) string {
	switch a := math.Abs(v); {
	case a >= 1e9:
		return fmt.Sprintf("%.2fG", v/1e9)
	case a >= 1e6:
		return fmt.Sprintf("%.2fM", v/1e6)
	case a >= 1e4:
		return fmt.Sprintf("%.0fk", v/1e3)
	case a >= 100:
		return fmt.Sprintf("%.0f", v)
	}
	return fmt.Sprintf("%.1f", v)
}

// change is one excursion of a series away from its normal level.
type change struct {
	Start  time.Time
	From   float64 // normal level (median before the target time)
	To     float64 // the extreme of the excursion
	Back   time.Time
	BackTo float64
}

func median(xs []float64) float64 {
	if len(xs) == 0 {
		return math.NaN()
	}
	s := append([]float64(nil), xs...)
	sort.Float64s(s)
	return s[len(s)/2]
}

// detect finds excursions bigger than the def's threshold away from the normal level (see
// baseline). An excursion already under way at the first sample is a level from before the
// window (a job starting, a GPU warming up), not a change, and is skipped.
func detect(ss []prom.Sample, from, at time.Time, d metricDef) []change {
	if len(ss) < 3 {
		return nil
	}
	base := baseline(ss, from, at)
	thr := math.Max(d.Abs, d.Rel*math.Abs(base))
	if thr <= 0 {
		thr = 1e-9
	}
	spacing := medianSpacing(ss)
	keep := func(c *change) bool {
		// A one-sample blip only counts when it is big: twice the threshold, or a fall to a
		// quarter of the normal level.
		short := !c.Back.IsZero() && c.Back.Sub(c.Start) <= spacing+spacing/2
		dev := math.Abs(c.To - c.From)
		return !short || dev >= 2*thr || dev >= 0.75*math.Abs(c.From)
	}
	var out []change
	var cur *change
	atStart := false
	for i, s := range ss {
		dev := math.Abs(s.V-base) > thr
		switch {
		case dev && cur == nil:
			cur = &change{Start: s.T, From: base, To: s.V}
			atStart = i == 0
		case dev:
			if math.Abs(s.V-base) > math.Abs(cur.To-base) {
				cur.To = s.V
			}
		case cur != nil:
			cur.Back, cur.BackTo = s.T, s.V
			if !atStart && keep(cur) {
				out = append(out, *cur)
			}
			cur = nil
		}
	}
	if cur != nil && !atStart {
		out = append(out, *cur)
	}
	return out
}

// baseline is a series' normal level just before ref (where the action is: the drop the
// logs found, else the time asked about): the median of the last six samples before it
// (half a minute at the usual 5 s scrape), widening to the quarter window, half window,
// everything before ref, then the first third, when there are too few samples.
func baseline(ss []prom.Sample, from, ref time.Time) float64 {
	var last []float64
	for i := len(ss) - 1; i >= 0 && len(last) < 6; i-- {
		if ss[i].T.Before(ref) {
			last = append(last, ss[i].V)
		}
	}
	if len(last) >= 3 {
		return median(last)
	}
	at := ref
	for _, start := range []time.Time{at.Add(-at.Sub(from) / 4), at.Add(-at.Sub(from) / 2), from} {
		var vs []float64
		for _, s := range ss {
			if s.T.Before(at) && !s.T.Before(start) {
				vs = append(vs, s.V)
			}
		}
		if len(vs) >= 3 {
			return median(vs)
		}
	}
	var vs []float64
	for _, s := range ss[:max(min(3, len(ss)), len(ss)/3)] {
		vs = append(vs, s.V)
	}
	return median(vs)
}

// nearest picks the change closest to at.
func nearest(cs []change, at time.Time) *change {
	var best *change
	bd := time.Duration(math.MaxInt64)
	for i := range cs {
		end := cs[i].Back
		if end.IsZero() {
			end = cs[i].Start.Add(time.Hour)
		}
		d := time.Duration(0)
		if at.Before(cs[i].Start) {
			d = cs[i].Start.Sub(at)
		} else if at.After(end) {
			d = at.Sub(end)
		}
		if d < bd {
			best, bd = &cs[i], d
		}
	}
	return best
}

// spark draws a sparkline of ss over [from, to] with a ┃ at the target time; each cell
// shows the sample farthest from the series' median (so dips and spikes survive
// downsampling) and a blank where Prometheus has no sample.
func spark(ss []prom.Sample, from, to, at time.Time, width int, zero bool) string {
	ticks := []rune("▁▂▃▄▅▆▇█")
	span := to.Sub(from).Seconds()
	if span <= 0 || width <= 0 {
		return ""
	}
	var all []float64
	for _, s := range ss {
		all = append(all, s.V)
	}
	med := median(all)
	vals := make([]float64, width)
	have := make([]bool, width)
	for _, s := range ss {
		i := int(float64(width) * s.T.Sub(from).Seconds() / span)
		if i < 0 || i >= width || math.IsNaN(s.V) {
			continue
		}
		if !have[i] || math.Abs(s.V-med) > math.Abs(vals[i]-med) {
			vals[i], have[i] = s.V, true
		}
	}
	lo, hi := math.Inf(1), math.Inf(-1)
	for i, v := range vals {
		if have[i] {
			lo, hi = math.Min(lo, v), math.Max(hi, v)
		}
	}
	if zero {
		lo = math.Min(lo, 0)
	}
	mark := int(float64(width) * at.Sub(from).Seconds() / span)
	var b strings.Builder
	for i := 0; i < width; i++ {
		if i == mark {
			b.WriteRune('┃')
		}
		switch {
		case !have[i]:
			b.WriteRune(' ')
		case hi-lo <= 1e-12:
			if zero && hi == 0 {
				b.WriteRune(ticks[0])
			} else {
				b.WriteRune(ticks[3])
			}
		default:
			b.WriteRune(ticks[int(math.Round((vals[i]-lo)/(hi-lo)*float64(len(ticks)-1)))])
		}
	}
	if mark >= width {
		b.WriteRune('┃')
	}
	return b.String()
}

func minMax(ss []prom.Sample) (float64, float64) {
	lo, hi := math.Inf(1), math.Inf(-1)
	for _, s := range ss {
		if !math.IsNaN(s.V) {
			lo, hi = math.Min(lo, s.V), math.Max(hi, s.V)
		}
	}
	return lo, hi
}

// MetricFacts is what Prometheus says about the window.
type MetricFacts struct {
	URL           string      `json:"url"`
	Changes       []string    `json:"changes,omitempty"`
	TargetGaps    []TargetGap `json:"target_gaps,omitempty"`
	PrevMax       *int        `json:"prev_max_step,omitempty"` // highest *_last_step before the first reset
	ResetAt       time.Time   `json:"reset_at,omitzero"`       // first time a rank's step went backwards
	PrevMaxCut    time.Time   `json:"-"`                       // PrevMax counts samples before this
	ResumedTo     *int        `json:"resumed_from_step,omitempty"`
	resumedAt     time.Time
	Events        []Event `json:"-"`
	gpuDrop       *gpuGroup
	gpuDropText   string
	powerDrop     *gpuGroup
	powerDropText string
	rateDrop      string
	prevReset     time.Time
	rateChange    *change           // the throughput series' drop nearest the focus
	rankOf        map[string]string // instance → rank
	gpuRank       map[string]string // GPU index → rank
	steadyNote    []string
}

type gpuGroup struct {
	label            string
	first            string // GPU that changed first
	firstAt, lastAt  time.Time
	back             time.Time
	n                int
	from, toLo, toHi float64
	unit             string
	gpus             []int
	others           string // GPUs that did not change, and their level
}

type mctx struct {
	ctx      context.Context
	c        *prom.Client
	at       time.Time
	focus    time.Time // where the action is: the logs' drop time, else at
	restart  time.Time // when the logs say torchrun restarted the workers (zero if not)
	untilNow bool      // to is now (the window would reach into the future)
	from, to time.Time
	sec      *report.Section
	facts    *MetricFacts
	panel    *report.Table
}

const sparkW = 48

// probeMetrics reads DCGM, target health, training metrics and --metric queries.
// focusKnown says the logs found the moment things went wrong; without it the training
// metrics' own drop (if any) becomes the focus for judging GPUs and scrape targets.
func probeMetrics(ctx context.Context, c *prom.Client, at, focus, restart, from, to time.Time, untilNow, focusKnown bool, extras []string, sec *report.Section) *MetricFacts {
	from, to = from.Truncate(time.Second), to.Truncate(time.Second)
	if focus.IsZero() {
		focus = at
	}
	m := &mctx{ctx: ctx, c: c, at: at, focus: focus, restart: restart, from: from, to: to, untilNow: untilNow, sec: sec, facts: &MetricFacts{URL: c.URL, rankOf: map[string]string{}, gpuRank: map[string]string{}}}
	sec.Source("Prometheus " + c.URL)
	names, err := c.LabelValues(ctx, "__name__", from, to)
	if err != nil {
		sec.Skipped = "Prometheus at " + c.URL + ": " + err.Error()
		return m.facts
	}
	if len(names) == 0 {
		sec.Skipped = fmt.Sprintf("Prometheus at %s has no samples between %s and %s (outside its retention?)", c.URL, from.Format("15:04:05"), to.Format("15:04:05"))
		return m.facts
	}
	has := map[string]bool{}
	for _, n := range names {
		has[n] = true
	}
	head := fmt.Sprintf("−%s %s ┃ %s +%s", ui.Dur(at.Sub(from)), strings.Repeat("·", 8), at.Format("15:04:05"), ui.Dur(to.Sub(at)))
	if untilNow {
		head = fmt.Sprintf("−%s %s ┃ %s → now +%s", ui.Dur(at.Sub(from)), strings.Repeat("·", 8), at.Format("15:04:05"), ui.Dur(to.Sub(at)))
	}
	m.panel = report.NewTable("METRIC", "SERIES", head, "RANGE", "CHANGE")
	m.panel.Title = "Metrics around " + at.Format("15:04:05") + " (┃ marks it; blank = no sample)"
	m.training(names)
	if rc := m.facts.rateChange; rc != nil && !focusKnown {
		m.focus = rc.Start
	}
	m.mapGPURanks(names)
	for _, d := range dcgmDefs {
		if has[d.Name] {
			m.dcgm(d)
		}
	}
	for _, n := range names {
		if strings.HasPrefix(n, "DCGM_FI_PROF_") {
			m.dcgm(profDef(n))
		}
	}
	if has["up"] {
		m.up()
	}
	for _, q := range extras {
		m.extra(q)
	}
	if len(m.panel.Rows) > 0 {
		sec.AddTable(m.panel)
	}
	if len(m.facts.steadyNote) > 0 {
		sec.Notes = append(sec.Notes, "steady on every GPU: "+strings.Join(m.facts.steadyNote, ", "))
	}
	return m.facts
}

func (m *mctx) raw(sel string) []prom.Series {
	ss, err := m.c.Raw(m.ctx, sel, m.from, m.to)
	if err != nil {
		m.sec.Notes = append(m.sec.Notes, "query "+sel+": "+err.Error())
		return nil
	}
	return ss
}

func (m *mctx) event(t time.Time, src, what, detail string, sev report.Severity, ref string) {
	m.facts.Events = append(m.facts.Events, Event{T: t, Source: src, What: what, Detail: detail, Sev: sev, Ref: ref})
}

// mapGPURanks reads which rank runs on which GPU from an *_info metric with gpu_uuid and
// rank labels (e.g. trainer_info), joined with DCGM's UUID label.
func (m *mctx) mapGPURanks(names []string) {
	info := ""
	for _, n := range names {
		if strings.HasSuffix(n, "_info") && !strings.HasPrefix(n, "prometheus_") && !strings.HasPrefix(n, "go_") {
			info = n
			break
		}
	}
	if info == "" {
		return
	}
	ss, err := m.c.Query(m.ctx, info, m.at)
	if err != nil {
		return
	}
	uuidRank := map[string]string{}
	for _, s := range ss {
		if u, r := s.Labels["gpu_uuid"], s.Labels["rank"]; u != "" && r != "" {
			uuidRank[u] = r
		}
	}
	if len(uuidRank) == 0 {
		return
	}
	us, err := m.c.Query(m.ctx, "DCGM_FI_DEV_GPU_UTIL", m.at)
	if err != nil {
		return
	}
	for _, s := range us {
		if r, ok := uuidRank[s.Labels["UUID"]]; ok {
			m.facts.gpuRank[s.Labels["gpu"]] = r
		}
	}
}

func (m *mctx) gpuName(s prom.Series) string {
	g := s.Labels["gpu"]
	if g == "" {
		return seriesLabel(s)
	}
	n := "GPU " + g
	if r, ok := m.facts.gpuRank[g]; ok {
		n += " (rank " + r + ")"
	}
	return n
}

func seriesLabel(s prom.Series) string {
	if r := s.Labels["rank"]; r != "" {
		return "rank " + r
	}
	var kv []string
	for k, v := range s.Labels {
		if k != "__name__" && k != "job" {
			kv = append(kv, k+"="+v)
		}
	}
	sort.Strings(kv)
	if len(kv) == 0 {
		return "-"
	}
	return strings.Join(kv, ",")
}

// endText names the end of the window: "11:52:00", or "11:50:46 (now)".
func (m *mctx) endText() string {
	if m.untilNow {
		return m.to.Format("15:04:05") + " (now)"
	}
	return m.to.Format("15:04:05")
}

func (m *mctx) changeText(c *change, d metricDef) string {
	s := fmt.Sprintf("%s→%s at %s", fmtV(c.From, d.Unit), fmtV(c.To, d.Unit), c.Start.Format("15:04:05"))
	if !c.Back.IsZero() {
		s += fmt.Sprintf(", back to %s at %s", fmtV(c.BackTo, d.Unit), c.Back.Format("15:04:05"))
	} else {
		s += " (not back by " + m.endText() + ")"
	}
	return s
}

// dcgm adds one DCGM metric: a panel row per GPU, and its changes clustered across GPUs
// (the same thing happening on several GPUs within 15 s is one event).
func (m *mctx) dcgm(d metricDef) {
	ss := m.raw(d.Name)
	if len(ss) == 0 {
		return
	}
	type item struct {
		series int
		gpu    int
		c      change
	}
	var items []item
	cells := make([]report.Cell, len(ss))
	changed := false
	lo, hi := math.Inf(1), math.Inf(-1)
	for i, s := range ss {
		a, b := minMax(s.Samples)
		lo, hi = math.Min(lo, a), math.Max(hi, b)
		switch d.Kind {
		case counter:
			if inc, first := counterIncrease(s.Samples); inc > 0 {
				changed = true
				sev := report.Warn
				if strings.Contains(d.Name, "ECC") {
					sev = report.Bad
				}
				cells[i] = report.C(sev, fmt.Sprintf("+%s from %s", fmtV(inc, ""), first.Format("15:04:05")))
				m.event(first, "dcgm", fmt.Sprintf("%s %s +%s", m.gpuName(s), d.Label, fmtV(inc, "")), "in the window", sev, d.Name)
			}
		case xidCode:
			for j, x := range s.Samples {
				if x.V != 0 && (j == 0 || s.Samples[j-1].V != x.V) {
					changed = true
					code := int(x.V)
					cells[i] = report.C(report.Bad, fmt.Sprintf("Xid %d at %s", code, x.T.Format("15:04:05")))
					m.event(x.T, "dcgm", fmt.Sprintf("%s Xid %d", m.gpuName(s), code), xid.Get(code).Name, report.Bad, d.Name)
				}
			}
		default:
			g, _ := strconv.Atoi(s.Labels["gpu"])
			for _, c := range detect(s.Samples, m.from, m.focus, d) {
				items = append(items, item{i, g, c})
			}
		}
	}
	// Cluster the gauge changes by start time.
	sort.SliceStable(items, func(a, b int) bool { return items[a].c.Start.Before(items[b].c.Start) })
	var clusters [][]item
	for _, it := range items {
		n := len(clusters)
		if n > 0 && it.c.Start.Sub(clusters[n-1][0].c.Start) <= 15*time.Second {
			clusters[n-1] = append(clusters[n-1], it)
		} else {
			clusters = append(clusters, []item{it})
		}
	}
	var focusCl []item
	bd := time.Duration(math.MaxInt64)
	for _, cl := range clusters {
		changed = true
		cs := make([]change, len(cl))
		for k, it := range cl {
			cs[k] = it.c
		}
		if c := nearest(cs, m.focus); c != nil {
			dd := absDur(c.Start.Sub(m.focus))
			if !c.Back.IsZero() && m.focus.After(c.Start) && m.focus.Before(c.Back) {
				dd = 0
			}
			if dd < bd {
				bd, focusCl = dd, cl
			}
		}
	}
	inFocus := map[int]bool{}
	for _, it := range focusCl {
		if !inFocus[it.series] {
			inFocus[it.series] = true
			cells[it.series] = report.C(report.Warn, m.changeText(&it.c, d))
		}
	}
	for _, it := range items { // GPUs not in the focus cluster: their own nearest change
		if !inFocus[it.series] && cells[it.series].Text == "" {
			var mine []change
			for _, x := range items {
				if x.series == it.series {
					mine = append(mine, x.c)
				}
			}
			if c := nearest(mine, m.focus); c != nil {
				cells[it.series] = report.C(report.None, m.changeText(c, d))
			}
		}
	}
	for _, cl := range clusters {
		grp := &gpuGroup{label: d.Label, unit: d.Unit}
		seen := map[int]bool{}
		for _, it := range cl {
			if seen[it.series] {
				continue
			}
			seen[it.series] = true
			c, name := it.c, m.gpuName(ss[it.series])
			if grp.n == 0 {
				grp.first, grp.firstAt, grp.lastAt, grp.back, grp.from, grp.toLo, grp.toHi = name, c.Start, c.Start, c.Back, c.From, c.To, c.To
			} else {
				grp.lastAt = later(grp.lastAt, c.Start)
				if c.Back.IsZero() || (!grp.back.IsZero() && c.Back.After(grp.back)) {
					grp.back = c.Back
				}
				grp.toLo, grp.toHi = math.Min(grp.toLo, c.To), math.Max(grp.toHi, c.To)
			}
			grp.n++
			grp.gpus = append(grp.gpus, it.gpu)
		}
		if grp.n < len(ss) {
			var rest []int
			var lv []float64
			for i, s := range ss {
				if !seen[i] {
					g, _ := strconv.Atoi(s.Labels["gpu"])
					rest = append(rest, g)
					lv = append(lv, baseline(s.Samples, m.from, m.focus))
				}
			}
			sort.Ints(rest)
			lo, hi := math.Inf(1), math.Inf(-1)
			for _, v := range lv {
				lo, hi = math.Min(lo, v), math.Max(hi, v)
			}
			grp.others = fmt.Sprintf("GPU%s %s unchanged (%s)", pluralS(len(rest)), ui.Ranks(rest), rangeText(lo, hi, d.Unit))
		}
		m.groupEvent(grp, len(ss), len(focusCl) > 0 && cl[0].c.Start.Equal(focusCl[0].c.Start))
	}
	if !changed && !d.Always {
		m.facts.steadyNote = append(m.facts.steadyNote, d.Label+" "+rangeText(lo, hi, d.Unit))
		return
	}
	for i, s := range ss {
		a, b := minMax(s.Samples)
		label := ""
		if i == 0 {
			label = d.Label
		}
		m.panel.RowCells(report.C(report.None, label), report.C(report.None, m.gpuName(s)),
			report.C(report.None, spark(s.Samples, m.from, m.to, m.at, sparkW, d.Zero)),
			report.C(report.None, rangeText(a, b, d.Unit)), cells[i])
	}
}

func pluralS(n int) string {
	if n == 1 {
		return ""
	}
	return "s"
}

func rangeText(lo, hi float64, unit string) string {
	if math.IsInf(lo, 0) {
		return "-"
	}
	if fmtV(lo, unit) == fmtV(hi, unit) {
		return fmtV(lo, unit)
	}
	return fmtV(lo, unit) + "–" + fmtV(hi, unit)
}

// groupEvent turns per-GPU changes of one metric into one timeline row.
func (m *mctx) groupEvent(g *gpuGroup, total int, focus bool) {
	sort.Ints(g.gpus)
	to := fmtV(g.toLo, g.unit)
	if fmtV(g.toLo, g.unit) != fmtV(g.toHi, g.unit) {
		to = fmtV(g.toLo, g.unit) + "–" + fmtV(g.toHi, g.unit)
	}
	who := g.first
	if g.n > 1 {
		who = "GPUs " + ui.Ranks(g.gpus)
		if g.n == total && total > 1 {
			who = fmt.Sprintf("all %d GPUs", total)
		}
	}
	what := fmt.Sprintf("%s %s %s→%s", who, g.label, fmtV(g.from, g.unit), to)
	var det []string
	if g.n > 1 && g.lastAt.Sub(g.firstAt) >= time.Second {
		det = append(det, fmt.Sprintf("%s first, the others by %s", g.first, g.lastAt.Format("15:04:05")))
	}
	if !g.back.IsZero() {
		det = append(det, "back by "+g.back.Format("15:04:05"))
	} else {
		det = append(det, "not back by "+m.endText())
	}
	if g.others != "" {
		det = append(det, g.others)
	}
	// Utilization changes always make the timeline; power, clocks, memory and temperature
	// follow load, so they only do near the focus (the panel still shows all of them).
	if g.label == "util" || absDur(g.firstAt.Sub(m.focus)) <= time.Minute {
		m.event(g.firstAt, "dcgm", what, strings.Join(det, "; "), report.Warn, "DCGM")
	}
	text := fmt.Sprintf("%s at %s (%s)", what, g.firstAt.Format("15:04:05"), strings.Join(det, "; "))
	m.facts.Changes = append(m.facts.Changes, text)
	near := absDur(g.firstAt.Sub(m.focus)) <= time.Minute || (m.focus.After(g.firstAt) && (g.back.IsZero() || m.focus.Before(g.back)))
	switch {
	case focus && near && g.label == "util" && g.toLo < g.from:
		m.facts.gpuDrop = g
		m.facts.gpuDropText = text
	case focus && near && g.label == "power" && g.toHi < 0.5*g.from:
		m.facts.powerDrop = g
		m.facts.powerDropText = text
	}
}

func counterIncrease(ss []prom.Sample) (float64, time.Time) {
	inc := 0.0
	var first time.Time
	for i := 1; i < len(ss); i++ {
		if d := ss[i].V - ss[i-1].V; d > 0 {
			inc += d
			if first.IsZero() {
				first = ss[i].T
			}
		}
	}
	return inc, first
}

type gap struct {
	name       string
	down, back time.Time // back is zero when still down at the end
	last       time.Time
}

// TargetGap is a scrape target (or several at once) that stopped answering.
type TargetGap struct {
	Who   string    `json:"who"` // "scrape target 127.0.0.1:8002 (rank 2)" or "4 scrape targets (ranks 0-3)"
	Text  string    `json:"text"`
	Down  time.Time `json:"down"`
	Back  time.Time `json:"back,omitzero"`
	Focus bool      `json:"near_focus"`
}

// up reports scrape targets that stopped answering, appeared or disappeared.
func (m *mctx) up() {
	ss := m.raw("up")
	var gaps []gap
	for _, s := range ss {
		inst := s.Labels["instance"]
		name := inst
		if r := m.facts.rankOf[inst]; r != "" {
			name += " (rank " + r + ")"
		} else if j := s.Labels["job"]; j != "" {
			name += " (" + j + ")"
		}
		var cur *gap
		for _, x := range s.Samples {
			switch {
			case x.V == 0 && cur == nil:
				cur = &gap{name: name, down: x.T}
			case x.V != 0 && cur != nil:
				cur.back = x.T
				gaps = append(gaps, *cur)
				cur = nil
			}
		}
		if cur != nil {
			cur.last = s.Last().T
			gaps = append(gaps, *cur)
		}
		if spacing := medianSpacing(s.Samples); spacing > 0 && len(s.Samples) > 0 {
			if f := s.Samples[0].T; f.Sub(m.from) > 3*spacing {
				m.event(f, "prom", name+" appeared", "Prometheus started scraping it (a job or exporter started)", report.Info, "up")
			}
			if l := s.Last().T; m.to.Sub(l) > 3*spacing {
				m.event(l, "prom", name+" disappeared", "Prometheus stopped scraping it after this (target removed: the job or exporter ended)", report.Info, "up")
			}
		}
	}
	// Targets that went down within 30 s of each other went down together.
	sort.SliceStable(gaps, func(i, j int) bool { return gaps[i].down.Before(gaps[j].down) })
	for i := 0; i < len(gaps); {
		j := i + 1
		for j < len(gaps) && gaps[j].down.Sub(gaps[i].down) <= 30*time.Second && (gaps[j].back.IsZero() == gaps[i].back.IsZero()) {
			j++
		}
		cl := gaps[i:j]
		i = j
		who := cl[0].name
		if len(cl) > 1 {
			var names []string
			var ranks []int
			for _, g := range cl {
				names = append(names, g.name)
				if i := strings.Index(g.name, "(rank "); i >= 0 {
					if r, err := strconv.Atoi(strings.TrimSuffix(g.name[i+6:], ")")); err == nil {
						ranks = append(ranks, r)
					}
				}
			}
			who = fmt.Sprintf("%d scrape targets (%s)", len(cl), strings.Join(names, ", "))
			if len(ranks) == len(cl) {
				sort.Ints(ranks)
				who = fmt.Sprintf("%d scrape targets (ranks %s)", len(cl), ui.Ranks(ranks))
			}
		} else {
			who = "Scrape target " + who
		}
		down, back := cl[0].down, cl[0].back
		for _, g := range cl {
			if g.back.After(back) {
				back = g.back
			}
		}
		downTxt := down.Format("15:04:05")
		if l := cl[len(cl)-1].down; l.Sub(down) >= time.Second {
			downTxt += "–" + l.Format("15:04:05")
		}
		tg := TargetGap{Who: lowerFirst(who), Down: down, Back: back}
		sev := report.Warn
		if back.IsZero() {
			tg.Text = fmt.Sprintf("%s stopped answering at %s and was still down at %s", who, downTxt, cl[0].last.Format("15:04:05"))
			m.event(down, "prom", trunc(strings.TrimPrefix(who, "Scrape target "), 50)+" stopped answering", "still failing at "+cl[0].last.Format("15:04:05"), report.Bad, "up")
			sev = report.Bad
		} else {
			tg.Text = fmt.Sprintf("%s stopped answering at %s, back by %s", who, downTxt, back.Format("15:04:05"))
			m.event(down, "prom", trunc(strings.TrimPrefix(who, "Scrape target "), 50)+" stopped answering", "scrapes failed until "+back.Format("15:04:05")+" ("+ui.Dur(back.Sub(down))+")", sev, "up")
		}
		end := back
		if end.IsZero() {
			end = m.to
		}
		tg.Focus = !m.focus.Before(down.Add(-30*time.Second)) && !m.focus.After(end.Add(15*time.Second))
		m.facts.TargetGaps = append(m.facts.TargetGaps, tg)
	}
}

func medianSpacing(ss []prom.Sample) time.Duration {
	var ds []time.Duration
	for i := 1; i < len(ss); i++ {
		ds = append(ds, ss[i].T.Sub(ss[i-1].T))
	}
	if len(ds) == 0 {
		return 0
	}
	sort.Slice(ds, func(i, j int) bool { return ds[i] < ds[j] })
	return ds[len(ds)/2]
}

var skipCounterPrefixes = []string{"prometheus_", "go_", "process_", "promhttp_", "scrape_", "net_conntrack_", "DCGM_", "up"}

// training reads the job's own metrics, found by name: *_last_step (progress, restarts),
// counters (*_total → rates), *resumed_from_step* and *checkpoint_step*.
func (m *mctx) training(names []string) {
	pick := func(pats ...string) []string {
		var out []string
		for _, n := range names {
			if prom.Matches(n, pats...) {
				out = append(out, n)
			}
		}
		return out
	}
	// The step gauge first: it finds the restart time the others are judged against.
	for _, n := range pick("*_last_step") {
		m.lastStep(n)
	}
	for _, n := range pick("*resumed_from_step*") {
		m.resumed(n)
	}
	for _, n := range pick("*checkpoint_step", "*ckpt_step") {
		m.checkpoints(n)
	}
	// Counters: with a step gauge (crucible_last_step), only the job's own (crucible_*). A
	// cluster Prometheus (kube-prometheus-stack) holds thousands of API server, kubelet and
	// Grafana counters whose blips are noise around a training incident.
	own := jobPrefixes(pick("*_last_step"))
	for _, n := range pick("*_total") {
		skip := len(own) > 0
		for _, p := range own {
			if strings.HasPrefix(n, p) {
				skip = false
			}
		}
		for _, p := range skipCounterPrefixes {
			if strings.HasPrefix(n, p) {
				skip = true
			}
		}
		if !skip {
			m.rateOf(n)
		}
	}
}

// jobPrefixes are the metric-name prefixes of the job's own metrics: "crucible_" from
// crucible_last_step.
func jobPrefixes(stepGauges []string) []string {
	var out []string
	for _, n := range stepGauges {
		if p := strings.TrimSuffix(n, "last_step"); p != "" && p != n {
			out = append(out, p)
		}
	}
	return out
}

// sumByBucket adds up per-series values aligned to step-wide buckets.
func sumByBucket(series [][]prom.Sample, from time.Time, step time.Duration, agg func(a, b float64) float64) []prom.Sample {
	if step <= 0 {
		step = 5 * time.Second
	}
	vals := map[int]float64{}
	for _, ss := range series {
		for _, s := range ss {
			i := int(s.T.Sub(from) / step)
			if v, ok := vals[i]; ok {
				vals[i] = agg(v, s.V)
			} else {
				vals[i] = s.V
			}
		}
	}
	var keys []int
	for k := range vals {
		keys = append(keys, k)
	}
	sort.Ints(keys)
	out := make([]prom.Sample, 0, len(keys))
	for _, k := range keys {
		out = append(out, prom.Sample{T: from.Add(time.Duration(k)*step + step/2), V: vals[k]})
	}
	return out
}

func (m *mctx) rateOf(name string) {
	ss := m.raw(name)
	if len(ss) == 0 {
		return
	}
	var rs [][]prom.Sample
	spacing := time.Duration(0)
	for _, s := range ss {
		rs = append(rs, prom.Rate(s.Samples))
		spacing = max(spacing, medianSpacing(s.Samples))
	}
	total := sumByBucket(rs, m.from, spacing, func(a, b float64) float64 { return a + b })
	label := strings.TrimSuffix(name, "_total") + "/s"
	d := metricDef{Label: label, Unit: "/s", Rel: 0.5, Zero: true}
	m.series(label, label, fmt.Sprintf("sum of %d", len(ss)), total, d, "prom", name)
}

// series adds one derived series to the panel with change detection.
func (m *mctx) series(label, rowLabel, who string, ss []prom.Sample, d metricDef, src, ref string) {
	if len(ss) == 0 {
		return
	}
	cell := report.C(report.None, "")
	if c := nearest(detect(ss, m.from, m.focus, d), m.focus); c != nil {
		cell = report.C(report.Warn, m.changeText(c, d))
		what := fmt.Sprintf("%s %s→%s", label, fmtV(c.From, d.Unit), fmtV(c.To, d.Unit))
		det := "not back by " + m.endText()
		if !c.Back.IsZero() {
			det = fmt.Sprintf("back to %s at %s", fmtV(c.BackTo, d.Unit), c.Back.Format("15:04:05"))
		}
		m.event(c.Start, src, what, det, report.Warn, ref)
		m.facts.Changes = append(m.facts.Changes, what+" at "+c.Start.Format("15:04:05")+" ("+det+")")
		if c.To < 0.2*c.From && m.facts.rateDrop == "" {
			m.facts.rateDrop = what + " at " + c.Start.Format("15:04:05")
			cc := *c
			m.facts.rateChange = &cc
		}
	}
	lo, hi := minMax(ss)
	m.panel.RowCells(report.C(report.None, rowLabel), report.C(report.None, who), report.C(report.None, spark(ss, m.from, m.to, m.at, sparkW, d.Zero)),
		report.C(report.None, rangeText(lo, hi, d.Unit)), cell)
}

// lastStep: steps/s from the per-rank step gauge, the highest step before the first
// restart, and ranks whose step went backwards (resumed from a checkpoint).
func (m *mctx) lastStep(name string) {
	ss := m.raw(name)
	if len(ss) == 0 {
		return
	}
	var rates [][]prom.Sample
	spacing := time.Duration(0)
	var resetAt time.Time
	for _, s := range ss {
		if in := s.Labels["instance"]; in != "" && s.Labels["rank"] != "" {
			m.facts.rankOf[in] = s.Labels["rank"]
		}
		spacing = max(spacing, medianSpacing(s.Samples))
		var r []prom.Sample
		for i := 1; i < len(s.Samples); i++ {
			x, p := s.Samples[i], s.Samples[i-1]
			if x.V < p.V && (resetAt.IsZero() || x.T.Before(resetAt)) {
				resetAt = x.T
			}
			if p.V == 0 && x.V > 0 && i <= 3 {
				continue // a new process loading its checkpoint (0 → resume step): a jump, not progress
			}
			if dt := x.T.Sub(p.T).Seconds(); dt > 0 {
				r = append(r, prom.Sample{T: x.T, V: math.Max(0, x.V-p.V) / dt})
			}
		}
		rates = append(rates, r)
	}
	// Restarts are where a rank's step goes backwards. The one that matters is the first at
	// or after the focus (a restart that came before it belongs to an earlier incident or a
	// new job), and the highest step reached since the previous one is what gets redone.
	var resets []time.Time
	after, before := map[time.Time]float64{}, map[time.Time]float64{}
	for _, s := range ss {
		for i := 1; i < len(s.Samples); i++ {
			if x := s.Samples[i]; x.V < s.Samples[i-1].V {
				resets = append(resets, x.T)
				after[x.T], before[x.T] = x.V, s.Samples[i-1].V
			}
		}
	}
	sort.Slice(resets, func(i, j int) bool { return resets[i].Before(resets[j]) })
	var prevReset time.Time
	resetAt = time.Time{}
	for _, t := range resets {
		if t.Before(m.focus.Add(-30 * time.Second)) {
			prevReset = t
			continue
		}
		if resetAt.IsZero() {
			resetAt = t
		}
	}
	// Without a step going backwards (resumed past the last scraped step), the restart
	// time from the logs is the cut.
	cut := resetAt
	if cut.IsZero() && !m.restart.IsZero() {
		cut = m.restart
	}
	prevMax := math.Inf(-1)
	for _, s := range ss {
		for _, x := range s.Samples {
			if !x.T.Before(prevReset) && (cut.IsZero() || x.T.Before(cut)) {
				prevMax = math.Max(prevMax, x.V)
			}
		}
	}
	if !math.IsInf(prevMax, 0) {
		v := int(prevMax)
		m.facts.PrevMax, m.facts.PrevMaxCut = &v, cut
	}
	m.facts.ResetAt, m.facts.prevReset = resetAt, prevReset
	reported := map[time.Time]bool{}
	for _, t := range resets {
		if reported[t.Truncate(30*time.Second)] {
			continue
		}
		reported[t.Truncate(30*time.Second)] = true
		hiBefore := before[t]
		for _, s := range ss {
			for _, x := range s.Samples {
				if x.T.Before(t) && x.T.After(t.Add(-time.Minute)) {
					hiBefore = math.Max(hiBefore, x.V)
				}
			}
		}
		m.event(t, "prom", "Step counter went back", fmt.Sprintf("%s %d → %d: new processes started from an earlier step", name, int(hiBefore), int(after[t])), report.Info, name)
	}
	steps := sumByBucket(rates, m.from, spacing, math.Max)
	m.series("steps/s", "steps/s", fmt.Sprintf("%s, %d ranks", name, len(ss)), steps, metricDef{Unit: "steps/s", Rel: 0.5, Zero: true}, "prom", name)
}

func (m *mctx) resumed(name string) {
	ss := m.raw(name)
	first := map[float64]time.Time{} // value → earliest time a rank reported it anew
	for _, s := range ss {
		for i, x := range s.Samples {
			// The first sample of a series that starts inside the window, or a new value.
			if (i == 0 && x.T.Sub(m.from) < 10*time.Second) || (i > 0 && x.V == s.Samples[i-1].V) {
				continue
			}
			if t, ok := first[x.V]; !ok || x.T.Before(t) {
				first[x.V] = x.T
			}
		}
	}
	for v, t := range first {
		step := int(v)
		if m.facts.ResumedTo == nil || t.After(m.facts.resumedAt) {
			m.facts.ResumedTo, m.facts.resumedAt = &step, t
		}
		what := fmt.Sprintf("Resumed from step %d", step)
		if step == 0 {
			what = "Fresh start (step 0)"
		}
		m.event(t, "prom", what, name+" on the new processes", report.Info, name)
	}
}

func (m *mctx) checkpoints(name string) {
	ss := m.raw(name)
	type ck struct {
		step float64
		at   time.Time
	}
	seen := map[float64]time.Time{}
	for _, s := range ss {
		for i, x := range s.Samples {
			if (i > 0 && x.V == s.Samples[i-1].V) || !x.T.After(m.facts.prevReset) {
				continue
			}
			if t, ok := seen[x.V]; !ok || x.T.Before(t) {
				seen[x.V] = x.T
			}
		}
	}
	var cks []ck
	for v, t := range seen {
		cks = append(cks, ck{v, t})
	}
	sort.Slice(cks, func(i, j int) bool { return cks[i].at.Before(cks[j].at) })
	limit := m.focus
	if r := m.facts.PrevMaxCut; !r.IsZero() && r.Before(m.focus.Add(time.Minute)) {
		limit = r
	}
	var newest *ck
	for i := range cks {
		if cks[i].at.After(limit) || !cks[i].at.After(m.facts.prevReset) || cks[i].at.Before(m.from.Add(10*time.Second)) {
			continue
		}
		if newest == nil || cks[i].step > newest.step {
			newest = &cks[i]
		}
	}
	if newest != nil {
		m.event(newest.at, "prom", fmt.Sprintf("Checkpoint step %d written", int(newest.step)), fmt.Sprintf("the newest %s before %s", name, limit.Format("15:04:05")), report.Info, name)
	}
}

// extra adds a --metric PROMQL expression.
func (m *mctx) extra(q string) {
	step := max(5*time.Second, m.to.Sub(m.from)/240).Round(time.Second)
	ss, err := m.c.QueryRange(m.ctx, q, m.from, m.to, step)
	if err != nil {
		m.sec.Notes = append(m.sec.Notes, "--metric "+q+": "+err.Error())
		return
	}
	if len(ss) == 0 {
		m.sec.Notes = append(m.sec.Notes, "--metric "+q+": no data in the window")
		return
	}
	if len(ss) > 8 {
		m.sec.Notes = append(m.sec.Notes, fmt.Sprintf("--metric %s: showing 8 of %d series", q, len(ss)))
		ss = ss[:8]
	}
	for i, s := range ss {
		row := ""
		if i == 0 {
			row = trunc(q, 40)
		}
		m.series(trunc(q, 40)+" "+seriesLabel(s), row, seriesLabel(s), s.Samples, metricDef{Rel: 0.5}, "prom", q)
	}
}
