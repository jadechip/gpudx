// Package health answers "is this GPU healthy, and if not, what do I do?" for every GPU on
// the node. It combines nvidia-smi counters (ECC, row remapping, retired pages, clock event
// reasons, PCIe link), NVLink state and error counters, DCGM's health check and Xid errors
// (kernel log, or DCGM's last-Xid field) into one verdict per GPU:
//
//	OK < MONITOR < RESET GPU < DRAIN NODE < RMA
package health

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/jadechip/gpudx/internal/dcgm"
	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/ui"
	"github.com/jadechip/gpudx/internal/xid"
)

// Verdict is the action a GPU needs, from none to replacement.
type Verdict int

const (
	OK Verdict = iota
	Monitor
	ResetGPU
	DrainNode
	RMA
)

func (v Verdict) String() string {
	switch v {
	case OK:
		return "OK"
	case Monitor:
		return "MONITOR"
	case ResetGPU:
		return "RESET GPU"
	case DrainNode:
		return "DRAIN NODE"
	case RMA:
		return "RMA"
	}
	return "?"
}

// MarshalJSON writes the verdict as its word.
func (v Verdict) MarshalJSON() ([]byte, error) { return json.Marshal(v.String()) }

// Level is the colour of a verdict.
func (v Verdict) Level() ui.Level {
	switch v {
	case OK:
		return ui.Good
	case Monitor:
		return ui.Warn
	}
	return ui.Bad
}

// FromXid maps an Xid action to a GPU verdict.
func FromXid(a xid.Action) Verdict {
	switch a {
	case xid.Ignore:
		return OK
	case xid.Monitor, xid.RestartJob:
		return Monitor
	case xid.ResetGPU:
		return ResetGPU
	case xid.DrainNode:
		return DrainNode
	}
	return RMA
}

// Cell is one column of the verdict table for one GPU.
type Cell struct {
	Level   ui.Level `json:"-"`
	Text    string   `json:"text"`
	Verdict Verdict  `json:"verdict"`
	Reason  string   `json:"reason,omitempty"` // why it raised the verdict, in plain words
}

// MarshalJSON adds the level as a word.
func (c Cell) MarshalJSON() ([]byte, error) {
	type plain Cell
	return json.Marshal(struct {
		plain
		Level string `json:"level"`
	}{plain(c), c.Level.String()})
}

func na(why string) Cell { return Cell{Level: ui.Unknown, Text: "n/a", Reason: why} }

// GPU is one GPU's health.
type GPU struct {
	Index    int      `json:"index"`
	UUID     string   `json:"uuid"`
	Name     string   `json:"name"`
	PCI      string   `json:"pci"`
	DCGM     Cell     `json:"dcgm"`
	ECC      Cell     `json:"ecc"`
	Remap    Cell     `json:"row_remap"`
	Xid      Cell     `json:"xid"`
	Throttle Cell     `json:"throttle"`
	NVLink   Cell     `json:"nvlink"`
	PCIe     Cell     `json:"pcie"`
	Verdict  Verdict  `json:"verdict"`
	Reasons  []string `json:"reasons,omitempty"`
}

// Cells returns the signal cells in table order.
func (g *GPU) Cells() []*Cell {
	return []*Cell{&g.DCGM, &g.ECC, &g.Remap, &g.Xid, &g.Throttle, &g.NVLink, &g.PCIe}
}

// Source says whether an input was available.
type Source struct {
	Name   string `json:"name"`
	OK     bool   `json:"ok"`
	Detail string `json:"detail,omitempty"`
}

// Report is the health of every GPU.
type Report struct {
	GPUs      []GPU            `json:"gpus"`
	Sources   []Source         `json:"sources"`
	Verdict   Verdict          `json:"verdict"`
	XidEvents []xid.Event      `json:"xid_events,omitempty"`
	Diag      *dcgm.DiagReport `json:"diag,omitempty"`
	DiagError string           `json:"diag_error,omitempty"`
	// Notes are things worth knowing that are not faults, e.g. DCGM reporting the unused
	// NVLink links of a card without an NVLink bridge as down.
	Notes []string `json:"notes,omitempty"`
}

// Inputs are the raw facts health is computed from. Collect fills it from the node; tests
// build it from fixtures.
type Inputs struct {
	Rows       []Row
	Links      []GPULinks
	LinksErr   error
	DCGM       *dcgm.HealthReport
	DCGMErr    error
	Watches    []dcgm.Watch
	Samples    dcgm.Samples // fields 202 (PCIe replays) and 230 (last Xid)
	XidEvents  []xid.Event
	XidSource  string
	XidErr     error
	QueryNotes []string
}

// Field groups for --query-gpu: short lists so fixture names stay unique (see QueryGPU).
var (
	qIdentity = []string{"index", "uuid", "name", "pci.bus_id", "pstate", "utilization.gpu", "ecc.mode.current"}
	qECC      = []string{"index", "ecc.errors.uncorrected.volatile.total", "ecc.errors.uncorrected.aggregate.total", "ecc.errors.corrected.volatile.total"}
	qPages    = []string{"index", "ecc.errors.corrected.aggregate.total", "retired_pages.sbe", "retired_pages.dbe", "retired_pages.pending"}
	qRemap    = []string{"index", "remapped_rows.correctable", "remapped_rows.uncorrectable", "remapped_rows.pending", "remapped_rows.failure"}
	qClocks   = []string{"index", "clocks_event_reasons.active", "temperature.gpu", "power.draw", "power.limit"}
	qPCIe     = []string{"index", "pcie.link.gen.current", "pcie.link.gen.max", "pcie.link.width.current", "pcie.link.width.max"}
)

// Collect gathers every input in parallel. Each source fails independently.
func Collect(ctx context.Context) (*Inputs, error) {
	in := &Inputs{}
	var mu sync.Mutex
	var wg sync.WaitGroup
	groups := [][]string{qIdentity, qECC, qPages, qRemap, qClocks, qPCIe}
	sets := make([][]Row, len(groups))
	errs := make([]error, len(groups))
	for i, g := range groups {
		wg.Add(1)
		go func(i int, g []string) {
			defer wg.Done()
			rows, dropped, err := QueryGPU(ctx, g...)
			// clocks_event_reasons was called clocks_throttle_reasons before driver 535
			if contains(dropped, "clocks_event_reasons.active") {
				if r2, _, err2 := QueryGPU(ctx, "index", "clocks_throttle_reasons.active"); err2 == nil {
					for _, r := range r2 {
						r["clocks_event_reasons.active"] = r["clocks_throttle_reasons.active"]
					}
					rows = MergeRows(rows, r2)
					dropped = without(dropped, "clocks_event_reasons.active")
				}
			}
			sets[i], errs[i] = rows, err
			if len(dropped) > 0 {
				mu.Lock()
				in.QueryNotes = append(in.QueryNotes, "nvidia-smi does not know: "+strings.Join(dropped, ", "))
				mu.Unlock()
			}
		}(i, g)
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		in.Links, in.LinksErr = NVLinks(ctx)
	}()
	if dcgm.Installed() {
		wg.Add(1)
		go func() {
			defer wg.Done()
			in.DCGM, in.DCGMErr = dcgm.HealthCheck(ctx)
			if in.DCGMErr == nil {
				in.Watches, _ = dcgm.HealthWatches(ctx)
				in.Samples, _ = dcgm.Dmon(ctx, []int{dcgm.FieldPCIeReplay, dcgm.FieldXID}, 1)
			}
		}()
	} else {
		in.DCGMErr = dcgm.ErrNotInstalled
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		text, src, err := xid.ReadKernelLog(ctx)
		in.XidSource, in.XidErr = src, err
		if err == nil {
			in.XidEvents = xid.Parse(text, src)
		}
	}()
	wg.Wait()
	if errs[0] != nil {
		return in, errs[0] // without identity rows there is nothing to report on
	}
	var ok [][]Row
	for i, s := range sets {
		if errs[i] == nil {
			ok = append(ok, s)
		}
	}
	in.Rows = MergeRows(ok...)
	return in, nil
}

// Evaluate turns inputs into a per-GPU report.
func Evaluate(in *Inputs) *Report {
	r := &Report{XidEvents: in.XidEvents}
	r.Sources = sources(in)
	linksBy := map[int]GPULinks{}
	anyActive := false
	for _, l := range in.Links {
		linksBy[l.GPU] = l
		if l.ActiveCount() > 0 {
			anyActive = true
		}
	}
	noBridge := map[string][]int{} // DCGM messages ignored on GPUs without NVLink -> GPUs
	xidBy := map[string][]xid.Event{}
	for _, e := range in.XidEvents {
		xidBy[e.PCI] = append(xidBy[e.PCI], e)
	}
	for _, row := range in.Rows {
		idx64, _ := row.Int("index")
		g := GPU{Index: int(idx64), UUID: row["uuid"], Name: row["name"], PCI: NormalizePCI(row["pci.bus_id"])}
		l0, hasL0 := linksBy[g.Index]
		var ignored string
		g.DCGM, ignored = dcgmCellFor(in, g.Index, g.Name, l0, hasL0)
		if ignored != "" {
			noBridge[ignored] = append(noBridge[ignored], g.Index)
		}
		g.ECC = eccCell(row)
		g.Remap = remapCell(row)
		g.Xid = xidCell(in, g, xidBy[g.PCI])
		g.Throttle = throttleCell(row)
		l, hasL := linksBy[g.Index]
		g.NVLink = nvlinkCell(in, l, hasL, anyActive)
		g.PCIe = pcieCell(row, in.Samples, g.Index)
		for _, c := range g.Cells() {
			if c.Verdict > g.Verdict {
				g.Verdict = c.Verdict
			}
		}
		g.Reasons = reasons(&g)
		if g.Verdict > r.Verdict {
			r.Verdict = g.Verdict
		}
		r.GPUs = append(r.GPUs, g)
	}
	for _, msg := range sortedNoteKeys(noBridge) {
		r.Notes = append(r.Notes, fmt.Sprintf("GPU %s: %s", ui.Ranks(noBridge[msg]), msg))
	}
	return r
}

func reasons(g *GPU) []string {
	type rv struct {
		v Verdict
		s string
	}
	var rs []rv
	for _, c := range g.Cells() {
		if c.Verdict > OK && c.Reason != "" {
			rs = append(rs, rv{c.Verdict, c.Reason})
		}
	}
	sort.SliceStable(rs, func(i, j int) bool { return rs[i].v > rs[j].v })
	out := make([]string, len(rs))
	for i, x := range rs {
		out[i] = x.s
	}
	return out
}

func sources(in *Inputs) []Source {
	s := []Source{{Name: "nvidia-smi", OK: len(in.Rows) > 0}}
	if len(in.QueryNotes) > 0 {
		s[0].Detail = strings.Join(in.QueryNotes, "; ")
	}
	switch {
	case in.LinksErr != nil:
		s = append(s, Source{Name: "nvlink", OK: false, Detail: in.LinksErr.Error()})
	case !HasNVLink(in.Links):
		s = append(s, Source{Name: "nvlink", OK: true, Detail: "no NVLink on these GPUs"})
	default:
		s = append(s, Source{Name: "nvlink", OK: true})
	}
	switch {
	case in.DCGMErr != nil:
		s = append(s, Source{Name: "dcgm", OK: false, Detail: dcgmWhy(in.DCGMErr)})
	case len(in.Watches) > 0 && dcgm.WatchesOn(in.Watches) == 0:
		s = append(s, Source{Name: "dcgm", OK: false, Detail: "health watches are off (dcgmi health -s a)"})
	default:
		s = append(s, Source{Name: "dcgm", OK: true})
	}
	if in.XidErr != nil {
		d := strings.TrimSuffix(strings.TrimPrefix(in.XidErr.Error(), "kernel log not readable ("), ")")
		if in.Samples != nil {
			d += "; using DCGM's last-Xid field instead"
		}
		s = append(s, Source{Name: "kernel log", OK: false, Detail: d})
	} else {
		s = append(s, Source{Name: "kernel log", OK: true, Detail: in.XidSource})
	}
	return s
}

func dcgmWhy(err error) string {
	switch {
	case errors.Is(err, dcgm.ErrNotInstalled):
		return "dcgmi not installed"
	case errors.Is(err, dcgm.ErrHostEngine):
		return "nv-hostengine not reachable"
	}
	return err.Error()
}

// --- cells ------------------------------------------------------------------------------

func eccCell(r Row) Cell {
	if r.Has("ecc.mode.current") && !r.Yes("ecc.mode.current") {
		return Cell{Level: ui.Warn, Text: "ECC off", Verdict: Monitor, Reason: "ECC is disabled, so memory errors go undetected"}
	}
	dbeV, okV := r.Int("ecc.errors.uncorrected.volatile.total")
	dbeA, okA := r.Int("ecc.errors.uncorrected.aggregate.total")
	sbeV, _ := r.Int("ecc.errors.corrected.volatile.total")
	if !okV && !okA {
		return na("ECC counters not reported")
	}
	switch {
	case dbeV > 0:
		return Cell{Level: ui.Bad, Text: fmt.Sprintf("%d DBE", dbeV), Verdict: ResetGPU,
			Reason: fmt.Sprintf("%d uncorrectable ECC error(s) since the last reset: reset the GPU before reuse", dbeV)}
	case dbeA > 0:
		return Cell{Level: ui.Warn, Text: fmt.Sprintf("%d DBE lifetime", dbeA), Verdict: Monitor,
			Reason: fmt.Sprintf("%d uncorrectable ECC error(s) over the GPU's lifetime", dbeA)}
	case sbeV >= 1000:
		return Cell{Level: ui.Warn, Text: fmt.Sprintf("%d SBE", sbeV), Verdict: Monitor,
			Reason: fmt.Sprintf("%d correctable ECC errors since the last reset: a high rate can precede uncorrectable ones", sbeV)}
	case sbeV > 0:
		return Cell{Level: ui.Good, Text: fmt.Sprintf("%d SBE", sbeV)}
	}
	return Cell{Level: ui.Good, Text: "0"}
}

// RetiredPagesRMA is the retired-page count at which NVIDIA's guidance treats a pre-A100
// GPU as due for replacement.
const RetiredPagesRMA = 60

func remapCell(r Row) Cell {
	if r.Has("remapped_rows.failure") || r.Has("remapped_rows.pending") {
		unc, _ := r.Int("remapped_rows.uncorrectable")
		cor, _ := r.Int("remapped_rows.correctable")
		switch {
		case r.Yes("remapped_rows.failure"):
			return Cell{Level: ui.Bad, Text: "FAILED", Verdict: RMA,
				Reason: "row remapping failed: a memory bank has no spare rows left, so the GPU should be replaced"}
		case r.Yes("remapped_rows.pending"):
			return Cell{Level: ui.Bad, Text: "pending", Verdict: ResetGPU,
				Reason: "a row remap is pending: reset the GPU so the bad memory row is replaced"}
		case unc+cor > 0:
			return Cell{Level: ui.Good, Text: fmt.Sprintf("%d remapped", unc+cor)}
		}
		return Cell{Level: ui.Good, Text: "0"}
	}
	// Pre-A100 GPUs retire pages instead.
	sbe, ok1 := r.Int("retired_pages.sbe")
	dbe, ok2 := r.Int("retired_pages.dbe")
	if !ok1 && !ok2 {
		return na("no row-remap or retired-page counters")
	}
	switch {
	case sbe+dbe >= RetiredPagesRMA:
		return Cell{Level: ui.Bad, Text: fmt.Sprintf("%d pages", sbe+dbe), Verdict: RMA,
			Reason: fmt.Sprintf("%d retired memory pages (≥%d): the GPU is due for replacement", sbe+dbe, RetiredPagesRMA)}
	case r.Yes("retired_pages.pending"):
		return Cell{Level: ui.Bad, Text: "retire pending", Verdict: ResetGPU,
			Reason: "a page retirement is pending: reset the GPU to apply it"}
	case sbe+dbe > 0:
		return Cell{Level: ui.Good, Text: fmt.Sprintf("%d pages", sbe+dbe)}
	}
	return Cell{Level: ui.Good, Text: "0"}
}

func xidCell(in *Inputs, g GPU, evs []xid.Event) Cell {
	if in.XidErr == nil {
		if len(evs) == 0 {
			return Cell{Level: ui.Good, Text: "none"}
		}
		s := xid.Summarize(evs, nil)[0]
		v := FromXid(s.Worst)
		top := s.Codes[0]
		c := Cell{Level: s.Worst.Level(), Text: xid.CodeList(s.Codes), Verdict: v}
		if v == OK {
			c.Level = ui.Info
		}
		c.Reason = fmt.Sprintf("Xid %d (%s) in the kernel log", top.Code, xid.Get(top.Code).Name)
		if top.Last != "" {
			c.Reason += ", last at " + top.Last
		}
		return c
	}
	if in.Samples != nil {
		v, ok := in.Samples.GPUValue(g.Index, dcgm.FieldXID)
		if !ok && !in.Samples.HasGPU(g.Index) {
			return na("kernel log not readable; DCGM has no last-Xid value")
		}
		n, _ := strconv.Atoi(v)
		if n == 0 {
			return Cell{Level: ui.Good, Text: "none (DCGM)"}
		}
		a := xid.ActionFor(n, "")
		return Cell{Level: a.Level(), Text: fmt.Sprintf("last %d (DCGM)", n), Verdict: FromXid(a),
			Reason: fmt.Sprintf("DCGM saw Xid %d (%s) since the host engine started", n, xid.Get(n).Name)}
	}
	return na("kernel log not readable and DCGM not available")
}

// Clock event reason bits (nvmlClocksEventReasons).
const (
	ReasonIdle          = 0x1
	ReasonAppClocks     = 0x2
	ReasonSWPowerCap    = 0x4
	ReasonHWSlowdown    = 0x8
	ReasonSyncBoost     = 0x10
	ReasonSWThermal     = 0x20
	ReasonHWThermal     = 0x40
	ReasonHWPowerBrake  = 0x80
	ReasonDisplayClocks = 0x100
)

func throttleCell(r Row) Cell {
	bits, ok := r.Int("clocks_event_reasons.active")
	if !ok {
		return na("clock event reasons not reported")
	}
	var hw []string
	if bits&ReasonHWThermal != 0 {
		hw = append(hw, "HW thermal")
	}
	if bits&ReasonHWPowerBrake != 0 {
		hw = append(hw, "HW power brake")
	}
	if bits&ReasonHWSlowdown != 0 && len(hw) == 0 {
		hw = append(hw, "HW slowdown")
	}
	temp := ""
	if t, ok := r.Int("temperature.gpu"); ok {
		temp = fmt.Sprintf(" at %d°C", t)
	}
	switch {
	case len(hw) > 0:
		return Cell{Level: ui.Warn, Text: strings.Join(hw, "+"), Verdict: Monitor,
			Reason: "hardware is cutting clocks (" + strings.Join(hw, ", ") + temp + "): check cooling and power delivery; this GPU will slow the whole job"}
	case bits&ReasonSWThermal != 0:
		return Cell{Level: ui.Warn, Text: "SW thermal", Verdict: Monitor,
			Reason: "the driver is slowing the GPU because it is hot" + temp}
	case bits&ReasonSWPowerCap != 0:
		return Cell{Level: ui.Good, Text: "power cap"}
	case bits&ReasonIdle != 0:
		return Cell{Level: ui.Good, Text: "idle"}
	}
	return Cell{Level: ui.Good, Text: "none"}
}

func nvlinkCell(in *Inputs, l GPULinks, has, anyActive bool) Cell {
	if in.LinksErr != nil {
		return na("nvidia-smi nvlink failed")
	}
	if !has || len(l.Links) == 0 {
		return Cell{Level: ui.Unknown, Text: "none"}
	}
	up, total := l.ActiveCount(), len(l.Links)
	text := fmt.Sprintf("%d/%d up", up, total)
	if down := l.Inactive(); len(down) > 0 {
		if !anyActive {
			return Cell{Level: ui.Warn, Text: text, Verdict: Monitor,
				Reason: "every NVLink on every GPU is down: NVLink is not being used (fabric manager not running on an NVSwitch system?)"}
		}
		return Cell{Level: ui.Bad, Text: text, Verdict: ResetGPU,
			Reason: fmt.Sprintf("NVLink %s down: GPU-to-GPU traffic is slower; reset the GPU to retrain the link, drain the node if it stays down", ui.Ranks(down))}
	}
	if n := l.TotalErrors(); n > 0 {
		var parts []string
		for _, k := range sortedKeys(l.Errors) {
			if l.Errors[k] > 0 {
				parts = append(parts, fmt.Sprintf("%s %d", k, l.Errors[k]))
			}
		}
		return Cell{Level: ui.Warn, Text: text + ", " + strings.Join(parts, " "), Verdict: Monitor,
			Reason: fmt.Sprintf("NVLink errors on link %s (%s): fine if they stay flat, a failing link if they keep growing", ui.Ranks(l.ErrLinks), strings.Join(parts, ", "))}
	}
	return Cell{Level: ui.Good, Text: text}
}

func pcieCell(r Row, s dcgm.Samples, idx int) Cell {
	gen, okG := r.Int("pcie.link.gen.current")
	genMax, okGM := r.Int("pcie.link.gen.max")
	w, okW := r.Int("pcie.link.width.current")
	wMax, okWM := r.Int("pcie.link.width.max")
	if !okG && !okW {
		return na("PCIe link not reported")
	}
	text := fmt.Sprintf("Gen%d x%d", gen, w)
	var replays int64 = -1
	if s != nil {
		if v, ok := s.GPUValue(idx, dcgm.FieldPCIeReplay); ok {
			replays, _ = strconv.ParseInt(v, 10, 64)
		}
	}
	// GPUs drop the PCIe link speed when idle to save power, so a lower generation only
	// matters while the GPU is working.
	busy := false
	if u, ok := r.Int("utilization.gpu"); ok && u >= 10 {
		busy = true
	}
	if bits, ok := r.Int("clocks_event_reasons.active"); ok && bits&ReasonIdle != 0 {
		busy = false
	}
	switch {
	case okW && okWM && w < wMax:
		return Cell{Level: ui.Bad, Text: fmt.Sprintf("Gen%d x%d/x%d", gen, w, wMax), Verdict: DrainNode,
			Reason: fmt.Sprintf("PCIe link trained at x%d instead of x%d: host bandwidth is cut; reseat or inspect the GPU/riser", w, wMax)}
	case okG && okGM && gen < genMax && busy:
		return Cell{Level: ui.Warn, Text: fmt.Sprintf("Gen%d/%d x%d", gen, genMax, w), Verdict: Monitor,
			Reason: fmt.Sprintf("PCIe running at Gen%d instead of Gen%d while the GPU is busy: check the slot, riser and BIOS settings", gen, genMax)}
	case okG && okGM && gen < genMax:
		text = fmt.Sprintf("Gen%d/%d x%d idle", gen, genMax, w)
	}
	if replays >= 100 {
		return Cell{Level: ui.Warn, Text: fmt.Sprintf("%s, %d replays", text, replays), Verdict: Monitor,
			Reason: fmt.Sprintf("%d PCIe replays (link-level retransmissions): signal-integrity problem if it keeps growing", replays)}
	}
	if replays > 0 {
		text += fmt.Sprintf(", %d replays", replays)
	}
	return Cell{Level: ui.Good, Text: text}
}

// --- small helpers ----------------------------------------------------------------------

func orErr(err error, msg string) error {
	if err != nil {
		return err
	}
	return errors.New(msg)
}

func contains(ss []string, s string) bool {
	for _, x := range ss {
		if x == s {
			return true
		}
	}
	return false
}

func sortedKeys(m map[string]int64) []string {
	ks := make([]string, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	sort.Strings(ks)
	return ks
}

// busyGPUs lists processes using GPUs (for the --diag safety check).
func busyGPUs(ctx context.Context) (int, error) {
	res, err := runx.Run(ctx, "nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader")
	if err != nil {
		return 0, err
	}
	n := 0
	for _, l := range strings.Split(res.Stdout, "\n") {
		if strings.TrimSpace(l) != "" && !strings.Contains(l, "No running") {
			n++
		}
	}
	return n, nil
}
