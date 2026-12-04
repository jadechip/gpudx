package viz

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/charmbracelet/lipgloss"

	"github.com/jadechip/gpudx/internal/ui"
)

// The interconnect, verdict first:
//
//	no NVLink: every GPU↔GPU transfer crosses PCIe and the host bridge (NODE)
//	      GPU0  GPU1  GPU2  GPU3  NUMA
//	GPU0   ·    NODE  NODE  NODE     0
//	GPU1  NODE   ·    NODE  NODE     0
//	…
//	link speed, fastest first (not health):  NV# NVLink  PIX/PXB PCIe switch  …
//
// Links are coloured by speed tier: NVLink green, PCIe switch blue, CPU host bridge
// yellow, across CPU sockets red. When the matrix is too wide, each link becomes one
// shade (denser = faster) and NIC headers shorten to n0, n1, ….

type tier int

const (
	tierUnknown tier = iota
	tierSelf
	tierSYS  // across CPU sockets
	tierHost // PHB / NODE: through the CPU's host bridge(s)
	tierPCIe // PIX / PXB: PCIe switches only
	tierNV   // NVLink
)

// linkKind normalises a matrix cell: "NV12" → ("NV", 12); old drivers' "SOC" is SYS.
// (A copy of smi.ConnKind, so viz needs nothing from nvidia-smi.)
func linkKind(cell string) (kind string, n int) {
	c := strings.ToUpper(strings.TrimSpace(cell))
	switch {
	case c == "X":
		return "X", 0
	case strings.HasPrefix(c, "NV"):
		n, _ = strconv.Atoi(c[2:])
		return "NV", n
	case c == "SOC":
		return "SYS", 0
	case c == "PIX", c == "PXB", c == "PHB", c == "NODE", c == "SYS":
		return c, 0
	}
	return "", 0
}

// linkScore orders links, higher is faster: NV# > PIX > PXB > PHB > NODE > SYS.
func linkScore(cell string) int {
	k, n := linkKind(cell)
	switch k {
	case "NV":
		return 100 + n
	case "PIX":
		return 50
	case "PXB":
		return 40
	case "PHB":
		return 30
	case "NODE":
		return 20
	case "SYS":
		return 10
	}
	return 0
}

func tierOf(cell string) tier {
	switch k, _ := linkKind(cell); k {
	case "X":
		return tierSelf
	case "NV":
		return tierNV
	case "PIX", "PXB":
		return tierPCIe
	case "PHB", "NODE":
		return tierHost
	case "SYS":
		return tierSYS
	}
	return tierUnknown
}

func (t tier) style() (string, lipgloss.Style) {
	switch t {
	case tierNV:
		return "good", ui.GoodS
	case tierPCIe:
		return "info", ui.InfoS
	case tierHost:
		return "warn", ui.WarnS
	case tierSYS:
		return "bad", ui.BadS
	}
	return "dim", ui.DimS
}

func (t tier) glyph() string {
	switch t {
	case tierNV:
		return "█"
	case tierPCIe:
		return "▓"
	case tierHost:
		return "▒"
	case tierSYS:
		return "░"
	case tierSelf:
		return "·"
	}
	return "?"
}

func topoView(t Topo, w int) []string {
	if w <= 0 {
		return nil
	}
	if len(t.GPUs) == 0 {
		return []string{fit(ui.Dim("no GPU topology"), w)}
	}
	out := wrapWords(topoVerdict(t), ui.BoldS, w)

	hasNUMA := false
	for _, n := range t.NUMA {
		hasNUMA = hasNUMA || strings.TrimSpace(n) != ""
	}
	hasNICs := len(t.NICs) > 0
	// roomiest first; then tighter columns, short NIC headers, shades instead of codes
	forms := []topoForm{
		{gap: 2, nics: hasNICs, numa: hasNUMA},
		{gap: 1, nics: hasNICs, numa: hasNUMA},
		{gap: 1, nics: hasNICs, numa: hasNUMA, shortNIC: true},
		{gap: 1, nics: hasNICs, shortNIC: true},
		{gap: 1, glyph: true, nics: hasNICs, numa: hasNUMA, shortNIC: true},
		{gap: 1, glyph: true, nics: hasNICs, shortNIC: true},
		{gap: 1, glyph: true},
	}
	var rows []string
	var form topoForm
	for _, f := range forms {
		form, rows = f, topoMatrix(t, f)
		widest := 0
		for _, r := range rows {
			widest = max(widest, width(r))
		}
		if widest <= w {
			break
		}
	}
	for _, r := range rows {
		out = append(out, fit(r, w))
	}
	if form.nics && form.shortNIC {
		var names []string
		for k, name := range t.NICs {
			if name != fmt.Sprintf("NIC%d", k) {
				names = append(names, ui.Dim(fmt.Sprintf("n%d", k))+" "+name)
			}
		}
		if len(names) > 0 {
			out = append(out, flow(append([]string{ui.Dim("NICs:")}, names...), "  ", w)...)
		}
	}
	out = append(out, flow(topoLegend(form.glyph), " ", w)...)
	return out
}

type topoForm struct {
	gap      int  // spaces between columns
	glyph    bool // one shade per link instead of its code
	nics     bool // NIC columns
	shortNIC bool // NIC headers n0, n1, … instead of their names
	numa     bool // NUMA column
}

// topoMatrix renders the header row and one row per GPU (not yet cut to a width).
func topoMatrix(t Topo, f topoForm) []string {
	n := len(t.GPUs)
	link := func(i, j int) string {
		if i < len(t.Link) && j < len(t.Link[i]) {
			return strings.TrimSpace(t.Link[i][j])
		}
		if i == j {
			return "X"
		}
		return ""
	}
	nicLink := func(i, k int) string {
		if i < len(t.NICLink) && k < len(t.NICLink[i]) {
			return strings.TrimSpace(t.NICLink[i][k])
		}
		return ""
	}
	cellText := func(code string) (string, string, lipgloss.Style) {
		tr := tierOf(code)
		key, st := tr.style()
		switch {
		case f.glyph:
			return tr.glyph(), key, st
		case tr == tierSelf:
			return "·", key, st
		case tr == tierUnknown && code == "":
			return "?", key, st
		}
		return code, key, st
	}

	// headers and column widths
	gpuHdr := make([]string, n)
	lw := 0
	for i, g := range t.GPUs {
		lw = max(lw, len(fmt.Sprintf("GPU%d", g)))
		if f.glyph {
			gpuHdr[i] = strconv.Itoa(g)
		} else {
			gpuHdr[i] = fmt.Sprintf("GPU%d", g)
		}
	}
	var nicHdr []string
	if f.nics {
		for k, name := range t.NICs {
			if f.shortNIC {
				nicHdr = append(nicHdr, fmt.Sprintf("n%d", k))
			} else {
				nicHdr = append(nicHdr, name)
			}
		}
	}
	gw, nw := 1, 1
	for _, h := range gpuHdr {
		gw = max(gw, width(h))
	}
	for _, h := range nicHdr {
		nw = max(nw, width(h))
	}
	if !f.glyph {
		for i := 0; i < n; i++ {
			for j := 0; j < n; j++ {
				c, _, _ := cellText(link(i, j))
				gw = max(gw, width(c))
			}
			for k := range nicHdr {
				c, _, _ := cellText(nicLink(i, k))
				nw = max(nw, width(c))
			}
		}
	}

	sep := strings.Repeat(" ", max(1, f.gap))
	var hdr run
	hdr.plain(strings.Repeat(" ", lw))
	for _, h := range gpuHdr {
		hdr.add("dim", ui.DimS, sep+center(h, gw))
	}
	if len(nicHdr) > 0 {
		hdr.plain(" ")
		for _, h := range nicHdr {
			hdr.add("dim", ui.DimS, sep+center(h, nw))
		}
	}
	if f.numa {
		hdr.add("dim", ui.DimS, "  NUMA")
	}
	rows := []string{hdr.String()}

	for i, g := range t.GPUs {
		var ln run
		ln.plain(fmt.Sprintf("%-*s", lw, fmt.Sprintf("GPU%d", g)))
		for j := 0; j < n; j++ {
			c, key, st := cellText(link(i, j))
			ln.plain(sep)
			ln.add(key, st, center(c, gw))
		}
		if len(nicHdr) > 0 {
			ln.plain(" ")
			for k := range nicHdr {
				c, key, st := cellText(nicLink(i, k))
				ln.plain(sep)
				ln.add(key, st, center(c, nw))
			}
		}
		if f.numa {
			numa := ""
			if i < len(t.NUMA) {
				numa = strings.TrimSpace(t.NUMA[i])
			}
			ln.plain("  " + padLeft(fit(numa, min(4, width(numa))), 4))
		}
		rows = append(rows, ln.String())
	}
	return rows
}

// topoLegend: "link speed, not health: NV# NVLink > PIX/PXB PCIe switch > …" as items to
// flow with single spaces (a wrapped line ends in ">").
func topoLegend(glyph bool) []string {
	item := func(tr tier, code, words string) string {
		_, st := tr.style()
		if glyph {
			return st.Render(tr.glyph()) + " " + words
		}
		return st.Render(code) + " " + words
	}
	gt := ui.Dim(">")
	return []string{
		ui.Dim("link speed, not health: "),
		item(tierNV, "NV#", "NVLink") + " " + gt,
		item(tierPCIe, "PIX/PXB", "PCIe switch") + " " + gt,
		item(tierHost, "PHB/NODE", "host bridge") + " " + gt,
		item(tierSYS, "SYS", "across CPUs"),
	}
}

type gpuPair struct {
	a, b int
	code string
}

// topoVerdict says in one line how the GPUs talk to each other.
func topoVerdict(t Topo) string {
	n := len(t.GPUs)
	switch n {
	case 0:
		return "no GPUs in the topology"
	case 1:
		return "one GPU: no GPU↔GPU links"
	}
	var pairs, nv, other []gpuPair
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			code := ""
			if i < len(t.Link) && j < len(t.Link[i]) {
				code = strings.TrimSpace(t.Link[i][j])
			}
			p := gpuPair{t.GPUs[i], t.GPUs[j], code}
			pairs = append(pairs, p)
			if k, _ := linkKind(code); k == "NV" {
				nv = append(nv, p)
			} else {
				other = append(other, p)
			}
		}
	}
	if len(other) == 0 {
		return fmt.Sprintf("NVLink between every pair (%s)", strings.Join(distinctCodes(nv), ", "))
	}
	otherKinds := distinctKinds(other)
	if len(nv) == 0 && len(otherKinds) == 1 && otherKinds[0] == "?" {
		return "GPU↔GPU links unknown"
	}
	if len(nv) > 0 {
		return fmt.Sprintf("NVLink in %s; other pairs over %s", pairList(nv, len(pairs)), strings.Join(otherKinds, "/"))
	}
	if len(otherKinds) == 1 {
		k := otherKinds[0]
		return fmt.Sprintf("no NVLink: every GPU↔GPU transfer %s (%s)", crossPhrase(k), k)
	}
	best := otherKinds[0]
	var bestPairs []gpuPair
	for _, p := range other {
		if k, _ := linkKind(p.code); k == best {
			bestPairs = append(bestPairs, p)
		}
	}
	return fmt.Sprintf("no NVLink: %s over %s; other pairs over %s",
		pairList(bestPairs, len(pairs)), best, strings.Join(otherKinds[1:], "/"))
}

func crossPhrase(kind string) string {
	switch kind {
	case "PIX":
		return "goes through one PCIe switch"
	case "PXB":
		return "crosses several PCIe switches"
	case "PHB", "NODE":
		return "crosses PCIe and the host bridge"
	case "SYS":
		return "crosses PCIe and the link between CPU sockets"
	}
	return "takes an unknown path"
}

// pairList is "pair 0↔1", "pairs 0↔1, 2↔3" or, when long, "12 of 28 pairs".
func pairList(ps []gpuPair, total int) string {
	if len(ps) > 4 {
		return fmt.Sprintf("%d of %d pairs", len(ps), total)
	}
	s := make([]string, len(ps))
	for i, p := range ps {
		s[i] = fmt.Sprintf("%d↔%d", p.a, p.b)
	}
	if len(ps) == 1 {
		return "pair " + s[0]
	}
	return "pairs " + strings.Join(s, ", ")
}

// distinctCodes lists NV codes fastest first: "NV18", "NV12".
func distinctCodes(ps []gpuPair) []string {
	seen := map[string]bool{}
	var out []string
	for _, p := range ps {
		c := strings.ToUpper(p.code)
		if !seen[c] {
			seen[c] = true
			out = append(out, c)
		}
	}
	sort.SliceStable(out, func(i, j int) bool { return linkScore(out[i]) > linkScore(out[j]) })
	return out
}

// distinctKinds lists link kinds fastest first: "PIX", "SYS" (unknown cells: "?").
func distinctKinds(ps []gpuPair) []string {
	seen := map[string]bool{}
	var out []string
	for _, p := range ps {
		k, _ := linkKind(p.code)
		if k == "" {
			k = "?"
		}
		if !seen[k] {
			seen[k] = true
			out = append(out, k)
		}
	}
	sort.SliceStable(out, func(i, j int) bool { return linkScore(out[i]) > linkScore(out[j]) })
	return out
}
