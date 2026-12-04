package viz

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/charmbracelet/lipgloss"

	"github.com/jadechip/gpudx/internal/ui"
)

// The job's world, from small to huge. The densest layout that still fits in the line
// budget wins:
//
//	labelled   node 0 ▕■0 ■1 ■2 ■3▏  node 1 ▕·4 ·5 ·6 ·7▏
//	bracketed  node 0 ▕■■■■■■■■▏  node 1 ▕········▏  …
//	per rank   node   0 ■■■■■■■■ ········ ········ ········ …   (one character per rank)
//	           node  10 ········ ········ …
//	per node   node    0 ■········· ·········· ……              (one character per node)
//
// This node's ranks take their state's colour (the GPU state colours); other nodes' ranks
// are a dim "·". Without colour each state has its own shape (■ compute, ▒ spin, □ idle,
// ║ stopped, × exited, ? unknown).

// worldMaxLines is WorldMap's budget of cell lines (the legend comes on top).
const worldMaxLines = 16

// severity orders states for a node's single cell: the worst rank wins.
var severity = map[State]int{
	StateUnknown: 0, StateFree: 1, StateCompute: 2, StateSpin: 3,
	StateIdle: 4, StateStopped: 5, StateExited: 6,
}

type nodeGroup struct {
	node  int
	ranks []WorldRank
}

func groupByNode(ranks []WorldRank) []nodeGroup {
	m := map[int][]WorldRank{}
	for _, r := range ranks {
		m[r.Node] = append(m[r.Node], r)
	}
	out := make([]nodeGroup, 0, len(m))
	for n, rs := range m {
		sort.SliceStable(rs, func(i, j int) bool { return rs[i].Rank < rs[j].Rank })
		out = append(out, nodeGroup{n, rs})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].node < out[j].node })
	return out
}

func nodeName(n int) string {
	if n < 0 {
		return "?"
	}
	return strconv.Itoa(n)
}

type cell struct {
	key string
	st  lipgloss.Style
	s   string
}

func rankCell(r WorldRank) cell {
	if !r.Here {
		return cell{"dim", ui.DimS, "·"}
	}
	return cell{stateKey(r.State), StateStyle(r.State), r.State.glyph()}
}

// worstState is the worst state among a node's ranks known here (ok = there are some).
func worstState(g nodeGroup) (worst State, ok bool) {
	for _, r := range g.ranks {
		if r.Here && (!ok || severity[r.State] > severity[worst]) {
			worst, ok = r.State, true
		}
	}
	return worst, ok
}

// nodeCell is a whole node: the worst state of the ranks known here, else dim.
func nodeCell(g nodeGroup) cell {
	worst, ok := worstState(g)
	if !ok {
		return cell{"dim", ui.DimS, "·"}
	}
	return cell{stateKey(worst), StateStyle(worst), worst.glyph()}
}

func paint(cells []cell) string {
	var ln run
	for _, c := range cells {
		ln.add(c.key, c.st, c.s)
	}
	return ln.String()
}

func worldMap(ranks []WorldRank, w, maxLines int) []string {
	if w <= 0 {
		return nil
	}
	if len(ranks) == 0 {
		return []string{fit(ui.Dim("no ranks known"), w)}
	}
	maxLines = max(1, maxLines)
	groups := groupByNode(ranks)
	// Each layout returns nil when it would not fit; sizes are worked out before any
	// styling, so a 16,384-rank world costs only the lines that are drawn.
	perNode := false
	lines := worldLabelled(groups, w, maxLines)
	if lines == nil {
		lines = worldBracketed(groups, w, maxLines)
	}
	if lines == nil {
		lines = worldPerRank(groups, w, maxLines)
	}
	if lines == nil {
		lines, perNode = worldPerNode(groups, w, maxLines), true
	}
	return append(lines, worldLegend(ranks, groups, perNode, w)...)
}

// flowLines is how many lines flow would need for items of these widths separated by
// sep cells; ok is false when an item is wider than w.
func flowLines(widths []int, sep, w int) (n int, ok bool) {
	cur := -1
	for _, iw := range widths {
		switch {
		case iw > w:
			return 0, false
		case cur < 0:
			cur, n = iw, 1
		case cur+sep+iw <= w:
			cur += sep + iw
		default:
			cur = iw
			n++
		}
	}
	return n, true
}

// groupsFit reports whether groups of these widths flow into at most maxLines lines.
func groupsFit(groups []nodeGroup, w, maxLines int, gw func(nodeGroup) int) bool {
	ws := make([]int, len(groups))
	for i, g := range groups {
		ws[i] = gw(g)
	}
	n, ok := flowLines(ws, 2, w)
	return ok && n <= maxLines
}

// worldLabelled: every rank as glyph + number, "node 0 ▕■0 ■1 ■2 ■3▏".
func worldLabelled(groups []nodeGroup, w, maxLines int) []string {
	cw := 2
	for _, g := range groups {
		for _, r := range g.ranks {
			cw = max(cw, 1+len(strconv.Itoa(r.Rank)))
		}
	}
	if !groupsFit(groups, w, maxLines, func(g nodeGroup) int {
		n := len(g.ranks)
		return len("node "+nodeName(g.node)+" ") + 2 + n*cw + n - 1
	}) {
		return nil
	}
	var items []string
	for _, g := range groups {
		var ln run
		ln.plain("node " + nodeName(g.node) + " ")
		ln.add("dim", ui.DimS, "▕")
		for i, r := range g.ranks {
			if i > 0 {
				ln.plain(" ")
			}
			c := rankCell(r)
			ln.add(c.key, c.st, fmt.Sprintf("%-*s", cw, c.s+strconv.Itoa(r.Rank)))
		}
		ln.add("dim", ui.DimS, "▏")
		items = append(items, ln.String())
	}
	return flow(items, "  ", w)
}

// worldBracketed: one character per rank, "node 0 ▕■■■■■■■■▏".
func worldBracketed(groups []nodeGroup, w, maxLines int) []string {
	if !groupsFit(groups, w, maxLines, func(g nodeGroup) int {
		return len("node "+nodeName(g.node)+" ") + 2 + len(g.ranks)
	}) {
		return nil
	}
	var items []string
	for _, g := range groups {
		cells := make([]cell, 0, len(g.ranks)+2)
		cells = append(cells, cell{"", lipgloss.Style{}, "node " + nodeName(g.node) + " "}, cell{"dim", ui.DimS, "▕"})
		for _, r := range g.ranks {
			cells = append(cells, rankCell(r))
		}
		cells = append(cells, cell{"dim", ui.DimS, "▏"})
		items = append(items, paint(cells))
	}
	return flow(items, "  ", w)
}

// worldLabelW is the width of a "node 120 " line label.
func worldLabelW(groups []nodeGroup) int {
	d := 1
	for _, g := range groups {
		d = max(d, len(nodeName(g.node)))
	}
	return len("node ") + d + 1
}

// worldPerRank: one character per rank, nodes separated by a space, each line labelled
// with its first node: "node  10 ■■■■■■■■ ········ …". A node wider than a line wraps.
func worldPerRank(groups []nodeGroup, w, maxLines int) []string {
	lw := worldLabelW(groups)
	avail := w - lw
	if avail < 1 {
		return nil
	}
	// count first: pieces of at most avail ranks, flowed with one space between nodes
	var ws []int
	for _, g := range groups {
		n := len(g.ranks)
		for ; n > avail; n -= avail {
			ws = append(ws, avail)
		}
		ws = append(ws, n)
	}
	if n, ok := flowLines(ws, 1, avail); !ok || n > maxLines {
		return nil
	}
	type piece struct {
		node  int
		cells []cell
	}
	var pieces []piece
	for _, g := range groups {
		cells := make([]cell, len(g.ranks))
		for i, r := range g.ranks {
			cells[i] = rankCell(r)
		}
		for len(cells) > avail {
			pieces = append(pieces, piece{g.node, cells[:avail]})
			cells = cells[avail:]
		}
		pieces = append(pieces, piece{g.node, cells})
	}
	var out []string
	var cur []cell
	label := ""
	flush := func() {
		if label != "" {
			out = append(out, fit(fmt.Sprintf("%-*s", lw, label)+paint(cur), w))
		}
		cur, label = nil, ""
	}
	for _, p := range pieces {
		if label != "" && len(cur)+1+len(p.cells) > avail {
			flush()
		}
		if label == "" {
			label = fmt.Sprintf("node %*s", lw-6, nodeName(p.node))
		} else {
			cur = append(cur, cell{"", lipgloss.Style{}, " "})
		}
		cur = append(cur, p.cells...)
	}
	flush()
	return out
}

// worldPerNode: one character per node, a space every ten nodes, each line labelled with
// its first node. Over maxLines, lines holding only other nodes are elided ("… nodes
// 880–2047"), never the lines with this node's ranks.
func worldPerNode(groups []nodeGroup, w, maxLines int) []string {
	lw := worldLabelW(groups)
	per := nodesPerLine(groups, w)
	if per < 1 { // not even one cell: just say how many nodes
		return []string{fit(plural(len(groups), "node"), w)}
	}
	type line struct {
		from, to int // index range into groups
		here     bool
	}
	var all []line
	for i := 0; i < len(groups); i += per {
		ln := line{from: i, to: min(i+per, len(groups))}
		for _, g := range groups[ln.from:ln.to] {
			_, here := worstState(g)
			ln.here = ln.here || here
		}
		all = append(all, ln)
	}
	draw := func(l line) string {
		var cells []cell
		for k, g := range groups[l.from:l.to] {
			if k > 0 && k%10 == 0 && per > 10 {
				cells = append(cells, cell{"", lipgloss.Style{}, " "})
			}
			cells = append(cells, nodeCell(g))
		}
		return fit(fmt.Sprintf("node %*s ", lw-6, nodeName(groups[l.from].node))+paint(cells), w)
	}
	gap := func(from, to int) string { // all[from:to] elided
		a, b := groups[all[from].from].node, groups[all[to-1].to-1].node
		text := fmt.Sprintf("… nodes %s–%s, all on other nodes", nodeName(a), nodeName(b))
		if lw+width(text) > w {
			text = fmt.Sprintf("… nodes %s–%s", nodeName(a), nodeName(b))
		}
		indent := lw
		if lw+width(text) > w {
			indent = 0
		}
		return fit(ui.Dim(strings.Repeat(" ", indent)+text), w)
	}

	// Over budget: keep the first top lines and every line with this node's ranks, and
	// mark each gap. plan(top) lists line indexes, -1-k for a gap starting at line k.
	plan := func(top int) []int {
		var p []int
		for i := 0; i < min(top, len(all)); i++ {
			p = append(p, i)
		}
		last := top - 1
		for i := top; i < len(all); i++ {
			if all[i].here {
				if i > last+1 {
					p = append(p, -1-(last+1))
				}
				p = append(p, i)
				last = i
			}
		}
		if last < len(all)-1 {
			p = append(p, -1-(last+1))
		}
		return p
	}
	chosen := plan(len(all))
	for top := maxLines; len(chosen) > maxLines && top >= 1; top-- {
		chosen = plan(top)
	}
	if len(chosen) > maxLines {
		chosen = chosen[:maxLines]
	}
	out := make([]string, 0, len(chosen))
	for n, k := range chosen {
		if k >= 0 {
			out = append(out, draw(all[k]))
			continue
		}
		from, to := -1-k, len(all) // the gap runs to the next drawn line
		if n+1 < len(chosen) && chosen[n+1] >= 0 {
			to = chosen[n+1]
		}
		out = append(out, gap(from, to))
	}
	return out
}

// nodesPerLine is how many node cells worldPerNode puts on a line.
func nodesPerLine(groups []nodeGroup, w int) int {
	avail := w - worldLabelW(groups)
	if avail >= 21 { // blocks of ten, a space between blocks
		return (avail + 1) / 11 * 10
	}
	return avail
}

// worldLegend: the states present here, "· other node", the world's size and, when
// nodes are single cells, a note saying so.
func worldLegend(ranks []WorldRank, groups []nodeGroup, perNode bool, w int) []string {
	present := map[State]bool{}
	other := false
	for _, r := range ranks {
		if r.Here && !perNode {
			present[r.State] = true
		} else if !r.Here {
			other = true
		}
	}
	if perNode { // only each node's worst state is on screen
		for _, g := range groups {
			if s, ok := worstState(g); ok {
				present[s] = true
			}
		}
	}
	var items []string
	for _, s := range []State{StateCompute, StateSpin, StateIdle, StateStopped, StateExited, StateFree, StateUnknown} {
		if present[s] {
			items = append(items, StateStyle(s).Render(s.glyph())+" "+s.String())
		}
	}
	if other {
		items = append(items, ui.Dim("·")+" other node")
	}
	items = append(items, ui.Dim(plural(len(ranks), "rank")+" on "+plural(len(groups), "node")))
	out := flow(items, "  ", w)
	if perNode {
		out = append(out, wrapWords("one cell per node: the worst state of its ranks known here", ui.DimS, w)...)
	}
	return out
}
