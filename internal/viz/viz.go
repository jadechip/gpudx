// Package viz draws the pictures in gpudx's live views: the node's GPUs as cards, a
// GPU × time heatmap, line charts, the GPU topology and a map of every rank in the job's
// world. Every function is pure: plain data in, a string of exactly the given width out
// (lipgloss-styled; colours come from internal/ui so they turn off for NO_COLOR and
// pipes). Nothing here knows about jobs, /proc or bubbletea.
//
// Every function returns lines (no trailing newlines), each exactly width display cells
// as ansi.StringWidth measures them; width < 1 returns no lines (LineChart: height empty
// strings). Narrow widths degrade (fewer columns, a compact form, finally "…"), never
// panic. Colour always has a word, a shape or a legend next to it, so every picture still
// reads with NO_COLOR. Owner colours (OwnerStyle) avoid green / yellow / red, which keep
// their Good / Warn / Bad meaning; state colours (StateStyle) are compute green, spin
// yellow, stopped and exited red, idle and free dim.
//
// Try them: go test ./internal/viz -run Demo -v (VIZ_WIDTH=100, NO_COLOR=1 to vary).
//
// The API below is shared by two people working at once: change bodies freely, but only
// add to the types and signatures, never rename or remove.
package viz

import (
	"math"
	"strings"
	"time"

	"github.com/charmbracelet/x/ansi"
)

// State is what a GPU (or the rank on it) is doing, from power draw and process state.
type State int

const (
	StateUnknown State = iota
	StateCompute       // drawing power: real work
	StateSpin          // busy at low power: waiting in a collective (NCCL spin)
	StateIdle          // allocated to a job but not running anything
	StateStopped       // the rank's process is stopped (T) or stuck in the kernel (D)
	StateExited        // the rank's process is gone
	StateFree          // no process on this GPU
)

func (s State) String() string {
	names := [...]string{"unknown", "compute", "spin", "idle", "stopped", "exited", "free"}
	if s < 0 || int(s) >= len(names) {
		return "unknown"
	}
	return names[s]
}

// Owner colours: each job on the node gets one, by its position in the job list.
// OwnerNone is a GPU no job owns (free, or a process outside any job).
const OwnerNone = -1

// GPUCard is one GPU in the node map.
type GPUCard struct {
	Index      int
	Name       string    // short model name, e.g. "A100-PCIE-40GB"
	Util       float64   // GPU utilisation %, NaN = unknown
	MemUsed    float64   // MiB, NaN = unknown
	MemTotal   float64   // MiB, 0 = unknown
	Power      float64   // W, NaN = unknown
	PowerLimit float64   // W, 0 = unknown
	TempC      float64   // NaN = unknown
	State      State     // compute / spin / idle / stopped / exited / free
	Owner      string    // who uses it, e.g. "job 1 · rank 2" or "pid 4182 python3"; "" = free
	OwnerColor int       // index of the owning job (0, 1, …), OwnerNone if none
	Health     string    // short badge when unhealthy, e.g. "Xid 79"; "" = fine or unknown
	Bad        bool      // Health is an act-now problem (vs a warning)
	History    []float64 // recent power draw in W, oldest first (for a mini sparkline)
	Selected   bool      // the cursor is on this card
}

// GPUGrid lays the cards out left to right, wrapping to as many rows as needed, in
// exactly width columns. It returns the lines (no trailing newline).
//
// Cards are 28–32 columns wide and 7 lines tall: title in the top border, util and
// memory bars, power with a sparkline of History, temperature and the state word, the
// owner, and the health badge in the bottom border. The border and owner take the
// job's colour (OwnerStyle); the selected card has a heavy border and a reversed title.
// Below 28 columns it falls back to GPUList.
func GPUGrid(cards []GPUCard, width int) []string { return gpuGrid(cards, width) }

// GPUList is the compact form of GPUGrid, one line per GPU:
// "> GPU 2 ▕████▍···▏  89W spin    job 1·r2  ⚠ Xid 31" ("> " marks the selected card;
// the bar and the power go first when the width is short).
func GPUList(cards []GPUCard, width int) []string { return gpuList(cards, width) }

// HeatRow is one row of a heatmap: a label (e.g. "GPU 2  r2") and samples over time,
// oldest first, all spaced by the same interval.
type HeatRow struct {
	Label  string
	Values []float64 // NaN = no sample
	Max    float64   // the value that gets the hottest colour (e.g. the power limit); <= 0: the largest value in the heatmap
	Owner  int       // owner colour for the label, OwnerNone if none
	Unit   string    // unit of Values for the legend, e.g. "W" or "%" (the first row's that has one is used)
	// States, when set, classifies each sample (parallel to Values, oldest first) and the
	// row is drawn from it instead of from Values: compute green █, spin yellow ▒, idle
	// dim ░, stopped red ■, exited red ×, free blank, unknown dim ·. A frozen rank shows
	// as a red or dim stripe in a band of yellow, green before. nil: colour by value.
	States []State
}

// Heatmap draws one row per HeatRow, newest sample on the right, in exactly width
// columns, with a time axis underneath (step = time between samples, now = the newest).
//
// Layout: len(rows) lines of label + cells (rows right-aligned on now; more samples than
// columns: the most recent), then the time axis ("-10m  -5m  now 07:26:05"), then the
// legend ("0 W ░▒▓█ 400 W", "· no sample"; one or two lines). Each cell is
// Values[i]/Max on a dark → bright scale: coloured blocks with 256+ colours, shade
// characters " ░▒▓█" without colour, NaN a dim "·". A stuck rank's row goes dark.
// Rows with States are drawn by state instead (see HeatRow.States), and the legend
// then reads "█ compute ▒ spin ░ idle ■ stopped" (plus any other state on screen).
func Heatmap(rows []HeatRow, width int, step time.Duration, now time.Time) []string {
	return heatmap(rows, width, step, now)
}

// HeatmapColumns is how many samples (the most recent) a heatmap of these rows shows in
// width columns: what a title saying "the last N minutes" should be based on.
func HeatmapColumns(rows []HeatRow, width int) int {
	_, plotW := heatLayout(rows, width)
	return plotW
}

// Series is one line on a chart.
type Series struct {
	Name   string
	Values []float64 // oldest first, NaN = gap
	Owner  int       // colour: the owning job's, OwnerNone for the default
}

// LineChart draws the series in a width × height box (braille, two dots per cell
// horizontally and four vertically), y from 0 to ymax (ymax <= 0: scale to the data),
// with the unit on the y axis (e.g. "W", "%") and a legend line underneath.
//
// It returns exactly height lines, everything included: height-1 plot rows with the y
// labels (max with the unit at the top, half way, 0 at the bottom) and one legend line
// ("━━ name newest-value" per series, in its owner's colour). height 1 is a plot row
// only. One dot column per sample, newest on the right; NaN leaves a gap.
func LineChart(series []Series, width, height int, ymax float64, unit string) []string {
	return lineChart(series, width, height, ymax, unit)
}

// TimeChart is LineChart with a time axis under the plot, labelled like the heatmap's:
// one sample per cell, so a heatmap and a chart of the same samples share their scale
// (step = time between samples, now = the newest). Exactly height lines: plot rows, the
// axis (from height 4), the legend.
func TimeChart(series []Series, width, height int, ymax float64, unit string, step time.Duration, now time.Time) []string {
	return timeChart(series, width, height, ymax, unit, step, now)
}

// Topo is the GPU interconnect from `nvidia-smi topo -m`.
type Topo struct {
	GPUs []int      // GPU indexes, in matrix order
	Link [][]string // Link[i][j] = "X", "NV4", "PIX", "PXB", "PHB", "NODE", "SYS"
	NUMA []string   // NUMA affinity per GPU ("" = unknown)
	NICs []string   // NIC names when the matrix lists them (rows/cols after the GPUs)
	// NICLink[i][k] = link between GPU i and NIC k, same codes as Link.
	NICLink [][]string
}

// TopoView draws the interconnect: the matrix with links coloured by speed (NVLink
// best, SYS worst) and a one-line verdict ("no NVLink: GPU↔GPU traffic crosses PCIe
// and the host bridge"), in exactly width columns.
//
// Layout: the verdict (word-wrapped when narrow), the matrix (header row, one row per
// GPU, NIC columns, NUMA column), then the legend, which says these are speed tiers,
// not health: NV# green, PIX/PXB blue, PHB/NODE yellow, SYS red. When the codes do not
// fit, each link becomes a shade (█ NVLink ▓ PCIe switch ▒ host bridge ░ across CPUs).
func TopoView(t Topo, width int) []string { return topoView(t, width) }

// WorldRank is one rank of the job's world (every node, not just this one).
type WorldRank struct {
	Rank  int
	Node  int   // node (group) number: GROUP_RANK, or rank / local world size
	Here  bool  // the rank runs on this node, so State means something
	State State // only when Here
	GPU   int   // GPU index on this node, -1 if unknown or not here
}

// WorldMap draws every rank in the world as a small cell grouped by node, this node's
// ranks coloured by state and the others dimmed ("on another node"), plus a legend,
// in exactly width columns. A world of thousands of ranks still fits: cells shrink
// to one character, nodes wrap.
//
// The densest layout that fits in 16 lines wins: ranks labelled with their numbers
// ("node 0 ▕■0 ■1 ■2 ■3▏"), one character per rank, then one character per node (its
// worst rank known here; the legend says so). Then 1–3 legend lines.
func WorldMap(ranks []WorldRank, width int) []string {
	return worldMap(ranks, width, worldMaxLines)
}

// WorldMapMax is WorldMap with a budget of maxLines map lines (the legend adds one to
// three). In the one-cell-per-node layout, lines holding only other nodes are elided
// first, so this node always shows.
func WorldMapMax(ranks []WorldRank, width, maxLines int) []string {
	return worldMap(ranks, width, maxLines)
}

// fit pads or cuts text, plain or styled, to exactly width cells (cut text ends in "…").
func fit(s string, width int) string {
	if width <= 0 {
		return ""
	}
	w := ansi.StringWidth(s)
	if w > width {
		s = ansi.Truncate(s, width, "…")
		w = ansi.StringWidth(s)
	}
	if w < width {
		s += strings.Repeat(" ", width-w)
	}
	return s
}

func nz(f float64) float64 {
	if math.IsNaN(f) {
		return 0
	}
	return f
}
