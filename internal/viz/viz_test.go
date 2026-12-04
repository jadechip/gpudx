package viz

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/charmbracelet/x/ansi"
	"github.com/muesli/termenv"

	"github.com/jadechip/gpudx/internal/smi"
)

var (
	profiles = []termenv.Profile{termenv.TrueColor, termenv.ANSI256, termenv.ANSI, termenv.Ascii}
	widths   = []int{1, 2, 5, 9, 10, 20, 27, 28, 29, 40, 59, 80, 100, 120, 200}
	nan      = math.NaN()
	inf      = math.Inf(1)
)

func profName(p termenv.Profile) string {
	return [...]string{"truecolor", "ansi256", "ansi", "ascii"}[p]
}

// checkWidths fails unless every line is exactly w cells.
func checkWidths(t *testing.T, what string, lines []string, w int) {
	t.Helper()
	for i, l := range lines {
		if got := ansi.StringWidth(l); got != w {
			t.Errorf("%s: line %d is %d cells, want %d: %q", what, i, got, w, ansi.Strip(l))
		}
	}
}

// forEach runs f for every colour profile and width, restoring the profile after.
func forEach(t *testing.T, f func(t *testing.T, w int)) {
	t.Helper()
	for _, p := range profiles {
		t.Run(profName(p), func(t *testing.T) {
			defer withProfile(p)()
			for _, w := range widths {
				f(t, w)
			}
		})
	}
}

func strip(lines []string) string { return ansi.Strip(strings.Join(lines, "\n")) }

// ---------------------------------------------------------------- GPUGrid

func edgeCards() [][]GPUCard {
	weird := GPUCard{
		Index: 123, Name: strings.Repeat("VeryLongModelName-", 4), Util: nan, MemUsed: nan,
		MemTotal: 0, Power: nan, PowerLimit: -5, TempC: nan, State: StateUnknown,
		Owner: strings.Repeat("pid 1 python3 ", 6), OwnerColor: 99, Health: strings.Repeat("Xid 79 ", 6), Bad: true,
		History: []float64{nan, -10, inf, math.Inf(-1), 5}, Selected: true,
	}
	neg := GPUCard{Index: -1, Util: -50, MemUsed: -1, MemTotal: -1, Power: -3, PowerLimit: 0, TempC: -40, State: StateExited, OwnerColor: -7}
	huge := GPUCard{Index: 7, Name: "H200", Util: 400, MemUsed: 1e9, MemTotal: 144384, Power: 1e6, PowerLimit: 700, TempC: 1e4, State: StateCompute, History: make([]float64, 500)}
	return [][]GPUCard{nil, {}, demoCards(), {weird}, {neg, huge, weird}, append(demoCards(), demoCards()...)}
}

func TestGPUGridWidths(t *testing.T) {
	forEach(t, func(t *testing.T, w int) {
		for i, cards := range edgeCards() {
			checkWidths(t, "GPUGrid", GPUGrid(cards, w), w)
			checkWidths(t, "GPUList", GPUList(cards, w), w)
			if len(cards) > 0 && len(GPUGrid(cards, w)) == 0 {
				t.Errorf("set %d width %d: no lines", i, w)
			}
		}
	})
	for _, w := range []int{0, -3} {
		if got := GPUGrid(demoCards(), w); len(got) != 0 {
			t.Errorf("width %d: %d lines, want none", w, len(got))
		}
	}
}

func TestGPUGridLayout(t *testing.T) {
	defer withProfile(termenv.Ascii)()
	cards := demoCards() // 5 cards, card 1 selected
	for _, tc := range []struct{ w, perRow int }{{28, 1}, {40, 1}, {80, 2}, {100, 3}, {120, 4}, {200, 5}} {
		lines := GPUGrid(cards, tc.w)
		rows := (len(cards) + tc.perRow - 1) / tc.perRow
		if len(lines) != rows*cardH {
			t.Errorf("width %d: %d lines, want %d rows of %d", tc.w, len(lines), rows, cardH)
		}
		if n := strings.Count(lines[0], "GPU "); n != tc.perRow {
			t.Errorf("width %d: %d cards in the first row, want %d: %q", tc.w, n, tc.perRow, lines[0])
		}
	}
	out := strip(GPUGrid(cards, 100))
	for _, want := range []string{
		"GPU 2 · A100-PCIE-40GB", "31.2/40 GiB", "89/250 W", "52 °C", "spin", "stopped",
		"compute", "free", "job 1 · rank 2", "✗ Xid 79", "⚠ ECC SBE 12", "no process", "100%",
		"┏━", "┗━", // the selected card
	} {
		if !strings.Contains(out, want) {
			t.Errorf("grid lacks %q:\n%s", want, out)
		}
	}
	// below one card: the compact list, one line per GPU
	list := GPUGrid(cards, 27)
	if len(list) != len(cards) {
		t.Fatalf("width 27: %d lines, want %d", len(list), len(cards))
	}
	if !strings.HasPrefix(list[1], "> GPU 1") {
		t.Errorf("selected line not marked: %q", list[1])
	}
	wide := strip(GPUList(cards, 60))
	for _, want := range []string{"▕", "89W", "spin", "job 1·r0", "✗ Xid 79"} {
		if !strings.Contains(wide, want) {
			t.Errorf("list lacks %q:\n%s", want, wide)
		}
	}
}

func TestGPUGridColour(t *testing.T) {
	defer withProfile(termenv.TrueColor)()
	out := strings.Join(GPUGrid(demoCards(), 100), "\n")
	if !strings.Contains(out, "\x1b[") {
		t.Fatal("no colour with a TrueColor profile")
	}
	defer withProfile(termenv.Ascii)()
	if out := strings.Join(GPUGrid(demoCards(), 100), "\n"); strings.Contains(out, "\x1b[") {
		t.Fatal("escape codes with the Ascii profile (NO_COLOR)")
	}
}

// ---------------------------------------------------------------- Heatmap

func edgeHeat() [][]HeatRow {
	long := make([]float64, 5000)
	for i := range long {
		long[i] = float64(i)
	}
	return [][]HeatRow{
		nil,
		{},
		demoHeat(),
		{{Label: "", Values: nil}},
		{{Label: "all nan", Values: []float64{nan, nan, nan}, Max: 100}},
		{{Label: "zero max", Values: []float64{1, 2, 3}, Max: 0}},
		{{Label: "neg max", Values: []float64{-1, 2, 3}, Max: -5}, {Label: "nan max", Values: []float64{4, inf}, Max: nan}},
		{{Label: "inf max", Values: []float64{1, 2}, Max: inf}, {Label: "neg", Values: []float64{-100, -1, math.Inf(-1)}, Max: 10}},
		{{Label: strings.Repeat("very long label ", 5), Values: long, Max: 4999, Owner: 42, Unit: "%"}},
		{{Label: "a", Values: []float64{0, 0}, Max: 0}, {Label: "b", Values: []float64{0}, Max: 0}},
		{{Label: "w1", Values: []float64{100}, Max: 250, Unit: "W"}, {Label: "w2", Values: []float64{100}, Max: 400, Unit: "W"}},
		demoStateHeat(),
		{{Label: "empty states", Values: []float64{1}, States: []State{}}},
		{{Label: "bad states", States: []State{-1, 99, StateFree, StateExited}}, {Label: "by value", Values: []float64{nan, 3}}},
		{{Label: "long", States: make([]State, 5000)}},
	}
}

func TestHeatmapWidths(t *testing.T) {
	steps := []time.Duration{0, -time.Second, time.Millisecond, 2 * time.Second, 10 * time.Minute, 72 * time.Hour}
	forEach(t, func(t *testing.T, w int) {
		for _, rows := range edgeHeat() {
			for _, st := range steps {
				for _, now := range []time.Time{demoNow, {}} {
					checkWidths(t, "Heatmap", Heatmap(rows, w, st, now), w)
				}
			}
		}
	})
	if got := Heatmap(demoHeat(), 0, time.Second, demoNow); len(got) != 0 {
		t.Errorf("width 0: %d lines", len(got))
	}
}

func TestHeatmapCells(t *testing.T) {
	defer withProfile(termenv.Ascii)()
	rows := []HeatRow{{Label: "GPU 0", Values: []float64{0, 125, 250, nan, -5, 1e9}, Max: 250, Unit: "W"}}
	lines := Heatmap(rows, 40, time.Second, demoNow)
	if len(lines) < 3 {
		t.Fatalf("got %d lines", len(lines))
	}
	// label (5) + space, then 34 cells right-aligned on now
	// a sample is at least ░ (blank is no data): 0 → ░, half → ▓, max → █, NaN → ·,
	// negative → ░, over max → █
	if want := "░▓█·░█"; !strings.HasSuffix(lines[0], want) {
		t.Errorf("row %q, want suffix %q", lines[0], want)
	}
	if !strings.HasPrefix(lines[0], "GPU 0 ") {
		t.Errorf("label: %q", lines[0])
	}
	axis := lines[1]
	if !strings.HasSuffix(strings.TrimRight(axis, " "), "now") || !strings.Contains(axis, "-10s") {
		t.Errorf("time axis: %q", axis)
	}
	legend := strip(lines[2:])
	for _, want := range []string{"0 W ░▒▓█ 250 W", "· no sample"} {
		if !strings.Contains(legend, want) {
			t.Errorf("legend lacks %q: %q", want, legend)
		}
	}

	// more samples than columns: the most recent win (the newest is the max here)
	long := make([]float64, 1000)
	for i := range long {
		long[i] = float64(i)
	}
	row := Heatmap([]HeatRow{{Label: "x", Values: long, Max: 999}}, 40, time.Second, demoNow)[0]
	if !strings.HasSuffix(row, "█") || strings.Contains(row, " ░") {
		t.Errorf("long row should show only the newest (hot) samples: %q", row)
	}

	// different maxima: the legend says each row has its own
	two := strip(Heatmap(edgeHeat()[10], 80, time.Second, demoNow))
	if !strings.Contains(two, "row max (250–400 W)") {
		t.Errorf("legend for mixed maxima:\n%s", two)
	}
	// 1 hour of 2 s samples at 200 columns: minute ticks
	if ax := Heatmap(demoHeat(), 200, 2*time.Second, demoNow); !strings.Contains(strip(ax), "-5m") {
		t.Errorf("no -5m tick:\n%s", strip(ax))
	}
}

func TestHeatmapStates(t *testing.T) {
	defer withProfile(termenv.Ascii)()
	sts := []State{StateCompute, StateCompute, StateSpin, StateSpin, StateStopped, StateStopped, StateIdle, StateExited, StateFree, StateUnknown}
	rows := []HeatRow{{Label: "GPU 2", Values: make([]float64, len(sts)), States: sts}}
	lines := Heatmap(rows, 60, time.Second, demoNow)
	if want := "██▒▒■■░× ·"; !strings.HasSuffix(lines[0], want) {
		t.Errorf("row %q, want suffix %q", lines[0], want)
	}
	legend := strip(lines[2:])
	for _, want := range []string{"█ compute", "▒ spin", "░ idle", "■ stopped", "× exited", "blank free", "· unknown"} {
		if !strings.Contains(legend, want) {
			t.Errorf("legend lacks %q:\n%s", want, legend)
		}
	}
	if strings.Contains(legend, "░▒▓█") {
		t.Errorf("value legend shown for a state-only heatmap:\n%s", legend)
	}
	// the time axis does not depend on the mode
	byValue := Heatmap([]HeatRow{{Label: "GPU 2", Values: make([]float64, len(sts))}}, 60, time.Second, demoNow)
	if lines[1] != byValue[1] {
		t.Errorf("time axis changed:\n%q\n%q", lines[1], byValue[1])
	}
	// the demo hang: green, then the culprit's stripe in a band of yellow
	hang := Heatmap(demoStateHeat(), 100, 2*time.Second, demoNow)
	for i, want := range []string{"██▒▒", "██▒▒", "██■■", "████"} {
		if row := hang[i]; !strings.Contains(row, want) || strings.Contains(row, "░▒▓") {
			t.Errorf("row %d lacks %q: %q", i, want, row)
		}
	}
	// a mixed heatmap keeps both legends
	mixed := strip(Heatmap(edgeHeat()[13], 80, time.Second, demoNow))
	if !strings.Contains(mixed, "■ stopped") || !strings.Contains(mixed, "░▒▓█") {
		t.Errorf("mixed legend:\n%s", mixed)
	}

	defer withProfile(termenv.TrueColor)()
	col := Heatmap(rows, 60, time.Second, demoNow)[0]
	green, red := goodFg(), badFg()
	if !strings.Contains(col, green+"▇▇") || !strings.Contains(col, red+"■■") {
		t.Errorf("colour states: %q", col)
	}
}

func goodFg() string { s := StateStyle(StateCompute).Render("x"); return s[:strings.Index(s, "x")] }
func badFg() string  { s := StateStyle(StateStopped).Render("x"); return s[:strings.Index(s, "x")] }

func TestHeatmapColour(t *testing.T) {
	defer withProfile(termenv.TrueColor)()
	rows := []HeatRow{{Label: "hot", Values: []float64{250, 250}, Max: 250}, {Label: "cold", Values: []float64{0, 0}, Max: 250}}
	lines := Heatmap(rows, 40, time.Second, demoNow)
	if lines[0] == lines[1] || !strings.Contains(lines[0], "\x1b[") {
		t.Fatalf("hot and cold rows should differ in colour:\n%q\n%q", lines[0], lines[1])
	}
	// with colour too, the shade carries the value (readable without telling colours
	// apart); the colour helps
	if !strings.Contains(ansi.Strip(lines[1]), "░░") || !strings.Contains(ansi.Strip(lines[0]), "██") {
		t.Errorf("cold row %q, hot row %q", ansi.Strip(lines[1]), ansi.Strip(lines[0]))
	}
}

// ---------------------------------------------------------------- LineChart

func edgeSeries() [][]Series {
	long := make([]float64, 10000)
	for i := range long {
		long[i] = math.Sin(float64(i)) * 100
	}
	return [][]Series{
		nil,
		{},
		demoSeries(),
		{{Name: "empty"}},
		{{Name: "nan", Values: []float64{nan, nan}}},
		{{Name: "neg", Values: []float64{-5, -1, math.Inf(-1)}, Owner: 3}},
		{{Name: "inf", Values: []float64{inf, 1, nan, 2}, Owner: 77}},
		{{Name: strings.Repeat("long name ", 20), Values: long, Owner: OwnerNone}},
		{{Name: "one", Values: []float64{42}}},
	}
}

func TestLineChartWidths(t *testing.T) {
	ymaxes := []float64{250, 0, -1, nan, inf, 1e-9, 1e12}
	forEach(t, func(t *testing.T, w int) {
		for _, ss := range edgeSeries() {
			for _, h := range []int{1, 2, 3, 4, 10, 25} {
				for _, ym := range ymaxes {
					lines := LineChart(ss, w, h, ym, "W")
					if len(lines) != h {
						t.Fatalf("width %d height %d: %d lines", w, h, len(lines))
					}
					checkWidths(t, "LineChart", lines, w)
				}
			}
		}
	})
	if got := LineChart(demoSeries(), 0, 5, 10, ""); len(got) != 5 {
		t.Errorf("width 0: %d lines, want 5 empty ones", len(got))
	}
	for _, h := range []int{0, -2} {
		if got := LineChart(demoSeries(), 80, h, 10, ""); len(got) != 0 {
			t.Errorf("height %d: %d lines", h, len(got))
		}
	}
}

func TestLineChartContent(t *testing.T) {
	defer withProfile(termenv.Ascii)()
	lines := LineChart(demoSeries(), 80, 10, 250, "W")
	if len(lines) != 10 {
		t.Fatalf("%d lines", len(lines))
	}
	if !strings.HasPrefix(lines[0], "250 W┤") || !strings.HasPrefix(lines[8], "    0┤") {
		t.Errorf("y axis:\n%s", strings.Join(lines, "\n"))
	}
	if !strings.Contains(strings.Join(lines[1:8], "\n"), "125┤") {
		t.Errorf("no half-way label:\n%s", strings.Join(lines, "\n"))
	}
	if got := lines[9]; !strings.Contains(got, "━━ GPU 0 89 W") || !strings.Contains(got, "━━ GPU 2 66 W") {
		t.Errorf("legend: %q", got)
	}
	braille := 0
	for _, l := range lines[:9] {
		for _, r := range l {
			if r >= 0x2800 && r <= 0x28ff {
				braille++
			}
		}
	}
	if braille < 40 {
		t.Errorf("only %d braille cells:\n%s", braille, strings.Join(lines, "\n"))
	}

	// a flat line at max is on the top row, at 0 on the bottom row; a NaN is a gap
	flat := LineChart([]Series{{Name: "top", Values: []float64{10, 10, 10, 10}}, {Name: "bottom", Values: []float64{0, 0, nan, nan, 0, 0}}}, 20, 4, 10, "")
	if !strings.Contains(flat[0], "⠉⠉") {
		t.Errorf("top row: %q", flat[0])
	}
	if !strings.Contains(flat[2], "⣀ ⣀") {
		t.Errorf("bottom row with a gap: %q", flat[2])
	}
	// ymax <= 0 scales to the data: 37 → 50
	if got := LineChart([]Series{{Values: []float64{37}}}, 30, 5, 0, "%")[0]; !strings.HasPrefix(got, "50%┤") {
		t.Errorf("auto scale: %q", got)
	}
}

// ---------------------------------------------------------------- TopoView

// topoFromSMI converts a parsed `nvidia-smi topo -m` into viz.Topo (what jobview does).
func topoFromSMI(st *smi.Topology) Topo {
	var t Topo
	gpus, nics := st.GPUs(), st.NICs()
	for _, g := range gpus {
		t.GPUs = append(t.GPUs, smi.GPUIndex(g))
		t.NUMA = append(t.NUMA, st.Affinity[g].NUMA)
		row := make([]string, len(gpus))
		for j, h := range gpus {
			row[j] = st.Conn(g, h)
		}
		t.Link = append(t.Link, row)
		nrow := make([]string, len(nics))
		for k, n := range nics {
			nrow[k] = st.Conn(g, n)
		}
		t.NICLink = append(t.NICLink, nrow)
	}
	for _, n := range nics {
		t.NICs = append(t.NICs, st.NICName(n))
	}
	return t
}

func loadTopo(t *testing.T, dir string) Topo {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("..", "..", "testdata", dir, "nvidia-smi__topo_-m.txt"))
	if err != nil {
		t.Fatal(err)
	}
	st, err := smi.ParseTopo(string(b))
	if err != nil {
		t.Fatal(err)
	}
	return topoFromSMI(st)
}

func edgeTopos(t *testing.T) []Topo {
	out := []Topo{
		{},
		{GPUs: []int{0}},
		{GPUs: []int{0, 1, 2}}, // no links at all
		{GPUs: []int{0, 1, 2}, Link: [][]string{{"X", "NV4"}, {}}}, // ragged
		{GPUs: []int{0, 1}, Link: [][]string{{"X", "weird"}, {"weird", "X"}}, NICs: []string{"mlx5_0", "mlx5_1"}},
		{GPUs: []int{0, 1}, Link: [][]string{{"X", "SOC"}, {"SOC", "X"}}, NUMA: []string{"0", strings.Repeat("9", 20)}, NICLink: [][]string{{"PIX", "SYS", "NODE"}}},
	}
	big := Topo{}
	for i := 0; i < 16; i++ {
		big.GPUs = append(big.GPUs, i)
		row := make([]string, 16)
		for j := range row {
			row[j] = "NV18"
			if i == j {
				row[j] = "X"
			}
		}
		big.Link = append(big.Link, row)
	}
	out = append(out, big)
	for _, dir := range []string{"vast-a100x4/idle", "vast-a100x2", "synthetic/hgx-h100x8-degraded", "synthetic/dgx-a100x8-hang", "synthetic/pcie-v100x4-old", "synthetic/pcie-vm-a100x2"} {
		out = append(out, loadTopo(t, dir))
	}
	for _, nt := range demoTopos() {
		out = append(out, nt.t)
	}
	return out
}

func TestTopoViewWidths(t *testing.T) {
	topos := edgeTopos(t)
	forEach(t, func(t *testing.T, w int) {
		for _, tp := range topos {
			lines := TopoView(tp, w)
			if len(lines) == 0 {
				t.Errorf("width %d: no lines for %v", w, tp.GPUs)
			}
			checkWidths(t, "TopoView", lines, w)
		}
	})
}

func TestTopoVerdict(t *testing.T) {
	defer withProfile(termenv.Ascii)()
	for _, tc := range []struct {
		dir, want string
	}{
		{"vast-a100x4/idle", "no NVLink: every GPU↔GPU transfer crosses PCIe and the host bridge (NODE)"},
		{"vast-a100x2", "NVLink between every pair (NV12)"},
		{"synthetic/dgx-a100x8-hang", "NVLink between every pair (NV12)"},
		{"synthetic/hgx-h100x8-degraded", "NVLink between every pair (NV18)"},
		{"synthetic/pcie-v100x4-old", "no NVLink: pairs 0↔1, 2↔3 over PIX; other pairs over SYS"},
	} {
		tp := loadTopo(t, tc.dir)
		if got := topoVerdict(tp); got != tc.want {
			t.Errorf("%s: verdict %q, want %q", tc.dir, got, tc.want)
		}
		if first := strings.TrimRight(TopoView(tp, 120)[0], " "); first != tc.want {
			t.Errorf("%s: first line %q", tc.dir, first)
		}
	}
	mixed := demoTopos()[3].t
	if got, want := topoVerdict(mixed), "NVLink in pairs 0↔1, 2↔3; other pairs over SYS"; got != want {
		t.Errorf("mixed: %q, want %q", got, want)
	}
	for _, tc := range []struct {
		t    Topo
		want string
	}{
		{Topo{}, "no GPUs in the topology"},
		{Topo{GPUs: []int{3}}, "one GPU: no GPU↔GPU links"},
		{Topo{GPUs: []int{0, 1}}, "GPU↔GPU links unknown"},
		{Topo{GPUs: []int{0, 1}, Link: [][]string{{"X", "SOC"}, {"SOC", "X"}}}, "no NVLink: every GPU↔GPU transfer crosses PCIe and the link between CPU sockets (SYS)"},
		{Topo{GPUs: []int{0, 1, 2}, Link: [][]string{{"X", "NV4", "NV2"}, {"NV4", "X", "NV2"}, {"NV2", "NV2", "X"}}}, "NVLink between every pair (NV4, NV2)"},
	} {
		if got := topoVerdict(tc.t); got != tc.want {
			t.Errorf("verdict %q, want %q", got, tc.want)
		}
	}
}

func TestTopoViewMatrix(t *testing.T) {
	defer withProfile(termenv.Ascii)()
	out := strip(TopoView(loadTopo(t, "vast-a100x4/idle"), 100))
	for _, want := range []string{"GPU0  GPU1  GPU2  GPU3  NUMA", "GPU2  NODE  NODE   ·    NODE     0", "not health", "PHB/NODE host bridge"} {
		if !strings.Contains(out, want) {
			t.Errorf("lacks %q:\n%s", want, out)
		}
	}
	// NICs as columns, with their names when there is room
	hgx := loadTopo(t, "synthetic/hgx-h100x8-degraded")
	if wide := strip(TopoView(hgx, 200)); !strings.Contains(wide, "mlx5_0  mlx5_1") || !strings.Contains(wide, "PIX") {
		t.Errorf("wide HGX:\n%s", wide)
	}
	v100 := strip(TopoView(loadTopo(t, "synthetic/pcie-v100x4-old"), 100))
	if !strings.Contains(v100, "mlx5_0") {
		t.Errorf("V100 NIC column:\n%s", v100)
	}
	// narrow: shades instead of codes, and the legend explains them
	narrow := strip(TopoView(hgx, 40))
	for _, want := range []string{"█", "▓", "░", "█ NVLink"} {
		if !strings.Contains(narrow, want) {
			t.Errorf("narrow HGX lacks %q:\n%s", want, narrow)
		}
	}
}

func TestTopoViewColour(t *testing.T) {
	defer withProfile(termenv.TrueColor)()
	nv := strings.Join(TopoView(loadTopo(t, "vast-a100x2"), 80), "\n")
	node := strings.Join(TopoView(loadTopo(t, "vast-a100x4/idle"), 80), "\n")
	green, yellow := ansiFg(t, "good"), ansiFg(t, "warn")
	if !strings.Contains(nv, green) {
		t.Errorf("NV12 not green")
	}
	if !strings.Contains(node, yellow) {
		t.Errorf("NODE not yellow")
	}
}

// ansiFg returns the escape sequence a tier style starts with.
func ansiFg(t *testing.T, key string) string {
	t.Helper()
	for _, tr := range []tier{tierNV, tierPCIe, tierHost, tierSYS} {
		if k, st := tr.style(); k == key {
			s := st.Render("x")
			return s[:strings.Index(s, "x")]
		}
	}
	t.Fatalf("no tier %s", key)
	return ""
}

// ---------------------------------------------------------------- WorldMap

func edgeWorlds() [][]WorldRank {
	oneNode := make([]WorldRank, 4096)
	for i := range oneNode {
		oneNode[i] = WorldRank{Rank: i, Node: 0, Here: true, State: State(i % 7)}
	}
	single := make([]WorldRank, 16384) // single-GPU nodes: 16,384 nodes
	for i := range single {
		single[i] = WorldRank{Rank: i, Node: i, Here: i == 9000, State: StateIdle}
	}
	return [][]WorldRank{
		nil,
		{},
		{{Rank: 0, Node: 0, Here: true, State: StateCompute}},
		{{Rank: 5, Node: -1}, {Rank: 5, Node: -1, Here: true, State: StateExited}, {Rank: -3, Node: 2}},
		demoWorld(8, 4, 0),
		demoWorld(16, 8, 1),
		demoWorld(1024, 8, 3),
		demoWorld(16384, 8, 700),
		oneNode,
		single,
		demoWorld(64, 8, 99), // this node not in the world
	}
}

func TestWorldMapWidths(t *testing.T) {
	forEach(t, func(t *testing.T, w int) {
		for _, ranks := range edgeWorlds() {
			lines := WorldMap(ranks, w)
			if len(lines) == 0 {
				t.Errorf("width %d: no lines", w)
			}
			checkWidths(t, "WorldMap", lines, w)
			checkWidths(t, "WorldMapMax", WorldMapMax(ranks, w, 3), w)
		}
	})
}

func TestWorldMapScales(t *testing.T) {
	defer withProfile(termenv.Ascii)()
	// 8 ranks: labelled cells
	small := strip(WorldMap(demoWorld(8, 4, 0), 80))
	for _, want := range []string{"node 0 ▕▒0 ▒1 ║2 ▒3▏", "node 1 ▕·4 ·5 ·6 ·7▏", "▒ spin", "║ stopped", "· other node", "8 ranks on 2 nodes"} {
		if !strings.Contains(small, want) {
			t.Errorf("8 ranks lacks %q:\n%s", want, small)
		}
	}
	// 1,024 ranks: one character per rank, nodes wrapped, within the budget
	mid := WorldMap(demoWorld(1024, 8, 3), 100)
	cells := 0
	for _, l := range mid {
		cells += strings.Count(l, "·") + strings.Count(l, "▒") + strings.Count(l, "║")
	}
	if cells < 1024 || len(mid) > worldMaxLines+3 {
		t.Errorf("1,024 ranks: %d cells in %d lines:\n%s", cells, len(mid), strip(mid))
	}
	if !strings.Contains(strip(mid), "▒▒║▒▒▒▒▒") {
		t.Errorf("this node's ranks not one char each:\n%s", strip(mid))
	}
	// 16,384 ranks: one cell per node, this node's worst state, and a note
	big := strip(WorldMap(demoWorld(16384, 8, 700), 100))
	for _, want := range []string{"one cell per node", "║", "16,384 ranks on 2,048 nodes", "all on other nodes"} {
		if !strings.Contains(big, want) {
			t.Errorf("16,384 ranks lacks %q:\n%s", want, big)
		}
	}
	if strings.Contains(big, "▒ spin") {
		t.Errorf("per-node legend lists a state that is not on screen:\n%s", big)
	}
	// single-GPU nodes, this node deep in the list: it is still on screen
	single := edgeWorlds()[9]
	got := strip(WorldMapMax(single, 80, 6))
	if !strings.Contains(got, "□") || len(WorldMapMax(single, 80, 6)) > 6+3 {
		t.Errorf("this node elided:\n%s", got)
	}
}

func TestWorldMapColour(t *testing.T) {
	defer withProfile(termenv.TrueColor)()
	out := strings.Join(WorldMap(demoWorld(8, 4, 0), 80), "\n")
	if !strings.Contains(ansi.Strip(out), "■0") || !strings.Contains(out, "\x1b[") {
		t.Errorf("colour world map:\n%q", out)
	}
	if !strings.Contains(ansi.Strip(out), "■ spin") || !strings.Contains(ansi.Strip(out), "■ stopped") {
		t.Errorf("legend:\n%s", ansi.Strip(out))
	}
}

// ---------------------------------------------------------------- helpers

func TestFit(t *testing.T) {
	defer withProfile(termenv.TrueColor)()
	styled := OwnerStyle(1).Render("hello world")
	for _, w := range []int{1, 3, 5, 11, 20} {
		if got := ansi.StringWidth(fit(styled, w)); got != w {
			t.Errorf("fit(styled, %d) = %d cells", w, got)
		}
	}
	if fit("abc", 0) != "" || fit("abc", -1) != "" {
		t.Error("fit to <= 0 should be empty")
	}
	if got := fit("abcdef", 4); got != "abc…" {
		t.Errorf("fit cut = %q", got)
	}
}

func TestFormatters(t *testing.T) {
	for v, want := range map[float64]string{0: "0", 0.5: "0.5", 12: "12", 12.5: "12.5", 250: "250", 1234: "1.2k", 18000: "18k", 2.5e6: "2.5M", nan: "?"} {
		if got := fmtNum(v); got != want {
			t.Errorf("fmtNum(%v) = %q, want %q", v, got, want)
		}
	}
	for v, want := range map[float64]float64{0: 1, -3: 1, 0.7: 1, 1: 1, 37: 50, 120: 200, 230: 250, 251: 500} {
		if got := niceCeil(v); got != want {
			t.Errorf("niceCeil(%v) = %v, want %v", v, got, want)
		}
	}
	if commas(16384) != "16,384" || commas(999) != "999" || commas(1000000) != "1,000,000" {
		t.Error("commas")
	}
	for d, want := range map[time.Duration]string{30 * time.Second: "30s", 5 * time.Minute: "5m", 90 * time.Second: "1m30s", 90 * time.Minute: "1h30m", 72 * time.Hour: "3d"} {
		if got := agoText(d); got != want {
			t.Errorf("agoText(%v) = %q, want %q", d, got, want)
		}
	}
	for s, want := range map[State]string{StateCompute: "ok", StateSpin: "warn", StateStopped: "bad", StateExited: "bad", StateIdle: "unknown"} {
		if got := StateLevel(s).String(); got != want {
			t.Errorf("StateLevel(%v) = %s, want %s", s, got, want)
		}
	}
}

// BenchmarkFrame draws one of each picture at width 200 in true colour (a live view
// redraws every 2 s): go test ./internal/viz -run - -bench Frame
func BenchmarkFrame(b *testing.B) {
	defer withProfile(termenv.TrueColor)()
	cards, heat, series := append(demoCards(), demoCards()[:3]...), demoHeat(), demoSeries()
	topo, world := demoTopos()[4].t, demoWorld(16384, 8, 700)
	for i := 0; i < b.N; i++ {
		GPUGrid(cards, 200)
		Heatmap(heat, 200, 2*time.Second, demoNow)
		LineChart(series, 200, 12, 250, "W")
		TopoView(topo, 200)
		WorldMap(world, 200)
	}
}

// TimeChart: exactly height lines, a time axis like the heatmap's (one sample a column).
func TestTimeChart(t *testing.T) {
	defer withProfile(termenv.Ascii)()
	vals := make([]float64, 300)
	for i := range vals {
		vals[i] = float64(i % 100)
	}
	ser := []Series{{Name: "power", Values: vals}}
	for _, w := range []int{0, 1, 10, 40, 120} {
		for _, h := range []int{1, 3, 4, 10} {
			lines := TimeChart(ser, w, h, 100, "%", 2*time.Second, demoNow)
			if w > 0 && len(lines) != h {
				t.Errorf("%dx%d: %d lines", w, h, len(lines))
			}
			checkWidths(t, "TimeChart", lines, w)
		}
	}
	lines := TimeChart(ser, 120, 10, 100, "%", 2*time.Second, demoNow)
	axis := strip(lines[8:9])
	heat := strip(Heatmap([]HeatRow{{Label: "GPU 0", Values: vals}}, 120, 2*time.Second, demoNow)[1:2])
	if !strings.Contains(axis, "now") || !strings.Contains(axis, "-3m") || !strings.Contains(heat, "-3m") {
		t.Errorf("axis %q (heatmap's %q)", axis, heat)
	}
}
