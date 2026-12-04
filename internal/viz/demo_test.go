package viz

import (
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/charmbracelet/lipgloss"
	"github.com/muesli/termenv"
)

// TestDemo prints every picture for eyeballing; it only runs with -v:
//
//	go test ./internal/viz -run Demo -v
//	VIZ_WIDTH=60 go test ./internal/viz -run Demo -v
//	NO_COLOR=1 go test ./internal/viz -run Demo -v
func TestDemo(t *testing.T) {
	if !testing.Verbose() {
		t.Skip("prints pictures; run with -v")
	}
	w := 100
	if v, err := strconv.Atoi(os.Getenv("VIZ_WIDTH")); err == nil && v > 0 {
		w = v
	}
	prof := termenv.TrueColor
	if os.Getenv("NO_COLOR") != "" {
		prof = termenv.Ascii
	}
	defer withProfile(prof)()

	frame := func(title string, lines []string) {
		fmt.Printf("\n── %s (width %d) %s\n", title, w, strings.Repeat("─", max(0, w-len(title)-14)))
		for _, l := range lines {
			fmt.Println(l + "│")
		}
	}
	frame("GPUGrid: a stopped rank, the others spinning", GPUGrid(demoCards(), w))
	frame("GPUList (the compact form under 28 columns)", GPUList(demoCards(), min(w, 48)))
	frame("Heatmap: power, rank 2 stopped 2 minutes ago", Heatmap(demoHeat(), w, 2*time.Second, demoNow))
	frame("Heatmap by state: the same hang", Heatmap(demoStateHeat(), w, 2*time.Second, demoNow))
	frame("LineChart: power per GPU", LineChart(demoSeries(), w, 10, 250, "W"))
	for _, tp := range demoTopos() {
		frame("TopoView: "+tp.name, TopoView(tp.t, w))
	}
	frame("WorldMap: 8 ranks", WorldMap(demoWorld(8, 4, 0), w))
	frame("WorldMap: 1,024 ranks", WorldMap(demoWorld(1024, 8, 3), w))
	frame("WorldMap: 16,384 ranks", WorldMap(demoWorld(16384, 8, 700), w))
}

var demoNow = time.Date(2026, 11, 24, 7, 26, 5, 0, time.UTC)

// withProfile sets lipgloss's colour profile and returns the undo.
func withProfile(p termenv.Profile) func() {
	old := lipgloss.ColorProfile()
	lipgloss.SetColorProfile(p)
	return func() { lipgloss.SetColorProfile(old) }
}

// demoCards: 4× A100 PCIe, job 1 on all four, rank 2 stopped (its GPU idle), the
// others spinning in the collective it never joined.
func demoCards() []GPUCard {
	hist := func(level, noise float64) []float64 {
		h := make([]float64, 30)
		for i := range h {
			h[i] = level + noise*math.Sin(float64(i)*0.9)
		}
		return h
	}
	compute := hist(320, 25)
	spin := append(hist(320, 20)[:20], hist(89, 3)[:10]...)
	idle := append(hist(320, 20)[:20], hist(66, 1)[:10]...)
	return []GPUCard{
		{Index: 0, Name: "A100-PCIE-40GB", Util: 100, MemUsed: 31948, MemTotal: 40960, Power: 89, PowerLimit: 250, TempC: 52, State: StateSpin, Owner: "job 1 · rank 0", OwnerColor: 0, History: spin},
		{Index: 1, Name: "A100-PCIE-40GB", Util: 100, MemUsed: 31948, MemTotal: 40960, Power: 91, PowerLimit: 250, TempC: 54, State: StateSpin, Owner: "job 1 · rank 1", OwnerColor: 0, History: spin, Selected: true},
		{Index: 2, Name: "A100-PCIE-40GB", Util: 0, MemUsed: 31948, MemTotal: 40960, Power: 66, PowerLimit: 250, TempC: 41, State: StateStopped, Owner: "job 1 · rank 2", OwnerColor: 0, History: idle, Health: "Xid 79", Bad: true},
		{Index: 3, Name: "A100-PCIE-40GB", Util: 97, MemUsed: 20480, MemTotal: 40960, Power: 212, PowerLimit: 250, TempC: 71, State: StateCompute, Owner: "pid 4182 python3", OwnerColor: 1, History: compute, Health: "ECC SBE 12"},
		{Index: 4, Name: "A100-PCIE-40GB", Util: math.NaN(), MemUsed: 0, MemTotal: 40960, Power: 34, PowerLimit: 250, TempC: 33, State: StateFree, OwnerColor: OwnerNone},
	}
}

func demoHeat() []HeatRow {
	n := 120
	row := func(label string, owner int, f func(i int) float64) HeatRow {
		v := make([]float64, n)
		for i := range v {
			v[i] = f(i)
		}
		return HeatRow{Label: label, Values: v, Max: 250, Owner: owner, Unit: "W"}
	}
	stuck := 60
	return []HeatRow{
		row("GPU 0  r0", 0, func(i int) float64 {
			if i >= stuck {
				return 89
			}
			return 300 + 20*math.Sin(float64(i))
		}),
		row("GPU 1  r1", 0, func(i int) float64 {
			if i >= stuck {
				return 91
			}
			return 290 + 25*math.Sin(float64(i)*1.3)
		}),
		row("GPU 2  r2", 0, func(i int) float64 {
			switch {
			case i == 30 || i == 31:
				return math.NaN()
			case i >= stuck:
				return 66
			}
			return 305 + 15*math.Sin(float64(i)*0.7)
		}),
		row("GPU 3  pid 4182", 1, func(i int) float64 { return 200 + 15*math.Sin(float64(i)*0.4) }),
		row("GPU 4", OwnerNone, func(i int) float64 { return 34 }),
	}
}

// demoStateHeat classifies demoHeat's samples the lab's way: compute until rank 2 is
// stopped, then the others spin in the collective it never joined.
func demoStateHeat() []HeatRow {
	rows := demoHeat()
	for i := range rows {
		st := make([]State, len(rows[i].Values))
		for k := range st {
			hung := k >= 60
			switch {
			case i == 3:
				st[k] = StateCompute
			case i == 4:
				st[k] = StateFree
			case i == 2 && (k == 30 || k == 31):
				st[k] = StateUnknown
			case i == 2 && hung:
				st[k] = StateStopped
			case hung:
				st[k] = StateSpin
			default:
				st[k] = StateCompute
			}
		}
		rows[i].States = st
	}
	return rows
}

func demoSeries() []Series {
	n := 200
	mk := func(name string, owner int, f func(i int) float64) Series {
		v := make([]float64, n)
		for i := range v {
			v[i] = f(i)
		}
		return Series{Name: name, Values: v, Owner: owner}
	}
	return []Series{
		mk("GPU 0", 0, func(i int) float64 {
			if i > 140 {
				return 89
			}
			return 220 + 20*math.Sin(float64(i)*0.2)
		}),
		mk("GPU 2", 1, func(i int) float64 {
			switch {
			case i > 100 && i < 110:
				return math.NaN()
			case i > 140:
				return 66
			}
			return 200 + 30*math.Sin(float64(i)*0.15)
		}),
	}
}

type namedTopo struct {
	name string
	t    Topo
}

func square(n int, f func(i, j int) string) [][]string {
	m := make([][]string, n)
	for i := range m {
		m[i] = make([]string, n)
		for j := range m[i] {
			if i == j {
				m[i][j] = "X"
			} else {
				m[i][j] = f(i, j)
			}
		}
	}
	return m
}

func demoTopos() []namedTopo {
	seq := func(n int) []int {
		s := make([]int, n)
		for i := range s {
			s[i] = i
		}
		return s
	}
	numa := func(n int, f func(i int) string) []string {
		s := make([]string, n)
		for i := range s {
			s[i] = f(i)
		}
		return s
	}
	hgxNIC := make([][]string, 8)
	for i := range hgxNIC {
		hgxNIC[i] = make([]string, 8)
		for k := range hgxNIC[i] {
			switch {
			case i == k:
				hgxNIC[i][k] = "PIX"
			case i/4 == k/4:
				hgxNIC[i][k] = "NODE"
			default:
				hgxNIC[i][k] = "SYS"
			}
		}
	}
	return []namedTopo{
		{"4× A100 PCIe (vast-a100x4)", Topo{GPUs: seq(4), Link: square(4, func(i, j int) string { return "NODE" }), NUMA: numa(4, func(int) string { return "0" })}},
		{"2× A100 SXM (vast-a100x2)", Topo{GPUs: seq(2), Link: square(2, func(i, j int) string { return "NV12" }), NUMA: numa(2, func(int) string { return "0" })}},
		{"4× V100 PCIe, two switches", Topo{GPUs: seq(4), Link: square(4, func(i, j int) string {
			if i/2 == j/2 {
				return "PIX"
			}
			return "SYS"
		}), NUMA: numa(4, func(i int) string { return strconv.Itoa(i / 2) }), NICs: []string{"mlx5_0"}, NICLink: [][]string{{"PIX"}, {"PIX"}, {"SYS"}, {"SYS"}}}},
		{"4× GPUs, NVLink bridges in pairs", Topo{GPUs: seq(4), Link: square(4, func(i, j int) string {
			if i/2 == j/2 {
				return "NV4"
			}
			return "SYS"
		})}},
		{"8× H100 HGX with 8 NICs", Topo{GPUs: seq(8), Link: square(8, func(i, j int) string { return "NV18" }),
			NUMA: numa(8, func(i int) string { return strconv.Itoa(i / 4) }),
			NICs: []string{"mlx5_0", "mlx5_1", "mlx5_2", "mlx5_3", "mlx5_4", "mlx5_5", "mlx5_6", "mlx5_7"}, NICLink: hgxNIC}},
	}
}

// demoWorld: n ranks, perNode per node, this node = here; rank here*perNode+2 stopped,
// the rest of this node spinning.
func demoWorld(n, perNode, here int) []WorldRank {
	out := make([]WorldRank, n)
	for r := range out {
		node := r / perNode
		wr := WorldRank{Rank: r, Node: node, GPU: -1}
		if node == here {
			wr.Here, wr.GPU, wr.State = true, r%perNode, StateSpin
			if r%perNode == 2 {
				wr.State = StateStopped
			}
		}
		out[r] = wr
	}
	return out
}
