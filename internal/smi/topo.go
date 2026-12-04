package smi

import (
	"context"
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/jadechip/gpudx/internal/runx"
)

// Topology is `nvidia-smi topo -m`: how every pair of devices (GPUs and NICs) is
// connected, plus each GPU's CPU and NUMA affinity.
type Topology struct {
	Devices  []string            `json:"devices"`             // GPU0.., then NIC0.. / mlx5_0..
	Matrix   [][]string          `json:"matrix"`              // Matrix[i][j]: Devices[i] -> Devices[j] ("X", "NV12", "PIX", ...)
	Affinity map[string]Affinity `json:"affinity"`            // per GPU
	NICNames map[string]string   `json:"nic_names,omitempty"` // NIC0 -> mlx5_0 (from the "NIC Legend")
	Legend   map[string]string   `json:"legend,omitempty"`    // code -> nvidia-smi's explanation
}

// Affinity is the CPUs / NUMA node a GPU is closest to.
type Affinity struct {
	CPUs    string `json:"cpus,omitempty"`
	NUMA    string `json:"numa,omitempty"`
	GPUNUMA string `json:"gpu_numa_id,omitempty"`
}

// Topo runs and parses `nvidia-smi topo -m`.
func Topo(ctx context.Context) (*Topology, error) {
	res, err := runx.Run(ctx, "nvidia-smi", "topo", "-m")
	if err != nil {
		return nil, Explain(err, res)
	}
	return ParseTopo(res.Stdout)
}

var (
	ansiRE   = regexp.MustCompile(`\x1b\[[0-9;]*[A-Za-z]`)
	spacesRE = regexp.MustCompile(`\s{2,}`)
)

// ParseTopo parses `nvidia-smi topo -m` output: tab-separated (with ANSI underline on
// the header), GPU rows with affinity columns, optional NIC rows, a legend and, on
// newer drivers, a "NIC Legend" mapping NIC0 to mlx5_0.
func ParseTopo(out string) (*Topology, error) {
	lines := strings.Split(ansiRE.ReplaceAllString(out, ""), "\n")
	t := &Topology{Affinity: map[string]Affinity{}, NICNames: map[string]string{}, Legend: map[string]string{}}

	hdr := -1
	for i, l := range lines {
		if f := splitTopo(l); len(f) > 1 && f[0] == "" && strings.HasPrefix(f[1], "GPU") {
			hdr = i
			break
		}
	}
	if hdr < 0 {
		return nil, fmt.Errorf("topo -m: no header row with GPU0 found")
	}
	var affCols []string
	for _, c := range splitTopo(lines[hdr])[1:] {
		c = strings.TrimSpace(c)
		switch {
		case c == "":
		case strings.Contains(c, "Affinity") || strings.Contains(c, "NUMA"):
			affCols = append(affCols, c)
		case len(affCols) == 0:
			t.Devices = append(t.Devices, c)
		}
	}
	n := len(t.Devices)
	t.Matrix = make([][]string, n)
	for i := range t.Matrix {
		t.Matrix[i] = make([]string, n)
	}

	i := hdr + 1
	for ; i < len(lines); i++ {
		f := splitTopo(lines[i])
		if strings.TrimSpace(lines[i]) == "" || len(f) < 2 {
			break
		}
		row := t.index(strings.TrimSpace(f[0]))
		if row < 0 {
			continue
		}
		for j := 0; j < n && j+1 < len(f); j++ {
			t.Matrix[row][j] = strings.TrimSpace(f[j+1])
		}
		var rest []string
		if n+1 < len(f) {
			for _, v := range f[n+1:] {
				if v = strings.TrimSpace(v); v != "" {
					rest = append(rest, v)
				}
			}
		}
		if len(rest) > 0 {
			var a Affinity
			for k, v := range rest {
				if k >= len(affCols) {
					break
				}
				v = clean(v)
				switch c := affCols[k]; {
				case strings.HasPrefix(c, "CPU"):
					a.CPUs = v
				case strings.HasPrefix(c, "GPU NUMA"):
					a.GPUNUMA = v
				case strings.HasPrefix(c, "NUMA"):
					a.NUMA = v
				}
			}
			t.Affinity[t.Devices[row]] = a
		}
	}

	legendRE := regexp.MustCompile(`^\s+(\S+)\s+= (.+)$`)
	nicRE := regexp.MustCompile(`^\s+(NIC\d+):\s*(\S+)\s*$`)
	for ; i < len(lines); i++ {
		if m := nicRE.FindStringSubmatch(lines[i]); m != nil {
			t.NICNames[m[1]] = m[2]
		} else if m := legendRE.FindStringSubmatch(lines[i]); m != nil {
			t.Legend[m[1]] = strings.TrimSpace(m[2])
		}
	}
	return t, nil
}

func splitTopo(l string) []string {
	if strings.Contains(l, "\t") {
		return strings.Split(l, "\t")
	}
	// Fallback for space-aligned output: separate on runs of 2+ spaces.
	f := spacesRE.Split(l, -1)
	if len(f) > 0 && strings.HasPrefix(l, " ") {
		f[0] = ""
	}
	return f
}

func (t *Topology) index(dev string) int {
	for i, d := range t.Devices {
		if d == dev {
			return i
		}
	}
	return -1
}

// Conn returns the connection between two devices ("" when unknown).
func (t *Topology) Conn(a, b string) string {
	i, j := t.index(a), t.index(b)
	if i < 0 || j < 0 {
		return ""
	}
	return t.Matrix[i][j]
}

// IsGPU reports whether a device name is a GPU ("GPU3").
func IsGPU(dev string) bool {
	if !strings.HasPrefix(dev, "GPU") {
		return false
	}
	_, err := strconv.Atoi(dev[3:])
	return err == nil
}

// GPUIndex returns 3 for "GPU3" (-1 otherwise).
func GPUIndex(dev string) int {
	if !IsGPU(dev) {
		return -1
	}
	i, _ := strconv.Atoi(dev[3:])
	return i
}

// GPUs returns the GPU devices in order.
func (t *Topology) GPUs() []string {
	var out []string
	for _, d := range t.Devices {
		if IsGPU(d) {
			out = append(out, d)
		}
	}
	return out
}

// NICs returns the non-GPU devices (NIC0.., mlx5_0..) in order.
func (t *Topology) NICs() []string {
	var out []string
	for _, d := range t.Devices {
		if !IsGPU(d) {
			out = append(out, d)
		}
	}
	return out
}

// NICName returns the RDMA device name for a NIC column ("NIC0" -> "mlx5_0").
func (t *Topology) NICName(dev string) string {
	if n, ok := t.NICNames[dev]; ok {
		return n
	}
	return dev
}

// Pair is two GPUs and how they are connected.
type Pair struct {
	A, B string
	Conn string
}

// GPUPairs returns every unordered GPU pair.
func (t *Topology) GPUPairs() []Pair {
	g := t.GPUs()
	var out []Pair
	for i := 0; i < len(g); i++ {
		for j := i + 1; j < len(g); j++ {
			out = append(out, Pair{g[i], g[j], t.Conn(g[i], g[j])})
		}
	}
	return out
}

// Closest returns the GPUs with the best connection to dev and that connection.
func (t *Topology) Closest(dev string) ([]string, string) {
	best, bestScore := []string(nil), -1
	conn := ""
	for _, g := range t.GPUs() {
		if g == dev {
			continue
		}
		c := t.Conn(dev, g)
		s := ConnScore(c)
		switch {
		case s > bestScore:
			best, bestScore, conn = []string{g}, s, c
		case s == bestScore:
			best = append(best, g)
		}
	}
	sort.SliceStable(best, func(i, j int) bool { return GPUIndex(best[i]) < GPUIndex(best[j]) })
	return best, conn
}

// ConnKind normalises a matrix cell: "NV12" -> ("NV", 12), "PIX" -> ("PIX", 0).
// Old drivers called SYS "SOC"; it is reported as "SYS".
func ConnKind(cell string) (kind string, nvlinks int) {
	c := strings.ToUpper(strings.TrimSpace(cell))
	switch {
	case c == "X":
		return "X", 0
	case strings.HasPrefix(c, "NV"):
		n, _ := strconv.Atoi(c[2:])
		return "NV", n
	case c == "SOC":
		return "SYS", 0
	case c == "PIX", c == "PXB", c == "PHB", c == "NODE", c == "SYS":
		return c, 0
	}
	return "", 0
}

// ConnScore ranks connections, higher is faster: NV# > PIX > PXB > PHB > NODE > SYS.
func ConnScore(cell string) int {
	k, n := ConnKind(cell)
	switch k {
	case "X":
		return 1000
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

// ConnMeaning explains a connection type in plain words.
func ConnMeaning(kind string) string {
	switch kind {
	case "X":
		return "the device itself"
	case "NV":
		return "NVLink: direct GPU-to-GPU links, fastest (NV12 = 12 bonded links)"
	case "PIX":
		return "same PCIe switch: fast P2P without touching the CPU"
	case "PXB":
		return "through several PCIe switches, no CPU: P2P works, a bit slower than PIX"
	case "PHB":
		return "through the CPU's PCIe host bridge: P2P often slow or disabled"
	case "NODE":
		return "between host bridges inside one NUMA node: P2P usually goes through host memory"
	case "SYS":
		return "across CPU sockets (QPI/UPI/Infinity Fabric): slowest, traffic goes through host memory"
	}
	return "unknown"
}
