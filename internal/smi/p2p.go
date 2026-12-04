package smi

import (
	"context"
	"fmt"
	"strings"

	"github.com/jadechip/gpudx/internal/runx"
)

// P2PMatrix is `nvidia-smi topo -p2p <kind>`: what CUDA/the driver says about
// peer-to-peer access between every GPU pair (r = read, w = write, n = NVLink,
// a = atomics, p = prop). It is the driver's view, not NCCL's: NCCL may still choose not
// to use P2P on a path the driver allows (see NCCL_P2P_LEVEL).
type P2PMatrix struct {
	Kind    string     `json:"kind"`    // "r", "w", ...
	Devices []string   `json:"devices"` // GPU0, GPU1, ...
	Status  [][]string `json:"status"`  // Status[i][j]: "X", "OK", "NS", "CNS", "GNS", "TNS", "U"
}

// P2P runs and parses `nvidia-smi topo -p2p <kind>` (kind: r, w, n, a or p).
func P2P(ctx context.Context, kind string) (*P2PMatrix, error) {
	res, err := runx.Run(ctx, "nvidia-smi", "topo", "-p2p", kind)
	if err != nil {
		return nil, Explain(err, res)
	}
	m, perr := ParseP2P(res.Stdout)
	if perr != nil {
		return nil, perr
	}
	m.Kind = kind
	return m, nil
}

// ParseP2P parses `nvidia-smi topo -p2p <kind>` output: a header of GPU columns (with
// an ANSI underline), one row per GPU, then a legend.
func ParseP2P(out string) (*P2PMatrix, error) {
	m := &P2PMatrix{}
	for _, raw := range strings.Split(ansiRE.ReplaceAllString(out, ""), "\n") {
		f := strings.Fields(raw)
		if len(f) == 0 {
			continue
		}
		if m.Devices == nil {
			if IsGPU(f[0]) && len(f) > 1 && IsGPU(f[1]) {
				for _, d := range f {
					if !IsGPU(d) {
						break
					}
					m.Devices = append(m.Devices, d)
				}
			}
			continue
		}
		if !IsGPU(f[0]) {
			if len(m.Status) > 0 {
				break // legend
			}
			continue
		}
		row := make([]string, len(m.Devices))
		for j := range row {
			if j+1 < len(f) {
				row[j] = strings.ToUpper(f[j+1])
			}
		}
		m.Status = append(m.Status, row)
	}
	if len(m.Devices) == 0 || len(m.Status) == 0 {
		return nil, fmt.Errorf("topo -p2p: no GPU matrix found")
	}
	return m, nil
}

// Get returns the status between GPU indexes a and b ("" when unknown).
func (m *P2PMatrix) Get(a, b int) string {
	if m == nil {
		return ""
	}
	ia, ib := -1, -1
	for i, d := range m.Devices {
		if GPUIndex(d) == a {
			ia = i
		}
		if GPUIndex(d) == b {
			ib = i
		}
	}
	if ia < 0 || ib < 0 || ia >= len(m.Status) {
		return ""
	}
	return m.Status[ia][ib]
}

// AllOK reports whether every pair among the first n GPUs (n <= 0: all) is "OK".
func (m *P2PMatrix) AllOK(n int) bool {
	if m == nil || len(m.Devices) < 2 {
		return false
	}
	if n <= 0 || n > len(m.Devices) {
		n = len(m.Devices)
	}
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			if i != j && m.Get(i, j) != "OK" {
				return false
			}
		}
	}
	return true
}

// P2PMeaning explains a `topo -p2p` status code in plain words.
func P2PMeaning(code string) string {
	switch strings.ToUpper(code) {
	case "X":
		return "the GPU itself"
	case "OK":
		return "supported"
	case "CNS":
		return "chipset not supported: the CPU/PCIe root complex does not allow P2P on this path"
	case "GNS":
		return "GPU not supported: this GPU model or its settings do not allow P2P"
	case "TNS":
		return "topology not supported: the path between these GPUs rules P2P out"
	case "NS":
		return "not supported"
	case "U":
		return "unknown"
	}
	return code
}
