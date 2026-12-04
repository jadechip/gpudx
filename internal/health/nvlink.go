package health

import (
	"context"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/jadechip/gpudx/internal/runx"
)

// Link is one NVLink of one GPU, from `nvidia-smi nvlink -s`.
type Link struct {
	Link     int     `json:"link"`
	Active   bool    `json:"active"`
	SpeedGBs float64 `json:"speed_gbs"` // per direction, as nvidia-smi prints it
}

// GPULinks is every NVLink of one GPU plus its error counters (from `nvlink -e`).
type GPULinks struct {
	GPU    int              `json:"gpu"`
	UUID   string           `json:"uuid,omitempty"`
	Links  []Link           `json:"links"`
	Errors map[string]int64 `json:"errors,omitempty"` // "Replay", "Recovery", "CRC" summed over links
	// ErrLinks lists the links that have any non-zero error counter.
	ErrLinks []int `json:"err_links,omitempty"`
}

// ActiveCount returns how many links are up.
func (g GPULinks) ActiveCount() int {
	n := 0
	for _, l := range g.Links {
		if l.Active {
			n++
		}
	}
	return n
}

// Inactive lists the links that are down.
func (g GPULinks) Inactive() []int {
	var out []int
	for _, l := range g.Links {
		if !l.Active {
			out = append(out, l.Link)
		}
	}
	return out
}

// Bandwidth is the sum of the active links' speeds (GB/s per direction).
func (g GPULinks) Bandwidth() float64 {
	var s float64
	for _, l := range g.Links {
		if l.Active {
			s += l.SpeedGBs
		}
	}
	return s
}

// TotalErrors sums every error counter.
func (g GPULinks) TotalErrors() int64 {
	var s int64
	for _, v := range g.Errors {
		s += v
	}
	return s
}

var (
	gpuHeader = regexp.MustCompile(`^GPU (\d+):.*?(?:\(UUID: ([^)]+)\))?\s*$`)
	linkSpeed = regexp.MustCompile(`^\s*Link (\d+):\s*(.+?)\s*$`)
	linkErr   = regexp.MustCompile(`^\s*Link (\d+):\s*([A-Za-z /-]+?) Errors?:\s*(\d+)`)
	gbps      = regexp.MustCompile(`([\d.]+)\s*GB/s`)
)

// ParseNVLinkStatus parses `nvidia-smi nvlink -s`. GPUs without NVLink appear with no links.
func ParseNVLinkStatus(out string) []GPULinks {
	var gpus []GPULinks
	for _, line := range strings.Split(out, "\n") {
		if m := gpuHeader.FindStringSubmatch(strings.TrimSpace(line)); m != nil && strings.HasPrefix(strings.TrimSpace(line), "GPU ") {
			idx, _ := strconv.Atoi(m[1])
			gpus = append(gpus, GPULinks{GPU: idx, UUID: m[2]})
			continue
		}
		m := linkSpeed.FindStringSubmatch(line)
		if m == nil || len(gpus) == 0 {
			continue
		}
		n, _ := strconv.Atoi(m[1])
		l := Link{Link: n}
		if s := gbps.FindStringSubmatch(m[2]); s != nil {
			l.SpeedGBs, _ = strconv.ParseFloat(s[1], 64)
			l.Active = true
		}
		g := &gpus[len(gpus)-1]
		g.Links = append(g.Links, l)
	}
	return gpus
}

// ParseNVLinkErrors parses `nvidia-smi nvlink -e` and adds the counters to gpus (matched by
// GPU index; GPUs not yet present are appended).
func ParseNVLinkErrors(out string, gpus []GPULinks) []GPULinks {
	byIdx := map[int]int{}
	for i, g := range gpus {
		byIdx[g.GPU] = i
	}
	cur := -1
	errLinks := map[int]map[int]bool{}
	for _, line := range strings.Split(out, "\n") {
		t := strings.TrimSpace(line)
		if strings.HasPrefix(t, "GPU ") {
			if m := gpuHeader.FindStringSubmatch(t); m != nil {
				idx, _ := strconv.Atoi(m[1])
				i, ok := byIdx[idx]
				if !ok {
					gpus = append(gpus, GPULinks{GPU: idx, UUID: m[2]})
					i = len(gpus) - 1
					byIdx[idx] = i
				}
				cur = i
			}
			continue
		}
		m := linkErr.FindStringSubmatch(line)
		if m == nil || cur < 0 {
			continue
		}
		link, _ := strconv.Atoi(m[1])
		v, _ := strconv.ParseInt(m[3], 10, 64)
		g := &gpus[cur]
		if g.Errors == nil {
			g.Errors = map[string]int64{}
		}
		g.Errors[strings.TrimSpace(m[2])] += v
		if v > 0 {
			if errLinks[cur] == nil {
				errLinks[cur] = map[int]bool{}
			}
			errLinks[cur][link] = true
		}
	}
	for i, set := range errLinks {
		for l := range set {
			gpus[i].ErrLinks = append(gpus[i].ErrLinks, l)
		}
		sort.Ints(gpus[i].ErrLinks)
	}
	return gpus
}

// NVLinks runs `nvidia-smi nvlink -s` and `-e` and returns per-GPU link state. An empty
// result with a nil error means the GPUs have no NVLink.
func NVLinks(ctx context.Context) ([]GPULinks, error) {
	res, err := runx.Run(ctx, "nvidia-smi", "nvlink", "-s")
	if err != nil && res.Stdout == "" {
		return nil, err
	}
	gpus := ParseNVLinkStatus(res.Stdout)
	if er, err := runx.Run(ctx, "nvidia-smi", "nvlink", "-e"); err == nil || er.Stdout != "" {
		gpus = ParseNVLinkErrors(er.Stdout, gpus)
	}
	return gpus, nil
}

// HasNVLink reports whether any GPU has at least one NVLink (active or not).
func HasNVLink(gpus []GPULinks) bool {
	for _, g := range gpus {
		if len(g.Links) > 0 {
			return true
		}
	}
	return false
}
