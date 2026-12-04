package jobview

import (
	"context"
	"sync"
	"time"

	"github.com/jadechip/gpudx/internal/smi"
)

// sampler feeds job discovery cheap GPU readings for live refreshes: the GPUs' identity
// (UUID, bus id, minor number, name) from one `nvidia-smi -q -x`, refreshed by the slow
// lane, and the numbers that move from `--query-gpu` and `--query-compute-apps` (tens
// of milliseconds, against a second or more for -q -x on a big node).
type sampler struct {
	mu       sync.Mutex
	base     *smi.Node
	failures int // the fast queries failed this many times in a row
	skip     int // refreshes left on full snapshots before trying the fast path again
}

// fastRetry is how many refreshes to wait before trying the fast queries again after
// they failed n times in a row: 5, 10, … up to 60 (two minutes at 2 s). A query that
// failed once (a busy driver, a timeout) does not cost every refresh after it a full
// -q -x, and one that always fails (an old nvidia-smi) is not retried every time.
func fastRetry(n int) int { return min(60, 5*n) }

// refresh takes a full snapshot and keeps it as the identity base.
func (s *sampler) refresh(ctx context.Context) (*smi.Node, error) {
	n, err := smi.Snapshot(ctx)
	if err == nil {
		s.mu.Lock()
		s.base = n
		s.mu.Unlock()
	}
	return n, err
}

// Live deadlines: a step that takes longer is a driver in trouble, and List reports the
// missing GPU data rather than wait (the slow lane's identity refresh may take longer).
const (
	pollWait     = 4 * time.Second
	snapshotWait = 5 * time.Second
)

// node is a job.Options.Node: the base snapshot with fresh numbers and processes.
func (s *sampler) node(ctx context.Context) (*smi.Node, error) {
	s.mu.Lock()
	base, slow := s.base, s.skip > 0
	if slow {
		s.skip--
	}
	s.mu.Unlock()
	snap := func() (*smi.Node, error) {
		c, cancel := context.WithTimeout(ctx, snapshotWait)
		defer cancel()
		return s.refresh(c)
	}
	if base == nil || slow {
		return snap()
	}
	pc, cancel := context.WithTimeout(ctx, pollWait)
	defer cancel()
	samples, err := smi.Poll(pc)
	if err != nil {
		s.mu.Lock()
		s.failures++
		s.skip = fastRetry(s.failures)
		s.mu.Unlock()
		return snap()
	}
	s.mu.Lock()
	s.failures = 0
	s.mu.Unlock()
	apps, appsErr := smi.ComputeApps(pc)
	n := *base
	n.GPUs = append([]smi.GPU(nil), base.GPUs...)
	byUUID := map[string]int{}
	for i, g := range n.GPUs {
		byUUID[g.UUID] = i
	}
	if len(samples) != len(n.GPUs) { // a GPU appeared or fell off the bus: re-read everything
		return snap()
	}
	for _, x := range samples {
		i, ok := byUUID[x.UUID]
		if !ok {
			return snap()
		}
		g := &n.GPUs[i]
		g.Util.GPU, g.Power.Draw, g.Power.Limit = x.Util, x.PowerW, x.PowerLimitW
		g.Memory.Used, g.Memory.Total, g.Temp.GPU = x.MemUsedMiB, x.MemTotalMiB, x.TempC
	}
	if appsErr == nil {
		for i := range n.GPUs {
			n.GPUs[i].Processes = nil
		}
		for _, a := range apps {
			i, ok := byUUID[a.GPUUUID]
			if !ok {
				continue
			}
			a.GPU = n.GPUs[i].Index
			n.GPUs[i].Processes = append(n.GPUs[i].Processes, a)
		}
	}
	return &n, nil
}
