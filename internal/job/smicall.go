package job

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/smi"
)

// DefaultGPUWait is how long List waits for nvidia-smi when Options.GPUWait is 0, and
// LiveGPUWait when Options.Node is set (a live view's sampler, refreshing every 2 s).
const (
	DefaultGPUWait = 15 * time.Second
	LiveGPUWait    = 3 * time.Second
)

// lateResultFor is how long the answer of a call nobody waited for anymore stays good
// for the next List.
const lateResultFor = 10 * time.Second

// smiCaller runs nvidia-smi with at most one call in flight. With a wedged driver (Xid
// 79, a GPU off the bus) nvidia-smi sits in D state: it can't be killed, and waiting for
// it would freeze every refresh. So List waits a bounded time and goes on without GPU
// data; the call keeps running, no other starts until it ends, and an answer that comes
// late serves the next List.
type smiCaller struct {
	mu    sync.Mutex
	done  chan struct{} // closed when the call in flight ends; nil when none runs
	since time.Time     // when it started
	node  *smi.Node     // the last call's answer...
	err   error
	ended time.Time // ...when it came...
	taken bool      // ...and whether a List used it
}

// liveSMI is the live process's caller. Replays use one per List: fixtures answer at
// once, and a test's stuck fake must not hold up the next test.
var liveSMI smiCaller

// errGPUTimeout is the error of a call that did not answer in time.
type errGPUTimeout struct{ running time.Duration }

func (e errGPUTimeout) Error() string {
	return fmt.Sprintf("nvidia-smi not answering (%s): the driver may be wedged", Ago(e.running))
}

// call returns nvidia-smi's answer (fetch), waiting at most wait. On a timeout the error
// is errGPUTimeout with how long the call has been running.
func (c *smiCaller) call(ctx context.Context, wait time.Duration, fetch func(context.Context) (*smi.Node, error)) (*smi.Node, error) {
	c.mu.Lock()
	if c.done == nil && !c.taken && !c.ended.IsZero() && time.Since(c.ended) < lateResultFor {
		c.taken = true // a late answer to an earlier List: fresh enough
		n, err := c.node, c.err
		c.mu.Unlock()
		return n, err
	}
	if c.done == nil {
		done := make(chan struct{})
		c.done, c.since, c.taken = done, time.Now(), false
		bg := context.WithoutCancel(ctx) // the call outlives a List that stops waiting (runx's timeout still applies)
		go func() {
			defer close(done)
			var n *smi.Node
			var err error
			func() {
				defer func() {
					if x := recover(); x != nil {
						err = fmt.Errorf("nvidia-smi: %v", x)
					}
				}()
				n, err = fetch(bg)
			}()
			c.mu.Lock()
			c.node, c.err, c.ended, c.done = n, err, time.Now(), nil
			c.mu.Unlock()
		}()
	}
	done, since := c.done, c.since
	c.mu.Unlock()
	t := time.NewTimer(wait)
	defer t.Stop()
	select {
	case <-done:
		c.mu.Lock()
		defer c.mu.Unlock()
		c.taken = true
		return c.node, c.err
	case <-t.C:
		return nil, errGPUTimeout{time.Since(since)}
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// nodeWithin is nodeOf bounded by o.GPUWait (see smiCaller).
func nodeWithin(ctx context.Context, o Options) (*smi.Node, error) {
	wait := o.GPUWait
	switch {
	case wait > 0:
	case o.Node != nil:
		wait = LiveGPUWait
	default:
		wait = DefaultGPUWait
	}
	fetch := func(ctx context.Context) (*smi.Node, error) { return nodeOf(ctx, o) }
	if runx.Replaying() {
		return new(smiCaller).call(ctx, wait, fetch)
	}
	return liveSMI.call(ctx, wait, fetch)
}
