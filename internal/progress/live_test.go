package progress

import (
	"bytes"
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/jadechip/gpudx/internal/prom"
	"github.com/jadechip/gpudx/internal/ui"
)

// #9: with two jobs on the node, gpudx progress says which one it reads, and --job N
// picks another (or fails when there is no job N).
func TestProgressSaysWhichJob(t *testing.T) {
	old, oldOut := LiveJob, ui.Out
	defer func() { LiveJob, ui.Out = old, oldOut }()
	var picked int
	LiveJob = func(ctx context.Context, pick int) ([]string, []string, error) {
		picked = pick
		if pick == 3 {
			return nil, nil, errors.New("no job 3 on this node")
		}
		return []string{fx4 + "logs/20261120-114922-sigstop.log"}, []string{"2 jobs run on this node; this is job 2, the one on GPUs 2-3 (launcher PID 6233)"}, nil
	}
	t.Setenv(prom.EnvURL, "http://127.0.0.1:1") // no Prometheus
	var buf bytes.Buffer
	ui.Out = &buf
	cmd := NewCommand()
	cmd.SetArgs([]string{"--job", "2", "--format", "json"})
	if err := cmd.ExecuteContext(context.Background()); err != nil {
		t.Fatal(err)
	}
	if picked != 2 || !strings.Contains(buf.String(), "this is job 2, the one on GPUs 2-3") {
		t.Errorf("picked %d, output lacks the note:\n%.400s", picked, buf.String())
	}
	cmd = NewCommand()
	cmd.SetArgs([]string{"--job", "3"})
	if err := cmd.ExecuteContext(context.Background()); err == nil || !strings.Contains(err.Error(), "no job 3") {
		t.Errorf("--job 3: %v", err)
	}
}
