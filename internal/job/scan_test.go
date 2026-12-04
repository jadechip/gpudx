package job

import (
	"context"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"

	"github.com/jadechip/gpudx/internal/testfx"
)

func TestListTwoJobs(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", testfx.TwoJobs(t, fx+"live-sigstop"))
	s, err := List(context.Background(), Options{NoProbe: true})
	if err != nil {
		t.Fatal(err)
	}
	if len(s.Jobs) != 2 {
		t.Fatalf("jobs = %d, want 2", len(s.Jobs))
	}
	ids := []int{s.Jobs[0].ID, s.Jobs[1].ID}
	if ids[0] != 15548 || ids[1] != 16548 {
		t.Errorf("job IDs (launcher PIDs) = %v", ids)
	}
	for _, j := range s.Jobs {
		if len(j.Ranks) != 4 || j.Launcher != "torchrun" || len(j.Missing) != 0 {
			t.Errorf("job %d: %d ranks, %s, missing %v", j.ID, len(j.Ranks), j.Launcher, j.Missing)
		}
	}
	if j, _ := s.Pick(2); j == nil || j.ID != 16548 {
		t.Error("Pick(2) should be the second job")
	}
	if j, _ := s.Pick(16627); j == nil || j.ID != 16548 {
		t.Error("Pick(a rank PID) should be that rank's job")
	}
	if _, err := s.Pick(3); err == nil || !strings.Contains(err.Error(), "gpudx job lists them") {
		t.Errorf("Pick(3): %v", err)
	}
	j, err := DiscoverWith(context.Background(), Options{NoProbe: true})
	if err != nil {
		t.Fatal(err)
	}
	if j.ID != 15548 || !strings.Contains(strings.Join(j.Notes, " "), "2 jobs run on this node") {
		t.Errorf("Discover with two jobs: ID %d, notes %v", j.ID, j.Notes)
	}
}

// GPU processes with no rank in their environment (a plain `python train.py`) are a job
// too: here the four sigstop processes with their rank variables removed, siblings
// under one launcher.
func TestListNoRankEnv(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", noRankEnv(t))

	sc, err := List(context.Background(), Options{NoProbe: true})
	if err != nil {
		t.Fatal(err)
	}
	if len(sc.Jobs) != 1 {
		t.Fatalf("jobs = %d, want 1 (siblings under one launcher)", len(sc.Jobs))
	}
	j := sc.Jobs[0]
	if !j.NoRankEnv || len(j.Ranks) != 4 || j.Agent == nil || j.Agent.PID != 15548 || j.ID != 15548 {
		t.Fatalf("job: norank %v, %d ranks, agent %+v, id %d", j.NoRankEnv, len(j.Ranks), j.Agent, j.ID)
	}
	for i, r := range j.Ranks {
		if r.GPU == nil || r.GPU.Index != i || r.GPUSource != "nvidia-smi" {
			t.Errorf("process %d: GPU %+v via %s", r.PID, r.GPU, r.GPUSource)
		}
	}
	if len(j.Logs) != 1 {
		t.Errorf("logs = %v (found by following stdout, rank or not)", j.Logs)
	}
}

// noRankEnv is the four sigstop processes (15625-15628 on GPUs 0-3) with their rank
// variables removed, siblings under one launcher, seen by nvidia-smi in this namespace.
func noRankEnv(t *testing.T) string {
	t.Helper()
	dir := testfx.Copy(t, fx+"live-sigstop")
	files := filepath.Join(dir, "files")
	names, _ := os.ReadDir(files)
	rankVar := regexp.MustCompile(`^(RANK|LOCAL_RANK|WORLD_SIZE|LOCAL_WORLD_SIZE|GROUP_RANK|TORCHELASTIC_[A-Z_]+)=`)
	for _, n := range names {
		if strings.HasSuffix(n.Name(), "-environ") {
			p := filepath.Join(files, n.Name())
			b, _ := os.ReadFile(p)
			var keep []string
			for _, kv := range strings.Split(string(b), "\x00") {
				if kv != "" && !rankVar.MatchString(kv) {
					keep = append(keep, kv)
				}
			}
			_ = os.WriteFile(p, []byte(strings.Join(keep, "\x00")+"\x00"), 0o644)
		}
	}
	// nvidia-smi ran on the host (PIDs 241925-8): make it see this namespace's PIDs.
	x := filepath.Join(dir, "nvidia-smi__-q_-x.txt")
	b, _ := os.ReadFile(x)
	s := string(b)
	for i := 0; i < 4; i++ {
		s = strings.ReplaceAll(s, "<pid>24192"+strconv.Itoa(5+i)+"</pid>", "<pid>1562"+strconv.Itoa(5+i)+"</pid>")
	}
	_ = os.WriteFile(x, []byte(s), 0o644)
	return dir
}

func TestShellish(t *testing.T) {
	if !shellish("bash") || !shellish("tmux: server") || shellish("python3") || shellish("torchrun") {
		t.Error("shellish")
	}
}
