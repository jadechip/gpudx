package hang

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/jadechip/gpudx/internal/job"
)

// A single-GPU crucible job in a Kubernetes pod (k3s, JobSet) on 1x A100 SXM, recorded
// live 100 s after a GPU kernel that never finishes (crucible FAULT_MODE=hang_gpu): GPU 0
// at 100% util and ~107 W, world size 1. The rank listens for /metrics inside the pod's
// network namespace; its log is JSON lines (crucible CRUCIBLE_LOG_FORMAT=json).
func TestK8sSingleRankGPUHang(t *testing.T) {
	dir := filepath.Join("..", "..", "testdata", "verda-a100x1", "k8s-hang_gpu")
	rep := build(t, dir, job.Options{})
	a := qa(t, rep)
	must(t, a["Stuck?"], "yes: no step for")
	must(t, a["Stuck?"], "last step 339")
	must(t, a["Who?"], "rank 0, the only rank (world size 1)")
	must(t, a["Where?"], "on the GPU")
	must(t, a["Where?"], "a kernel that never finishes")
	must(t, a["Back?"], "restart the job")
	must(t, a["Back?"], "in Kubernetes a liveness probe")
	all := strings.Join([]string{a["Who?"], a["Where?"], a["Back?"]}, "\n")
	for _, bad := range []string{"desync", "fabric (NCCL", "NCCL watchdog", "the job ends"} {
		if strings.Contains(all, bad) {
			t.Errorf("%q in:\n%s", bad, all)
		}
	}
	for _, f := range rep.Findings {
		if strings.Contains(f.Detail, "inside a collective") || strings.Contains(f.Hint, "gpudx comm") {
			t.Errorf("collective/fabric finding for a single rank: %+v", f)
		}
	}
	j := rep.Job
	if !j.InKubernetes() {
		t.Error("not seen as a Kubernetes pod")
	}
	e := j.Ranks[0].Endpoint()
	if e == nil || !e.Answers() || e.Via == "" || e.Metrics == nil || e.Metrics.LastStep != 339 {
		t.Fatalf("metrics endpoint in the pod's network namespace: %+v", e)
	}
}
