package smi

import (
	"context"
	"encoding/csv"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/jadechip/gpudx/internal/runx"
)

// QueryFields is the --query-gpu field list Poll asks for. Keep it stable and short:
// replay fixtures are named after the exact command line and runx truncates fixture
// names at 180 characters. Every field here exists since driver R418, so the query
// works on old drivers too.
const QueryFields = "index,uuid,utilization.gpu,power.draw,power.limit," +
	"clocks.sm,clocks.max.sm,temperature.gpu,memory.used,memory.total"

const queryFieldCount = 10

// AppsFields is the --query-compute-apps field list ComputeApps asks for.
const AppsFields = "pid,process_name,gpu_uuid,used_memory"

// Sample is one fast reading of one GPU (from --query-gpu), for live views.
type Sample struct {
	Time        time.Time `json:"time"`
	Index       int       `json:"index"`
	UUID        string    `json:"uuid"`
	Util        Value     `json:"util_pct"`
	PowerW      Value     `json:"power_w"`
	PowerLimitW Value     `json:"power_limit_w"`
	SMClock     Value     `json:"sm_mhz"`
	SMClockMax  Value     `json:"sm_max_mhz"`
	TempC       Value     `json:"temp_c"`
	MemUsedMiB  Value     `json:"mem_used_mib"`
	MemTotalMiB Value     `json:"mem_total_mib"`
}

// Poll takes one fast sample of every GPU with `nvidia-smi --query-gpu` (tens of ms,
// against a second or more for -q -x on a big node).
func Poll(ctx context.Context) ([]Sample, error) {
	res, err := runx.Run(ctx, "nvidia-smi", "--query-gpu="+QueryFields, "--format=csv,noheader,nounits")
	if err != nil {
		return nil, Explain(err, res)
	}
	return ParseSamples(res.Stdout, time.Now())
}

// ParseSamples parses `--query-gpu=<QueryFields> --format=csv,noheader,nounits`.
func ParseSamples(out string, at time.Time) ([]Sample, error) {
	rows, err := readCSV(out)
	if err != nil {
		return nil, err
	}
	var ss []Sample
	for _, r := range rows {
		if len(r) < queryFieldCount {
			return nil, fmt.Errorf("query-gpu: expected %d fields, got %d in %q", queryFieldCount, len(r), strings.Join(r, ", "))
		}
		idx, err := strconv.Atoi(r[0])
		if err != nil {
			return nil, fmt.Errorf("query-gpu: bad index %q", r[0])
		}
		ss = append(ss, Sample{
			Time: at, Index: idx, UUID: clean(r[1]), Util: ParseValue(r[2]),
			PowerW: ParseValue(r[3]), PowerLimitW: ParseValue(r[4]),
			SMClock: ParseValue(r[5]), SMClockMax: ParseValue(r[6]),
			TempC: ParseValue(r[7]), MemUsedMiB: ParseValue(r[8]), MemTotalMiB: ParseValue(r[9]),
		})
	}
	return ss, nil
}

// ComputeApps lists compute processes with `nvidia-smi --query-compute-apps` (GPU is
// left at -1; match GPUUUID against a Snapshot or Poll to fill it).
func ComputeApps(ctx context.Context) ([]Process, error) {
	res, err := runx.Run(ctx, "nvidia-smi", "--query-compute-apps="+AppsFields, "--format=csv,noheader,nounits")
	if err != nil {
		return nil, Explain(err, res)
	}
	return ParseComputeApps(res.Stdout)
}

// ParseComputeApps parses `--query-compute-apps=<AppsFields> --format=csv,noheader,nounits`.
// Inside a container process_name is often "[Not Found]": the PID is a host PID.
func ParseComputeApps(out string) ([]Process, error) {
	rows, err := readCSV(out)
	if err != nil {
		return nil, err
	}
	var ps []Process
	for _, r := range rows {
		if len(r) < 4 {
			continue
		}
		pid, err := strconv.Atoi(r[0])
		if err != nil {
			continue
		}
		ps = append(ps, Process{PID: pid, Name: clean(r[1]), GPUUUID: clean(r[2]), UsedMiB: ParseValue(r[3]), GPU: -1, Type: "C"})
	}
	return ps, nil
}

func readCSV(out string) ([][]string, error) {
	var lines []string
	for _, l := range strings.Split(out, "\n") {
		l = strings.TrimSpace(l)
		if l == "" || strings.HasPrefix(l, "No running") || strings.HasPrefix(l, "#") {
			continue
		}
		lines = append(lines, l)
	}
	r := csv.NewReader(strings.NewReader(strings.Join(lines, "\n")))
	r.TrimLeadingSpace = true
	r.FieldsPerRecord = -1
	r.LazyQuotes = true
	rows, err := r.ReadAll()
	if err != nil {
		return nil, err
	}
	for _, row := range rows {
		for i := range row {
			row[i] = strings.TrimSpace(row[i])
		}
	}
	return rows, nil
}
