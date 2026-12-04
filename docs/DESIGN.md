# gpudx design and contributor guide

`gpudx` is one binary that answers the questions GPU platform engineers ask during an
incident (which rank is stuck? why is communication slow? what happened at 07:26?). It
composes small deterministic probes over the tools they use every day (nvidia-smi, dcgmi,
nccl-tests, /proc, Prometheus, NCCL/PyTorch logs, Flight Recorder dumps) and turns their
output into **answers that say what is wrong, show the evidence, and say what to do next**.

The research that motivated it is in `reports/` and `research_notes/`, especially
"Cross rank GPU hang diagnosis". Read the report's "joint signatures" and "verdict table"
sections: `gpudx` is the practical, single-node and file-based first step towards that.

## Principles

1. **One verb per question.** Every command answers one question an engineer actually
   asks. The "Ask a question" commands (job, hang, comm, around, progress, rank, report) open
   with a short QA block (e.g. hang's Stuck? Who? Where? Sick? Back?); the primitives
   (status, topo, logs, fr, health, nccl, …) open with findings. Detail comes after.
2. **Probes compose into investigations.** A probe is a plain function that returns a
   `*report.Section` (findings, tables, sources; `Skipped` with a reason when it can't
   run). Investigations and `gpudx report` are lists of probes. Every finding carries
   evidence: source (command, file:line, metric), time, measured, expected, interpretation;
   comparisons that are rules of thumb are marked `Preliminary`.
3. **Colour carries meaning, never decoration.** Good = healthy, Warn = look at this,
   Bad = act now, Info = neutral highlight, Dim = skippable context. Colours switch off
   automatically for pipes, `NO_COLOR` and `--json`.
4. **Explain, then hint.** After a finding, print *why* in one line and `ui.Hint` the next
   command to run. The tool should teach its users the way a senior engineer would.
5. **Scale by grouping.** Never print 2,000 near-identical rows. Group identical things
   into classes and print the members compactly with `ui.Ranks` ("0,2-1023"). Always show
   the odd one out first.
6. **`--json` everywhere.** Build a plain struct, then either `ui.JSON(v)` or render tables.
7. **Read-only by default.** Only `setup` changes the system, and only after showing the
   plan and getting `--yes` or interactive confirmation. Signals to user processes only
   with an explicit flag: `hang --resume` (SIGCONT to stopped ranks, then verifies and
   records a `report.Action` with the outcome), `hang --stacks` / `rank --stack` (py-spy,
   or SIGUSR1 only where /proc/PID/status SigCgt shows a handler). Next steps that change
   anything are `report.Step{Changes: true}` and render as "makes changes". Nothing kills.
   Privacy: from /proc/*/environ read only an allowlist; redact token/key/secret values
   from command lines; never record either raw.
8. **Works without GPUs.** All external commands go through `internal/runx`, which can
   record (`GPUDX_RECORD=dir`) and replay (`GPUDX_FIXTURES=dir`). Every GPU command must
   run on a laptop against `testdata/` (see "Testing on a real GPU box" below).
9. **Degrade gracefully.** Missing tool / permission → say what is missing, what it costs
   (which checks you lose), and how to get it (`gpudx setup ...`). Never a stack trace.

## Layout

```
cmd/gpudx/            main: wires every command into internal/cli; injects job log discovery
internal/app/         global options (app.Opts), version, help group IDs (GroupAsk first)
internal/ui/          styles, Finding/Hint, Table, Bar, Spark, Ranks, Short, Bytes, JSON
internal/report/      the common result model: Doc, Section, Finding, Evidence, Step, QA,
                      Action; renderers for terminal, Markdown, HTML, JSON; Output flags + Emit
internal/runx/        Run/RunEnv/RunFiltered/Has/ReadFile, Proc* (procfs.go), HTTPGet
                      (http.go): timeouts, -v tracing, record/replay
internal/job/         live discovery from /proc: every job on the node (List: rank processes
                      grouped by launcher, then rank-less GPU processes), ranks, agent,
                      state, CPU, wchan, signal handlers, GPU mapping, endpoints, logs, FR
                      dumps; command rank
internal/jobview/     gpudx job: the watcher, events and renderer, the terminal app (tui*.go,
                      Bubble Tea), snapshots and the --watch event log; composes job, hang,
                      health, progress
internal/viz/         pure pictures for the live views: GPU cards, heatmap, line chart,
                      topology, world map
internal/hang/        hang investigation: FR + logs + /proc + GPU activity → rank classes,
                      the five questions, --stacks / --resume; command hang
internal/comm/        communication investigation: topology, links, P2P, NCCL settings,
                      benchmark with NCCL's transport evidence, experiments; command comm
internal/around/      what happened around a time: merged timeline of logs, Prometheus
                      (DCGM, scrape health, training metrics), kernel log, processes
internal/progress/    training progress: attempts, restarts and why, checkpoint resume
                      check, verdict, --wait; command progress
internal/prom/        small Prometheus HTTP client (query, query_range, raw samples)
internal/reportcmd/   gpudx report: runs the probes in parallel and assembles one Doc
internal/cli/         root command, global flags, Exit(code)
internal/smi/         nvidia-smi backend: parse -q -x XML, topo -m, nvlink -s/-gt/-e
internal/insight/     heuristics shared by commands (idle / spin / compute, odd-one-out)
internal/gpucmd/      commands: status, top, topo, nvlink, procs
internal/fr/          Flight Recorder: load pickled dumps, analyse, render; command fr
internal/logs/        log search, presets, incident timeline, detectors; command logs
internal/dcgm/        dcgmi wrappers (discovery, health, diag, dmon)
internal/xid/         Xid knowledge base; command xid
internal/nccltest/    run and parse nccl-tests; commands nccl bench / nccl compare
internal/doctor/      node readiness checks; commands doctor, setup
internal/health/      per-GPU health verdict; command health
internal/testfx/      test helpers that edit copies of recordings (a moment earlier, two jobs)
testdata/vast-a100x2/ real outputs from 2x A100-SXM4-80GB (NV12), in a Docker container
                      without CAP_SYS_ADMIN (so DCGM profiling fields fail), driver 570,
                      DCGM 4.8, PyTorch 2.13 / NCCL 2.29.7. Includes logs/ and fr/.
testdata/vast-a100x4/ 4x A100-PCIE-40GB (no NVLink, topology NODE), driver 595, NCCL
                      2.30.7: idle/, comm/ (+ p2p-disabled/, socket/), live-<fault>/ (/proc
                      snapshots during sigstop, hang_dataloader, mismatch_collective drills),
                      prom-<time>/ (Prometheus history of real incidents), logs/, fr-mismatch/,
                      job-<name>/ (gpudx job field test: eight-ranks, rankless,
                      dataloader-stall, crash-down, two-jobs)
```

## Conventions

- Each feature package exports `NewCommand() *cobra.Command` (or several) with `GroupID`
  set to one of `app.GroupAsk|GroupGPU|GroupJob|GroupHealth|GroupSetup`. Commands use
  `RunE` and return errors; `return cli.Exit(2)` exits non-zero silently.
- Question commands build a `report.Doc` and finish with `report.Emit(doc, out)` after
  `out.AddFlags(cmd)`: that gives `--json`, `--format md|html|json|text` and `-o FILE` for
  free. Export the probes (`ProbeX(ctx) *report.Section`) so `gpudx report` can compose them.
- Keep parsing and analysis in plain functions with unit tests on `testdata/`; keep the
  cobra layer thin. Expose library APIs other packages can reuse.
- All external commands via `runx.Run(ctx, ...)` (or `runx.RunFiltered` when raw output
  could hold secrets, e.g. `ps`: the filter runs before anything is recorded); host files
  via `runx.ReadFile`; HTTP via `runx.HTTPGet`. `/proc` reads go through `runx.Proc*`,
  which never record on their own: callers record what they have scrubbed (`ProcRecord*`).
  A file read several times in one run is recorded once per read (`path`, `path@2`, … as
  fixtures `-2`, `-3`) and replayed in order (`ProcReadNth`); recordings without
  `files/gpudx-reads` predate that (`ProcLegacyReads`). torchrun's error files go through
  `job.ReadErrorFiles` so they are recorded too.
- No new third-party dependencies without a good reason (current: cobra, lipgloss and its
  x/ansi, bubbletea and bubbles (v1, for gpudx job only), gopickle, x/term).
- Tables: always `ui.NewTable`. The default look is a full grid (square borders, a line
  between rows, centred headers). Tables longer than `ui.GridMaxRows` go compact
  automatically; force with `.Grid()` / `.Compact()` (use compact for live views and
  dense data). The full-screen job view is the exception: it renders `report.Table`s
  without borders (width is scarce, and the same table goes into its Markdown/JSON doc).
- `gofmt`, `go vet`, and `go test ./internal/<yours>/...` must pass.
- Help text: `Short` is one line in plain words; `Example` shows 2–4 real invocations.

## Live views (`gpudx job`)

A terminal app (Bubble Tea v1, alternate screen), k9s's navigation without its
complexity: a header (the node; this view's keys on the right; a tab bar), one view, and a
status line (when the data is from and how old, a refresh error over the last good data,
the filter, when health was checked). Nothing to learn first: the keys that matter are on
screen, `?` has the rest.

- **Views.** Jobs (every job on the node, other GPU processes; ⏎ opens one), Job (hang's
  answers, the ranks with a cursor, where things are, what changed; ⏎ a rank's describe
  page, `l` its log), GPUs (`viz` cards coloured by owner, a GPU × time heatmap of states,
  `p` power, the selected GPU's chart, `t` topology, the world map when the job spans
  nodes), Events (all of them, up to 1,000), Log (the last 256 KiB, following like tail
  -f). Several jobs start in Jobs (it replaced the picker), one in Job.
- **Keys.** Tab / Shift-Tab, 1–5, `:view` (`:rank N`, Tab completes); ↑↓ jk, PgUp/PgDn,
  g/G in every list; `/` filters the list in view; Esc closes, clears, then goes back;
  `q` / Ctrl-C quit and print the last frame to the scrollback. Keys typed together
  arrive as one message, and Esc then a key as alt+key: both are split, never dropped.
  `helpLines` (tui_views.go) is the key map: change it with tui_keys.go.
- **Refresh lanes.** Every 2 s, in a tea.Cmd (one in flight; the next starts an interval
  after the last one started, so the history stays evenly spaced): /proc (rank states,
  CPU from tick deltas between refreshes, workers), `nvidia-smi --query-gpu` +
  `--query-compute-apps` on top of a cached `-q -x` identity (`jobview/sampler.go`), the
  ranks' metrics endpoints, and the log's last 256 KiB (re-parsed only when its size or
  mtime changed: parsing 4 MiB takes ~0.6 s). Every 30 s, in the background:
  `health.Collect` (Xid from the kernel log or DCGM, ECC, remapping, DCGM health), a 4 MiB
  log read for `progress.Analyze` (restarts and why), and a fresh `-q -x`. Stacks are never
  taken automatically (py-spy pauses the process). Drawing never does I/O: what stats
  files (the facts) is read during the refresh, the Log view's tail and the topology
  (once) in their own commands.
- **What the app keeps** (`tui_data.go`, on every refresh whatever the job state): ten
  minutes of power, utilisation, memory and state per GPU (interval-wide slots; missed
  refreshes and a silent nvidia-smi are gaps, never old values), a summary of every job,
  the event list (each event tagged with its job: the Job tab's Changed shows that job's
  and the node's, the Events tab all of them, labelled). A GPU's state is its rank's
  process state first (T stopped, Z exited; D only once it held two refreshes and not
  while the job starts: CUDA init is no freeze), then its activity smoothed over 3
  samples, as the ACTIVITY column classifies it.
- **What the screen says about text from the node.** Log lines, command lines, env values,
  process names and error messages pass one sanitiser (`safe.go`) where they enter a View
  or an Event, and every drawn line passes it again at the boundary, keeping only our
  colours. STATE reads "busy" for R or S at ≥ 50% CPU (a busy process's main thread flips
  between the two); a gone job's rows read exited, with the last step. A rank's log shows
  its lines by the prefixes the file has ([rank1]:, [default1]:, NCCL's PID, the
  trainer's "[rank 1]"), or says it has none.
- **Events, not noise.** `jobview/events.go` diffs two refreshes. Stopped / exited changes
  report at once (ranks exiting together are one event); an endpoint going silent at once
  for a stopped process, after two refreshes otherwise, never for a zombie or a process
  that is gone by then (a job being stopped); GPU activity is smoothed over 3 samples and
  must hold for 2 refreshes; D state must last 2 refreshes. One "stopped stepping" per
  stall, "steps again" only when the step moved. The first look at a job only sets
  baselines, and while a job starts only stops and exits are reported. Log events
  (timeouts, exceptions, restarts, OOM, Xid lines) and Xids from the health check are
  keyed so each is reported once.
- **The live verdict** (`jobview/live.go`, from a field test on the 4× A100 box). A job
  (or a new attempt) with no step logged since its ranks started, and ranks under 2
  minutes old, is *starting* (CUDA init puts ranks in D state inside the driver): no
  Who?/Where?/Back?. A D state counts once it held for 2 refreshes. Stuck? turns to
  *probably* after max(10 s, 5× the step cadence) without a step, and is never "no" next
  to a stopped or odd rank. Ranks gone while torchrun's agent lives is *restarting*, not
  ended (the job ID is the agent's PID). A gone job whose log ends with torchrun's success
  or "training finished" is *finished*; an ended frame drops the live answers and dims
  its table.
- **Rows are ranks, not PIDs.** A torchrun restart replaces every process; rows (and the
  cursor) are keyed by rank number and the job by its launcher's PID, which survives
  restarts. A job that ends keeps its last frame, marked ended or finished.
- **The header is hang's.** `Stuck?` (the live verdict above) and `Sick?` always; `Who?`,
  `Where?`, `Back?` when something is wrong, worded exactly as `gpudx hang` words them
  (hang.Build with `Inputs.Log` set, so the live view never re-reads the whole log).
- **Screen contract.** Every frame is exactly the terminal's height and no line is wider
  than it (cut with "…", never wrapped by the terminal); small terminals drop sections by
  priority (Job: the changes, then the facts; GPUs: the chart, the world map, then the
  heatmap; the cards become one line per GPU). The cursor row is drawn from plain text in
  reverse video, with a ▶ that survives NO_COLOR; the current tab gets brackets without
  colour. Lipgloss's background-colour query (OSC 11) is resolved before the program
  starts, or Bubble Tea's key reader steals the terminal's reply (it once ate a `q`).
  SIGINT, SIGTERM and SIGHUP quit cleanly. No mouse capture: text stays selectable, and
  terminals send the wheel as arrow keys on the alternate screen.
- **Not on a terminal:** one snapshot (`render.go`); `--watch` prints one line (or JSON
  object) per event, so a pipe or file becomes the job's event log.
- **Tests** replay sequences: `testfx` copies a recording and edits it into the moment
  before (rank running, endpoint answering, GPUs computing), then the watcher is ticked
  across the two fixture directories. `tui_test.go` drives the app's Update with keys,
  window sizes and refreshes the same way, and checks every frame fits 60×15 to 200×60.

## Domain knowledge to encode (measured in this lab)

- **Utilisation is not work.** NVML/`nvidia-smi` "utilization" = a kernel was resident.
  On the A100 box: real training 100% util at ~325–360 W; a rank spinning in a stuck
  NCCL all-reduce 100% util at ~89 W; an idle GPU (culprit stuck in its data loader) 0%
  at ~66–68 W (power limit 400 W). Heuristic: util ≥ 90% and power < ~35% of the limit
  → "spin?" (busy but not computing: waiting on communication); util ≈ 0 while a job's
  process holds the GPU → "idle in job". DCGM profiling fields (SM_ACTIVE 1002, TENSOR
  1004) are better when available; they need privileges the container lacks.
- **Victim vs culprit.** In a hang the rank that errors (NCCL watchdog) is the victim; the
  culprit is the quiet one that never joined. torchrun's "Root Cause" names the victim.
- **Flight Recorder.** Per-rank ring of collectives with seq id, op, sizes, state
  (scheduled → started → completed). Culprit = rank(s) missing from the first collective
  others started. DDP sends gradients in buckets (several all-reduces per step), so a
  victim shows one `started` followed by `scheduled` ones queued behind it.
- **Stale dump signal after torchrun restarts.** After a watchdog timeout, restarted
  workers log "Observed flight recorder dump signal from another rank via TCPStore" with
  "Last enqueued NCCL work: -1" (nothing ran yet). The heartbeat monitor then kills them
  480 s later (`TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC`) with "Terminating the process after
  attempting to dump debug info". Cause: torchrun reuses its TCPStore across restarts.
- **NCCL transport.** `NCCL INFO Channel 00/0 : 0[0] -> 1[1] via P2P/CUMEM/read` (NVLink /
  PCIe P2P), `via SHM/...` (through host memory), `via NET/Socket/0` (TCP), `via NET/IB/...`
  with `GDRDMA` (healthy multi-node). A silent fallback looks like "100% util but slow".
- **PIDs.** nvidia-smi inside a container reports host PIDs; map processes by GPU UUID
  and by the process environment (RANK, LOCAL_RANK, CUDA_VISIBLE_DEVICES) instead.
- **DCGM health watches** only see what happened after they were enabled
  (`dcgmi health -s a`). `dcgmi diag -r 2/3` needs idle GPUs (drain first). On PCIe cards
  without an NVLink bridge DCGM lists all unused NVLink links as "down": not a fault.
- **NCCL on PCIe-only nodes.** nvidia-smi `NODE` (GPUs meet at the CPU's host bridges) is
  NCCL's `PHB`. On the 4× A100 PCIe box NCCL 2.30.7 picks SHM by default
  (`isAllDirectP2p 0 … isAllCudaP2p 1`): 4.2 GB/s busbw. `NCCL_P2P_LEVEL=SYS` gives
  `P2P/direct pointer` at ~19.7 GB/s with correct results, though `topo -p2p r` said OK
  all along. With `NCCL_SHM_DISABLE=1` NCCL counts each rank as its own node. Ring
  all-reduce busbw reaches ~75–85% of the slowest link, so ratios to the link are
  preliminary.
- **Live hang signatures** (from /proc). Stopped rank: state T, wchan `do_signal_stop`,
  0% CPU, GPU idle, metrics endpoint silent. Data-loader hang: state S, wchan
  `hrtimer_nanosleep`, 0% CPU, GPU idle. Victims: state R at ~100% CPU in `synchronize`,
  GPU 100% util at ~74 W (spinning). A stopped process can't run its SIGUSR1 handler, and
  SIGUSR1 without a handler kills the process. A live mismatched collective looks like a
  fabric hang until the watchdog writes the desync report and FR dumps.
- **GPU of a process in a container.** nvidia-smi PIDs are host PIDs and `minor_number`
  ≠ index; the GPU a rank uses is the `/dev/nvidiaN` it holds open most (its own ~23
  times vs ~7 for each NCCL peer). Never probe NCCL RAS (:28028) or bootstrap ports.
  torch.cuda work before `set_device` leaves a small context (416 MiB on the A100s) on
  GPU 0 in every rank, held 23 times like its own: then nvidia-smi's memory for the
  processes on exactly those GPUs decides (`internal/job/gpus.go`). Host PIDs are
  attributed to the processes here by GPU set, then GPU by GPU; only the surplus is
  "another namespace". Rank-less GPU processes in a container are found by scanning
  `/proc/*/fd` (cached by PID and start time) only while nvidia-smi shows host PIDs
  nobody explains; NVML tools hold each device 1–4 times and are no GPU job.
- **CUDA init is not a hang.** At start and after every torchrun restart, ranks sit in D
  state inside the NVIDIA driver (`os_acquire_rwlock_read`, `os_acquire_mutex`,
  `uvm_gpu_retain_by_uuid`) for seconds, GPUs idle, endpoints quiet: `job.Starting` (no
  step in this attempt, ranks younger than 2 minutes; never longer: Stuck? shows "starting
  for 53s (counts as stuck after 2m)", and ranks idle while the others spin are reported
  even then). In a job that
  steps, a rank that stays there means a wedged GPU or driver (check Xid / dmesg). A D
  state gone by the end of the CPU sample (`Rank.StateEnd`) was a moment in the kernel.
- **Step lines without timestamps** ("step 10 loss 2.31", no rank either) count: the last
  one is dated by the next timestamped line or the log's last write (in a live view, the
  refresh that first saw it if earlier), and with no cadence to compare with, two minutes
  without one is a stall. Rates come from timestamped steps only.
- **Teardown.** When some ranks are gone and every survivor is stopped or blocked, the
  survivor is the culprit: the watchdog ended the ranks that waited for it. Nobody is
  "waiting" in a process that is gone.
- **Orphaned data-loader workers.** Workers (comm `pt_data_worker`) inherit RANK; when
  their rank dies they are reparented to PID 1 and keep their memory (and the inherited
  GPU context) until killed: `Job.Orphans`, or `Scan.Leftovers` when the job is gone.
- **nvidia-smi can hang.** With a wedged driver (Xid 79, a GPU off the bus) it sits in D
  state and can't be killed. `job.List` waits at most `Options.GPUWait` (3 s for the live
  view, 15 s otherwise), then returns the /proc results without GPU data
  (`Scan.GPUTimeout`, "nvidia-smi not answering (12s): the driver may be wedged"); the
  call goes on in the background, no other starts until it ends, and a late answer serves
  the next refresh. runx sets `cmd.WaitDelay`, so a child holding stdout open can't hold a
  command past its timeout.
- **A job's identity is `Job.Key`**: its launcher, else (torchrun as PID 1 of a container)
  TORCHELASTIC_RUN_ID, MASTER_ADDR:MASTER_PORT or SLURM_JOB_ID. `Job.ID` (a PID `gpudx job`
  also takes) moves when that process exits. Jobs are numbered by start time, oldest
  first (`Job.Launched`), so `gpudx job 2` keeps meaning the same job while it runs. Rank-less jobs number their
  processes by GPU index, so one exiting does not renumber the others.
- **A stopped rank can't answer.** Its endpoint is not probed (a probe waits up to
  `job.ProbeTimeout`, 0.4 s; probes run concurrently, during the CPU sample).
- **Desync in FR dumps.** The first collective whose size/op differs across ranks is the
  root cause; the minority signature is the culprit (with 2 ranks it is ambiguous). A
  rank that issued an extra collective is shifted by one, so later "missing at #N" is a
  consequence, not a second culprit.
- **Node-readiness false alarms** (seen on a PCIe-only cloud VM). `/dev/nvidia-nvswitchctl`
  exists without any NVSwitch, and GPUs before Hopper report fabric state `N/A`: trust
  DCGM's switch count. CUDA minor-version compatibility: binaries from a 13.4 toolkit run on
  a 13.0 driver; only a newer *major* fails. DCGM 4's profiling module (SM/tensor activity)
  is in `datacenter-gpu-manager-4-proprietary(-cudaN)`, which only `--install-recommends`
  pulls in; outside a container its absence, not CAP_SYS_ADMIN, is the usual cause. Root
  without CAP_SYS_ADMIN means a container even when the cgroup shows none (Vast).

## Testing on a real GPU box

The lab box is reachable as `ssh -q vast` (Ubuntu 24.04 container, 4× A100 PCIe, root but
no CAP_SYS_ADMIN, dmesg unreadable, DCGM + dcgm-exporter + Prometheus on 127.0.0.1:9090).
Cross-compile and copy a binary there:

```
GOOS=linux GOARCH=amd64 CGO_ENABLED=0 go build -o /tmp/gpudx-linux ./cmd/gpudx
scp -q /tmp/gpudx-linux vast:/tmp/gpudx-test/gpudx && ssh -q vast /tmp/gpudx-test/gpudx <command>
```

Rules on that box: never signal processes you did not start; no installs or config
changes (test `setup` with `--dry-run`); anything that loads the GPUs (nccl-tests, drills,
`dcgmi diag -r 2+`) only while holding the lock directory `/tmp/gpudx-test/gpu.lock` and
only when no other `trainer.py` runs. Drills: use a copy of the lab's `run.sh` and
`trainer.py` (faults: sigstop, hang_dataloader, mismatch_collective, crash, slow), never
the user's own lab directory and never its hidden pager-drill config. Record fixtures with
`GPUDX_RECORD=/tmp/fx …`, check them for secrets, copy them into `testdata/`, and clean up
`/tmp` when done.
