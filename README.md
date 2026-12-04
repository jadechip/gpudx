# gpudx

**Answers for GPU training incidents.** One static binary that asks the questions a GPU
platform engineer asks at 3 a.m., runs the tools you would run (`nvidia-smi`, `dcgmi`,
`nccl-tests`, `/proc`, Prometheus, NCCL/PyTorch logs, Flight Recorder dumps), and answers
in a few lines, with the evidence and the next step.

| Ask | Command |
|---|---|
| What is my job doing right now, and what just changed? | `gpudx job` |
| Which rank is stuck, and what are the others waiting for? | `gpudx hang` |
| Why is GPU communication slower than expected? | `gpudx comm` |
| What happened around 07:26 when throughput dropped? | `gpudx around 07:26 job.log` |
| Is training progressing? Did it restart, why, from which checkpoint? | `gpudx progress job.log` |
| Which PID, GPU and log is rank 3, and what is it doing? | `gpudx rank 3` |
| All of the above, as one page I can attach to a ticket | `gpudx report -o node.html` |

On a node where a job is running, `job`, `hang`, `rank`, `progress` and `around` need no
arguments: gpudx finds the ranks from `/proc`, their GPUs, their log file (by following
their stdout through pipes and `tee`) and their Flight Recorder dump location.

## Keep an eye on a job

`gpudx job` is a live terminal app for what runs on the node, like k9s or top (no web
page, no server). The same 4-GPU job, replayed from a recording a minute after rank 2 was
frozen:

```
$ gpudx job
gpudx · 38af56512508 · 4 × A100-PCIE-40GB · driver 595.91.07            ⏎ describe rank · ↑↓ select · l log · / filter
 1 Jobs(1) │ 2 Job 15548 │ 3 GPUs(4) │ 4 Events(0) │ 5 Log
──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
torchrun · 4 of 4 ranks on 38af56512508 · agent PID 15548 · restart 0 of 3 · up 1m32s

  Stuck?    yes: no step for 1m01s (normally every 6.0 s); last step 199 at 11:25:01
  Who?      rank 2 (PID 15627, GPU 2): process stopped (state T); ranks 0-1,3 waiting in all-reduce (phase
            backward_allreduce, GPUs spinning)
  Where?    stopped by a signal: the process is frozen (SIGSTOP, Ctrl-Z or a debugger), not in NCCL and not on the
            GPU (GPU 2 idle (0%, 42 W)); nothing inside it is broken
  Sick?     no: no Xid, ECC, row-remap or DCGM health problem on GPUs 0-3: don't drain the node
  Back?     resume it: kill -CONT 15627 (gpudx hang --resume does it and checks that steps come back); otherwise the
            NCCL watchdog aborts the waiting ranks at ≈11:35:01 (in 8m59s; collective timeout 10m00s), then torchrun
            restarts all ranks (restart 1 of 3) from checkpoint step 200; verify: gpudx progress --wait
  Restarts  none yet (3 allowed)

  RANK    PID  STATE       CPU  RAM     GPU  ACTIVITY           GPU MEM    STEP
  0     15625  busy       102%  1.3 GB  0    spin? 100% · 73 W  3.6/40 GB  199
  1     15626  busy       102%  1.3 GB  1    spin? 100% · 73 W  3.6/40 GB  199
▶ 2 ◀   15627  T stopped    0%  1.3 GB  2    idle 0% · 42 W     3.6/40 GB  150 · :8002 ✗
  3     15628  busy       104%  1.3 GB  3    spin? 100% · 71 W  3.6/40 GB  199
  ◀ the odd one out · spin? = busy at low power: waiting in a collective, not computing

  Logs     /tmp/gpudx-test/lab/logs/20261120-112430-sigstop.log · 28.0 KB · written 3s ago · all ranks: fd 1 → pipe →…
  Errors   /tmp/torchelastic_vmngcznv/d5644446-da28-4eb3-b7aa-8755fe256298_bildr4f4/attempt_0/{0-3}/error.json · none…
  Dumps    /tmp/gpudx-test/lab/state/fr/nccl_trace_rank_<rank> · none yet (written when a collective times out)
  Metrics  :8000-8003/metrics · 3 of 4 answer
  GPUs     4 × A100-PCIE-40GB · driver 595.91.07 · 40–44 °C

Changed
  nothing yet: what changes while you watch shows up here


● 11:26:02 UTC · updated just now │ health checked just now                                   replay · ? help · q quit
```

Five views, one per tab; the keys for the view you are in are at the top right, and `?`
lists them all:

| View | What it shows |
|---|---|
| **1 Jobs** | every job on the node (ranks, GPUs, state, steps/s, uptime) and other GPU processes; ⏎ opens one |
| **2 Job** | the answers (`Stuck?` `Sick?`, and `Who?` `Where?` `Back?` when something is wrong), a row per rank, where the logs, error files, dumps and metrics are, what changed; ⏎ on a rank describes it (process, GPU, endpoint, files, environment), `l` shows its log |
| **3 GPUs** | every GPU on the node coloured by the job that owns it, what each GPU did over the last 10 minutes (compute, spin, idle, stopped; `p` for power), the selected GPU's power, utilisation and memory; `t` for the topology, and the whole world of ranks when the job spans nodes |
| **4 Events** | everything that changed since gpudx started: rank states, GPU activity, silent endpoints, restarts, new log errors, new Xids |
| **5 Log** | the job's (or the rank's) log, following its end like `tail -f`; scroll up to pause, `G` to follow |

Tab / Shift-Tab and 1–5 switch views, `:` takes a view's name (`:gpus`, `:rank 3`, Tab
completes), `/` filters the list you are looking at, Esc goes back, `q` quits and leaves
the last screen in your terminal. When the job is healthy the header is just `Stuck? no:
step 1,932 · 7.9 steps/s · last step 2s ago` and `Sick?`; while it starts, `Stuck?
starting` (ranks sit in the NVIDIA driver during CUDA init: that is not a hang); after
five missed steps, `probably`. gpudx finds the jobs by itself (torchrun, DeepSpeed,
accelerate, MPI, Slurm, or GPU processes without a rank), shows a torchrun restart as
restarting (not ended), says when the job finished or ended, and picks up a new one.
Watching never touches the job.

```bash
gpudx job --once                  # one snapshot (the default when piped)
gpudx job --watch > events.txt    # one line per change: the job's event log
gpudx job --json | jq '.qa'       # the answers, for scripts and agents
```

## A hung job, live

Rank 2 of a 4-GPU DDP job frozen with SIGSTOP. Nothing has errored yet; the NCCL watchdog
would only fire in 9 minutes:

```
$ gpudx hang
Hang · torchrun · 4 of 4 ranks on 38af56512508 · agent PID 21869 · restart 0 of 3

  Stuck?  yes: no step for 45s (normally every 6.0 s); last step 199 at 11:49:53
  Who?    rank 2 (PID 21950, GPU 2): process stopped (state T); ranks 0-1,3 waiting in all-reduce (GPUs spinning)
  Where?  stopped by a signal: frozen (SIGSTOP, Ctrl-Z or a debugger), not in NCCL and not on the GPU (GPU 2 idle (0%, 43 W))
  Sick?   no: no Xid, ECC, row-remap or DCGM health problem on GPUs 0-3: don't drain the node
  Back?   resume it: kill -CONT 21950; otherwise the NCCL watchdog aborts the waiting ranks at ≈11:59:53
          (collective timeout 10m), then torchrun restarts all ranks from checkpoint step 200; verify: gpudx progress --wait

┌───────┬───────┬───────────┬──────┬───────────────────────────────┬────────────┬───────────────────┬──────────────────┐
│ CLASS │ RANKS │   STATE   │ CPU  │           PROGRESS            │    GPU     │     ACTIVITY      │     VERDICT      │
├───────┼───────┼───────────┼──────┼───────────────────────────────┼────────────┼───────────────────┼──────────────────┤
│ A     │ 2     │ T stopped │ 0%   │ step 150 · :8002 silent       │ GPU 2      │ idle 0% · 43 W    │ CULPRIT, stopped │
├───────┼───────┼───────────┼──────┼───────────────────────────────┼────────────┼───────────────────┼──────────────────┤
│ B     │ 0-1,3 │ R running │ 101% │ step 199 · backward_allreduce │ GPUs 0-1,3 │ spin? 100% · 73 W │ victim, spinning │
└───────┴───────┴───────────┴──────┴───────────────────────────────┴────────────┴───────────────────┴──────────────────┘

$ gpudx hang --resume          # shows the plan, asks y/N, sends SIGCONT, then checks
✓ 11:50:51 sent SIGCONT to rank 2 (PID 21950)  (resolved)
  rank 2 R; steps advance: 199 → 228; GPU 2 compute 100% · 240 W (after 4s)
```

Every answer carries its evidence in the full output (`/proc/21950/stat: state T, wchan
do_signal_stop`, `GET :8002/metrics: no answer within 1s`, …). The same five questions
work for a rank stuck in its data loader ("CPU side: sleeping in hrtimer_nanosleep, GPU
idle"), and `gpudx hang DUMPS LOG` reads Flight Recorder dumps of a job that already died
(it names the rank that issued a different collective, not the ranks that timed out).

## Slow communication, explained

```
$ gpudx comm
  Bottleneck?  NCCL configuration, not hardware: P2P skipped, data staged through host memory (4.2 GB/s; 19.6 GB/s with P2P)
  Transport?   SHM/direct: through host shared memory (crosses PCIe twice)
  Links?       PCIe Gen4 x16 on all 4 GPUs; no NVLink
  P2P?         CUDA P2P OK for all 6 pairs; NCCL didn't use it by default
  Fix?         export NCCL_P2P_LEVEL=SYS → 4.7× faster here (changes the job's settings; validate on your platform)
```

`comm` checks topology, PCIe and NVLink state, the CUDA P2P matrix and NCCL settings,
runs nccl-tests with `NCCL_DEBUG=INFO` so the transport NCCL picked is evidence from the
same run, compares bus bandwidth with the slowest link (labelled preliminary: busbw,
algbw and raw link bandwidth are not the same thing), then re-runs with changed settings
to prove the cause. All nccl-tests knobs are flags: `gpudx comm -b 8M -e 1G -f 2 -g 4
--op all_gather -n 20 -w 5`. It won't benchmark GPUs another job is using.

## What happened at 07:26?

```
$ gpudx around 07:26 job.log
  What changed?  throughput dropped to 0 at 07:26:49 (last step 1500 at 07:26:44)
  Why?           rank 2 exited with ValueError('shard-00006.tar: corrupt record at offset 12171503: …
  Recovered?     yes: resumed from step 1500 at 07:26:55, 6 s down; 7.9 steps/s after vs 8.1 before

✗ Throughput dropped to 0 at 07:26:49: rank 2 exited with ValueError(…); torchrun restarted at 07:26:52;
  training resumed from checkpoint step 1500 at 07:26:55; ~6 s lost, 36 steps redone
ℹ DCGM: all 4 GPUs util 100%→23%–34% at 07:26:50 (GPU 2 (rank 2) first, the others by 07:26:55)
⚠ Scrape target 127.0.0.1:8002 (rank 2) stopped answering at 07:26:50, back by 07:26:55
```

followed by one merged timeline (logs, torchrun, DCGM metrics, scrape health, training
metrics, kernel log, process starts) with the time you asked about marked. Metrics come
from Prometheus when one answers (`--prom URL`, `$GPUDX_PROMETHEUS`, or `127.0.0.1:9090`).

## Everything, as one report

```
$ gpudx report -o node.html           # or .md for an issue, --json for scripts and agents
  Healthy?  yes: all 4 GPUs OK
  Links?    PCIe Gen4 x16 on all 4 GPUs; no NVLink
  Busy?     3 of 4 GPUs busy, 4 GPU process(es)
  Job?      hung: rank 2 (PID 21950, GPU 2): process stopped (state T); ranks 0-1,3 waiting in all-reduce
  Ready?    yes, with 4 warning(s)
```

Sections: GPUs, health, interconnect, job (and the hang verdict when a rank stands out),
training progress, node readiness; `--bench` adds the NCCL benchmark and experiments.
Every finding lists its evidence as *measured · expected · interpretation [source @
time]*, and every next step that would change something is marked **makes changes**.

## Install

```bash
curl -fsSL https://raw.githubusercontent.com/jadechip/gpudx/main/install.sh | sh
# or
go install github.com/jadechip/gpudx/cmd/gpudx@latest
```

A single static binary for Linux and macOS (amd64, arm64): no Python, no CUDA, no root.

```bash
gpudx doctor           # is this node ready? driver, DCGM, NCCL, permissions, debug settings
gpudx setup --dry-run  # what it would install to fix that (DCGM, nccl-tests, py-spy)
```

## All commands

| | Command | Answers |
|---|---|---|
| **Ask** | `job` | The running job, live: ranks, GPUs, logs, error files, dumps, Xids, and what changed |
| | `hang` | Stuck? Who? Where? Sick? Back? Live from `/proc`, or from dumps and logs |
| | `comm` | Why is GPU communication slow: PCIe, NVLink, NCCL settings or the network? |
| | `around TIME` | What happened around a time: one timeline from logs, metrics, processes |
| | `progress` | Progressing, stalled or slowed? Restarts, why, resumed from which checkpoint; `--wait` verifies recovery |
| | `rank N` | Everything about one rank: PID, GPU, endpoint, log, state, stack (`rank` alone = `job --once`) |
| | `report` | All probes on one page: terminal, Markdown, HTML or JSON |
| **GPUs** | `status`, `top` | What every GPU is doing: busy, spinning (waiting) or idle, and what looks wrong |
| | `topo`, `nvlink` | How GPUs are wired; NVLink state, errors and live traffic |
| | `procs` | Which process is on which GPU (container-aware) |
| **Logs** | `logs search` | grep for GPU jobs, with presets (`-p timeout`, `-p culprit`, …) and per-rank colour |
| | `logs timeline` | An incident timeline from torchrun/NCCL/PyTorch logs, with the culprit named |
| | `fr` | Flight Recorder dumps: who never joined, who desynced, collective by collective |
| **Health** | `health` | Per-GPU verdict: OK, monitor, reset, drain or RMA, with the reason |
| | `xid` | What an Xid means and what to do; `--scan` the kernel log |
| | `nccl bench`, `nccl compare` | Bus bandwidth with any nccl-tests op and sizes; cost of each transport |
| **Setup** | `doctor`, `setup` | Node readiness; install what is missing |

Every command takes `--json`, `--no-color`, and `-v` to print the raw commands it runs (so
it doubles as a way to learn the underlying tools). The question commands also take
`-o FILE` (`.md`, `.html`, `.json`, `.txt`) and `--format`.

## Ideas it's built on

- **Questions, not tools.** Each question is answered by composing small deterministic
  probes (topology, links, P2P, /proc state, logs, metrics…). Every probe returns findings
  with evidence; the same findings render to the terminal, Markdown, HTML and JSON.
- **Utilization isn't work.** A rank spinning in a stuck all-reduce reads 100% just like
  real training. Power tells them apart (A100: ~89 W spinning vs ~325 W training). gpudx
  shows *activity* (idle / spin? / compute) next to the raw numbers.
- **The rank that errors is usually the victim.** The NCCL watchdog fires on ranks that
  were waiting; torchrun's "Root Cause" names whichever exited first. gpudx names the
  culprit: the stopped, sleeping, silent or desynced one.
- **Scale by grouping.** 2,000 ranks never become 2,000 rows: ranks with the same state form
  a class (`ranks 0,2-1023`), least progressed first.
- **Read-only by default.** Only `setup`, `hang --resume` (SIGCONT, nothing else),
  `hang --stacks` and `rank --stack` touch anything, each only when asked, after showing
  the plan. SIGUSR1 (for faulthandler stack dumps) is only sent to processes that have a
  handler for it; without one it would kill the process. From `/proc/*/environ` gpudx
  reads only an allowlist (RANK, LOCAL_RANK, NCCL_*, TORCH_NCCL_*, …), and redacts tokens
  and keys from command lines.

## Develop without a GPU

Every external command, host file, `/proc` read and HTTP request goes through one runner
that can record and replay:

```bash
GPUDX_RECORD=/tmp/fx gpudx hang                                    # on a GPU node: save everything it reads
GPUDX_FIXTURES=testdata/vast-a100x4/live-sigstop go run ./cmd/gpudx hang   # on a laptop: replay
make demo                                                          # every command against fixtures
```

`GPUDX_NOW=2026-11-20T11:50:46Z` pins "now", so a live investigation recorded mid-incident
replays exactly as it looked at that moment. Recording the live view (`gpudx job`) keeps
its last refresh: each refresh's reads, command outputs and clock replace the previous one's.

`testdata/vast-a100x4` was recorded on 4× A100-PCIE-40GB (no NVLink) during real drills:
a SIGSTOPped rank, a rank stuck in its data loader, a mismatched collective, a crash with
restart and resume, plus the matching Prometheus history and nccl-tests runs.
`testdata/vast-a100x2` is 2× A100-SXM4 with NVLink. See [docs/DESIGN.md](docs/DESIGN.md).

## Roadmap

- Fleet mode: run any question across nodes over SSH or `kubectl exec` and merge the answers
- NCCL RAS integration (tell a live desync from a fabric hang before the watchdog fires)
- Multi-node `comm` (MPI-launched nccl-tests, NIC selection, GPUDirect RDMA checks)
- DCGM profiling fields (SM/tensor activity) when the container is privileged
