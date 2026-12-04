# Read first, inject last: rebuilding the hang-doctor proposal

The proposal gets the problem right and most of its toolbox wrong. In November 2026, the pieces that make 1,000-rank PyTorch/NCCL hang diagnosis work are read-only stack capture, PyTorch Flight Recorder, NCCL RAS, NCCL's host-side proxy state and DCGM profiling counters. The headline primitives it leans on (sys.remote_exec, Tachyon's 1 MHz rate, Python 3.15 frame pointers, in-GPU eBPF) contribute little. **The single most important correction is that `sys.remote_exec` runs only on the main thread, and only when that thread reaches a bytecode eval-breaker check or calls `PyErr_CheckSignals()`.** On victim ranks blocked inside a CUDA, NCCL or c10d C++ call, the script therefore never runs until the call returns. It also gives no completion signal and has no timeout. The design must invert its order: read-only capture first, and injection only on ranks that a dump shows executing Python. The novelty claim also collapses. LLNL's STAT has merged per-rank stacks into rank equivalence classes since 2007 (208K processes by 2008). ByteDance's ByteRobust and Mycroft, Ant's FLARE and Meta's NCCLX Fault Analyzer already flag the odd rank across thousands of GPUs. Open-source PyTorch (`torch.distributed.debug`, 2.10+), NCCL RAS and NVIDIA's nvidia-resiliency-ext (NVRx) between them already collect every layer the proposal names. The cited `--llm-analyze` flag was removed from NVRx on 27 Aug 2026. What survives is integration. No open tool fuses Python+native stacks, collective progress, in-flight kernel state and GPU telemetry into one per-rank signature, merges it STAT-style with least-progressed ordering, and fires within a minute instead of at the 10-minute watchdog. No system found puts GPU telemetry inside the hang-class key. The line recorder survives as a scoped, native per-collective branch hash rather than "the last 500 lines", and that change makes it possible to catch divergence before it becomes a hang. The riskiest untested assumption is that DCGM can tell an NCCL-spinning victim from a CPU-stuck or compute-hung culprit. That experiment costs a few GPU-hours and should run first.

## Most building blocks are real; most of their rationales are not

Each claim below was checked against the research notes. Verdicts are TRUE, PARTLY TRUE, FALSE, OUTDATED, UNVERIFIED or OMITTED. The evidence tags say how much weight each verdict carries:

| Tag | Meaning |
|---|---|
| **SRC** | The researchers read the primary docs or source code. |
| **VEN** | A vendor or paper author reported it, and no one has independently replicated it. |
| **SEC** | Comes from a secondary summary. |
| **BENCH** | The research team's own laptop-CPU measurement. |
| **INF** | The researchers' inference, without direct evidence. |

| # | Proposal claim | Verdict | Key evidence | Tag |
|---|---|---|---|---|
| A1 | PEP 768 `sys.remote_exec` (3.14) runs code in a live process without restart | **TRUE** | PEP 768 Final, resolved 17 Mar 2025. The call returns immediately and the code runs "at the next available opportunity" ([PEP 768](https://peps.python.org/pep-0768/)) | SRC |
| A2 | ...so a hung rank can report its locals, tensor shapes, NCCL state and step counter | **FALSE for the typical hang** | Runs only on the main thread, at an eval-breaker check or `PyErr_CheckSignals()`. A main thread inside a CUDA, NCCL or c10d call reaches neither. No completion signal and no timeout ([ceval_gil.c](https://github.com/python/cpython/blob/3.14/Python/ceval_gil.c), [sys docs](https://docs.python.org/3.14/library/sys.html#sys.remote_exec)) | SRC + INF |
| A3 | ...without gdb's fragility | **TRUE** | Code runs only at safe eval-breaker points. Galindo called gdb-style injection "fundamentally unsynchronized" ([LWN](https://lwn.net/Articles/1031979)) | SRC/SEC |
| A4 | Python 3.15 has a built-in sampling profiler, Tachyon | **TRUE** | Shipped as `profiling.sampling` (PEP 799) in 3.15.0, released 9 Oct 2026 ([What's New 3.15](https://docs.python.org/3.15/whatsnew/3.15.html)) | SRC |
| A5 | Tachyon has a 1 MHz sampling ceiling | **PARTLY TRUE** | 1 µs is the smallest interval the CLI accepts; it rejects anything shorter. "Up to 1,000,000 Hz" is a What's New claim with no published test conditions. Default rate is 1 kHz, and the achieved rate "may be lower" ([cli.py](https://github.com/python/cpython/blob/3.15/Lib/profiling/sampling/cli.py), [docs](https://docs.python.org/3.15/library/profiling.sampling.html)) | SRC |
| A6 | Frame pointers are on by default in 3.15 | **TRUE** | PEP 831 Final, resolved 30 Apr 2026. Under 2% geometric-mean overhead ([PEP 831](https://peps.python.org/pep-0831/)) | SRC |
| A7 | ...making it much cheaper for eBPF tools to walk Python frames | **FALSE (wrong mechanism)** | Frame pointers make the native C chain walkable. Python names still need the perf trampoline, or a profiler that reads interpreter state. OTel-lineage profilers already read interpreter state for 3.6–3.15 ([PEP 831 source](https://github.com/python/peps/blob/main/peps/pep-0831.rst), [OTel python.go](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/blob/main/interpreter/python/python.go)) | SRC + VEN |
| A8 | Polar Signals built an open-source, low-overhead, always-on GPU profiler from CUPTI, USDT and eBPF | **TRUE; overhead not measured** | parca-agent v0.43.0 (22 Oct 2025), Apache-2.0. Overhead is described only as "pretty close to being in the noise" ([Polar Signals](https://www.polarsignals.com/blog/posts/2025/10/22/gpu-profiling)). An OTel prototype of the same design measured 1.7–3.6% slowdown with the profiler attached ([OTel PR #2065](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/pull/2065)) | SRC + VEN |
| A9 | zymtrace builds stacks from PyTorch/JAX through native code and CUDA kernels to the Linux kernel | **UNVERIFIED (vendor claim)** | The quote is marketing copy, and the product is closed-source. Its architecture docs show CPython, native and CUDA frames, but no kernel frames on GPU stacks. Costs about 25 µs of CPU per kernel launch ([architecture](https://zymtrace-docs.pages.dev/gpu-profiler-architecture), [resource guide](https://zymtrace-docs.pages.dev/install/profiler/profiler-resource-guide)) | VEN |
| A10 | bpftime runs eBPF inside GPU kernels on NVIDIA and AMD | **PARTLY TRUE** | NVIDIA support is labelled "experimental". AMD has only an experimental `rocm-counter` example ([bpftime GPU docs](https://eunomia.dev/bpftime/documents/gpu/)) | SRC |
| A11 | ...3–10× faster than NVBit | **PARTLY TRUE (one microbenchmark)** | Measured with a vector-add timing probe. P40: bpftime 1.56× slowdown vs NVBit 3.37×. RTX 5090: 2.0× vs 13.6× ([benchmark](https://github.com/eunomia-bpf/bpftime/blob/master/benchmark/gpu/README.md)) | VEN |
| A12 | ...which in principle shows what a spinning NCCL kernel waits on | **FALSE in practice** | NCCL links cudart statically. Its default CUDA ≥12.8 builds include PTX only for `compute_120`, so there is nothing to rewrite for H100 (sm_90) or B200 (sm_100). Entry and exit probes never fire in a kernel that never returns ([Makefile](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/Makefile), [common.mk](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/makefiles/common.mk)) | SRC + INF |
| A13 | NCCL RAS gives collective-level progress across all ranks | **PARTLY TRUE** | RAS is live and cross-rank, but it counts host-side launches. The source calls these counters "independent of GPU completed-work counters" ([comm.h](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/include/comm.h)). GPU-side progress counters exist only from NCCL 2.32, and are opt-in | SRC |
| A14 | Flight Recorder gives collective-level progress across all ranks | **PARTLY TRUE** | FR is a per-rank ring that someone must dump. It cannot tell "scheduled" from "started" unless `TORCH_NCCL_ENABLE_TIMING` is on, which it is not by default ([FlightRecorderDetail.hpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/FlightRecorderDetail.hpp)) | SRC |
| B1 | Existing tools are either aggregate profilers or single-layer hang tools | **FALSE** | ByteRobust, Mycroft, FLARE and the NCCLX Fault Analyzer are multi-layer hang localizers running in production. NVRx captures py-spy, gdb and cuda-gdb output ([ByteRobust](https://arxiv.org/abs/2509.16293), [FLARE](https://arxiv.org/html/2502.05413v2)) | VEN + SRC |
| B2 | Flight Recorder only sees collectives | **PARTLY TRUE** | It records only collective state, but every entry carries the Python stack (and optionally the C++ stack) that scheduled it ([FR blog](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/)) | SRC |
| B3 | py-spy only sees one process | **OUTDATED** | Since PyTorch 2.10 (21 Jan 2026), the `torch.distributed.debug` `/pyspy_dump` endpoint fans out to all ranks, including subprocesses with `subprocesses=1` ([docs](https://docs.pytorch.org/docs/2.15/distributed.html)) | SRC |
| B4 | Nobody groups 1,000 ranks into a table with the odd rank flagged | **FALSE for grouping; PARTLY TRUE for full fusion** | STAT has grouped stacks into rank classes since 2007, reaching 208K processes in 2008 ([SC08](https://ftp1.cs.wisc.edu/par-distr-sys/papers/Lee08ScalingSTAT.pdf)). RAS groups ranks by operation count. ByteRobust clusters stacks into dominant and outlier groups. What no open tool does is fuse stacks, collective state, kernel state and GPU telemetry into one signature | SRC + VEN |
| B5 | NVIDIA's analyzer already has `--llm-analyze` | **OUTDATED** | The NVRx Flight Recorder analyzer had the flag in v0.5.0 (Feb 2026) through v0.7.x. It was removed on 27 Aug 2026 and is absent from v0.8.0 and main ([commit 27e4a0b](https://github.com/NVIDIA/nvidia-resiliency-ext/commit/27e4a0b3614552bcfa20bf118d24a29225e19b2c)) | SRC |
| B6 | So an LLM write-up alone would not differentiate | **TRUE** | Meta's agent (25 Jun 2026) already clusters ranks and walks back to the first divergence. Datadog markets "agentic" root-cause analysis. Neither publishes accuracy data ([@Scale](https://atscaleconference.com/leveraging-agents-to-debug-nccl-watchdog-timeouts/)) | VEN |
| C1 | Black box: one agent per node, no code changes | **PARTLY TRUE** | No code changes are needed. Still required: environment variables set at process start, a privileged agent, and Linux ≥5.10 ([OTel PR #2065](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/pull/2065)) | SRC |
| C2 | Rolling eBPF buffer of Python+native stacks, cheap thanks to 3.15 frame pointers | **PARTLY TRUE** | Feasible with the OTel profiler (≤1% CPU, 250 MB), but frame pointers are not the reason. Existing profilers only produce aggregates, so a raw time-ordered ring has to be built. On-CPU sampling misses ranks blocked off-CPU ([OTel README](https://github.com/open-telemetry/opentelemetry-ebpf-profiler)) | SRC + INF |
| C3 | CUDA calls and launches via uprobes on libcuda, linked to the Python line | **PARTLY TRUE** | Uprobes on the driver API work and cost about 0.3 µs per hit, but they cannot see GPU completion or kernel names. Hooking libcudart instead misses NCCL. Capturing a stack costs "a few µs", so launches must be sampled ([Datadog gpu.c](https://github.com/DataDog/datadog-agent/blob/main/pkg/gpu/ebpf/c/runtime/gpu.c), [OTel PR #2065](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/pull/2065)) | SRC |
| C4 | Collective sequence numbers from FR or the NCCL profiler plugin | **TRUE; two numbering schemes** | FR numbers collectives per process group, across all op types. NCCL numbers them per communicator and per function type ([profiler.cc](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/plugin/profiler.cc)) | SRC |
| C5 | DCGM utilisation, power and Xid errors, keyed by GPU UUID | **TRUE; badly configured by default** | dcgm-exporter samples every 30 s, and Xid is only a last-value gauge. NVML's utilisation figure means "a kernel was executing", so an NCCL kernel spinning while it waits reads about 100% ([config.yaml](https://github.com/NVIDIA/dcgm-exporter/blob/main/etc/config.yaml), [NVML](https://docs.nvidia.com/deploy/nvml-api/api/structnvmlUtilization__t.html)) | SRC |
| C6 | Trigger when collective progress stops for N seconds | **PARTLY TRUE** | Counts freeze alike in CPU stalls, GPU or network hangs, and legitimate pauses such as checkpointing. Mycroft triggers on missing completions and reports detecting 90% of stuck cases in about 15 s ([Mycroft](https://arxiv.org/html/2509.03018v1)) | SRC + VEN |
| C7 | Then use `sys.remote_exec` to pull deeper state | **FALSE as a default step** | See A2. Usable only on ranks a read-only dump shows executing Python | SRC |
| C8 | Aggregator output such as "998 ranks in allreduce #8812, 100% util at 90 W" vs "1 rank in dataloader.py:214, 0% util" | **PARTLY TRUE** | The grouping is prior art (STAT, ByteRobust). Putting telemetry in the class key is unclaimed but unvalidated: no one has measured power or SM activity during an NCCL spin hang | INF |
| C9 | Optional LLM write-up | **TRUE, but not a differentiator** | See B5–B6 | — |
| D1 | sys.monitoring LINE events can be scoped to the training package | **TRUE** | Uses `PY_START` + `set_local_events` + `DISABLE`. Out-of-scope code ran at 0.95–1.00× normal speed ([sys.monitoring](https://docs.python.org/3.15/library/sys.monitoring.html), [bench_mon.py](../research_notes/Cross%20rank%20GPU%20hang%20diagnosis/line_flight_recorder_bench/bench_mon.py)) | SRC + BENCH |
| D2 | Cheap because a step runs only a few thousand Python lines | **PARTLY TRUE** | The user script ran 86 lines per step. All Python code ran 10,476 lines per step in eager mode and 134,899 under FSDP2. Recording everything under FSDP2 added 32.8% to step time with a C callback and 99.7% with a Python callback | BENCH |
| D3 | "The last 500 lines this rank ran" | **FALSE as a unit** | 500 lines covers 5.8 steps of scoped user code, 4.8% of one eager step, or 0.37% of one FSDP2 step | BENCH |
| D4 | Diffing ranks shows where one rank's path split | **TRUE for eager Python only** | Compiled source lines emit no LINE or BRANCH events. CUDA Graph replay runs no Python. Hangs in native code are invisible ([compile_mon.py](../research_notes/Cross%20rank%20GPU%20hang%20diagnosis/line_flight_recorder_bench/compile_mon.py)) | BENCH + INF |
| D5 | Fallback: start recording once the watchdog suspects a stall | **FALSE for divergence** | By then the diverged rank is blocked and runs no more Python. Late recording helps only with livelocks, replays and sampled steps | INF |
| D6 | Fallback: high-rate sampling | **PARTLY TRUE** | Even at 1 MHz, Tachyon sees only about 1 in 15–70 tight Python lines, and never records which way a branch went | INF |
| E1 | rr-style record/replay is infeasible across GPUs and 1,000 nodes | **TRUE (inferred)** | No rr document addresses CUDA. TotalView ReplayEngine cannot replay CUDA threads ([TotalView](https://help.totalview.io/current/HTML/TotalView/totalviewlhug-gpu-cuda.28.36.html)) | INF + SRC |
| E2 | In-GPU eBPF is research-grade | **TRUE** | Evidence consists of a workshop paper, a preprint, an LPC talk, "experimental" docs and microbenchmarks | SRC |
| E3 | remote_exec needs 3.14+ and ptrace rights, which many clusters lock down | **TRUE but incomplete** | Also needed: the same minor version and free-threading build in caller and target, remote debugging enabled on both sides, and a script path the target can see. NGC 26.10 still ships Python 3.12 ([HOWTO](https://docs.python.org/3.14/howto/remote_debugging.html), [NGC 26.10](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel-26-10.html)) | SRC |
| E4 | (caveats the proposal leaves out) | **OMITTED** | The main-thread-in-C limit on remote_exec. CUPTI serves only one tool per process. DCGM profiling conflicts with Nsight. A coredump triggered by one MPS client faults every client on that MPS server | SRC |

### remote_exec waits for a main thread that never comes back

`sys.remote_exec(pid, path)` writes a script path and a "pending" flag into the target's main-thread `PyThreadState`, then sets bit 5 of that thread's eval breaker. The script runs only when that same thread reaches an eval-breaker check in the bytecode loop, or calls `PyErr_CheckSignals()` ([Remote debugging HOWTO](https://docs.python.org/3.14/howto/remote_debugging.html), [signalmodule.c](https://github.com/python/cpython/blob/3.14/Modules/signalmodule.c)). The public API always passes a thread id of 0, which selects the main thread, and that is still true on the 3.15 branch ([sysmodule.c 3.15](https://github.com/python/cpython/blob/3.15/Python/sysmodule.c)).

In a typical large-job hang, almost every rank's main thread sits inside a C++ call that has released the GIL: a c10d wait, a CUDA synchronize or a `.item()`. That thread does neither of the two things that run the script, so **the script does not run until the call returns, which in a hang is never**. Other Python threads that take the GIL will not run it either, because only the main thread's eval breaker was flagged. If a C++ deadlock is holding the GIL, no thread can run Python at all. Sending a signal helps only when the blocking call is a CPython-wrapped syscall that retries on EINTR. CUDA driver waits and NCCL progress loops never pass through `PyErr_CheckSignals()`. pdb's own SIGINT nudge would also raise `KeyboardInterrupt` inside the training loop. (These conclusions are inferred from the CPython source; the researchers did not read PyTorch's bindings to confirm them.)

Three more hazards follow from the source:

- **No feedback.** There is no completion signal and no timeout. CPython's own `pdb.attach()` carries the comment `# TODO Add a timeout?` ([pdb.py](https://github.com/python/cpython/blob/3.14/Lib/pdb.py)).
- **Late firing.** A pending request stays set. If the rank ever unblocks, the script runs then, perhaps minutes later, against a changed state.
- **The script can hang too.** An injected script that touches CUDA or NCCL can block on the same driver locks as the hung call.

A January 2026 practitioner write-up reached the same conclusion: "If the process is blocked in C code, the script won't run until Python resumes" ([Hadani](https://adamhadani.github.io/debugging/python/llm/2026/01/23/debugging-stuck-processes-python314-llm.html)).

The irony is that remote_exec is most useful on the one rank that matters. Meta attributes more than 60% of NCCL watchdog timeouts to CPU-side causes, and notes that "the rank that first raises the NCCL watchdog timeout is rarely the culprit" ([FR blog](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/)). A culprit stuck on the CPU side (spinning in a Python loop, polling a queue with a timeout, or deadlocked in Python) is the rank most likely to keep returning to bytecode. The 998 victims will not (inference). So remote_exec belongs on the third rung of an escalation ladder, aimed only at ranks that a read-only dump shows executing Python.

The documented low-level protocol also lets a debugger target any thread by its `native_thread_id` ([HOWTO](https://docs.python.org/3.14/howto/remote_debugging.html)). That suggests an untested way around the main-thread limit. The launcher installs a heartbeat thread that wakes every few hundred milliseconds. The tool injects into that thread, which reads the blocked main thread's frames and locals through `sys._current_frames()`. This works only if the stuck call has released the GIL.

Read-only capture should be the primary mechanism, because it runs no code in the target.

- **Built-in readers (3.14 and 3.15).** CPython 3.14 has a private `_remote_debugging` module, which powers `python -m asyncio ps`. In 3.15 it also backs Tachyon's `dump` command. Both read frame chains from outside the process with `process_vm_readv`, so they return the Python call site of the blocking C call even on a wedged rank.
- **Thread status (3.15).** Each thread gets flags: has GIL, on CPU, GIL requested, has exception, main thread ([threads.c 3.15](https://github.com/python/cpython/blob/3.15/Modules/_remote_debugging/threads.c), [profiling.sampling docs](https://docs.python.org/3.15/library/profiling.sampling.html)). These separate a thread spinning on a device wait from one sleeping on a lock or stuck in a GIL deadlock.
- **py-spy.** The built-in readers do not read local variables. py-spy does (`--locals`), and it also shows native frames (`--native`). It supports CPython 3.3–3.15 ([py-spy README](https://github.com/benfred/py-spy)).
- **faulthandler, where ptrace is forbidden.** `faulthandler.register(signum, all_threads=True)` dumps every thread's traceback from a C signal handler, and needs only permission to send a signal. It must be armed at startup, and it caps output at 100 frames and 100 threads ([faulthandler docs](https://docs.python.org/3.14/library/faulthandler.html)).

Python versions in production limit all of this. NVIDIA's NGC PyTorch 26.10 container (PyTorch 2.15.0a0, CUDA 13.4.3) still ships **Python 3.12** ([NGC 26.10](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel-26-10.html)). remote_exec needs 3.14, and Tachyon needs 3.15 and can only attach to a process on the same minor version. Both are fast paths, not foundations.

### Frame pointers fix the C chain, not the Python names

PEP 831 is Final. CPython 3.15 builds with `-fno-omit-frame-pointer -mno-omit-leaf-frame-pointer` by default, and C extensions built through sysconfig inherit the flags ([PEP 831](https://peps.python.org/pep-0831/)). That buys a reliable native stack walk through libpython. To get Python function names in perf or eBPF, you still need either the perf trampoline (`-X perf`, 3.12+), whose stubs can only be walked via frame pointers, or a profiler that reads interpreter structures ([PEP 831 source](https://github.com/python/peps/blob/main/peps/pep-0831.rst)).

Production eBPF profilers never needed frame pointers. The OpenTelemetry eBPF profiler reads `PyThreadState` and `_PyInterpreterFrame` for CPython 3.6–3.15, and unwinds native code from `.eh_frame` tables. Its documented ceiling is 1% CPU and 250 MB ([OTel README](https://github.com/open-telemetry/opentelemetry-ebpf-profiler), [python.go](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/blob/main/interpreter/python/python.go)).

In a GPU hang, the stack that matters runs through libcuda, libnccl and libtorch. None of them inherit CPython's build flags. PEP 831 notes that PyTorch enables frame pointers only on AArch64. And "a single native component built without frame pointers can break stack unwinding for the whole Python process" ([What's New 3.15](https://docs.python.org/3.15/whatsnew/3.15.html)). Alibaba's SysOM-AI measured about **5% frame accuracy with frame-pointer-only unwinding**, versus 70% with hybrid unwinding and 95% with centralized symbolization (author-reported, [SysOM-AI](https://arxiv.org/html/2603.29235)).

Ubuntu 24.04 also explicitly exempted CPython from its distribution-wide frame-pointer rebuild. NGC images use that Python 3.12, so PEP 831 does nothing for them. Frame pointers make ad-hoc bpftrace one-liners nicer, but they do not enable anything new. For a one-shot hang dump, DWARF-capable unwinders such as `py-spy --native` or gdb are affordable anyway.

### Host-side NCCL data already answers what in-GPU eBPF promises

bpftime hooks the CUDA runtime's fat-binary registration calls with Frida, extracts the PTX, splices eBPF-compiled PTX in at kernel entry/exit or at load/store sites, and recompiles with NVCC. Its GPU support is labelled experimental, and only one example supports attaching to an already-running process ([nv_attach README](https://github.com/eunomia-bpf/bpftime/blob/master/attach/nv_attach_impl/README.md), [GPU docs](https://eunomia.dev/bpftime/documents/gpu/)). The 3–10× figure comes from a vector-add timing probe. Recomputed from that benchmark, it is **2.2–6.8× end-to-end and 4.2–12.6× in added overhead**, and bpftime itself still adds 56–100% to the kernel's runtime ([benchmark](https://github.com/eunomia-bpf/bpftime/blob/master/benchmark/gpu/README.md)).

Against stock NCCL it fails on three counts that the researchers checked in source:

- **Static linking.** NCCL links cudart statically, so its registration calls never pass through the shared libcudart that Frida hooks.
- **No usable PTX.** Default builds for CUDA ≥12.8 embed PTX only for `compute_120`. PTX only compiles forward to newer GPUs, so there is nothing to rewrite for sm_90 (H100) or sm_100 (B200).
- **Probes never fire.** Entry and exit probes never fire inside a kernel that is spinning and never returns ([Makefile](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/Makefile), [common.mk](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/makefiles/common.mk)).

Seeing what the spin waits on would require load probes on the step-counter reads inside NCCL's hottest loop, running on every collective, and enabled before the hang.

The host can already answer the question. A spinning NCCL kernel is polling a head/tail step counter or a flag embedded in the data, and checks an abort flag every 10,000 spins ([prims_simple.h](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/device/prims_simple.h), [primitives.h](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/device/primitives.h)). NCCL exposes what it is waiting on in three ways:

- **Proxy-state dump.** The undocumented `NCCL_PROXY_DUMP_SIGNAL` setting carries the source comment "Set to SIGUSR1 or SIGUSR2 to help debug proxy state during hangs". On that signal, NCCL prints every active proxy operation with its peer, channel and a status letter: Init, Receiving, Flushing, waiting on GPU, Sending or Done ([proxy.cc](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/proxy.cc)).
- **Profiler plugin.** Its ProxyStep events record explicit wait states such as `SendGPUWait`, `SendPeerWait` and `RecvWait` ([profiler README](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/plugins/profiler/README.md)).
- **GPU progress counters.** NCCL 2.32.3 (Sept 2026) added opt-in counters that live on the GPU. They track which channels are active and are copied to host memory every second, "for diagnosing stalled collective kernels" ([init.cc](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/init.cc), [progress_monitor.cc](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/ras/progress_monitor.cc), [release notes](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2323/pdf/NCCL-Release-Notes.pdf)).

The remaining blind spot is traffic inside a node over NVLink, which has no proxy thread. There, a GPU coredump (triggered by writing to a pipe, if armed at launch) or a cuda-gdb attach shows each warp's program counter in the spin loop. The price is steep: NVRx QA measured about **41 s for cuda-gdb symbol loading alone** on GB300 ([NVRx release notes](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/main/docs/source/release-notes.md), [CUDA-GDB docs](https://docs.nvidia.com/cuda/cuda-gdb/index.html)).

One more caution applies to every GPU profiler cited in the proposal. They are all built on CUPTI, and CUPTI reports kernel activity only when a kernel completes. A hung kernel produces no record at all ([OTel PR #2065](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/pull/2065)).

### RAS and Flight Recorder count different things

**NCCL RAS.** RAS has existed since NCCL 2.24, is on by default, and listens on localhost port 28028. It builds a TCP side network across all processes and marks a peer DEAD after 60 s of failed reconnects. It reports groups such as "26 ranks have launched up to operation 6650 / 6 ranks have launched up to operation 6649" ([RAS docs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html)). Those numbers count **launches**: they are copied from `ncclComm->seqNumber`, which the source describes as "independent of GPU completed-work counters" ([collectives.cc](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/ras/collectives.cc), [comm.h](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/include/comm.h)). The researchers found no evidence that the `ncclras` client reports the new 2.32 GPU counters yet ([client_support.cc](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/ras/client_support.cc)). So RAS catches the minority of ranks whose CPU fell behind. When every rank shows the same frozen count, it cannot tell which rank's GPU or link stalled. Meta's NCCLX paper makes the same critique: RAS "lacks the capability to monitor the start and end of collective kernels" ([NCCLX](https://arxiv.org/abs/2510.20171)).

**Flight Recorder.** FR is a per-rank, CPU-side ring of 2,000 entries, indexed by a sequence ID per process group. It is dumped on watchdog timeout (default 10 minutes), when the first timed-out rank broadcasts a signal over the TCPStore, through a named pipe, through the Python API, or over HTTP ([FR blog](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/), [ProcessGroupNCCL.hpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp)). It is not a live feed. It also cannot tell "scheduled" from "started" unless `TORCH_NCCL_ENABLE_TIMING` is set, and the source warns that this setting "can increase chances of a watchdog hang".

**Different numbering.** FR's `collective_seq_id` counts per PyTorch process group, across all op types. NCCL's `seqNumber` counts per communicator and per function type ([profiler.cc](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/plugin/profiler.cc)). A tool that joins them without first mapping one onto the other will report mismatches that do not exist. The proposal's "allreduce #8812" has to say which numbering it uses.

## Nineteen years of prior art leave one narrow, defensible niche

The proposal's aggregator output, a table of rank classes with the odd one flagged, is essentially a flattened STAT prefix tree. LLNL's Stack Trace Analysis Tool gathers a stack from every process and merges them into a call-graph prefix tree, with each branch labelled by the set of ranks that took it. It then hands one representative per class to a full debugger.

STAT ran at **208K processes on BlueGene/L in 2008**. It uses a tree-shaped overlay network with one daemon per node. It still ships in HPE Cray Programming Environment 26.03, and has had CUDA-GDB backends since version 4.0 ([STAT README](https://github.com/LLNL/STAT), [SC08](https://ftp1.cs.wisc.edu/par-distr-sys/papers/Lee08ScalingSTAT.pdf), [HPE man page](https://cpe.ext.hpe.com/docs/26.03/debugging-tools/stat/man/stat-cl.1.html)).

STAT's successors anticipated "flag the odd rank":

- **STAT temporal-order analysis (SC09) and PRODOMETER (PLDI'14)** order rank classes by logical progress to find the least-progressed tasks ([SC09](https://ftp1.cs.wisc.edu/par-distr-sys/papers/Miller09ScalableDebugging.pdf), [PRODOMETER](https://www.academia.edu/8291864/Accurate_application_progress_analysis_for_large_scale_parallel_debugging)).
- **AutomaDeD** clusters tasks by control-flow models and flags the outliers ([AutomaDeD](https://www.osti.gov/biblio/1010829)).
- **ParaStack (SC17)** detects hangs without a timeout, from sampled stacks, and reports over 99% accuracy ([ParaStack](https://www.cs.ucr.edu/~hli035/publications/papers/parastack_sc17_hli.pdf)).

What these HPC tools never covered is Python frames, NCCL internals and GPU telemetry.

The ML-era version of the gap closed in 2024–2026, mostly inside hyperscalers. All figures below are author-reported, and none has been independently replicated.

- **ByteRobust (SOSP'25).** For each pod, it parses the process tree, including dataloader and checkpoint workers. It clusters py-spy stacks into dominant and outlier groups, maps the outliers onto the tensor-, pipeline- or data-parallel groups they share, and evicts those machines. It triggers on signals such as zero RDMA traffic or a drop in TensorCore utilisation, and was used on jobs of up to 9,600 GPUs ([ByteRobust](https://arxiv.org/abs/2509.16293)).
- **Mycroft.** It instruments NCCL proxy threads, triggers when no collective completes within a window, and automatically dumps all Python stacks, colouring identical ones on a topology grid. It reports detecting 90% of stuck cases in about 15 s, and finding the root cause within 20 s in about 60% of cases ([Mycroft](https://arxiv.org/html/2509.03018v1)).
- **FLARE (NSDI'26).** It is open source as DLRover `xpu_timer`. It compares call stacks across ranks for hangs outside communication, and reads ring-step registers via cuda-gdb for communication hangs. It was deployed on 6,000 GPUs at 0.43% overhead ([FLARE slides](https://www.usenix.org/system/files/nsdi26_slides-cui.pdf), [arXiv](https://arxiv.org/html/2502.05413v2)).
- **Meta's NCCLX Fault Analyzer.** It tracks each collective kernel as not running, running or finished, and applies dependency rules to find the first stalled collective. One reported case was a tensor-parallel rank that never scheduled the last collective because of a model-code bug ([NCCLX](https://arxiv.org/abs/2510.20171)).
- **Open source.** `torch.distributed.debug` (PyTorch ≥2.10) gathers faulthandler and py-spy stacks plus FR tables from every rank, and was tested at 100k ranks with simple requests ([dev-discuss](https://dev-discuss.pytorch.org/t/distributed-debug-server/3274)). NCCL RAS groups ranks by operation count. NVRx captures py-spy, gdb and cuda-gdb output when a workload section times out ([NVRx timeout dumps](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/main/docs/source/fault_tolerance/timeout_dump.rst)).

| System | Layers fused | Groups ranks / flags outlier | Availability | Gap relative to this proposal |
|---|---|---|---|---|
| STAT / Cray ATP | Native stacks; top of CUDA stacks via cuda-gdb | Yes: rank equivalence classes | Open source (BSD); in HPE Cray PE | No Python frames, NCCL state or GPU telemetry |
| NCCL RAS (2.24+) | Collective launch counts; process liveness | Yes: groups ranks by operation count | Open source; on by default | No stacks; no GPU completion before 2.32 |
| `torch.distributed.debug` (2.10+) | Python+native stacks; FR; profiler | No: one block per rank, plus an FR missing-ranks table | Open source; experimental | No clustering, no telemetry, no trigger before the timeout |
| NVRx (main, Nov 2026) | py-spy, gdb, cuda-gdb; FR "wavefront" | Partly: FR missing ranks only | Open source | No stack clustering; skips DataLoader and checkpoint workers |
| ByteRobust (SOSP'25) | py-spy including subprocesses; FR; RDMA and TensorCore triggers | Yes: dominant vs outlier, mapped to parallel groups | Internal | Not open; no human-readable class table |
| Mycroft (2025) | NCCL proxy chunk state; automatic py-spy | Yes: identical stacks coloured; minimum-progress rank | Internal | Cannot see application intent; not open |
| FLARE (NSDI'26) | Python/C++ interception; CUDA events; cuda-gdb registers | Yes: stack divergence; minimum ring step | Open source (DLRover) | No telemetry; needs LD_PRELOAD and Python profiling hooks |
| NCCLX Fault Analyzer | Per-collective kernel state; RDMA operations | Yes: first stalled collective; faulty host | Analyzer internal; NCCLX code open | No Python stacks; requires NCCLX, not stock NCCL |
| Meta agentic FR (Jun 2026) | FR; per-rank stacks; LLM | Yes: behavioural groups | Internal | No published accuracy |

What remains open is integration. Nobody has built an open, vendor-neutral tool that:

- fuses, per rank, Python+native stacks (including subprocesses), FR and RAS progress, in-flight kernel state and GPU activity telemetry into one joint signature;
- merges those signatures STAT-style into a readable class table, ordered by least progress;
- fires within a minute of a stall rather than at the 10-minute watchdog.

One element appears in no system the researchers found: **GPU power and utilisation inside the hang-class key**, rather than as a separate trigger. ByteRobust uses TensorCore utilisation only as a trigger. Megatron's straggler detector logs per-rank minimum and maximum power and utilisation, but for stragglers, not hangs ([DeepWiki summary](https://deepwiki.com/JinjieNi/MegaDLMs/5.4-performance-utilities)).

The proposal should stop claiming any of the following as new: per-node agents, equivalence classes, flagging the odd rank, py-spy fan-out, FR missing-rank detection, triggering on a progress stall, or mapping outliers onto parallel groups. Reviewers will cite STAT and ByteRobust first.

There is a second open niche. A PARCOACH-style check that collective participation does not depend on rank-local data exists for MPI programs compiled with GCC or LLVM ([PARCOACH](https://www.labri.fr/perso/barthou/ps/hal-01078762.pdf)). The researchers found nothing equivalent for Python or PyTorch.

## A refined design: pre-arm at launch, read before you inject

The evidence forces four rules on the design:

1. **Pre-arm everything that cannot be switched on in a hung process.** Many of the useful mechanisms only work if they were configured at launch.
2. **Read before injecting.** Read-only capture works on a wedged rank; injection usually does not.
3. **Send the expensive debugger to one representative per class**, not to every rank.
4. **Differentiate on fusion and classification, not on new probes.**

It also accepts that fleets in late 2026 run Python 3.10–3.12, so every 3.14 and 3.15 feature is an optional fast path.

### Five planes, mostly reused

| Plane | Purpose | Reused components | New code | Steady-state cost |
|---|---|---|---|---|
| P0 Launch-time arming | Make capture possible without a restart | NCCL, PyTorch and CUDA environment variables; `PR_SET_PTRACER`; faulthandler | A launcher wrapper, Slurm TaskProlog, CDI edit or admission webhook that injects them | About zero. Exceptions: the dormant CUPTI shim costs 0.1–1.4% (OTel RFC); NCCL progress counters are unmeasured |
| P1 Always-on telemetry and triggers | Detect stalls in seconds | DCGM host engine (DCP fields and power at 1 Hz; Xid as events); InfiniBand sysfs counters; RAS JSON and MONITOR; NCCL Inspector | Trigger logic; suppression during legitimate pauses | DCGM negligible; the first RAS query on a large job takes seconds |
| P2 Optional in-process history | Context from before the hang | OTel eBPF profiler (low-rate on-CPU and off-CPU stacks); parcagpu or an `otel_gpu_v1` producer | Raw time-ordered ring; unsampled ledger of in-flight kernels; branch-hash extension | ≤1% CPU for stacks; 1.7–3.6% with the GPU producer attached (OTel RFC, measured on T4, A10G and L4) |
| P3 Snapshot ladder on trigger | Each rank's state at hang time | py-spy; Tachyon and `_remote_debugging`; FR pipe and debug server; NCCL proxy dump; cuda-gdb; CUDA coredump | Orchestration, timeouts, adapters per Python version | Incurred only during incidents |
| P4 Aggregation and verdict | Classes, culprit, evidence | Algorithms from STAT, PRODOMETER, NCCLX dependency rules, the NVRx wavefront, ByteRobust's topology mapping | Joint-signature normalizer, clustering, wait-for graph, report, optional LLM narration | Runs off-node |

Sources for the cost column: OTel README and RFC ([README](https://github.com/open-telemetry/opentelemetry-ebpf-profiler), [PR #2065](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/pull/2065)).

Plane P2 is where the proposal put most of its weight. It deserves less. A hang is a static state, not a time distribution. The snapshot at hang time, the collective history in FR, and per-segment branch hashes answer most questions. Continuous stack sampling mainly adds context such as "this rank spent the last 40 seconds in garbage collection". Keep it optional and low-rate, and record off-CPU stacks too: SysOM-AI's on-CPU sampler explicitly misses blocked threads ([SysOM-AI](https://arxiv.org/html/2603.29235)). If you do build it, the steps are: sample launch stacks (capturing a stack costs a few µs, and jobs launch thousands of kernels per second per thread); hook the libcuda driver API (`cuLaunchKernel`, `cuLaunchKernelEx`, `cuGraphLaunch`) rather than libcudart; and prefer CUPTI with USDT where the shim is allowed.

### Pre-arming is the price of diagnosing without a restart

| Setting | Effect | Default or caveat |
|---|---|---|
| `TORCH_FR_BUFFER_SIZE=2000` | FR ring of collectives, each with its scheduling stack | Default is 2000; 0 disables FR ([FlightRecorder.hpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/FlightRecorder.hpp)) |
| `TORCH_NCCL_DUMP_ON_TIMEOUT=1` | Every rank dumps FR when the first rank times out, signalled via TCPStore | The source defaults to true but the tutorial says false, so set it explicitly ([ProcessGroupNCCL.cpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp)) |
| `TORCH_NCCL_DEBUG_INFO_PIPE_FILE=<stem>` | A named pipe per rank for on-demand FR dumps | Pipe is created when the process group initialises ([ProcessGroupNCCL.hpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp)) |
| Leave `TORCH_NCCL_ENABLE_TIMING` off | Avoids the watchdog-hang risk the source warns about | Learn "kernel started" from NCCL progress counters instead |
| `NCCL_PROXY_DUMP_SIGNAL=12` (SIGUSR2 on x86-64 Linux) | Dumps NCCL proxy state on that signal | Undocumented; calls `printf` from a signal handler; writes to stdout, so stdout must be captured per rank. SIGUSR2 avoids NVRx's SIGUSR1 ([proxy.cc](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/proxy.cc)) |
| `NCCL_PROGRESS_COUNTERS=1` | GPU-side progress counters, copied to host every 1 s | Needs NCCL ≥2.32.3 with RAS on; overhead undocumented ([init.cc](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/init.cc)) |
| `NCCL_PROFILER_PLUGIN` (optional) | ProxyStep wait states; per-channel kernel events | RAS `CONTROL PROFILER_MASK` (2.31+) can change the mask, but only for work enqueued afterwards ([RAS docs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html)) |
| `CUDA_ENABLE_USER_TRIGGERED_COREDUMP=1` plus `CUDA_COREDUMP_PIPE` and `CUDA_COREDUMP_FILE` | A GPU coredump whenever someone writes to the pipe | Must be set before the process starts. Use `skip_global_memory`. Unsupported while other CUDA developer tools are attached. With MPS, one client's dump faults every client ([CUDA-GDB docs](https://docs.nvidia.com/cuda/cuda-gdb/index.html)) |
| `CUDA_INJECTION64_PATH=<shim>` (optional) | CUPTI producer that feeds the in-flight kernel ledger | Occupies the single CUPTI slot, so PyTorch's profiler then records no GPU activity ([OTel PR #2065](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/pull/2065)) |
| `faulthandler.register(<free signal>, all_threads=True, file=<per-rank>)` | Python stack dump that needs no ptrace | Armed by the launcher or sitecustomize. Choosing an otherwise unused real-time signal is the researchers' suggestion |
| `prctl(PR_SET_PTRACER, agent_pid)` or `setpriv --ptracer` | Lets the agent attach under Yama scope 1 | NVRx already does this ([NVRx timeout dumps](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/main/docs/source/fault_tolerance/timeout_dump.rst)) |
| `start_debug_server(...)` (optional) | HTTP fan-out for stacks and FR across ranks | Experimental; for trusted networks only ([debug/__init__.py](https://github.com/pytorch/pytorch/blob/main/torch/distributed/debug/__init__.py)) |

### Triggers fire on divergence and silence, not a fixed timeout

A frozen collective count is ambiguous. The same freeze appears in a CPU-side stall, in a GPU or network hang, and during legitimate checkpoint or evaluation pauses. The refined design fires on any of five sharper triggers:

1. **Launch counts diverge across ranks and stay diverged** for X seconds (from RAS). This catches the majority CPU-side class in seconds.
2. **No collective completes anywhere** for k × the p95 step time. Sources: FR's last completed sequence, Inspector going silent, or the 2.32 progress counters.
3. **A process group shows the DCGM "no progress" signature.** Every rank sits at about 100% NVML utilisation with low SM_ACTIVE and near-zero NVLink, PCIe and InfiniBand bytes. Alternatively, one GPU sits idle while its peers spin.
4. **Hard events.** RAS `PEER_DEAD`, Xid events delivered as events rather than a polled gauge, or NIC error deltas.
5. **Branch-hash divergence across ranks**, from the line recorder below. This one can fire before the hang.

Suppress triggers during known pauses, such as NVRx section markers for checkpointing. Mycroft's roughly 15-second detection shows that sub-minute triggering works in production ([Mycroft](https://arxiv.org/html/2509.03018v1)). The expected DCGM signatures are inferred from the metric definitions; nobody has measured them ([DCGM profiling](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/profiling.html)).

### The escalation ladder climbs from passive reads to one debugger per class

| Rung | Action | Preconditions | What it answers | Cost and risk |
|---|---|---|---|---|
| 0 Passive | Use data already collected: DCGM, RAS counts, FR rings, branch-hash tables, CUPTI ledger | Pre-armed | Who fell behind in launch count; which GPUs are idle, spinning or computing | None; no process is touched |
| 1 Read-only stacks | On every rank and on DataLoader and checkpoint children: `py-spy dump --native` (any version, optionally `--locals`), or `python3.15 -m profiling.sampling dump -a --native --blocking`, or `_remote_debugging` on 3.14. Repeat after about 5 s | ptrace read access (same UID plus Yama, or `CAP_SYS_PTRACE`). Fallback: the faulthandler signal, which needs only kill permission | Python call site of the blocking C call; GIL, CPU and exception status; stuck versus still moving | Pauses the target only with `--blocking`; safe on wedged ranks |
| 2 Collective state | One `ncclras -f json` query; FR via the pipe or the debug server's `fr_trace_json`; SIGUSR2 to every rank for the proxy dump; read the 2.32 counter mirrors and the CUPTI ledger | The environment variables above; per-rank stdout captured | Least-progressed process group and rank; per-peer and per-channel wait state on network paths; whether a kernel is running or never launched | The proxy dump is undocumented; the first RAS query can take seconds |
| 3 Conditional injection | `sys.remote_exec` of a pure-Python script (frames, locals, step counter) only where rung 1 shows the main thread in Python. Experimental alternative: raw-protocol injection into a heartbeat thread | CPython 3.14+, matching minor version and build flavour, remote debugging enabled on both sides, script on a path the target can see | Locals, tensor shapes, framework state | No completion signal, so enforce a timeout in the tool. Never call CUDA or NCCL from the script. A request may fire late. Every injection raises audit events |
| 4 GPU forensics, one rank per class | cuda-gdb batch commands (`info cuda kernels`, `info cuda threads`) or a user-triggered coredump with `skip_global_memory` | Coredump pipe pre-armed; for cuda-gdb, ptrace rights and the same `$TMPDIR` as the app; a budget of 60 s or more | Warp program counters in the NCCL spin loop; which channel or peer; where a compute kernel hangs | About 41 s for symbol loading on GB300. Pauses the GPU context. Faults other MPS clients. May abort the process |
| 5 Hand-off | Pass evidence to recovery: `ncclCommRevoke`, `ncclCommShrink`, or eviction through NVRx or the scheduler | — | — | Out of scope for this tool |

Rung 4 borrows STAT's representative trick, and the costs show why. FLARE's cuda-gdb localisation took 29.4–309.2 s on 16 A100s ([FLARE](https://arxiv.org/html/2502.05413v2)), so attaching to every rank of a 1,000-rank job is out of the question. Rung 1 is safe because nothing executes in the target. Rung 3 leaves an audit trail: the target raises a `cpython.remote_debugger_script` audit event on every injection ([sys docs](https://docs.python.org/3.14/library/sys.html#sys.remote_exec)). Security teams can therefore enforce "read-only by default, injection audited".

### Joint signatures, STAT merging and progress order produce the verdict

Each rank produces a record of a few kilobytes. The aggregator then works in five steps:

1. **Normalise each record.** It contains:
   - the top-k frames of the main thread as (file, function, line), plus the thread-status flags;
   - FR's last enqueued and last completed sequence number for each process group;
   - RAS launch counts per (communicator hash, function);
   - a summary of the proxy-dump state;
   - the in-flight kernel's name, stream and age;
   - a DCGM bucket (idle, spin or compute) with power;
   - Xid events and NIC error deltas.
2. **Group ranks** by the discretised signature. Use a STAT prefix tree to show where the stacks of different classes part ways.
3. **Order the classes by progress.** Progress is a partial order across process groups. Apply NCCLX's rule ("If A is active, and B and C are pending… B and C are blocked on A") and NVRx's wavefront: the culprit is the set of missing ranks at the innermost process group where divergence first appears ([NCCLX](https://arxiv.org/abs/2510.20171), [fr_attribution.py](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/v0.7.0-main/src/nvidia_resiliency_ext/attribution/trace_analyzer/fr_attribution.py)).
4. **Build a wait-for graph** from the proxy states. If rank A is receiving and waiting on data from peer X, and X's matching send is waiting on its own GPU, then X is behind.
5. **Map minority classes onto parallel groups**, as ByteRobust does.

At 1,000 ranks, a few megabytes of signatures fit in a direct fan-in to one aggregator. At 100k ranks, use tree reduction; the debug server switched to aiohttp "to scale to 100k workers". Symbolise addresses off-node: SysOM-AI's frame accuracy rose from 70% to 95% with centralised symbolisation.

An illustrative verdict, showing the target format (mock-up, not measured data):

| Class | Ranks | Main-thread call site | Thread state | FR dp-PG enqueued/completed | RAS AllReduce launches | Proxy | DCGM bucket | Verdict |
|---|---|---|---|---|---|---|---|---|
| A | 1,022 | `distributed_c10d.py: all_reduce` → wait | on CPU, no GIL | 8812 / 8811 | 8812 | recv R from 517 | spin: util ≈100%, SM_ACTIVE low, NVLink ≈0 | Victims (waiting) |
| B | 1 (517) | `dataloader.py:214` | sleeping | 8811 / 8811 | 8811 | — | idle: util 0% | **Least progressed; CPU-side culprit** |
| C | 1 (518) | same as A | same as A | 8812 / 8811 | 8812 | send G (waiting on own GPU) | compute: SM_ACTIVE high | Secondary suspect; check representative with cuda-gdb |

### Reuse versus build

| Component | Use | License | Decision |
|---|---|---|---|
| py-spy | All-version read-only stacks, locals, native frames | MIT† | Reuse; fallback reader |
| CPython `_remote_debugging`, `profiling.sampling` | Fast path for 3.14/3.15 targets, with thread-status flags | PSF† | Reuse via `python3.x -m` subprocess. The module is private and its API changed between 3.14 and 3.15 |
| OpenTelemetry eBPF profiler | Continuous Python and native stacks, including off-CPU | Apache-2.0 ([repo](https://github.com/open-telemetry/opentelemetry-ebpf-profiler)) | Reuse, optional P2 |
| parca-agent / parcagpu | CUPTI-to-USDT producer for kernel launches | Apache-2.0 ([parcagpu](https://github.com/parca-dev/parcagpu)) | Reuse or target the OTel `otel_gpu_v1` contract; add an unsampled in-flight ledger |
| PyTorch FR, `fr_trace`, `torch.distributed.debug` | Collective history, per-rank fan-out | BSD-3† | Reuse |
| NCCL RAS, profiler plugin, Inspector, proxy dump | Launch counts, liveness, wait states | BSD-3† | Reuse; write a small profiler plugin if ProxyStep events are needed |
| NVRx | Timeout dumps, FR wavefront, `PR_SET_PTRACER` pattern | Apache-2.0† | Reuse or interoperate |
| DCGM, dcgm-exporter | Telemetry | Apache-2.0† | Reuse the host-engine API; reconfigure to 1 Hz DCP fields and Xid as events |
| cuda-gdb, CUDA coredump | Rung 4 forensics | NVIDIA proprietary (CUDA toolkit)† | Reuse; do not redistribute |
| STAT, DLRover `xpu_timer` | Algorithms and designs to study | BSD ([STAT](https://github.com/LLNL/STAT)); Apache-2.0† | Borrow ideas |
| Datadog system-probe GPU eBPF | Reference for uprobes on the driver API | GPL ([gpu.c](https://github.com/DataDog/datadog-agent/blob/main/pkg/gpu/ebpf/c/runtime/gpu.c)) | Read for reference; do not vendor |
| zymtrace | Commercial profiler | Closed ([pricing](https://zymtrace-landing.pages.dev/pricing)) | Not a dependency |
| bpftime | In-GPU eBPF | MIT† | Skip for v1 |
| **Build** | Launch-time arming, trigger engine, ladder orchestrator, signature normaliser, clustering and progress ordering, proxy-dump parser and wait-for graph, in-flight kernel ledger, branch-hash recorder, report | — | Core product |

† License from general knowledge; not verified in this research. Confirm before vendoring.

### Three deployment modes, including the torchrun-parent trick

| Mode | Where it fits | Required privileges | What works | What is lost |
|---|---|---|---|---|
| Full | Bare-metal Slurm (root systemd service); self-managed Kubernetes, GKE Standard or EKS node groups (privileged DaemonSet with host PID); GKE Autopilot via an allowlist | Root, or `CAP_BPF` + `CAP_PERFMON` + ptrace; Linux ≥5.10 (6.6+ to handle multiple probes in one program); DCGM admin rights for profiling counters | Everything, including continuous eBPF stacks and the driver-API uprobe fallback | — |
| Ptrace-only | Kubernetes sidecar with `shareProcessNamespace` and `SYS_PTRACE`, or the torchrun-parent trick | Ptrace rights over the workers | Rungs 1–4, remote_exec, cuda-gdb, periodic stack dumps | Continuous eBPF ring and uprobes |
| Unprivileged | Container clouds that forbid privileged pods and ptrace | Permission to send signals; a shared `/dev/shm` | faulthandler signal dumps, FR pipe, NCCL proxy-dump signal, RAS on localhost, in-process CUPTI ledger and branch-hash rings in `/dev/shm`, NVML utilisation and power, coredump pipe | DCGM profiling counters (admin-only since driver 418.43); remote_exec; cuda-gdb |

Sources: OTel PR #2065, the Grafana Alloy docs, GKE's Autopilot docs and the DCGM profiling docs ([PR #2065](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/pull/2065), [Alloy](https://grafana.com/docs/alloy/next/reference/components/pyroscope/pyroscope.ebpf/), [GKE](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/about-autopilot-privileged-workloads), [DCGM](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/profiling.html)).

The **torchrun-parent trick** follows from Yama's rule. With the common default `ptrace_scope=1`, a process may attach only to its descendants, unless it holds `CAP_SYS_PTRACE` or the target has named it with `PR_SET_PTRACER` ([ptrace(2)](https://man7.org/linux/man-pages/man2/ptrace.2.html)). The torchrun elastic agent is the parent of every local worker. So reader code running inside the agent process, as a thread rather than a spawned child (a child would be a sibling of the workers, not an ancestor), can read and inject without any capability.

The researchers infer a bonus: the agent normally runs the same interpreter as the workers. That automatically satisfies remote_exec's requirement for the same minor version and the same free-threading build.

Two caveats from the source apply. A cluster-wide `PYTHON_DISABLE_REMOTE_DEBUG` disables the tool's own interpreter as well, because the caller-side check fails ([remote_debugging.c](https://github.com/python/cpython/blob/3.14/Python/remote_debugging.c)). And a sidecar's script path must exist at the same path inside the worker's mount namespace, for example on a shared emptyDir volume.

### Positioning statement

> An open, vendor-neutral hang classifier for PyTorch/NCCL jobs. It turns signals that PyTorch, NCCL, CUDA and DCGM already emit into a STAT-style verdict table within a minute of a stall. Each row is one class of ranks, keyed on a joint signature (Python+native stack, collective progress, in-flight kernel and GPU activity bucket). Classes are ordered by least progress, and the heavy debugger is aimed at one representative per class. Always-on control-flow fingerprints flag rank divergence before it becomes a hang. It builds on STAT, ByteRobust, Mycroft, FLARE and NCCLX. It claims no new probes, no in-GPU eBPF, and no value from an LLM narrative alone.

## Line recorder redesign: hash branches per collective segment

### Laptop measurements bound the cost

The research team ran these benchmarks on an **Apple M1 Max laptop under macOS**, with CPython 3.12.0, 3.13.12 and 3.14.3, and a CPU-only build of PyTorch 2.13.0 on Python 3.12.0. They are **not GPU-node numbers**; read them as orders of magnitude. Scripts and the C extension are in [line_flight_recorder_bench](../research_notes/Cross%20rank%20GPU%20hang%20diagnosis/line_flight_recorder_bench/).

**Microbenchmark** (added ns per event over a baseline of about 14–16 ns per executed line; minimum of 7 runs; [bench_mon.py](../research_notes/Cross%20rank%20GPU%20hang%20diagnosis/line_flight_recorder_bench/bench_mon.py), [ringrec.c](../research_notes/Cross%20rank%20GPU%20hang%20diagnosis/line_flight_recorder_bench/ringrec.c)):

| Callback | 3.12.0 | 3.13.12 | 3.14.3 |
|---|---|---|---|
| LINE, Python ring buffer + timestamp | 165 ns | 163 ns | 158 ns |
| LINE, C-extension ring, no timestamp | 15.9 ns | 14.5 ns | 13.6 ns |
| LINE, C-extension ring + timestamp | 22.3 ns | 24.0 ns | 22.9 ns |
| BRANCH, C-extension ring + timestamp | 27.3 ns | 22.9 ns | 22.1 ns |
| BRANCH, C-extension FNV rolling hash (no ring) | 19.8 ns | 16.6 ns | 14.5 ns |
| BRANCH, Python rolling hash | 117 ns | 105 ns | 104 ns |
| Legacy `sys.settrace` writing the same ring | 241 ns | 212 ns | 202 ns |

**Inside real training steps** (toy 8-layer GPT, d=128, batch 8×64, gloo, world size 1, median of 20 steps; step-time noise about ±1 ms; [torch_lines.py](../research_notes/Cross%20rank%20GPU%20hang%20diagnosis/line_flight_recorder_bench/torch_lines.py)):

| Mode | LINE events per step | Baseline step | C ring, all code | C ring, user code only | Python ring, all code |
|---|---|---|---|---|---|
| Eager | 10,476 | 33.60 ms | +3.6% | +0.8% | +10.8% |
| DDP | 10,655 | 32.40 ms | +4.4% | +4.1% (within noise) | +7.9% |
| FSDP2 (`fully_shard` per block) | 134,899 | 48.71 ms | **+32.8%** | +4.9% (within noise) | **+99.7%** |
| `torch.compile` (Inductor) | 11,190 | 31.50 ms | +15.9% | −1.2% | +23.7% |

The gap between the two tables is the lesson. The C callback costs about 20 ns in isolation but **about 115–135 ns per event inside real PyTorch code**; a Python callback costs about 240–360 ns. The likely cause is the one PEP 669 warns about: instrumentation "interferes with specialization" of bytecode ([PEP 669](https://peps.python.org/pep-0669/)).

Translated to per-step cost: 10k events cost about 1.2 ms with a C callback, and 100k events cost about 12 ms. FSDP2 ran about 135k events per step for just 8 sharded blocks. If that scales linearly with the number of blocks (an assumption), an 80-layer model reaches about 1.35M events per step, or roughly 160 ms of extra CPU per step even with a C callback.

Ring sizing follows the same numbers. The scoped user script executed only **86 lines per step**, so 500 entries cover 5.8 steps of user code but just 0.37% of one FSDP2 step. Coverage tools' famous ~5% overhead does not transfer to a recorder. They switch off each site after its first hit ("repeated execution adds no overhead"), and a recorder cannot ([Batchelder](https://nedbatchelder.com/blog/202503/faster_branch_coverage_measurement)).

### Design: scoped native branch hashing over a shared-memory ring

The recorder should be a small C or Rust extension registered as sys.monitoring tool ID 3 or 4. PyTorch's Dynamo bytecode debugger takes ID 0, coverage takes 1 and profilers take 2.

**Scope.** A global `PY_START` callback turns on per-code-object events only for code whose filename matches an allowlist, and returns `DISABLE` for everything else. The allowlist covers the training package, the trainer framework's loop, and optionally the Python wrappers in `torch/distributed` that issue collectives. DTensor and FSDP internals are excluded by default. The events turned on are `BRANCH_LEFT` and `BRANCH_RIGHT` (3.14+; plain `BRANCH` on 3.12/3.13), plus `PY_START`, `PY_RETURN` and `PY_UNWIND` for function boundaries. Branch events fire about half as often as LINE events in PyTorch code (49–61% in the local runs), and they record which way each branch went directly ([sys.monitoring docs](https://docs.python.org/3.15/library/sys.monitoring.html)). The callback must stay cheap and idempotent, because another tool calling `restart_events()` re-enables every disabled site.

**Ring.** Each thread gets its own ring of 16–24-byte records (code index, source offset, destination offset, timestamp). About 64k entries per thread is roughly 1.5 MB. The ring lives in an **mmap'ed file under `/dev/shm`**. The node agent or launcher can then read it after a watchdog SIGABRT or a scheduler SIGKILL, and no dump code ever has to run inside a wedged process.

**The core primitive is a rolling 64-bit hash of the branch events in each collective segment.** The hash is finalised each time the main thread issues a collective, and stored in a side table as (process group, sequence number, segment hash, ring position). Estimated cost is 0.2–1 ms per step for 2k–8k scoped branch events at about 120 ns each in context (inference from the measurements).

At hang time the comparison runs in three steps:

1. FR identifies the first `collective_seq_id` where ranks disagree.
2. For the segment just before it, ranks are grouped by hash value. At 1,000 ranks that is a dictionary group-by, not pairwise diffs.
3. One representative ring per minority group is diffed against the majority, and the report names the first differing `file:line` and branch direction.

The hash is the product; the ring is the evidence, pulled for only one or two ranks per group.

The comparator must mask branches that are legitimately rank-dependent, such as `if rank == 0:` logging. It can learn them during the first N steps, or users can annotate them. It should also flag differing `PYTHONHASHSEED` values. Per-process hash randomisation changes set and dict iteration order over strings, which shows up as branch divergence. The researchers infer that it can also genuinely reorder collectives across ranks.

### torch.compile, CUDA Graphs and forked workers are the blind spots

In the local tests, sys.monitoring enabled before compilation caused no graph breaks or recompiles. But source lines inside a Dynamo-compiled function emitted **zero LINE and zero BRANCH events**: Dynamo resolves the Python `if` at trace time and turns it into a guard ([compile_mon.py](../research_notes/Cross%20rank%20GPU%20hang%20diagnosis/line_flight_recorder_bench/compile_mon.py)). In compiled mode, the recorder should therefore log which compiled artifact ran. It can record `PY_START` of Inductor's hash-named wrapper modules (791 and 434 lines per step in the toy run) and each rank's Dynamo recompile events. A rank that took a different guard path ran a different graph. If that graph contains different collectives, that is the compiled equivalent of taking a different branch. CUDA Graph replay runs no Python inside the captured region, so divergence can occur only in the choice of graph; record graph IDs at the call sites that replay them. These compile tests ran only on Python 3.12 with PyTorch 2.13 on CPU, and need re-verifying on CUDA.

Monitoring events are per interpreter, not per thread. Callbacks therefore fire on autograd threads and helper threads too, which is why rings must be per thread. Cross-rank comparison should start with the main training thread.

A forked DataLoader worker **inherits** the registered tool, its per-code-object events and the parent's buffer contents (measured on 3.14.3). Register `os.register_at_fork(after_in_child=...)` to switch events off and clear the rings in the child ([fork_thread.py](../research_notes/Cross%20rank%20GPU%20hang%20diagnosis/line_flight_recorder_bench/fork_thread.py)).

On free-threaded builds, monitoring itself was made thread-safe (gh-116818), but a Python-level shared ring would race. This is untested on 3.13t and 3.14t ([PEP 703 tracking issue](https://github.com/python/cpython/issues/108219)).

### Catching divergence before it becomes a hang

The proposal's fallback of starting recording only once the watchdog suspects a stall cannot recover a divergence that has already happened. By then the diverged rank is blocked in a collective and runs no more Python. Always-on segment hashes invert this.

The research notes propose packing a (MIN, MAX) pair of the step's control-flow hash into the loss or metrics all-reduce that most trainers already run. If MIN ≠ MAX, ranks diverged, and rings can be dumped while every rank is still alive. This is far cheaper than `TORCH_DISTRIBUTED_DEBUG=DETAIL`, which runs synchronous consistency checks on every collective and "may impact the application performance" ([torch.distributed docs](https://docs.pytorch.org/docs/2.15/distributed.html)).

The report adds a caveat (inference). An in-band check works only while the divergence has not yet changed the collective sequence. Once a rank has skipped a collective, the check's all-reduce pairs with the wrong operation. The default should therefore be **out-of-band**: node agents read the `/dev/shm` side tables and stream (process group, sequence number, hash) tuples to the aggregator. The aggregator groups them continuously, with no collective added to the job.

Meta's agent suggests related probes, such as a hash of tensor metadata before each collective ([@Scale](https://atscaleconference.com/leveraging-agents-to-debug-nccl-watchdog-timeouts/)). The minimal version is a fingerprint of the collective sequence itself: (op, dtype, shape, call site) per process group. It catches exactly the desyncs that cause hangs.

For data-dependent divergence there is a second route: deterministic single-rank replay. Each rank logs its sampler state and RNG seeds per step. The suspect rank's step N is then re-run alone on one device, using PyTorch's "fake" distributed backend, with full LINE recording on, and its collective sequence is diffed against a healthy rank. That turns a 1,000-node hang into a single-process reproduction without recording the GPU ([torch.distributed docs](https://docs.pytorch.org/docs/2.15/distributed.html)).

## Brainstorm: what these building blocks newly enable

### Ideas borrowed from prior art

| Idea | Rationale | Evidence it builds on | Feasibility | Novelty in open-source PyTorch tooling |
|---|---|---|---|---|
| STAT prefix-tree merge, with heavy debugging only on one representative per class | cuda-gdb is too slow to attach to every rank | STAT ([SC08](https://ftp1.cs.wisc.edu/par-distr-sys/papers/Lee08ScalingSTAT.pdf)); FLARE's 29.4–309.2 s cuda-gdb runs | High | Low |
| Least-progressed partial order across process groups | The rank that times out first is rarely the culprit | STAT-TO, PRODOMETER, NCCLX rules, NVRx wavefront ([SC09](https://ftp1.cs.wisc.edu/par-distr-sys/papers/Miller09ScalableDebugging.pdf)) | High | Low |
| Two snapshots about 5 s apart to separate stuck ranks from looping ones | Hung stacks stay identical; slow ranks move | STAT's sampling over time ([IPDPS'07](https://ftp1.cs.wisc.edu/par-distr-sys/papers/Arnold06STAT.pdf)) | High | Low |
| Timeout-free hang detection | A 10-minute watchdog wastes thousands of GPU-minutes | ParaStack runs test, >99%; Mycroft ~15 s ([ParaStack](https://www.cs.ucr.edu/~hli035/publications/papers/parastack_sc17_hli.pdf)) | High | Low–Med |
| Cover the whole process tree (DataLoader and async-checkpoint workers) | The culprit often lives in a child process | ByteRobust; NVRx explicitly skips these ([NVRx](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/main/docs/source/fault_tolerance/timeout_dump.rst)) | High | Low |
| Progress below the collective level, for hangs where every rank sits in the same collective | Stacks are identical everywhere in network hangs | Mycroft chunk states, CCL-D in-kernel counts, FLARE ring steps ([CCL-D](https://arxiv.org/abs/2605.04478)) | Med | Med (doing it with stock NCCL is new) |
| Machine-metric similarity plus persistence for telemetry outliers | Reduces false alarms | Minder: 3.6 s reaction, F1 0.893 ([Minder](https://www.usenix.org/conference/nsdi25/presentation/deng)) | Med | Low |
| PARCOACH for PyTorch: static or trace-based rank-dependence check on collective participation | Prevents the >60% CPU-side class instead of diagnosing it | PARCOACH for MPI ([HAL](https://www.labri.fr/perso/barthou/ps/hal-01078762.pdf)) | Med–Low | **High** |
| Labelled hang-injection benchmark, also used to score LLM narratives | No public dataset exists, and no LLM root-cause tool publishes accuracy | CCL-D taxonomy; Meta and NVRx LLM work | High | Med–High |
| Raise NCCL profiler verbosity job-wide when a slowdown starts | Verbose events must be on before the hang | RAS `CONTROL PROFILER_MASK`, 2.31+ ([RAS docs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html)) | Med | Med |

### Original ideas, untested (researchers' inference)

| Idea | Rationale | Evidence it builds on | Feasibility | Novelty |
|---|---|---|---|---|
| DCGM odd-one-out culprit detector | Needs no injection: one GPU at 0% while its process-group peers read about 100% means a CPU-stuck culprit; high SM_ACTIVE or tensor activity among spinning peers means a compute hang | NVML utilisation definition; DCGM DCP definitions; user reports of 100% utilisation in hung NCCL jobs ([forum](https://discuss.pytorch.org/t/allreduce-takes-100-gpu-utilization-if-it-is-getting/146871)) | High, if the signatures validate | Med–High |
| Telemetry bucket (idle, spin, compute) inside the class key | Separates waiting, compute-hang and CPU-stuck classes in the verdict itself | No system found does this | Med | Med–High |
| Ledger of in-flight kernels, exported as a dynamic symbol and read from `/proc/pid/mem` on trigger | CUPTI reports only completions, so a hung kernel otherwise leaves no trace | OTel RFC's GPU-UUID table read from process memory ([PR #2065](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/pull/2065)) | Med | Med–High |
| Cross-rank wait-for graph from stock NCCL's undocumented proxy dump | Answers "what is it waiting on" without touching the GPU | Status letters in [proxy.cc](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/proxy.cc) | Med | Med (Mycroft does it with custom instrumentation) |
| Cross-rank diff of NCCL 2.32 active-channel masks | A rank with no active channel while its peers have one never launched the kernel | NCCL 2.32 counters ([device.h](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/include/device.h)) | Med (the `ncclras` client does not expose them) | Med |
| Out-of-band branch-hash comparison by node agents | Detects divergence before the hang, with no collective added to the job | Laptop measurements; FR sequence alignment | High | Med–High |
| Raw-protocol injection into a heartbeat thread | Sidesteps the main-thread-in-C limit | The HOWTO allows targeting a thread by `native_thread_id` ([HOWTO](https://docs.python.org/3.14/howto/remote_debugging.html)) | Med (needs the GIL free) | **High** |
| Short CUPTI PC-sampling burst on a hung GPU | Could tell send-wait from receive-wait inside NCCL | Parca's PC sampling plus cubin disassembly ([Polar Signals](https://www.polarsignals.com/blog/posts/2026/06/10/nvidia-cuda-pc-sampling)) | Low–Med (unknown whether it can be enabled on a hung context) | **High** |
| Deterministic single-rank replay with the fake backend and full LINE recording | Turns a cluster hang into a one-process reproduction | Fake backend; logged sampler state | Med | Med |
| Detecting divergence in compiled mode via Inductor wrapper identity and recompile events | Line events are blind inside compiled code | [compile_mon.py](../research_notes/Cross%20rank%20GPU%20hang%20diagnosis/line_flight_recorder_bench/compile_mon.py) results | Med | Med |
| Use 3.15's remote GC statistics, `<GC>` frames and has-exception flags to classify ranks | Spots GC-pause stragglers and ranks unwinding an exception | [_remote_debugging 3.15](https://github.com/python/cpython/blob/3.15/Modules/_remote_debugging/module.c) | High (3.15 targets only) | Med |
| Infer the stuck NVLink edge from per-channel masks plus NCCL's ring/tree topology | Fills the blind spot where there is no proxy | NCCL `GRAPH` debug output; 2.32 masks | Low–Med | Med–High |
| Pre-arm at the container-runtime level (CDI `containerEdits.env`) or via Slurm TaskProlog | Near-universal coverage without editing job specs | Not documented by any profiler vendor | High | Med |
| Governance mode: read-only by default, every injection audited | Makes ptrace-averse security teams comfortable | PEP 768 audit events ([sys docs](https://docs.python.org/3.14/library/sys.html#sys.remote_exec)) | High | Low–Med |
| `PYTHONHASHSEED` preflight across ranks | Removes a source of false branch divergence, and possibly of real desyncs | Inference only | High | Low–Med |

## Open questions and a validation plan, riskiest assumption first

Several load-bearing facts are unknown:

- **DCGM signatures.** No primary measurement exists of SM_ACTIVE or power during an NCCL spin hang. The signatures above are inferred from metric definitions and forum reports.
- **Overheads.** None is published for `NCCL_PROGRESS_COUNTERS=1`, the proxy-dump handler, Flight Recorder stack capture, or a CUPTI shim at H100/B200 launch rates with CUDA Graphs.
- **Behaviour under a wedge.** Nobody has tested whether FR's pipe and the debug server respond while a hung call holds the CUDA driver lock, or whether a user-triggered coredump aborts the process.
- **Scale.** None of the open tools has been measured at 1,000+ ranks in hang scenarios.
- **Remaining gaps.** PyTorch's own bindings were not read to confirm which waits poll `PyErr_CheckSignals()`. Uprobe costs on arm64 (Grace) after the 2024–2025 kernel work are unpublished.

The plan below orders experiments so that the cheapest tests of the riskiest assumptions run first.

| Priority | Experiment | Assumption it confirms or kills | Setup and cost | Kill criterion |
|---|---|---|---|---|
| 1 | DCGM hang signatures | Telemetry can separate NCCL-spin victims, CPU-stuck culprits, compute hangs and network stalls. This is the only unclaimed piece of the class key | One or two nodes of 8×H100 or B200. Inject: (a) one rank sleeps before all_reduce; (b) one rank runs a never-ending compute kernel; (c) drop traffic on one NIC between two nodes; (d) a healthy baseline. Record DCGM fields 1001–1012 plus power at 100 ms and 1 s, and NVML utilisation. A few GPU-hours | Drop telemetry from the signature if culprit and victims overlap in more than 10% of 1-second windows, or if multiplexing zeroes make the data unusable |
| 2 | remote_exec in real hang states | Injection never reaches victims but does reach culprits looping in Python. The heartbeat-thread escape hatch works | CPython 3.14 with PyTorch 2.15 on 2 GPUs. Hang the main thread in a c10d wait, a barrier, `.item()`, `cudaStreamSynchronize`, DataLoader `next()` and a Python loop. Test late firing of a pending request after the rank unblocks. Hours | If heartbeat-thread injection cannot read the main thread's frames and locals, drop rung 3's alternative |
| 3 | Read-only dump robustness and latency | py-spy, Tachyon and `_remote_debugging` work on ranks wedged in NCCL or the driver; dumping 8 ranks per node takes seconds; FR's pipe and debug server respond while the driver lock is held | Same rigs, then 128+ ranks | If FR reads block, switch to reading FR from process memory or rely on dump-on-timeout |
| 4 | Wait-for graph from the NCCL proxy dump | The undocumented output is parseable, safe and localises network culprits | Two to four nodes with injected link faults and a delayed rank; watch for deadlocks caused by `printf` in the signal handler | If the handler deadlocks or the format drifts across NCCL versions, fall back to profiler-plugin ProxyStep events |
| 5 | Trigger quality | Divergence and no-completion triggers beat "stalled for N seconds" without false alarms during checkpoint and evaluation | Replay RAS, FR and DCGM traces from real jobs that include checkpoints. Measure detection latency against the 10-minute watchdog, and false positives per day | If false positives exceed 1 per job per day at under 60 s latency, require two independent triggers to agree |
| 6 | `NCCL_PROGRESS_COUNTERS=1` | Cheap enough to leave on; the host copy can be read; it distinguishes "never launched" from "spinning" | nccl-tests and a training job, with and without; read the host copy via process memory | If overhead exceeds 1% or no stable read path exists, use profiler kernel-channel events instead |
| 7 | Line recorder on GPU nodes | The scoped native recorder stays under 1% on x86 with CUDA under FSDP2, `torch.compile` and free-threaded builds | Port `ringrec.c`; run FSDP2 on 8 GPUs with Python 3.12, 3.14 and 3.14t | If scoped cost exceeds 1% of step time, ship the hash alone, without the ring |
| 8 | CUPTI shim at production launch rates | The in-flight ledger's overhead is acceptable with CUDA Graphs and NCCL-heavy jobs, it coexists with PyTorch's profiler, and it can be read during a wedge | H100/B200 running Megatron, or `torch.compile` in reduce-overhead mode | If cost exceeds 2% or the profiler conflict is unacceptable, make the shim opt-in and rely on driver-API uprobes |
| 9 | Cost of GPU forensics | A coredump with `skip_global_memory`, or cuda-gdb in batch mode, fits a 60–120 s budget; find out whether the coredump aborts the process | One H100 node and one B200 node with a hung NCCL kernel | If it takes more than 120 s or aborts unrecoverably, restrict it to post-mortem use |
| 10 | Scale and accuracy | Fan-in and clustering for 1,000+ ranks finish in under 60 s; accuracy beats RAS, `fr_trace` and NVRx | Build a labelled injection suite using CCL-D's taxonomy; run at 128 ranks, then 1,024 | If the tool is not more accurate than RAS plus `fr_trace` alone, the fusion layer lacks value |

## Conclusion

The proposal treats 1,000-rank hang diagnosis as a problem of missing probes. By November 2026 it is a problem of **arming and fusing probes that already exist**. Nearly every decisive signal has to be configured before the job starts: FR's pipe, NCCL's proxy-dump signal and progress counters, the CUDA coredump pipe, `PR_SET_PTRACER`, and the CUPTI shim. The winning tool is therefore as much a launch-time configuration and deployment system as an analyser. The features the proposal treats as newly enabling are fast paths at best: remote_exec works only for a main thread in Python, Tachyon needs a 3.15 target, frame pointers fix only the C chain, and in-GPU eBPF is experimental. They matter less than old, boring mechanisms that work on a process that will never run another bytecode.

The most promising differentiators are cheap, categorical signals that move detection earlier, rather than deeper introspection after the fact. One is a GPU bucketed as idle, spinning or computing beside its peers. Another is an 8-byte branch hash per collective that disagrees across ranks before anything hangs. A third is a least-progressed ordering that points the one expensive debugger at the right rank. ByteRobust, Mycroft and FLARE prove the cross-rank classification idea works, but they live inside hyperscalers or demand intrusive hooks. An open, signature-based version can be defended only if two cheap experiments come out right: the DCGM signature test and the remote_exec reality check. Both should run before any architecture is built.
