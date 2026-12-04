# Host-side eBPF continuous profilers with CPU/Python to GPU correlation: feasibility as the data-collection layer of a per-node hang "black box" (state as of Nov 2026)

## 1. Polar Signals / Parca GPU profiling (validating claim 1: "open-source, low-overhead, always-on GPU profiler from CUPTI, USDT probes and eBPF")

### Takeaway
Claim 1 is substantially accurate. Polar Signals shipped "Continuous NVIDIA CUDA profiling" in parca-agent v0.43.0 (blog post dated 22 Oct 2025) and CUDA PC sampling in v0.48.0 (10 Jun 2026). Both are Apache-2.0. They work by injecting a CUPTI shim (`libparcagpucupti.so`) through `CUDA_INJECTION64_PATH`. The shim re-emits CUPTI callbacks and activity records through USDT probes, which eBPF in parca-agent attaches to. Their overhead claims are qualitative, not benchmarked. Polar Signals was acquired by Dash0 in Aug 2026, and the design is now being upstreamed into the OpenTelemetry eBPF profiler.

### Cited Findings
- Name and date: "Continuous NVIDIA CUDA Profiling In Production" (22 Oct 2025). The feature shipped in `parca-agent` v0.43.0 and is enabled with `parca-agent --instrument-cuda-launch`. — [Polar Signals blog](https://www.polarsignals.com/blog/posts/2025/10/22/gpu-profiling)
- Components:
  - `github.com/parca-dev/parcagpu`: CUPTI shim, `libparcagpucupti.so`, with `cupti/cupti-prof.c`.
  - `parca-agent`: the privileged agent.
  - Parca's fork of `opentelemetry-ebpf-profiler`: `support/ebpf/cuda.ebpf.c` (eBPF on the USDT probes), `interpreter/gpu/cuda.go` (correlation and attach) and `parcagpu/parcagpu.go` (perf-buffer reader and trace matching).
  — [Polar Signals blog](https://www.polarsignals.com/blog/posts/2025/10/22/gpu-profiling)
- Licenses: `parca-dev/parcagpu` is Apache-2.0, described as "CUPTI based GPU profiling library exposing usdt hooks". The repo was created 1 Oct 2025 and was still active on 19 Nov 2026. `parca-dev/parca-agent` is Apache-2.0, described as an "eBPF based always-on CPU/GPU profiler… zero code changes or restarts needed!". The latest release is v0.51.5 (10 Nov 2026). — [GitHub API: parcagpu](https://github.com/parca-dev/parcagpu), [GitHub: parca-agent](https://github.com/parca-dev/parca-agent), [parca-agent releases](https://github.com/parca-dev/parca-agent/releases)
- Injection: the user runs `export CUDA_INJECTION64_PATH=/path/to/libparcagpucupti.so` before starting the application. Polar Signals calls this "probably as close as we can realistically get" to zero instrumentation. — [Polar Signals blog](https://www.polarsignals.com/blog/posts/2025/10/22/gpu-profiling)
- CUPTI usage: the shim subscribes to runtime-API callbacks for `cudaLaunchKernel` and `cudaGraphLaunch`, and registers with the CUPTI Activity API for kernel execution records. — [Polar Signals blog](https://www.polarsignals.com/blog/posts/2025/10/22/gpu-profiling)
- USDT probes:
  - `parcagpu:cuda_correlation` (DTRACE_PROBE3) fires at launch with correlation ID, callback ID (regular or graph launch) and kernel name.
  - `parcagpu:kernel_executed` (DTRACE_PROBE8) fires when CUPTI delivers the activity record, with start/end timestamps, correlation ID, device ID, stream ID, graph ID, graph node ID and kernel name.
  — [Polar Signals blog](https://www.polarsignals.com/blog/posts/2025/10/22/gpu-profiling)
- eBPF side:
  - Probes are attached by address via the `.note.stapsdt` ELF section.
  - A uprobe on `dlopen` catches the shim being loaded.
  - On kernels with multi-uprobe support ("usually 6.6 kernels and above"), one program handles both probes and dispatches on the attach cookie.
  - Data goes to userspace through perf event buffers. A `gpuTraceFixer` joins launch stacks with timing records by CUPTI correlation ID.
  — [Polar Signals blog](https://www.polarsignals.com/blog/posts/2025/10/22/gpu-profiling)
- What is captured: kernel duration (GPU timestamps), kernel name (demangled), the CPU stack at launch, and correlation/device/stream/graph/graph-node IDs. Profiles carry the labels `cuda_device`, `cuda_stream`, `cuda_graph` and `cuda_id`. Each kernel inside a CUDA graph gets its own sample, with the kernel name as a pseudo-frame. The post also notes "We never know when the stream of kernels for a particular graph ends". — [Polar Signals blog](https://www.polarsignals.com/blog/posts/2025/10/22/gpu-profiling)
- Overhead (qualitative only): the probes are "virtually free when profiling is disabled", and CUPTI "adds a little overhead but its pretty close to being in the noise". No benchmark, CUDA version matrix or Nsight/Kineto conflict discussion is published. Architectures are AMD64 and ARM64. — [Polar Signals blog](https://www.polarsignals.com/blog/posts/2025/10/22/gpu-profiling)
- PC sampling (10 Jun 2026, parca-agent v0.48.0):
  - Uses CUPTI's PC Sampling API (Volta+).
  - Samples are stored as counters keyed by PC offset and stall reason, "no call stacks and no timestamps".
  - Sampling is duty-cycled in ~50 ms bursts toward a target of ~100 PC/stall-reason pairs per second, with a hardware sampling factor of 2^20 cycles as the default.
  - The cubin is disassembled to map PCs to source lines.
  - The only overhead statement is "something you can leave running in production". No % figure is given.
  — [Polar Signals PC sampling blog](https://www.polarsignals.com/blog/posts/2026/06/10/nvidia-cuda-pc-sampling)
- USDT support was added to the Parca Agent with argument-location decoding rather than hardcoded offsets. — [Polar Signals USDT deep dive](https://www.polarsignals.com/blog/posts/2025/12/10/usdt-deep-dive)
- Corporate status: Dash0 announced on 17 Aug 2026 that it had acquired Polar Signals. The team and the Parca project moved to Dash0, and the profiling (including GPU) is being folded into Dash0's SignalStore/Agent0. — [Dash0 blog](https://dash0.com/blog/dash0-acquires-polar-signals), [DevOps.com](https://devops.com/dash0-acquires-polar-signals-for-continuous-profiling-and-gpu-visibility/)
- Upstreaming: in Sept 2026 a Dash0 engineer (GitHub `gnurizen`, author of the PS GPU posts) wrote that "Now that custom probes have landed we (Dash0) plan to rebase our CUPTI profiler on top of them… leverage parca's usdt and parcagpu projects". He also said the ebpf-profiler "should just contain the API definitions and hooks… and the actual CUPTI impl would be separate". The same thread notes the parcagpu work "lives on their profiler fork, not upstream". — [OTel ebpf-profiler issue #1813](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/issues/1813)

### Inferences
- "Open-source" holds for the agent, the shim and the eBPF code (all Apache-2.0). The hosted Polar Signals Cloud/Dash0 backend is commercial. For a self-built black box, the OSS pieces are enough: you consume the USDT events yourself.
- The mechanism is not "uprobes on libcuda". It is CUPTI in-process plus USDT plus eBPF. The proposal's description of the mechanism (claim 3) therefore does not match how the leading OSS implementation works.
- The design is aggregation-oriented, producing flame-graph profiles. It is not a time-ordered event log, so a hang black box would have to consume the raw USDT/perf events itself.

### Gaps
- No published quantitative overhead for parcagpu (CPU %, step-time %) at high launch rates.
- No public statement on behaviour when another CUPTI client (Kineto/PyTorch profiler, Nsight) is already attached. See section 3 for the OTel RFC's statement on CUPTI exclusivity.

## 2. zymtrace (validating claim 2: "builds stacks from PyTorch/JAX code through native code and CUDA kernels down to the Linux kernel")

### Takeaway
Claim 2 is a verbatim vendor marketing claim, not independently verified. zymtrace is a commercial, self-hosted, closed-source product (free CPU tier, GPU profiling on trial/paid tiers). Its architecture mirrors Polar Signals' design:
- A CUPTI-based library loaded via `CUDA_INJECTION64_PATH`.
- An eBPF uprobe on an exported function in that library, which triggers the general eBPF stack unwinder.
- Optional PC sampling with SASS stall reasons.

Its own docs give the most concrete overhead number in this space: about 25 µs of CPU per kernel launch.

### Cited Findings
- The New Stack quotes zymtrace: "The zymtrace GPU profiler builds stack traces, from high-level PyTorch and JAX code and user-space libraries through native code and CUDA kernels, all the way down to the Linux kernel." This comes from a search snippet; the page returned 403 on fetch. — [The New Stack](https://thenewstack.io/zymtrace-launches-end-to-end-gpu-and-cpu-observability/)
- Architecture:
  - The CUDA profiler is `libzymtracecudaprofiler.so`, loaded into the workload via `CUDA_INJECTION64_PATH`. It "places callbacks on all CUDA functions that can launch a CUDA kernel".
  - The host agent "attaches a uprobe to an exported function that runs on each kernel launch". That uprobe calls the same CPU stack unwinder used for CPU profiling.
  - The host agent merges stacks with launch/completion data.
  - The flame graph shows CPython, native and CUDA frames. The architecture page does not mention kernel-space frames.
  - AMD uses `libzymtracerocmprofiler.so`.
  — [zymtrace GPU profiler architecture](https://zymtrace-docs.pages.dev/gpu-profiler-architecture)
- PC sampling is optional. It records "which SASS instruction a warp was on and why it stalled" (16 stall reasons on H100) and is pre-aggregated in-process. Requirements are "Any NVIDIA GPU with CUDA 12 or later on x86_64 and Arm64", Volta through Blackwell, with MIG instances detected automatically. Samples carry the Slurm job ID, name and user. — [zymtrace GPU profiling page](https://zymtrace-landing.pages.dev/solutions/gpu-profiling), [architecture](https://zymtrace-docs.pages.dev/gpu-profiler-architecture)
- Overhead (vendor docs):
  - Host agent: "Maximum 1% overhead in testing, typically much lower", with up to 256 MB memory.
  - CUDA profiler: "~25 µs per GPU kernel launch (e.g. 0.25 cores for 10k kernels/sec)", one thread (up to ~1 logical core), and a ~314 MB hard heap limit.
  - "Overhead may be more noticeable on high-throughput or multi-GPU systems". CUPTI "may add host memory overhead".
  — [zymtrace profiler resource guide](https://zymtrace-docs.pages.dev/install/profiler/profiler-resource-guide)
- Licensing and deployment:
  - Basic tier is "Free Forever" for CPU profiling on up to 5 machines. GPU profiling is trial-only on that tier and continuous on the Pro tier (quote-based pricing).
  - "All plans are self-hosted by default".
  - No open-source components are described.
  — [zymtrace pricing](https://zymtrace-landing.pages.dev/pricing)
- The launch post (23 Dec 2024) is bylined by Israel Ogbole and Joel Höner. It describes an eBPF-based, "fully self-hosted and on-premises" profiler, with GPU profiling to follow. — [zymtrace intro](https://zymtrace-landing.pages.dev/article/introducing-zymtrace)

### Inferences
- "Down to the Linux kernel" most plausibly means the same eBPF unwinder also collects kernel-space frames for CPU samples, as the OTel-lineage profilers do. For GPU-attributed stacks, the docs only show CPython, native and CUDA frames.
- 25 µs per launch is roughly 10x the stack-capture cost the OTel RFC cites ("a few microseconds"). At 20k launches/s per process that is about 0.5 core per process. That is fine for profiling but expensive for an always-on, all-ranks black box unless launches are sampled.

### Gaps
- zymtrace's site has been reported as saying its team helped create and donate the OTel eBPF profiler, but no fetched page confirmed this.
- No independent overhead benchmarks.
- No statement on behaviour with CUDA Graphs beyond "CUDA graphs included" for stall reasons.

## 3. OpenTelemetry eBPF profiler and other fleet profilers (Pyroscope, Datadog, Grafana OBI, Meta Strobelight, Nsight)

### Takeaway
The OTel eBPF profiler (the Elastic donation) is the de facto OSS base. It is the basis of Parca's fork, Grafana Pyroscope/Alloy's `pyroscope.ebpf` and the SysOM-AI-style systems. It unwinds Python 3.6–3.15 by reading interpreter state and native code via `.eh_frame`, with no frame pointers needed. Its documented upper bound is 1% CPU and 250 MB.

As of Nov 2026, upstream has no CUDA support, only an open RFC (#2065, 2 Nov 2026) with a prototype and real overhead numbers. Datadog is the main production example of the alternative, "raw uprobes on libcudart/libcuda". It has no CUDA-graph probes.

### Cited Findings
- OTel README:
  - "1% CPU and 250MB memory are our upper limits in testing".
  - Native C/C++ is unwound "without the need for DWARF debug information" by "leveraging `.eh_frame` data".
  - Minimum kernel is 5.10.
  - The example runs under `sudo`.
  — [OTel ebpf-profiler README](https://github.com/open-telemetry/opentelemetry-ebpf-profiler)
- Python support in the current source:
  - `minVer := pythonVer(3, 6)` and `maxVer := pythonVer(3, 15)`.
  - It reads `Py_Version`, `PyThreadState`, `_PyInterpreterFrame` (3.11+) and code-object fields such as `co_linetable`/`co_qualname`, which give function and line.
  - It handles 3.15 replacing `autoTSSkey` with the thread-local `_Py_tss_gilstate`.
  — [OTel python.go](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/blob/main/interpreter/python/python.go)
- The eBPF sources include `python_tracer.ebpf.c`, `native_stack_trace.ebpf.c`, `off_cpu.ebpf.c`, `usdt.ebpf.c` and `generic_probe.ebpf.c`. Off-CPU and custom/USDT probes exist upstream; there is no CUDA file. — [OTel support/ebpf](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/tree/main/support/ebpf)
- 31 Aug 2026 interest-check issue: "Today this repository has no CUDA/CUPTI tracer." It notes that OTel eBPF Instrumentation (OBI) already emits `gpu.cuda.*` metrics from libcudart uprobes (launch counts, grid/block, malloc/memcpy). Those are "CPU-side enqueue events, not GPU execution time". OBI "dropped kernel-name symbolication from metrics… because of cardinality". — [OTel issue #1813](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/issues/1813)
- RFC "[RFC] design doc: GPU profiling" (PR #2065, author Mattia Meleleo, 2 Nov 2026, status open/TBD). — [OTel PR #2065](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/pull/2065)
  - Mechanism: a vendor "producer" library is loaded via `CUDA_INJECTION64_PATH`, uses CUPTI, and fires a single versioned USDT probe `otel_gpu_v1:event`. The event has a 16-byte header (correlation_id, sample_weight, kind, payload_size) plus a protobuf payload of at most 4 KiB.
  - Event kinds: LAUNCH (stack captured on the app thread), KERNEL, FILL, COPY_*, DEVICE.
  - The producer exports a table of GPU UUIDs. Samples carry `hw.id` = GPU UUID to join with `hw.gpu.*` metrics.
  - It adds four profiles: `gpu_launches`, `gpu_kernel_time`, `gpu_mem_time`, `gpu_mem_bytes`.
  - Tested on T4, A10G, L4, T4G (arm64) and H100 with MIG. AMD is untested.
  - Cost control: "Capturing a stack costs a few microseconds… jobs can launch thousands of kernels per second on one thread", so the producer samples launches. The default is 200 calls/s per process and kind, and 20/s for graph launches; 10k launches/s gives roughly 1 in 51 reported.
  - Measured overhead:
    - A10G: PyTorch training 2.4% slower with the profiler attached, 0.1% with the producer alone. Ollama inference 4.4% and 1.3%.
    - L4: PyTorch training 3.6% and 1.4%.
    - T4G: 1.7% attached.
    - T4 with per-process sampling: PyTorch 1.9% and 1.1%.
    - The profiler used 0.8–2.5% more of a core and 115–158 MiB more memory.
  - Accuracy: totals were off by up to 2% over 1 min of PyTorch training, and up to 12% over 10 s of ollama inference, which is dominated by a few hundred graph launches.
  - CUDA graphs: "All kernels of a CUDA graph share one call id and land on the same stack."
  - Compatibility: Linux 5.10, CUDA 12 and 13, glibc ≥ 2.34.
  - Stated limitations:
    - "the producer can only be loaded when a process starts". A process started with it is profiled even if the profiler attaches later.
    - "CUPTI serves one tool per process… Next to the producer, PyTorch's profiler records no GPU activity". If another tool got CUPTI first, the producer disables itself.
    - NVTX ranges need `NVTX_INJECTION64_PATH`.
    - The NVIDIA producer does not report GPU-to-GPU copies or device-launched kernels.
  - Listed as "Later": an NCCL plugin for inter-GPU data exchange.
- Grafana: Alloy's `pyroscope.ebpf` "embeds the grafana/opentelemetry-ebpf-profiler which is a fork of open-telemetry/opentelemetry-ebpf-profiler". Older docs require running "as root and inside the host PID namespace". — [Grafana Alloy pyroscope.ebpf](https://grafana.com/docs/alloy/next/reference/components/pyroscope/pyroscope.ebpf/)
- Grafana also presented "Auto-instrumentation for GPU performance using eBPF" at FOSDEM 2025, capturing CUDA kernel launches and memory allocations. The slides call it experimental. — [FOSDEM 2025](https://fosdem.org/schedule/event/fosdem-2025-5162-auto-instrumentation-for-gpu-performance-using-ebpf)
- Datadog GPU monitoring: `system-probe` sets up eBPF uprobes. In current main, `pkg/gpu/ebpf/c/runtime/gpu.c` has `SEC()` programs for `cudaLaunchKernel`, `cuLaunchKernel`, `cuLaunchKernelEx`, `cudaMalloc/Free`, `cudaStreamSynchronize`, `cuStreamSynchronize`, `cudaDeviceSynchronize`, `cudaEvent*`, `cudaMemcpy`, `cudaSetDevice` and `setenv`. There are no `cudaGraphLaunch`/`cuGraphLaunch` probes. It is GPL-licensed eBPF. — [datadog-agent gpu.c](https://github.com/DataDog/datadog-agent/blob/main/pkg/gpu/ebpf/c/runtime/gpu.c), [datadog-agent probe.go](https://github.com/DataDog/datadog-agent/blob/main/pkg/gpu/probe.go)
- Datadog: the fine-grained GPU metrics need system-probe and privileged mode, while per-process/pod attribution does not. One setup page warns against Agent v7.82.0 because of a kernel-panic bug. — [Datadog GPU reference architecture](https://www.datadoghq.com/architecture/gpu-monitoring/), [Datadog GPU setup](https://docs.datadoghq.com/gpu_monitoring/setup/?tab=datadogoperator)
- Meta:
  - Strobelight is made of subprofilers covering CPU, GPU and memory.
  - A Meta engineer says eBPF "lacks visibility into GPU internals… and it lacks application-specific understanding", so PyTorch needs in-app observability. (Search snippet.) — [The New Stack](https://thenewstack.io/?p=22779625)
  - MAIProf triggers the Kineto (libcupti-based) tracer inside the training process from a host daemon. — [PyTorch blog](https://pytorch.org/blog/performance-debugging-of-production-pytorch-models-at-meta/)
- Nsight Systems "generally has to start the process (`nsys profile …`)", which "does not work for turning collection on and off on a live training or inference job". — [OTel issue #1813](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/issues/1813)
- DCGM profiling metrics "will conflict with usage of other developer tools from NVIDIA such as Nsight Systems or Nsight Compute". The workaround is `dcgmi profile --pause`. — [DCGM profiling docs](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/profiling.html)

### Inferences
- The industry has converged on CUPTI injection plus a USDT/uprobe handoff to eBPF: Polar Signals/Dash0, zymtrace and the OTel RFC all use it. Raw uprobes on CUDA APIs (Datadog, OBI) are used only for enqueue-side metrics.
- The OTel RFC's "producer alone" numbers (0.1–1.4%) are the best available estimate of the cost of keeping the CUPTI shim always loaded but dormant.
- CUPTI exclusivity is a real operational conflict. Teams that run Kineto or `torch.profiler` on demand will lose GPU activity while the shim holds CUPTI.

### Gaps
- No primary source found on Google-Wide Profiling's GPU capabilities.
- No primary source on Strobelight's GPU subprofiler internals; "gpusnoop" was not found.
- No data on Nsight Systems' current "attach to running process" capabilities.

## 4. Python stack unwinding from eBPF and Python 3.15 frame pointers ("cheap now that 3.15 has frame pointers")

### Takeaway
The proposal's rationale is mostly wrong. PEP 831 (Final; frame pointers by default in CPython 3.15, released Oct 2026) gives frame-pointer chains through the interpreter's own C code and through extensions built with sysconfig flags. It does not give Python function names or line numbers.

Production eBPF profilers (OTel and derivatives, SysOM-AI) already get Python frames by walking `PyThreadState`/`_PyInterpreterFrame` in eBPF, and native frames via `.eh_frame`-derived unwind tables, so they never depended on frame pointers. Frame pointers help mainly FP-only tools (`bpf_get_stack`, bpftrace `ustack`, plain `perf`). Even then, libtorch, libcudart, libnccl and libcuda are not covered, because they do not inherit CPython's flags.

### Cited Findings
- PEP 831 "Frame Pointers Everywhere" is Final for 3.15, resolved 30 Apr 2026. The default build adds `-fno-omit-frame-pointer -mno-omit-leaf-frame-pointer`, with `--without-frame-pointers` as the opt-out. Extensions built through sysconfig CFLAGS (pip/setuptools) inherit the flags; "Those with their own build systems must enable them". — [PEP 831](https://peps.python.org/831)
- PEP 831 on eBPF: `bpf_get_stackid()`/`bpf_get_stack()` walk only the frame-pointer chain. "There is no DWARF fallback, no SFrame fallback, no alternative unwinding path". A "single library without frame pointers breaks profiling, debugging, and tracing for the entire process". — [PEP 831](https://peps.python.org/831)
- PEP 831 overhead: "under 2% geometric mean" on pyperformance, 0.1% (M3 Pro) to 2.3% (Graviton c7g). Worst cases are 9.5% (`scimark_sparse_mat_mult`, Fedora) and up to 1.31x on some `xml_etree_*` benchmarks. Python names in `perf` come from the perf trampoline (`-Xperf`, 3.12+), not from frame pointers themselves. The PEP mentions PyTorch only as enabling frame pointers on AArch64. — [PEP 831](https://peps.python.org/831)
- The 3.15 What's New lists "Frame pointers enabled by default". — [What's new in Python 3.15](https://docs.python.org/fr/3.15/whatsnew/3.15.html)
- A news report says 3.15 went stable on 9 Oct 2026 (single source). — [BetaNews](https://betanews.com/article/python-3-15-release/)
- The OTel profiler reads CPython interpreter structures for 3.6–3.15, including line tables. — [OTel python.go](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/blob/main/interpreter/python/python.go)
- The OTel profiler unwinds native code via `.eh_frame` with no DWARF debug info. — [OTel README](https://github.com/open-telemetry/opentelemetry-ebpf-profiler)
- Pyroscope eBPF: "frame pointers aren't needed" because of `.eh_frame` unwinding (search snippet). — [Grafana Alloy pyroscope.ebpf](https://grafana.com/docs/alloy/next/reference/components/pyroscope/pyroscope.ebpf/)
- SysOM-AI (Alibaba, 80k+ GPUs):
  - It finds `PyThreadState` via `_PyRuntime` and walks `_PyInterpreterFrame` (3.11+) in eBPF, stitched with native frames.
  - Measured frame accuracy on production workloads: about 5% with FP-only unwinding, 70% with hybrid unwinding, and 95% with centralized symbol resolution.
  - It supports CPython 3.10+.
  — [SysOM-AI, arXiv 2603.29235](https://arxiv.org/html/2603.29235)

### Inferences
- For a 1,000+ rank PyTorch job, the stack sampler should be OTel-lineage: interpreter walking plus `.eh_frame`. Its cost is dominated by sampling frequency and unwinding depth, not by Python's frame pointers. 3.15 frame pointers mainly make the CPython part of mixed stacks reliable for ad-hoc FP-only tools (bpftrace one-liners during an incident). That is a nice-to-have, not an enabler.
- Most fleets in late 2026 will still run Python 3.10–3.12 (PyTorch/NGC containers). A design that depended on 3.15 frame pointers would exclude them, while OTel-style unwinding already covers 3.6–3.15.
- NVIDIA's closed libraries (libcuda, libcudart, libnccl, cuBLAS) ship without debug info and are generally not built with frame pointers. `.eh_frame` unwinding (present in practically all x86-64 ELF for C++ exception handling) is what makes stacks through them work. SysOM-AI's 5% FP-only accuracy is strong empirical evidence of this.

### Gaps
- Not verified: whether current PyTorch x86-64 wheels build libtorch with frame pointers (PEP 831 says AArch64 only).
- No eBPF-unwinder overhead breakdown (Python walk vs native walk) published per sample.

## 5. uprobes on libcuda/libcudart: per-call cost, CUDA Graphs, stripped binaries, alternatives

### Takeaway
Raw uprobes are now much cheaper than the folklore 1–3 µs:
- About 0.3 µs per hit for an empty BPF program on recent x86 kernels (~3.2–3.4 M hits/s per thread).
- About 0.14 µs for USDT on nop5 with the x86 "optimized uprobes" in the 6.18 cycle (which has a CVE fix to track).

The real cost is the work done per hit: stack capture costs "a few µs", and zymtrace's whole pipeline costs about 25 µs. At tens of thousands of launches per second, that forces sampling.

Raw uprobes on CUDA APIs have three structural gaps:
- They miss kernels inside CUDA Graphs.
- They cannot see GPU-side start/end or completion.
- Hooking only `libcudart.so` misses NCCL, which links cudart statically by default.

libcuda is closed and stripped, but its exported driver API (`cuLaunchKernel`, `cuLaunchKernelEx`, ...) is attachable, as Datadog and SysOM-AI show.

### Cited Findings
- Kernel uprobe performance work:
  - Andrii Nakryiko's 2024 series made the uprobe hot path RCU-protected and lockless. — [LKML RCU hot path series](https://lkml.iu.edu/hypermail/linux/kernel/2407.3/09277.html)
  - Switching to RCU Tasks Trace improved single-thread uprobe throughput "3.276 mln/s to 3.396 mln/s (+3.5%)" and uretprobes "2.055 mln/s to 2.174 mln/s (+5.8%)", with multi-CPU throughput up to about 28%. — [tip commit: RCU Tasks Trace](https://lkml.iu.edu/hypermail/linux/kernel/2409.0/07301.html)
  - Reusing return_instances (Dec 2024) reached about 143 M/s on an 80-CPU uprobe-nop run. — [tip commit](https://lkml.iu.edu/hypermail/linux/kernel/2412.1/00933.html)
- Jiri Olsa's "optimize usdt probes on x86_64" (PATCHv4, Jul 2025) enters the kernel via a new uprobe syscall instead of a breakpoint trap for probes on a 5-byte NOP. Benchmark: uprobe-nop 3.160 → 3.204 M/s, uprobe-nop5 3.132 → 7.286 M/s, uretprobe-nop5 2.115 → 3.487 M/s. It is x86_64 only and nop5 only; generic optimization of all uprobes is "hard". — [LWN](https://lwn.net/Articles/1029166)
- "uprobes/x86: Add support to optimize uprobes" was committed to tip perf/core on 21 Aug 2025. — [patchew tip-bot](https://patchew.org/linux/175611749830.1420.12577171865927719665.tip-bot2@tip-bot2/)
- The optimization appears in the 6.18 stable tree. — [kernel mirror v6.18.21](https://git.radix-linux.su/kernel/linux.git/atom/include/linux/uprobes.h?h=v6.18.21)
- CVE-2026-93164: optimized uprobes can clobber the stack red zone. The fix moves from NOP5 to NOP10. 6.18 is affected. — [stack.watch CVE-2026-93164](https://stack.watch/vuln/CVE-2026-93164/)
- Cost of the work done per hit:
  - OTel RFC: "Capturing a stack costs a few microseconds, about as much as a CPU sample, while training and inference jobs can launch thousands of kernels per second on one thread". — [OTel PR #2065](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/pull/2065)
  - zymtrace: "~25 µs per GPU kernel launch (e.g. 0.25 cores for 10k kernels/sec)". — [zymtrace resource guide](https://zymtrace-docs.pages.dev/install/profiler/profiler-resource-guide)
- Attaching to the closed driver: Datadog attaches to the exported driver-API symbols `cuLaunchKernel`, `cuLaunchKernelEx` and `cuStreamSynchronize` as well as cudart symbols. — [datadog-agent gpu.c](https://github.com/DataDog/datadog-agent/blob/main/pkg/gpu/ebpf/c/runtime/gpu.c)
- SysOM-AI uses a uprobe on `cuLaunchKernelEx` for launch interception, without CUPTI. It notes "Production NCCL builds ship without debug symbols", so it pre-parses `ncclComm` layouts at version-specific offsets for NCCL 2.14–2.21. — [SysOM-AI](https://arxiv.org/html/2603.29235)
- NCCL's `src/Makefile` defaults to `CUDARTLIB ?= cudart_static`, so NCCL's own kernel launches never pass through a shared `libcudart.so`. — [NVIDIA/nccl src/Makefile](https://github.com/NVIDIA/nccl/blob/master/src/Makefile)
- CUDA Graphs:
  - Polar Signals hooks `cudaGraphLaunch` via CUPTI and gets per-kernel activity records with graph and node IDs. — [Polar Signals blog](https://www.polarsignals.com/blog/posts/2025/10/22/gpu-profiling)
  - In the OTel RFC, "All kernels of a CUDA graph share one call id and land on the same stack". — [OTel PR #2065](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/pull/2065)
  - Datadog has no graph-launch probe. — [datadog-agent gpu.c](https://github.com/DataDog/datadog-agent/blob/main/pkg/gpu/ebpf/c/runtime/gpu.c)
- CUPTI is the only path that yields GPU-side timing and completion: "eBPF can see the application make a GPU call, but not how long the resulting GPU work took, nor which GPU work a call caused. Only the vendor's tracing library knows both." — [OTel PR #2065](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/pull/2065)

### Inferences
- Arithmetic on the cost of raw uprobes, at 20k launches/s on one launching thread:
  - Trap and empty program: 20k × ~0.3 µs ≈ 6 ms/s, about 0.6% of that thread.
  - With a full eBPF stack unwind of ~3 µs: about 6% of the thread, which is unacceptable for always-on use.
  - With the zymtrace pipeline (25 µs): about 0.5 core.
  - So an always-on black box must either sample launch stacks (as the OTel RFC does) or record only cheap launch metadata unsampled and capture stacks sparsely.
- Hooking `cudaLaunchKernel` in libcudart alone is wrong for hang diagnosis. NCCL kernels, the ones that hang, bypass it through static cudart, and graph-captured kernels bypass it entirely. Hook the libcuda driver API (`cuLaunchKernel`, `cuLaunchKernelEx`, `cuGraphLaunch`) or use CUPTI, which sees both runtime and driver calls.
- Raw driver-API uprobes give a CUfunction handle, not a name. Naming needs extra tracking (module/function load hooks or fatbin parsing). CUPTI provides names directly.
- Alternatives:
  - CUPTI via `CUDA_INJECTION64_PATH`: the industry default, but it needs an env var at process start and has a single-subscriber limit.
  - `LD_PRELOAD` shims: same deployment constraint as CUPTI injection, no completion data, and they break with static linking.
  - Raw uprobes: truly zero-config, but blind to graphs and completion.
  - A hybrid is best: driver-API uprobes as the zero-config fallback, upgraded to CUPTI/USDT when the shim is present.

### Gaps
- No published per-hit uprobe numbers on arm64 (Grace/GH200) after the 2024–2025 work. NOP emulation on ARM64 was listed as pending work in late 2024.
- Unverified: the exact mainline version that first shipped the x86 uprobe optimization (6.18 per perf-core pull and stable mirror; not confirmed from a mainline changelog).

## 6. Is "no code changes" realistic? Privileges, kernels, and platforms

### Takeaway
"No code changes" is true. "No changes" is false:
- The GPU/CUDA part needs `CUDA_INJECTION64_PATH`, and optionally `NVTX_INJECTION64_PATH`, in the environment at process start.
- The eBPF agent needs root or privileged mode with host PID, or at least CAP_BPF + CAP_PERFMON plus ptrace/proc-mem access.
- It needs Linux ≥ 5.10, and 6.6+ for multi-uprobe efficiency.

Bare-metal Slurm and self-managed Kubernetes (GKE Standard/EKS node groups/CoreWeave-style) are feasible. GKE Autopilot needs an allowlist. Container-only GPU clouds that forbid privileged pods cannot run the eBPF layer at all.

### Cited Findings
- `CUDA_INJECTION64_PATH` is required for the Polar Signals, zymtrace and OTel RFC designs:
  - "the producer can only be loaded when a process starts". The OTel RFC puts "how those libraries get loaded into applications, for example through an environment variable or a Kubernetes webhook" out of scope. — [OTel PR #2065](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/pull/2065)
  - CUPTI "typically still needs to be present at CUDA context creation". — [OTel issue #1813](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/issues/1813)
  - zymtrace can enable profiling "from the UI with agent rules, or by setting `CUDA_INJECTION64_PATH`". — [zymtrace GPU page](https://zymtrace-landing.pages.dev/solutions/gpu-profiling)
- Kernel requirements: the OTel profiler's minimum is Linux 5.10, and the GPU RFC adds nothing beyond that. — [OTel README](https://github.com/open-telemetry/opentelemetry-ebpf-profiler), [OTel PR #2065](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/pull/2065) Parca's single-program multi-probe mode needs "usually 6.6 kernels and above". — [Polar Signals blog](https://www.polarsignals.com/blog/posts/2025/10/22/gpu-profiling)
- Privileges:
  - Pyroscope eBPF must run "as root and inside the host PID namespace". — [Grafana Alloy pyroscope.ebpf](https://grafana.com/docs/alloy/next/reference/components/pyroscope/pyroscope.ebpf/)
  - Since Linux 5.6, CAP_BPF + CAP_PERFMON allow eBPF tracing that can "read memory of all processes". — [kubernetes-security-discuss](https://groups.google.com/g/kubernetes-security-discuss/c/RKXgcV-QUt4)
  - Unprivileged pods need relaxed pod security or privileged pods to mount bpffs. — [Red Hat Emerging Tech](https://next.redhat.com/2023/07/18/using-ebpf-in-unprivileged-pods)
  - DCGM profiling counters require administrator privileges since driver 418.43. — [DCGM profiling docs](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/profiling.html)
  - Datadog's fine-grained GPU metrics need system-probe and privileged mode. — [Datadog GPU reference architecture](https://www.datadoghq.com/architecture/gpu-monitoring/)
- GKE Autopilot: privileged workloads are admitted only via partner allowlists or, for eligible customers, customer-owned allowlists. The allowlist pins exact image digests, so upgrades require allowlist updates (Speedscale doc via search). Examples are the eBPF sensors of groundcover and Orca. — [GKE: about Autopilot privileged workloads](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/about-autopilot-privileged-workloads), [GKE: allowlists](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/autopilot-privileged-allowlists)
- Security model of injection: "The profiler places its uprobe in every process that loads a library with the `otel_gpu_v1:event` probe… A process cannot opt out other than by not loading such a library." "The producer runs inside the application, with its permissions, and needs no more." — [OTel PR #2065](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/pull/2065)
- SysOM-AI needs no training-code changes; only the env var `SYSOM_SOCK_PATH` must be set. — [SysOM-AI](https://arxiv.org/html/2603.29235)

### Inferences
- Slurm/bare metal: run the agent as a root systemd service. Inject `CUDA_INJECTION64_PATH` cluster-wide, for example through a Slurm TaskProlog or job-environment default, or via the container runtime. This is the easiest target.
- Kubernetes (self-managed, GKE Standard, EKS managed/self-managed node groups, CoreWeave-style bare-metal K8s): use a privileged DaemonSet plus a mutating admission webhook or an NVIDIA Container Toolkit/CDI edit that adds the env var and mounts the shim into GPU pods.
- GKE Autopilot needs the allowlist route.
- RunPod-style container platforms where tenants do not control the node: the eBPF layer is infeasible. A degraded mode is the in-process CUPTI shim plus an unprivileged in-container sidecar, using py-spy-style `process_vm_readv` within the same PID namespace and DCGM/NVML where exposed.
- Non-obvious: injecting the env var at the container-runtime level (CDI `containerEdits.env`) gives near-universal coverage without touching job specs. The OTel RFC's semaphore design means the dormant shim costs about 0.1–1.4% until an agent attaches.

### Gaps
- No primary sources found on RunPod, Lambda or CoreWeave policies for privileged pods/eBPF, or on EKS Fargate. Treat the platform statements above as inference.
- The CDI env-injection approach is not documented by any of the profiler vendors.

## 7. DCGM: utilisation, power, Xid, interconnect counters, and the "100% utilisation while spinning in NCCL" problem

### Takeaway
DCGM covers utilisation, power, Xid and NVLink/PCIe bytes, keyed by GPU (UUID available). But dcgm-exporter defaults to a 30 s interval and exposes Xid as a "last value" gauge, which is too coarse for a black box. NVML/DCGM "GPU utilisation" means "a kernel was resident" over a 1/6–1 s window, so a spinning NCCL kernel reads ~100%.

The discriminators are the profiling (DCP) metrics. A hung collective shows:
- GPU_UTIL ≈ 100%.
- Low SM_ACTIVE: only the NCCL CTAs' SMs.
- TENSOR_ACTIVE ≈ 0, DRAM_ACTIVE ≈ 0.
- NVLink/PCIe TX/RX ≈ 0 (no progress).
- Power sagging toward idle.

These should be sampled at about 1 s, with awareness of multiplexing and of conflicts with Nsight.

### Cited Findings
- dcgm-exporter defaults:
  - `every: 30s  # --collect-interval / -c`. — [dcgm-exporter config.yaml](https://github.com/NVIDIA/dcgm-exporter/blob/main/etc/config.yaml)
  - The default counters include `DCGM_FI_DEV_GPU_UTIL_RATIO` ("the sample period varies depending on the product"), `DCGM_FI_DEV_BOARD_POWER_WATTS`, `DCGM_FI_DEV_GPU_ENERGY_JOULES_TOTAL`, `DCGM_FI_DEV_PCIE_REPLAY_TOTAL`, the FB memory fields and `DCGM_FI_DEV_XID_ERROR` ("Value of the last XID error encountered").
  - `DCGM_EXP_XID_ERRORS_COUNT/TOTAL`, `DCGM_EXP_GPU_HEALTH_STATUS`, `DCGM_EXP_P2P_STATUS` (NVLink P2P per peer link), the fabric-health fields and the ECC/retired-page fields are commented out (off) by default.
  — [dcgm-exporter default-counters.csv](https://github.com/NVIDIA/dcgm-exporter/blob/main/etc/default-counters.csv)
- DCGM profiling metric definitions (field IDs): — [DCGM profiling docs](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/profiling.html)
  - 1001 GR engine activity: "fraction of time any portion of the graphics or compute engines were active".
  - 1002 SM activity: "fraction of time at least one warp was active on a multiprocessor, averaged over all multiprocessors".
  - 1003 SM occupancy.
  - 1004 tensor pipe activity.
  - 1005 DRAM activity.
  - 1006–1008 FP64/FP32/FP16 pipe activity.
  - 1009/1010 PCIe TX/RX bytes.
  - 1011/1012 NVLink TX/RX bytes.
- Caveats on the profiling metrics: — [DCGM profiling docs](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/profiling.html)
  - Metrics are interval averages, and examples use 1000 ms.
  - "A side-effect of multiplexing is that collection at higher frequencies will result in zeroes returned".
  - SM active ≥ 0.8 is "necessary, but not sufficient".
  - Warps waiting on memory count as "active".
  - Supported on datacenter GPUs from Volta.
- NVML `nvmlUtilization_t.gpu`: percent of time over the past sample period during which one or more kernels was executing. The period is between 1 s and 1/6 s depending on product. (Search snippet of the NVML reference; PyTorch's `torch.cuda.utilization` docs repeat it.) — [NVML API reference](https://docs.nvidia.com/deploy/nvml-api/api/structnvmlUtilization__t.html), [PyTorch docs](https://docs.pytorch.org/1.12/generated/torch.cuda.utilization.html)
- Practitioner reports of hung or waiting NCCL collectives showing ~100% GPU utilisation:
  - A PyTorch forum thread: "Allreduce takes 100% gpu utilization if it is getting…". — [PyTorch forum](https://discuss.pytorch.org/t/allreduce-takes-100-gpu-utilization-if-it-is-getting/146871)
  - An NVIDIA forum report of nccl-tests `sendrecv_perf` hanging with "Volatile GPU-Util: 100%". — [NVIDIA forum](https://forums.developer.nvidia.com/t/sendrecv-perf-nccl-tests-the-process-needs-to-be-terminated-manually-volatile-gpu-util-100/322743)
  - A community case study notes "below-average power draw with near 100% GPU utilization" before an NCCL timeout. — [adhdecode case study](https://adhdecode.com/ai-infrastructure/real-incident-case-studies/nccl-timeout-cascading-failure/)
- The OTel RFC proposes GPU samples carrying `hw.id` = GPU UUID, "which identifies a GPU in the `hw.gpu.*` metrics too", enabling a join between stacks and metrics. — [OTel PR #2065](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/pull/2065)

### Inferences
- Signature of a hung collective (inferred from the definitions, not from a published NVIDIA statement):
  - GPU_UTIL/GR_ENGINE ≈ 1.0, because a kernel is resident.
  - SM_ACTIVE ≈ the fraction of SMs hosting NCCL CTAs (one CTA per channel, so typically well under 0.5 on H100-class parts).
  - SM_OCCUPANCY low.
  - TENSOR/FP pipes ≈ 0, DRAM_ACTIVE ≈ 0.
  - NVLINK/PCIe TX/RX ≈ 0, which is the key "no progress" signal.
  - Power drifting toward idle.
- Real compute shows high TENSOR_ACTIVE and DRAM_ACTIVE. A slow but progressing collective shows non-zero NVLink/PCIe/IB bytes.
- Spinning on the CPU side, such as `cudaStreamSynchronize` busy-wait, shows up in CPU stacks, not DCGM.
- For a black box, run DCGM field watches at 1 s for the DCP group (GR_ENGINE, SM_ACTIVE, TENSOR, DRAM, NVLink/PCIe bytes) plus power. Subscribe to Xid as events, through DCGM policy/health watches or NVML events plus `dmesg` `NVRM: Xid`, rather than polling the "last XID" gauge.
- InfiniBand/RoCE NIC counters are not DCGM fields; they come from `/sys/class/infiniband/*/ports/*/counters`. Read them directly, keyed by the NIC↔GPU topology.
- DCGM DCP counters are host-engine-wide and conflict with Nsight. The agent must tolerate `BLANK` values when a user pauses DCGM for Nsight.

### Gaps
- No primary NVIDIA document explicitly confirming SM_ACTIVE values for a spin-waiting NCCL kernel.
- A third-party claim that an 8×H100 NCCL-heavy workload shows ~100% utilisation with ~10–20% SM activity could not be verified; the pages returned 403 or were unreachable.
- DCGM's minimum supported update interval for DCP fields was not stated in the fetched docs.

## 8. Existing projects combining eBPF stack sampling, GPU correlation and cross-rank comparison (hangs vs flame graphs)

### Takeaway
The closest existing system is Alibaba's SysOM-AI (arXiv, Mar 2026). It uses:
- eBPF CPU and Python stacks.
- A `cuLaunchKernelEx` uprobe.
- NCCL uprobes with version-specific struct offsets.
- Per-communication-group cross-rank statistics (μ+2σ) on 80k+ GPUs.

It targets stragglers and slowdowns, not hangs, and its code release is not stated. Other work (eACGM, a host-side telemetry paper, Ingero) is smaller-scale, single-node or vendor material. No OSS project found combines eBPF stacks, GPU in-flight kernel state and per-rank diffing specifically for hang diagnosis.

### Cited Findings
- SysOM-AI (Alibaba Group and UC Santa Cruz): — [SysOM-AI, arXiv 2603.29235](https://arxiv.org/html/2603.29235)
  - CPU stacks via eBPF perf_event at 10–999 Hz (default 99 Hz), aggregated in-kernel and drained every 5 s. CPython 3.10+ frames are walked in eBPF.
  - GPU launch via a `cuLaunchKernelEx` uprobe, with no CUPTI and no GPU-side timing.
  - NCCL via uprobes on `ncclAllReduce` and similar, with `ncclComm` layouts pre-parsed for NCCL 2.14–2.21/ACCL. Collectives are matched across ranks by temporal overlap.
  - Cross-rank analysis: CPU "waterline" per communication group over W=100 iterations with a mean+2σ flag, a straggler flag on NCCL entry time, and a layered GPU→CPU→OS diff.
  - Overhead: −0.33% throughput at the 10% sampling default and −1.72% at 100% (2×A100, Llama-3.2-1B; only a 2-GPU test).
  - Scale: more than 80,000 GPUs on 10,000+ nodes, ~400 TiB/day, 2,649 diagnostic events in six months.
  - Stated limitations: off-CPU blocking is not captured, no GPU-side stacks, version-specific NCCL layouts. The paper does not explicitly address hangs.
- eACGM uses eBPF plus libnvml across the CUDA, Python, PyTorch, NCCL and GPU layers, instruments NCCL APIs for latency and message size, and was tested in multi-node training. — [eACGM, arXiv 2506.02007](https://arxiv.org/html/2506.02007v1)
- A host-side telemetry paper proposes per-node eBPF agents feeding a central correlation engine for collective stragglers, with multi-node validation left as "future work". — [arXiv 2510.16946](https://arxiv.org/pdf/2510.16946)
- Ingero (vendor blog posts) describes per-host eBPF agents with a cross-rank SQL query that found a straggler across 4 GPU nodes. These are product demos, not peer-reviewed. — [Ingero on dev.to](https://dev.to/ingero/a-cluster-stall-looks-healthy-on-every-host-the-cause-is-in-the-pattern-across-hosts-hp8)
- GPU-side eBPF (eGPU, bpftime GPU attach) exists as research or experimental work. — [eGPU, HCDS'25](https://camps.aptaracorp.com/ACM_PMS/PMS/ACM/HCDS25/10/13a8f7c0-0a7e-11f0-ada9-16bb50361d1f/OUT/hcds25-10.html), [eunomia blog](https://dev.to/yunwei37/the-gpu-observability-gap-why-we-need-ebpf-on-gpus-26jh)

### Inferences
- SysOM-AI validates the architecture at a scale larger than the target (per-node eBPF agents, central cross-rank correlation, NCCL uprobes on stripped binaries). Its off-CPU blind spot and lack of hang handling are exactly where a hang tool must differ.
- Its 5%/70%/95% frame-accuracy result argues for central (off-node) symbolization.
- PyTorch Flight Recorder and the NCCL profiler plugin are in-process alternatives for collective-level state. They are covered by other research streams; the OTel RFC lists an NCCL plugin as future work.

### Gaps
- SysOM-AI's code availability is unknown.
- Found nothing published that uses eBPF to find which rank never entered or never completed a collective in a hang. That is likely a genuine whitespace.

## 9. Verdict: is the proposed data-collection layer feasible, what is off-the-shelf, what must be built?

### Takeaway
The layer is feasible, and most of the hard collectors exist as Apache-2.0 code. The proposal is wrong in three specifics:
1. Python 3.15 frame pointers are not what makes eBPF Python stacks cheap; interpreter walking and `.eh_frame` already do it.
2. Raw "uprobes on libcuda" are the weaker way to link CUDA launches to Python lines. Every serious implementation uses CUPTI injection plus USDT plus eBPF. Raw uprobes miss CUDA-graph kernels and GPU completion, and libcudart-only hooks miss NCCL.
3. "No code changes" is true, but an env var at process start, a privileged node agent and DCGM are required. Platforms that forbid privileged pods are out.

What must be built is the black-box layer itself: a time-ordered ring buffer, an in-flight kernel ledger, off-CPU/all-thread snapshots, the hang trigger and the cross-rank diff.

### Cited Findings
- Python and native stacks: off-the-shelf in the OTel eBPF profiler (Python 3.6–3.15, `.eh_frame` native unwinding, ≤1% CPU / 250 MB, Linux ≥ 5.10). — [OTel README](https://github.com/open-telemetry/opentelemetry-ebpf-profiler), [python.go](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/blob/main/interpreter/python/python.go)
- CUDA launches linked to stacks: off-the-shelf in parca-agent and parcagpu (Apache-2.0). An upstream OTel design exists with measured overheads of 1.7–3.6% attached and 0–1.4% dormant. — [Polar Signals blog](https://www.polarsignals.com/blog/posts/2025/10/22/gpu-profiling), [OTel PR #2065](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/pull/2065)
- DCGM collection is off-the-shelf (dcgm-exporter), but the 30 s default and the last-value Xid gauge need reconfiguring. — [dcgm-exporter config.yaml](https://github.com/NVIDIA/dcgm-exporter/blob/main/etc/config.yaml), [default-counters.csv](https://github.com/NVIDIA/dcgm-exporter/blob/main/etc/default-counters.csv)
- Production-scale precedent for cross-rank eBPF diagnosis: SysOM-AI at 80k+ GPUs. — [SysOM-AI](https://arxiv.org/html/2603.29235)

### Inferences
- Status of each element of the proposed layer:

| Proposed element | Status | Notes |
| --- | --- | --- |
| Python and native stacks via eBPF | Reuse (OTel/Parca) | Feasible today. Drop the 3.15 rationale. Add off-CPU (`off_cpu.ebpf.c` exists) and on-trigger all-thread dumps, since hung ranks are usually blocked or spinning in sync calls. |
| CUDA calls and kernel launches linked to the Python line | Reuse parcagpu, or follow the OTel `otel_gpu_v1` contract | Use CUPTI injection rather than raw uprobes. Keep driver-API uprobes (`cuLaunchKernel(Ex)`, `cuGraphLaunch`) as a zero-config fallback. |
| DCGM utilisation, power, Xid by GPU UUID | Reuse dcgm-exporter/DCGM API | Re-tune to 1 s, enable DCP fields, make Xid event-driven, add IB sysfs counters. |
| Rolling 1–5 min buffer | Build | Existing tools aggregate into 5–10 s profiles. A black box needs raw, time-stamped events (launch/complete per stream, per-thread stack snapshots, metrics) in a bounded per-node ring, frozen and uploaded on trigger. |
| "No code changes" | Mostly true | Needs an env var (webhook, CDI or Slurm prolog), a privileged DaemonSet or systemd agent, and kernel ≥ 5.10 (6.6+ preferred). Not possible on non-privileged container clouds. |

- Budget per node (8 GPUs), inferred:
  - Stack sampler ≤ 1% CPU.
  - GPU producer and profiler about 1–4% step time at default sampling. Reduce this for always-on use by lowering the stack-sampling rate and recording unsampled launch metadata without stacks.
  - DCGM negligible.
  - Memory around 0.3–0.6 GB.
  - These figures come from the OTel README, the OTel RFC and the zymtrace resource guide. They are acceptable for an always-on black box only with aggressive launch-stack sampling.

### Gaps
- No public measurement of any of these stacks at 1,000+ ranks for hang scenarios specifically.
- No data on CUPTI shim overhead with NCCL-heavy, CUDA-graph-heavy (Megatron/torch.compile) training at H100/B200 launch rates.

## 10. Implications and opportunities for a hang-diagnosis tool

### Takeaway
Reuse the OTel-lineage eBPF unwinder, the CUPTI/USDT producer pattern and DCGM. Spend the build effort on hang-specific state: what each rank is blocked on, which kernel is in flight on which stream, and how ranks differ. Profilers are throughput-oriented, and a hang is a state problem, not a time-distribution problem.

### Cited Findings
- CUPTI activity records report work "the GPU finished". A persistent or hung kernel is "a single `KERNEL` event when it ends". Launches are sampled at 200/s per process by default, and an unsampled call "fires nothing". — [OTel PR #2065](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/pull/2065)
- The OTel producer exports a GPU-UUID table as a dynamic symbol that the profiler "reads… from the process's memory when it attaches". The producer reports nothing until a profiler raises the USDT semaphore. — [OTel PR #2065](https://github.com/open-telemetry/opentelemetry-ebpf-profiler/pull/2065)
- SysOM-AI's on-CPU sampling does not capture off-CPU blocking. — [SysOM-AI](https://arxiv.org/html/2603.29235)
- Production NCCL lacks debug symbols, so layouts must be parsed per version. — [SysOM-AI](https://arxiv.org/html/2603.29235)
- NCCL links cudart statically by default. — [NVIDIA/nccl src/Makefile](https://github.com/NVIDIA/nccl/blob/master/src/Makefile)
- PC sampling buckets warps by PC and stall reason, with no stacks or timestamps. — [Polar Signals PC sampling](https://www.polarsignals.com/blog/posts/2026/06/10/nvidia-cuda-pc-sampling)

### Inferences
1. **What to reuse:**
   - The OTel eBPF profiler (or the Parca fork) as the stack engine, Apache-2.0.
   - parcagpu, or a producer written to the `otel_gpu_v1` contract, so that later upstream tooling interoperates.
   - DCGM via the host engine API rather than scraping the exporter.
   - Do not write a new Python unwinder.
2. **Build an in-flight kernel ledger, not a kernel-time profile.** Hangs show up as launches that never complete. CUPTI only reports completions, and profilers sample launches. Have the in-process producer keep an unsampled, lock-free per-stream ring of the last N launches (correlation ID, kernel name, stream, graph ID, launch timestamp, completed flag), with a stack captured only for sampled launches and for all NCCL/collective launches.
   - Export the ring as a dynamic symbol, like the OTel GPU table. The node agent then reads it from `/proc/<pid>/mem` on trigger, at zero steady-state eBPF cost.
   - At trigger time, the ring answers "which kernel, on which stream, launched from which Python line, has been running for how long" on every rank.
3. **Snapshot all threads on trigger, including off-CPU.** On-CPU sampling at 19–99 Hz is nearly blind to a rank blocked in a futex, poll or `cudaStreamSynchronize` yield. On trigger (DCGM no-progress signature, a step-time watchdog or an NCCL timeout approaching), take a full all-thread Python and native dump per rank via the same eBPF unwinder or `process_vm_readv`, plus off-CPU wait reasons. Then diff across ranks.
4. **Cross-rank diff primitive:** for each communication group, compare the last collective entered (sequence/op count from Flight Recorder, the NCCL profiler plugin or NCCL uprobes), the in-flight kernel names, and the top Python frame. The odd one out, whether a rank not in the collective or a different collective, is the root-cause candidate. SysOM-AI's μ+2σ statistic suits stragglers; hangs need categorical "who differs" logic.
5. **Hang signature from DCGM without any injection:** GPU_UTIL ≈ 1, low SM_ACTIVE, TENSOR ≈ 0, NVLink/PCIe/IB bytes ≈ 0 and power sag, sustained for more than N seconds on all ranks of a group. That is a cheap, zero-config trigger. A rank that shows a different pattern (compute active, or GPU idle) is the suspect.
6. **Hook the right layer:** if using raw uprobes, attach to libcuda's driver API (`cuLaunchKernel`, `cuLaunchKernelEx`, `cuGraphLaunch`), not libcudart's `cudaLaunchKernel`. NCCL (static cudart) and graph replays bypass libcudart.
7. **PC sampling as a hang-time forensic (novel):** a short PC-sampling burst on a hung GPU would show where the NCCL kernel's warps are spinning (PC and stall reason). Mapped to NCCL primitives via cubin disassembly, as Parca does, that could tell send-wait from recv-wait or a specific protocol step. This is unexplored for hangs and depends on the CUPTI shim being loaded from process start.
8. **Mind CUPTI exclusivity and DCGM/Nsight conflicts:** offer a mode that yields CUPTI to Kineto when users profile, and tolerate DCGM `BLANK` values during Nsight sessions.
9. **Deployment strategy:** inject the shim at the runtime level (CDI env/mount, a webhook or a Slurm prolog) so it is always present but dormant. Run the privileged agent as a DaemonSet or systemd service. Provide a degraded unprivileged mode (in-process shim ring plus a same-namespace sidecar reader plus NVML) for platforms that forbid eBPF.
10. **Symbolization off-node:** given SysOM-AI's 70% vs 95% frame accuracy (hybrid vs centralized symbolization), ship raw addresses and build IDs and symbolize centrally. This also keeps the per-node agent small.

### Gaps
- Unverified: whether reading a shim's in-memory ring post-hoc is robust when the process is wedged inside the driver (it should be, since only memory reads are needed, but this is untested).
- Unverified: whether CUPTI PC sampling can be enabled on a context whose kernels are already hung.
