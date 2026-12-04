# GPU-side and communication-library-side introspection of a hung collective (NCCL, PyTorch ProcessGroupNCCL), and validation of three proposal claims

Research date: 19 Nov 2026. Versions checked: PyTorch main and v2.10.0 through v2.15.0 (latest release, 28 Oct 2026); NCCL v2.32.6-1 (9 Nov 2026) source and the 2.32.3 release-notes PDF; nvidia-resiliency-ext (NVRx) main (18 Nov 2026) with tags v0.5.0 to v0.8.0; bpftime master (18 Nov 2026).

Many findings below come from reading source code directly, because the docs lag the code. When a fact comes from source, the citation links to the file.

---

## Q1. PyTorch Flight Recorder (FR) and the torch.distributed.debug server: what they expose, how to trigger them, overhead, limits

### Takeaway
Flight Recorder is a per-rank CPU-side ring buffer, 2,000 entries by default, kept by ProcessGroupNCCL. Each entry records per-process-group sequence IDs, op type, sizes and dtypes, a state (scheduled, started, completed) and call stacks. It is dumped on watchdog timeout (dump-on-timeout now defaults to on in source), when another rank broadcasts a signal over TCPStore, when someone writes to a named pipe, through the Python API, or over HTTP. Since PyTorch 2.10 (Jan 2026), an experimental `torch.distributed.debug` HTTP server does exist. It fans out from rank 0 to per-rank C++ worker servers and gathers stacks, py-spy dumps, FR traces, profiler captures, wait counters and TCPStore contents from all ranks of a live job. FR is not a live cross-rank progress feed, though. It is a per-rank buffer that someone must pull or dump. It sees only collectives that the CPU enqueued. Without `TORCH_NCCL_ENABLE_TIMING=1` it cannot tell "scheduled" from "started".

### Cited Findings
**What FR is and what each entry records**
- FR is "a per-rank, CPU-side ring buffer, shared globally across all process groups". It records the collective type, state, input/output dtype and size, and the CPU call stack *from which the collective was scheduled* (Python and C++). "Collectives go through 4 states: not scheduled (a.k.a. missing) → scheduled (from CPU) → started (on GPU) → completed (on GPU)". Collectives are indexed by "a sequence ID that is monotonically increasing within each process group". — [PyTorch blog, "Flight Recorder: A New Lens for Understanding NCCL Watchdog Timeouts" (updated 2026-03-26)](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/)
- Dump format: top level `version` (format "2.5"), `pg_config` (name, desc, ranks) and `pg_status` (last enqueued/started/completed collective IDs per PG). Per entry: `frames`, `record_id`, `pg_id`, `process_group`, `collective_seq_id`, `p2p_seq_id`, `op_id`, `profiling_name`, `time_created_ns`, `input_sizes/dtypes`, `output_sizes/dtypes`, `state`, `time_discovered_started_ns`, `time_discovered_completed_ns`, `retired`, `timeout_ms`, `is_p2p`. Requires PyTorch ≥2.5. — [PyTorch Flight Recorder tutorial](https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html)
- "Started" is detected only if a start CUDA event exists: `update_state()` queries `r.start_` only when non-null. — [FlightRecorderDetail.hpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/FlightRecorderDetail.hpp). The start event is created only when `enableTiming` is set (`ncclStartEvent_ = enableTiming ? ... : nullptr`). `enableTiming_` defaults to `TORCH_NCCL_ENABLE_TIMING` (default false) OR desync-debug. — [ProcessGroupNCCL.cpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp)
- The source comment on `TORCH_NCCL_ENABLE_TIMING` warns that turning it on "can increase chances of a watchdog hang due to performing a CUDA event query which eventually calls cudaEventElapsedTime()". — [ProcessGroupNCCL.hpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp). The tutorial says timing "may incur some CPU overhead". — [tutorial](https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html)

**Environment variables (current source unless noted)**
- `TORCH_FR_BUFFER_SIZE` (alias `TORCH_NCCL_TRACE_BUFFER_SIZE`): ring-buffer entries, default 2000, 0 disables. `TORCH_FR_CPP_STACK` (alias `TORCH_NCCL_TRACE_CPP_STACK`): default false. — [FlightRecorder.hpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/FlightRecorder.hpp)
- `TORCH_FR_DUMP_TEMP_FILE` (alias `TORCH_NCCL_DEBUG_INFO_TEMP_FILE`): dump path prefix, default `/tmp/nccl_trace_rank_`. — [FlightRecorder.cpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/FlightRecorder.cpp); [tutorial](https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html)
- `TORCH_NCCL_DUMP_ON_TIMEOUT` (alias `TORCH_FR_DUMP_ON_TIMEOUT`): the heartbeat monitor reads it as `getCvarBool(TORCH_NCCL_DUMP_ON_TIMEOUT, true)`, so it **defaults to true in current source**. It "must be set together with TORCH_NCCL_ENABLE_MONITORING=1 and TORCH_NCCL_TRACE_BUFFER_SIZE > 0". — [ProcessGroupNCCL.cpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp), [ProcessGroupNCCL.hpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp). **Conflict:** the tutorial still says "Default `false`". — [tutorial](https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html)
- Heartbeat-monitor knobs: `TORCH_NCCL_ENABLE_MONITORING` (default true), `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC` (default 480 s, "8 Mins"; aborts the process if the watchdog thread stops heart-beating), `TORCH_NCCL_WAIT_TIMEOUT_DUMP_MILSEC` (default 15 s of extra time to finish a dump), `TORCH_NCCL_COORD_CHECK_MILSEC` (default 1000 ms TCPStore poll for a remote dump signal), `TORCH_NCCL_LOG_CPP_STACK_ON_UNCLEAN_SHUTDOWN` (default true), `TORCH_NCCL_PROPAGATE_ERROR`, `TORCH_NCCL_EXTRA_DUMP_ON_EXEC`, `TORCH_INCLUDE_STACK_TRACE` (default true), `TORCH_INCLUDE_ONLY_ACTIVE` (default false). — [ProcessGroupNCCL.cpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp), [ProcessGroupNCCL.hpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp), [FlightRecorder.hpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/FlightRecorder.hpp)
- `TORCH_SYMBOLIZE_MODE`: `dladdr`, `addr2line` (default) or `fast` (experimental, faster). — [tutorial](https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html)
- The default collective timeout is 10 minutes per the PyTorch blog. — [blog](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/)

**How dumps are triggered**
1. **Local timeout or exception.** The watchdog sets `shouldDump_` and the monitor thread dumps. — [ProcessGroupNCCL.cpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp)
2. **Remote signal.** The first rank to time out writes a dump key containing its rank ID to the TCPStore. Every rank's default-PG monitor thread polls the key (every `TORCH_NCCL_COORD_CHECK_MILSEC`) and dumps when it sees it ("Observed flight recorder dump signal from another rank via TCPStore"). — [ProcessGroupNCCL.cpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp). This side channel is what gives a "near 100% Flight Recorder full dump rate" at Meta. — [blog](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/)
3. **On demand by named pipe.** Set `TORCH_NCCL_DEBUG_INFO_PIPE_FILE=<stem>`. The global PG then creates the FIFO `<stem><rank>.pipe` with `mkfifo` and logs "write to it to trigger NCCL Debug Dump". Requires trace buffer > 0. — [ProcessGroupNCCL.hpp `struct DumpPipe`](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp). The blog confirms "manually trigger a dump ... by writing to a pipe file ... or through HTTP request". — [blog](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/)
4. **Python API.** `torch._C._distributed_c10d._dump_nccl_trace(includeCollectives, includeStackTraces, onlyActive)` returns a pickle. A JSON variant (`dump_nccl_trace_json`) also exists. — [tutorial](https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html); [ProcessGroupNCCL.cpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp)
5. **HTTP worker handlers.** Each rank's C++ `WorkerServer` registers `fr_trace_json`, `fr_dump_file`, `pyspy_dump` (shells out to `py-spy dump`), `wait_counter_values` and `ping`. — [control_plane/Handlers.cpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/control_plane/Handlers.cpp)
6. **Custom sinks.** Subclass `c10d::DebugInfoWriter` and call `registerWriter`. — [tutorial](https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html)
- No dedicated Unix signal (for example SIGUSR1) for FR dumps appears in the tutorial or the code paths reviewed. The pipe and HTTP are the on-demand paths. — [tutorial](https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html)

**The analyzer (fr_trace / torchfrtrace)**
- Usage: `torchfrtrace <dir> [-o out]`, with `--selected-ranks`, `--pg-filters` and `-j` for raw output. It needs `tabulate`. — [tutorial](https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html). The code now lives under `torch/distributed/flight_recorder/` (builder, loader, types, utils).
- Mismatch taxonomy (`MatchState`): `FULLY_MATCHED`, `COLLECTIVE_TYPE_MISMATCH`, `SIZE_OR_SYNTAX_MISMATCH`, `COLLECTIVE_STATE_MISMATCH` ("one finished while another just started or scheduled"), `COLLECTIVE_DTYPE_MISMATCH` and `UNDECIDED` ("e.g., we might need to check all ranks for alltoall_base"). `MatchInfo` carries a `culprit` field. — [torch/distributed/flight_recorder/components/types.py](https://github.com/pytorch/pytorch/blob/main/torch/distributed/flight_recorder/components/types.py)
- The analyzer "enumerates all NCCL collective mismatches, outputting the participating ranks ..., collective metadata, and the collective call stack for one representative participating rank". Meta built a cross-rank grid visualization on top of it (proof-of-concept PR #166095). — [blog](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/)
- How the blog maps root causes to signatures. CPU stuck: *missing rank* or *state mismatch*. CPU divergence: missing rank, or a type, call-stack or dtype mismatch. GPU hang: missing rank or state mismatch. Bad arguments: dtype or size mismatch. Network: may show *no* mismatch (all collectives `started`) or a state mismatch. — [blog](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/)

**Field statistics and overhead at Meta**
- "Almost all NCCL watchdog timeout errors are caused by collective desync (i.e., mismatch), not collective slowness/hang". CPU-side issues are ">60% across all training frameworks". Network or hardware issues account for "between 20-30%". "The rank that first raises the NCCL watchdog timeout is rarely the culprit". — [blog](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/)
- "Within Meta's fleet, FR dump on timeout is enabled for all jobs across most training stacks. The minor overhead ... is outweighed by the value". No percentage is given. Meta prefers offline post-timeout analysis to real-time cross-rank coordination, because "historical experience with tools like desync-debug ... showed performance regressions and scaling issues". — [blog](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/)
- The blog also notes: "FR needs to be coupled with a similar distributed visualization of CPU main thread call stacks ... PyTorch does not currently provide any diagnostic tools for this ... could be collected using OSS tools like py-spy". — [blog](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/). The debug server below now partly fills this gap.

**torch.distributed.debug (verified to exist)**
- `start_debug_server(port=25999, worker_port=0, start_method=None, dump_dir=None, dump_interval=60.0, enabled_dumps=None, handlers=None, fetch_timeout=60.0)`. Docstring: "HTTP frontend that allows for debugging slow and deadlocked distributed jobs across all ranks simultaneously. This collects data such as stack traces, FlightRecorder events, and performance profiles". "Experimental", "trusted network environments only", needs Jinja2 and aiohttp. Workers publish `rank{N}` → URL in the TCPStore, and rank 0 runs the frontend process. — [torch/distributed/debug/__init__.py](https://github.com/pytorch/pytorch/blob/main/torch/distributed/debug/__init__.py)
- Pages and handlers: `/stacks`, `/pyspy_dump`, `/fr_trace` (CPU), `/fr_trace_nccl`, JSON variants, `/fr_dump_file`, `/profile` (torch profiler for N seconds, `profile_all_threads=True`), `/wait_counters`, `/tcpstore`, TorchComms FR, `/torchcomms_health_check`, and `/c10d_health_check`. The last one, if any rank reports `healthy: false`, fetches FR dump files for the unhealthy backends from all ranks. — [_debug_handlers.py](https://github.com/pytorch/pytorch/blob/main/torch/distributed/debug/_debug_handlers.py), [_handlers.py](https://github.com/pytorch/pytorch/blob/main/torch/distributed/debug/_handlers.py)
- Version history. First landed 2025-11-18 (PR #167395). Present in **v2.10.0** (released 2026-01-21) with stacks, py-spy, FR CPU/NCCL, profiler, wait counters and TCPStore pages. Switched to aiohttp "to scale to 100k workers" (PR #169096, Dec 2025). Periodic dumping (`dump_interval`) is in v2.11.0. Configurable worker `fetch_timeout` with partial data is in v2.12.0. TorchComms health check is in v2.13.0. c10d health check with automatic FR dump fetch is in v2.15.0 (PR #199092). — [GitHub commit history of torch/distributed/debug](https://github.com/pytorch/pytorch/commits/main/torch/distributed/debug/__init__.py); file presence checked per release tag; [releases](https://github.com/pytorch/pytorch/releases)
- The official docs describe it as letting you "inspect live distributed training jobs across all ranks from a single browser tab — collecting stack traces, flight-recorder events, NCCL traces, profiler captures, wait-counter metrics, and TCPStore contents without restarting or redeploying your job". It has a two-tier architecture: a frontend on rank 0 and a C++ WorkerServer per rank. The docs include a `verify_nccl2_flight_recorder.py` example that deliberately hangs a collective and checks that every rank writes an FR dump. — [docs/source/distributed.md](https://github.com/pytorch/pytorch/blob/main/docs/source/distributed.md)
- `HealthCheckHook` "reports aborted backends through the `/c10d_health_check` debug server endpoint". — [docs/source/distributed.md](https://github.com/pytorch/pytorch/blob/main/docs/source/distributed.md)

### Inferences
- FR's `collective_seq_id` is PyTorch's per-process-group enqueue counter. It is not NCCL's internal counter (see Q2). A tool that wants to join FR with NCCL-level data needs a mapping from PG to NCCL communicator, and from collective seq to NCCL per-function seqNumber.
- FR exposes collective-level progress across ranks only after aggregation, either pulled by HTTP or pipe, or dumped on timeout. Its default trigger is the watchdog timeout (10 min by default). A sub-timeout "progress stopped for N seconds" agent must poll (`fr_trace_json` per rank, or the debug server), or listen to a cheaper signal and then pull FR.
- The rank that never enqueued the collective ("missing rank", in other words CPU-side stuck) shows up in FR as a lower last-enqueued seq on that PG. This is the single most diagnostic FR field, because >60% of Meta's timeouts are CPU-side.
- Because "started" requires `TORCH_NCCL_ENABLE_TIMING`, which is off by default and carries a watchdog-hang risk, default FR data cannot tell "kernel queued behind a hung compute kernel" from "kernel running and spinning". A GPU-side signal is needed for that distinction (NCCL 2.32 progress counters, profiler KernelCh events, or DCGM).
- The FR watchdog and monitor are CPU threads inside the training process. If the process is wedged in a way that blocks them (GIL is not involved, but CUDA driver locks can be), or the CPU never reaches the collective, FR still records what was enqueued so far. Remote TCPStore signalling, the heartbeat monitor and the HTTP worker server are the mitigations.

### Gaps
- No quantified FR overhead (per-collective CPU ns, or % step time) was found in primary sources. Meta says only "minor overhead".
- Whether `/fr_trace_nccl` and the pipe dump still work when the CUDA driver lock is held by a hung call was not tested.
- Whether a dedicated documentation page exists for TORCH_NCCL_DEBUG_INFO_PIPE_FILE was not verified. It is confirmed in source and the blog.

---

## Q2. NCCL RAS, profiler plugin API, Inspector, debug env vars and fault-tolerance APIs (2.24 to 2.32)

### Takeaway
NCCL RAS (2.24+, on by default, port 28028) gives a true cross-rank, live, out-of-band view. It reports which processes are unreachable or dead, and per-communicator, per-collective-type **launch** counts, grouping ranks by count to flag outliers (for example "6 ranks have launched up to operation 6649"). Those counts are host-side enqueue counters, not GPU completions. NCCL 2.32 (Sept 2026) adds opt-in GPU-resident progress counters with a host DMA mirror specifically "for diagnosing stalled collective kernels", but I could not confirm that the RAS client prints them yet. The profiler plugin API (v1 in 2.23, now up to v8 headers) gives in-process event streams down to proxy-step granularity, with explicit wait states. Inspector (2.28+) reports only *completed* collectives. Fault-tolerance APIs: ncclCommAbort, ncclCommGetAsyncError, ncclCommShrink (2.27), ncclCommRevoke (2.28.7) and ncclCommGrow (2.29).

### Cited Findings
**RAS: what it reports and how**
- One RAS thread per process. The threads form a TCP overlay over the bootstrap/OOB interface with keep-alives. Crashed or hung processes are detected "when its RAS connections shut down or stop responding". Enabled by default (`NCCL_RAS_ENABLE`). Listens on localhost:28028 (`NCCL_RAS_ADDR`). — [NCCL RAS docs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html)
- Client: `ncclras` (`-h -p -v -t` with default 5 s timeout, `-f text|json` (2.28.7+), `-m` monitor (2.29+), `-D` diagnostics), or a plain text protocol (`echo verbose status | nc localhost 28028`). — [RAS docs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html)
- Output: a per-communicator-group table (Status `INIT`/`RUNNING`/`FINALIZE`; Errors `OK`/`MISMATCH`/`INCOMPLETE`; `NOCOMM` from 2.26). Example: "Communicator ranks have different collective operation counts / 26 ranks have launched up to operation 6650 / 6 ranks have launched up to operation 6649". Outliers get per-rank detail when they are ≤25% of ranks and ≤10 members (verbose: <50%, no size limit). — [RAS docs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html)
- Missing versus stuck. `INCOMPLETE` means data could not be collected from some processes (it names the process, node and GPU). After 60 s of failed reconnects a peer is marked `DEAD` ("1 job process is considered dead (unreachable via the RAS network) / Process 3487984 on node ... managing GPU 5"). For progress, the docs say rising counts are normal, and "if the counts stay the same across repeated queries, the communicator may be stuck". — [RAS docs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html)
- JSON (2.28.7+) has per-rank `host`, `pid`, `cuda_dev`, `nvml_dev`, `status` (`init_state`, `async_error`), `collective_counts` broken down per type (Broadcast/Reduce/AllGather/ReduceScatter/AllReduce, from 2.26), and `missing_ranks` with `unresponsive: true`. Monitor mode (2.29) streams events such as `PEER_DEAD`. In 2.31+, `CONTROL PROFILER_MASK <mask>` changes the profiler event mask job-wide at runtime with no restart. It applies only to work enqueued afterwards, and CUDA-graph-captured work keeps its capture-time mask. — [RAS docs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html)
- RAS Diagnostics (2.31): a readiness probe across ranks (GPU inventory, driver versions, volatile ECC, Xid/SXid, NVLink state, NCCL env, PCI via `rdma_topo check`, IOMMU, ATS). Runs on init with `NCCL_RUN_RAS_DIAGNOSTICS=1` or on demand with `ncclras -D`. The Xid scan reads only the active log file. — [RAS docs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html); [NCCL release notes PDF](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2323/pdf/NCCL-Release-Notes.pdf)
- Limitations in the docs: the first query on a large or troubled job can take several seconds. RAS "is a diagnostic aid"; root cause needs other tools. Diagnostics "do not exercise NCCL data paths". — [RAS docs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html)
- **What the RAS op counts actually measure.** RAS copies `ncclComm->seqNumber` into `collOpCounts` ([src/ras/collectives.cc](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/ras/collectives.cc)). `seqNumber[NCCL_NUM_FUNCTIONS]` is commented "Host-side collective sequence counters maintained by profiler support and also used by RAS; they are independent of GPU completed-work counters" ([src/include/comm.h](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/include/comm.h)). It is incremented per function type when a plan is launched ([src/plugin/profiler.cc](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/plugin/profiler.cc)).
- Release timeline from the NCCL release notes: "Added RAS subsystem and ncclras tool to allow for a report of the NCCL state in case of a hang" (2.24.3). Per-collective-type op counts and missing-rank details (2.26.2). RAS JSON plus `ncclCommRevoke` (2.28.7). "Realtime monitoring support in RAS, Prometheus output format for Inspector, and profiler support for CopyEngine (CE) based collectives" plus `ncclCommGrow` (2.29.2). RAS Diagnostics, `NCCL_RUN_DIAGNOSTICS=1` P2P checks, and Profiler V7 per-kernel initial_sync/compute/final_sync phases (2.31.2). **"Expanded RAS capability with GPU-resident progress counters and a watchdog DMA mirror for diagnosing stalled collective kernels"**, an ATTN log level, and NVLink/NIC/PCI/GDR/Xid diagnostics (2.32.3). — [NCCL Release Notes PDF (2.32.3 archive)](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2323/pdf/NCCL-Release-Notes.pdf)

**NCCL 2.32 GPU-resident progress counters (source-level detail)**
- Opt-in through `NCCL_PROGRESS_COUNTERS` (default 0): "enables GPU-resident NCCL progress counters when RAS is enabled". — [src/init.cc](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/init.cc)
- Layout `ncclProgressCountersBlock { completedWorkCount[NCCL_NUM_PROGRESS_COUNTERS]; completedTimeNs[...]; collOpActive[MAXCHANNELS]; }`. Each channel owns an active-slot bitmask. — [src/include/device.h](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/include/device.h). The kernel sets `collOpActive[channelId] = 1<<slot` when work starts, clears it on completion, and publishes completed counts. — [src/device/common.h](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/device/common.h)
- A per-GPU host thread copies the block from device to host with `cudaMemcpyAsync` on a side stream every `NCCL_PROGRESS_COUNTER_MONITOR_POLL_MS` (default 1000, minimum 50). It warns "counter DMA still pending ... progress-counter mirrors may be stale" after `NCCL_PROGRESS_COUNTER_MONITOR_STALE_MS` (default 5000), rate-limited by `..._STALE_WARN_SEC` (default 600). — [src/ras/progress_monitor.cc](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/ras/progress_monitor.cc)
- I found no reference to the host mirror in the RAS client code (`client_support.cc`), and the RAS user-guide page in the 2.32.6 tree does not document progress counters. — [src/ras/client_support.cc](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/ras/client_support.cc); [docs/userguide/source/troubleshooting/ras.rst](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/docs/userguide/source/troubleshooting/ras.rst)

**Profiler plugin API**
- Loaded with `NCCL_PROFILER_PLUGIN`. A versioned struct (`ncclProfiler_vN`) with `init`, `startEvent`, `stopEvent`, `recordEventState` and `finalize`. Headers `profiler_v1.h` through `profiler_v8.h` ship in 2.32.6. "Add profiler plugin API" first appeared in 2.23.4. — [plugins/profiler/README.md](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/plugins/profiler/README.md); [src/include/plugin/profiler/](https://github.com/NVIDIA/nccl/tree/v2.32.6-1/src/include/plugin/profiler); [release notes](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2323/pdf/NCCL-Release-Notes.pdf)
- Event types: GroupApi, CollApi, P2pApi, KernelLaunch (API events added in 2.28.3), Group, Coll (`seqNumber`, func, count, datatype, nChannels, nWarps, algo, proto), P2p (`peer`), ProxyOp (`channelId`, `peer`, `nSteps`, `chunkSize`, `isSend`), ProxyStep (`step`), ProxyCtrl, KernelCh (`channelId`, kernel `ptimer`) and NetPlugin. — [README](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/plugins/profiler/README.md)
- **Wait states** (recordEventState): `ProxyStepSendGPUWait` ("waiting of send data from GPU"), `ProxyStepSendPeerWait_v4` ("waiting of recv clear to send credits"), `ProxyStepSendWait` (network send completion), `ProxyStepRecvWait` ("waiting of recv data from network"), `ProxyStepRecvFlushWait`, `ProxyStepRecvGPUWait` ("waiting of recv data consumption from GPU"), and ProxyCtrl Idle/Active/Sleep/Wakeup. — [README](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/plugins/profiler/README.md)
- Version notes from the README. v3: intra-node kernel events no longer need network activity. v4: a per-channel ring buffer of 64 entries with kernel-supplied start/stop ptimers, and ProxyOp states deprecated in favour of ProxyStep. v6: NetPlugin events enabled independently. — [README](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/plugins/profiler/README.md). v7 (2.31.2) moved kernel-channel profiling to a dedicated per-communicator thread, "extending kernel timing to proxy-less NVLink/SHM and graph-captured collectives". — [release notes](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2323/pdf/NCCL-Release-Notes.pdf)
- Caveats: "`stopEvent` for collectives simply indicates to the profiler that the collective has been enqueued". Completion must be inferred from proxy and kernel events. Proxy-thread load delays kernel probing. With PXN, proxy ops run in a remote proxy and the hierarchy breaks, so the plugin must check the originator PID. — [README](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/plugins/profiler/README.md)
- Coll `seqNumber` is `plan->comm->seqNumber[ct->func]`, so it is per communicator **per collective function type**. — [src/plugin/profiler.cc](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/plugin/profiler.cc)

**Inspector plugin**
- "Per-communicator, per-collective performance and metadata logging". JSON, Prometheus textfile or OTLP. Env: `NCCL_INSPECTOR_ENABLE=1`, `NCCL_INSPECTOR_DUMP_THREAD_INTERVAL_MICROSECONDS` (default −1, meaning dump only at teardown; Prometheus mode enforces ≥30 s). Ring sizes default to 1024, and drops are counted. Metrics: `nccl_bus_bandwidth_gbs` and `nccl_collective_exec_time_microseconds`, labelled with node, gpu, comm_name, nranks, collective, message_size bucket and algo_proto. Verbose OTLP adds `coll_sn` and per-op points timestamped at the *completed operation*. — [plugins/profiler/inspector/README.md](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/plugins/profiler/inspector/README.md)
- Introduced as an "Inspector Profiler example plugin for always-on performance monitoring" in 2.28.3. Prometheus output arrived in 2.29.2. — [release notes](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2323/pdf/NCCL-Release-Notes.pdf)

**Debug logging**
- `NCCL_DEBUG_SUBSYS` default `INIT,BOOTSTRAP,ENV`. Subsystems: INIT, COLL, P2P, SHM, NET, GRAPH, TUNING, ENV, ALLOC, ALLOC_HOST, CALL, PROXY, NVLS, BOOTSTRAP, REG, PROFILE, RAS, DIAG, ALL. — [docs/userguide/source/env.rst](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/docs/userguide/source/env.rst). 2.32 adds an `ATTN` level for "important non-fatal conditions". — [release notes](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2323/pdf/NCCL-Release-Notes.pdf)

**Fault-tolerance APIs**
- `ncclCommGetAsyncError`: after an error, "nothing can be assumed about the completion or correctness of operations". Recover with `ncclCommAbort`, which "aborts any uncompleted operations before destroying the communicator". — [NCCL comms API docs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/comms.html)
- `ncclCommRevoke` (2.28.7) "revokes in-flight operations without destroying resources". It may return `ncclInProgress`, so poll `ncclCommGetAsyncError`. Afterwards the comm is quiesced and safe to destroy, split or shrink. New collectives return `ncclInvalidUsage`. — [comms API](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/comms.html); [release notes](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2323/pdf/NCCL-Release-Notes.pdf)
- `ncclCommShrink` (2.27.3). With `NCCL_SHRINK_ABORT`, NCCL "will automatically abort any outstanding operations on the parent". `ncclCommGrow` (2.29.2) adds ranks. — [comms API](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/comms.html); [release notes](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2323/pdf/NCCL-Release-Notes.pdf)
- PyTorch `ProcessGroupNCCL::shrink` "requires NCCL version 2.27.0 or later", exposed as `torch.distributed.shrink_group`. — [ProcessGroupNCCL.cpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp); [distributed_c10d.py](https://github.com/pytorch/pytorch/blob/main/torch/distributed/distributed_c10d.py)
- Device kernels poll the abort flag every `NCCL_SPINS_BEFORE_CHECK_ABORT` = 10000 spins, which is why abort or revoke can break a spinning kernel. — [src/device/primitives.h](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/device/primitives.h)

### Inferences
- RAS's "launched up to operation N" grouping finds the minority of ranks whose **CPU** fell behind. That corresponds to FR's "missing rank" and is cross-rank and live, with no PyTorch dependency. If all ranks launched the same count and counts stay frozen, the hang is on the GPU or network side, and RAS ≤2.31 says nothing about which rank. That case is exactly what the 2.32 progress counters (completedWorkCount, collOpActive per channel) are meant to cover.
- The NCCL profiler `seqNumber` is per (communicator, function type). PyTorch FR's seq is per process group across all op types. Cross-rank alignment must be done per (comm hash, func), not on a single global seq.
- Inspector only emits completed operations. During a hang it goes silent ("absence of data"). That is useful as a cheap fleet-wide "progress stopped" trigger but useless for localising the culprit.
- `CONTROL PROFILER_MASK` lets a hang agent raise profiler verbosity job-wide on suspicion without a restart. It does not apply to an already-enqueued hung collective, so verbose events need to be pre-armed, or enabled early when a slowdown starts.

### Gaps
- Whether the 2.32 GPU progress counters are surfaced through the `ncclras` text or JSON output, or a public API, could not be confirmed from source or docs. Their runtime overhead is undocumented.
- The exact feature contents of profiler v5, v6 and v8, and the NCCL release where each landed, were not fully mapped. Only v1 (2.23), API events (2.28.3) and v7 (2.31.2) are confirmed from release notes.
- No published overhead numbers for RAS or the profiler plugins were found, beyond a 2.32 fix for "profiler overhead when no profiler plugin is loaded".

---

## Q3. What a "spinning NCCL kernel" actually waits on, and whether host-side tools already reveal which peer or channel is blocked

### Takeaway
A spinning NCCL kernel is polling a step counter (head or tail) in a connection FIFO, or LL/LL128 flags embedded in data lines. A peer GPU writes these over NVLink/P2P/SHM, or the local proxy thread writes them for network transports. The kernel checks the abort flag every 10,000 spins. For network traffic, host-side tools already show the blocked peer and channel without GPU instrumentation. NCCL's undocumented `NCCL_PROXY_DUMP_SIGNAL` prints every active proxy op with (peer, channel, status letter: Init / Receiving / Flushing / waiting on GPU / Sending / Done). Profiler ProxyStep events carry explicit SendGPUWait / RecvWait / PeerWait states. For intra-node NVLink/P2P paths there is no proxy, so host-side visibility is limited to KernelCh events and (2.32) GPU progress counters, which tell you which channel is active but not which peer flag is stale.

### Cited Findings
- `waitPeer()` in the Simple protocol spins `while (connStepCache + (isSendNotRecv ? NCCL_STEPS : 0) < step + StepPerSlice) { connStepCache = loadStepValue(connStepPtr); if (checkAbort(...)) break; }`. A commented-out debug printf prints "SPUN OUT got=%d want=%d". — [src/device/prims_simple.h](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/device/prims_simple.h)
- LL and LL128 receive loops call `checkAbort(abort, 1, spins)` while waiting on line flags. `NCCL_SPINS_BEFORE_CHECK_ABORT` is 10000. — [src/device/prims_ll.h](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/device/prims_ll.h), [prims_ll128.h](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/device/prims_ll128.h), [primitives.h](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/device/primitives.h)
- `NCCL_PROXY_DUMP_SIGNAL` (default −1; source comment: "Set to SIGUSR1 or SIGUSR2 to help debug proxy state during hangs") installs a handler that calls `dumpProxyState()`. It prints "ACTIVE OPS" with `[pool-op|opCount| Send/Recv/Coll` followed, per sub-op, by `peer` + status + `/channelId`. Recv status: `I` Init, `R` Receiving, `F` Flushing, `G` "Waiting on GPU", `D` Done. Send status: `I`, `G` "Waiting on GPU", `S` Sending, `D`. An analogous `NCCL_RMA_PROXY_DUMP_SIGNAL` exists. — [src/proxy.cc](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/proxy.cc), [src/rma/rma_proxy.cc](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/rma/rma_proxy.cc). The variable does not appear in the NCCL 2.32.6 user-guide sources (grep of `docs/`). — [docs tree](https://github.com/NVIDIA/nccl/tree/v2.32.6-1/docs)
- Profiler ProxyStep states (`SendGPUWait`, `SendPeerWait_v4`, `SendWait`, `RecvWait`, `RecvFlushWait`, `RecvGPUWait`) are per network transfer step, with parent ProxyOp carrying `peer` and `channelId`. — [plugins/profiler/README.md](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/plugins/profiler/README.md)
- "In intra-node communication, or whenever a rank does not have any network activity for which proxy events are unavailable, the profiler will only report the enqueue events". From v3 onward, kernel events (KernelCh) come from counters "exposed by the kernel to the host and the proxy progress thread". — [README](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/plugins/profiler/README.md)
- NCCL 2.32 progress counters expose per-channel `collOpActive` bitmasks and per-slot `completedWorkCount` / `completedTimeNs`, DMA-mirrored to host every 1 s. — [src/include/device.h](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/include/device.h), [src/ras/progress_monitor.cc](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/ras/progress_monitor.cc)

### Inferences
- With `NCCL_PROXY_DUMP_SIGNAL` pre-armed on every rank, a cross-rank **wait-for graph** can be built from host-side data alone. Rank A's recv sub-op stuck in `R` (waiting for network data) from peer B, where B's matching send sub-op is in `G` (waiting for its own GPU to produce data), implies B's GPU is behind: B is still in a previous kernel, never launched this collective, or is stuck. A send stuck in `S` with the peer's recv in `R` points at the network path between them. The root of the graph (a rank waiting on its own GPU, or with no matching op at all) is the culprit candidate. This is the "what is it waiting on" answer the proposal attributes to in-GPU eBPF.
- The dump is printed with `printf` to the process stdout. It needs the env var set at launch, and it uses a signal (SIGUSR1/2) that may collide with other handlers. NVRx's segment-health watcher uses SIGUSR1 per its release notes, so SIGUSR2 is the safer pick. Deployment must capture per-rank stdout.
- For pure NVLink-domain hangs (TP within a node or NVL72 rack), the remaining blind spot is the identity of the stale peer flag. 2.32 progress counters narrow it to (communicator, function, channel active) per GPU. Combining the per-channel active masks across ranks with the ring or tree topology from `NCCL_DEBUG_SUBSYS=GRAPH` output can usually infer the stuck edge without in-GPU instrumentation.

### Gaps
- No NVIDIA documentation of `NCCL_PROXY_DUMP_SIGNAL`, its output stability, or its async-signal-safety (it calls printf from a signal handler) was found.
- How the 2.32 counters behave when the kernel never launched (queued behind a hung compute kernel) versus launched and spinning was not tested. Inference: the first shows `collOpActive=0` with no completion, the second `collOpActive≠0`.

---

## Q4. bpftime / eGPU / gpu_ext: in-GPU eBPF. Mechanism, NVIDIA vs AMD status, the "3–10× faster than NVBit" claim, NCCL applicability, maturity

### Takeaway
bpftime's GPU support is real but explicitly "experimental". It hooks CUDA *runtime* fat-binary registration calls with Frida, extracts **PTX**, splices in eBPF-compiled PTX at kernel entry/exit or at load/store sites, and recompiles with NVCC. The "3–10×" figure comes from a vector-add microbenchmark with timing probes: P40 overhead 1.56× (bpftime) vs 3.37× (NVBit), and RTX 5090 2.0× vs 13.6×. Applying it to NCCL is doubtful in practice. NCCL links cudart statically, and its default builds ship SASS plus PTX for only one, newest arch (compute_120 with CUDA ≥12.8). The probes are entry/exit or memory-op based, so instrumenting a hung kernel requires loading before the hang and touching NCCL's hot spin loop. AMD support is limited to an experimental ROCm example.

### Cited Findings
- eGPU paper: "eGPU: Extending eBPF Programmability and Observability to GPUs". Y. Yang, T. Yu, Y. Zheng, A. Quinn. HCDS '25 (4th Workshop on Heterogeneous Composable and Disaggregated Systems), Rotterdam, March 2025, DOI 10.1145/3723851.3726984. It JIT-compiles eBPF to PTX and injects it ("PTX injection"). The evaluation is a load/store-instrumentation micro-benchmark on a P40 against NVBit-based gpumemtrace. The authors call it early-stage with "initial micro-benchmark evaluation" and no "extensive end-to-end performance evaluations". — [ACM HCDS'25 paper page](https://camps.aptaracorp.com/ACM_PMS/PMS/ACM/HCDS25/10/13a8f7c0-0a7e-11f0-ada9-16bb50361d1f/OUT/hcds25-10.html)
- LPC 2025 talk "Extending eBPF to GPU Device and Driver Contexts" (Y. Zheng, T. Yu; 12 Dec 2025). GPU-side attach points (device function entry/exit, thread begin/end, memory ops), eBPF compiled to PTX or SPIR-V, verifier, helpers and maps. It claims the approach "can be 3–10× faster than NVBit" without stating conditions. — [LPC 2025 contribution 2168](https://lpc.events/event/19/contributions/2168/)
- gpu_ext preprint (arXiv:2512.12615, Dec 2025): eBPF hooks in GPU drivers plus a "device-side eBPF runtime for running verified policy logic inside GPU kernels". It reports up to 4.8× throughput and 2× tail-latency gains. These are *policy* results, not observability. — [arXiv 2512.12615](https://arxiv.org/abs/2512.12615)
- Mechanism (bpftime source README). It "uses Frida-gum to hook key CUDA runtime functions including `__cudaRegisterFatBinary`, `__cudaRegisterFunction`, `__cudaRegisterFatBinaryEnd`, and `cudaLaunchKernel`". It "extracts PTX code from CUDA fat binaries", patches it, and "recompiles the modified PTX back to a binary format using NVCC". Attach types: memory capture (load/store found "using regex patterns" in PTX), function entry probes and return probes. Limitations: "Requires a compatible NVCC version for recompilation", "May have performance overhead for complex kernels". — [bpftime attach/nv_attach_impl/README.md](https://github.com/eunomia-bpf/bpftime/blob/master/attach/nv_attach_impl/README.md)
- Maturity: "GPU support is still experimental". Most examples use "preload-at-start" mode, and only `threadscheduling_dynamic_hook` supports late attach. The "kprobe/kretprobe" naming is a placeholder. AMD appears only as an experimental `rocm-counter` example. — [bpftime GPU docs](https://eunomia.dev/bpftime/documents/gpu/); [example/gpu/README.md](https://github.com/eunomia-bpf/bpftime/blob/master/example/gpu/README.md)
- **Source of "3–10×"**: a CUDA vector-add benchmark (10,000 iterations, eBPF probe counting invocations and execution time vs an equivalent NVBit tool). NVIDIA P40: baseline 51.8 µs, bpftime 81.1 µs (1.56×), NVBit 174.4 µs (3.37×). RTX 5090: baseline 4.1 µs, bpftime 8.2 µs (2.0×), NVBit 55.8 µs (13.6×). — [bpftime benchmark/gpu/README.md](https://github.com/eunomia-bpf/bpftime/blob/master/benchmark/gpu/README.md), [benchmark/gpu/nvbit/README.md](https://github.com/eunomia-bpf/bpftime/blob/master/benchmark/gpu/nvbit/README.md)
- A secondary source reports first attach costs about 100 ms (PTX rewrite and recompile). It is unverified against primary sources. — [besthub.dev summary](https://besthub.dev/articles/bringing-ebpf-inside-gpu-kernels-the-bpftime-for-gpu-breakthrough-0dc396f6ac8f)
- NCCL build facts. `CUDARTLIB ?= cudart_static` ([src/Makefile](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/Makefile)). Default `NVCC_GENCODE` for CUDA ≥12.8 is SASS for sm_60/61/70/80/90/100/120 (plus 110/107 on CUDA 13.x) and **PTX only `compute_120`**. For CUDA 11.8–12.7 it is PTX only `compute_90`. Fatbins are built with `-Xfatbin -compress-all`. — [makefiles/common.mk](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/makefiles/common.mk)

### Inferences
- **The "3–10×" claim, conditioned.** In end-to-end time it is about 2.2× (P40: 174.4/81.1) to 6.8× (5090: 55.8/8.2). In *added overhead* it is about 4.2× (122.6 vs 29.3 µs) to 12.6× (51.7 vs 4.1 µs). It covers a trivial entry/exit timing probe on a tiny kernel, and bpftime itself still adds 1.56–2× to that kernel. It says nothing about memory-op instrumentation inside a spin loop.
- **NCCL applicability.** (a) Statically linked cudart means NCCL's `__cudaRegisterFatBinary` calls are internal to libnccl.so rather than going through the shared libcudart that Frida export-hooks normally target. Whether bpftime handles that is undemonstrated. (b) PTX is forward-JIT-only to equal or higher compute capability, so a `compute_120`-only PTX cannot be rebuilt for H100 (sm_90) or B200 (sm_100). With stock CUDA ≥12.8 NCCL builds, bpftime's PTX-rewrite path has no usable PTX on those GPUs unless NCCL is rebuilt with matching PTX. (c) Entry and return probes never fire for the part of a kernel that is spinning, because the kernel never returns. Seeing "what it's waiting on" would require memcapture-style probes on the step-counter loads inside the spin loop, which run every iteration on the hot path of every collective. (d) Instrumentation happens at module load or launch, so it cannot be attached to an already-hung kernel and must be always-on before the hang.
- "In-GPU eBPF is research-grade" is accurate. Two workshop or preprint papers, an LPC talk, "experimental" docs, microbenchmark-only evidence, and no NCCL or production demonstrations found.

### Gaps
- No public demonstration of bpftime instrumenting NCCL kernels (or any statically linked, SASS-only vendor library) was found.
- How the PyPI `nvidia-nccl-cu12/cu13` wheels set NVCC_GENCODE (they may embed different PTX) was not checked.
- bpftime overhead for memcapture probes on real workloads is not published.

---

## Q5. Other ways to see inside a hung GPU kernel, and which work on a production hang without restart

### Takeaway
Only tools that are **pre-armed or in-process** work without restart. They are: CUDA user-triggered GPU coredumps (env var at launch, or the driver API from inside the process), cuda-gdb attach (needs ptrace rights, the same `$TMPDIR`, and tens of seconds), and CUPTI PC sampling (needs an in-process agent). NVRx (unreleased v0.7.1 on main) already automates py-spy + gdb + cuda-gdb capture on section timeout for Megatron-style jobs. QA measured CUDA-GDB symbol loading alone at about 41 s on GB300.

### Cited Findings
- **User-triggered GPU coredump**: `CUDA_ENABLE_USER_TRIGGERED_COREDUMP=1` "will open a communication pipe for each subsequently running CUDA process. To induce the GPU core dump, the user simply writes to the pipe". The default pipe is `corepipe.cuda.HOSTNAME.PID` (override with `CUDA_COREDUMP_PIPE`). It is supported "for the devices that support compute preemption". Output defaults to `core_TIME_HOSTNAME_PID.nvcudmp` (`CUDA_COREDUMP_FILE`, which also accepts a FIFO or `'| gzip -9 > ...'`). Driver-API equivalent: `cuCoredumpSetAttributeGlobal(CU_COREDUMP_ENABLE_USER_TRIGGER)`, settable only globally, with the pipe set first. — [CUDA-GDB docs](https://docs.nvidia.com/cuda/cuda-gdb/index.html)
- Coredump content and cost: per-SM state collection plus memory segments ("Writing out global memory (1073741824 bytes)" in the progress example). Flags include `skip_global_memory`, `skip_shared_memory`, `skip_local_memory`, `skip_constbank_memory`, `skip_abort` ("Disables calling abort() at the end of the GPU core dump generation process"), `gzip_compress` and `log_only`. Dumps "do not currently include the device instruction memory". Inspect offline with `target cudacore` ("does not require that a GPU be installed"). `CUDA_ENABLE_LIGHTWEIGHT_COREDUMP` was removed in 13.0. "If an MPS client triggers a core dump, every other client running on the same MPS server will fault". Coredumps are unsupported while other CUDA developer tools are attached. "Enabling core dump generation can impact application performance even if no exception is encountered" (said of exception-triggered dumps). — [CUDA-GDB docs](https://docs.nvidia.com/cuda/cuda-gdb/index.html)
- **cuda-gdb attach**: it "can attach to and detach from a CUDA application" using GDB attach, and `cuda-gdbserver --attach PID` exists. It needs root or `ptrace_scope=0`, and the same `$TMPDIR` as the app, otherwise "CUDA-GDB will fail to attach". `CUDA_DEVICE_WAITS_ON_EXCEPTION=1` makes an app wait for a debugger on a device exception. Recent releases note "Improved CUDA attach and detach reliability, including late attach". — [CUDA-GDB docs](https://docs.nvidia.com/cuda/cuda-gdb/index.html)
- **NVRx timeout dumps** (opt-in): `ft_launcher --ft-timeout-dump-tools=pyspy,gdb,cuda-gdb` captures on section timeout. The worker calls `PR_SET_PTRACER` so the rank monitor can attach under Yama mode 1. A user-supplied CUDA-GDB command file was validated with CUDA-GDB 13.2 on four-GPU GB300 nodes (`thread apply all bt 32`, `info cuda devices`, `info cuda contexts device N`, `info cuda kernels`, `info cuda threads`). Batch and stdin launch modes are supported. — [NVRx docs/source/fault_tolerance/timeout_dump.rst](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/main/docs/source/fault_tolerance/timeout_dump.rst)
- NVRx known issues: "CUDA-GDB may need more than the default 30-second capture budget. QA measurements on aarch64 GB300 with Megatron-LM 26.10 and Transformer Engine 2.21 showed approximately 41 seconds for library symbol loading alone". Also: "Timeout capture and worker teardown are not coordinated". The feature is listed under "v0.7.1 (Unreleased)". — [NVRx release notes](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/main/docs/source/release-notes.md)
- **CUPTI PC sampling**: "At a fixed interval of cycles, the sampler in each streaming multiprocessor (SM) selects an active warp and records both its program counter and the warp scheduler state". It has continuous mode ("does not interrupt kernel execution and incurs minimal runtime overhead") and serialized mode, selectable stall reasons, Turing+ (CC ≥7.5). Samples "lack time resolution". — [CUPTI docs §2.10](https://docs.nvidia.com/cupti/main/main.html). CUPTI "can be attached by calling any CUPTI API as CUPTI supports lazy initialization" and detached with `cuptiFinalize()`. That requires code running inside the target process. — [CUPTI docs §2.3.13](https://docs.nvidia.com/cupti/main/main.html)
- The torch debug server's `/profile` endpoint starts a torch profiler (Kineto/CUPTI) capture in a live job for a requested duration. — [torch/distributed/debug/_handlers.py](https://github.com/pytorch/pytorch/blob/main/torch/distributed/debug/_handlers.py)
- The bpftime authors characterise vendor tools (CUPTI, Nsight Compute, NVBit) as imposing "substantial overhead (10-100x slowdowns for fine-grained instrumentation)" and say "Nsight cannot attach dynamic probes to persistent kernels without restart". These are competitor claims, not NVIDIA statements. — [bpftime example/gpu/README.md](https://github.com/eunomia-bpf/bpftime/blob/master/example/gpu/README.md)

### Inferences
- **Works on a live production hang without restart (if pre-armed):**
  - User-triggered coredump. Set the env var at launch, use `skip_global_memory` to avoid writing 80–192 GB of HBM, and check whether the process aborts afterwards.
  - cuda-gdb attach. Use 60 s+ budgets, ptrace capability in the container, and the same TMPDIR.
  - py-spy/gdb CPU stacks.
  - FR pipe or HTTP dumps.
  - NCCL RAS queries.
  - NCCL proxy-dump signal.
  - CUPTI PC sampling, only if an in-process agent (for example a preloaded library or the torch debug server's profiler path) can turn it on.
- **Does not apply to an in-flight hang:**
  - Nsight Compute (kernel-replay profiler).
  - Compute Sanitizer and NVBit (launch-time instrumentation).
  - CUPTI kernel activity records, which are reported for completed kernels. A hung kernel produces none.
  - bpftime in preload mode, unless already loaded.
- A coredump or cuda-gdb shows the PC of each warp of the NCCL kernel, which will sit in the spin loop. Shared memory (`ncclShmem`) holds the channel and work descriptors. In principle this identifies which channel or peer connection each block is polling. It needs NCCL symbol and struct knowledge, because NCCL device code has no debug info, and it gives a single snapshot per rank.
- Attaching cuda-gdb pauses the GPU context (per the docs' breakpoint behaviour, "Any GPU hitting a breakpoint will pause all the GPUs running CUDA on that system"). In a hang this is acceptable, but it is not a "monitoring" technique.

### Gaps
- Whether a user-triggered coredump aborts the process by default (as exception dumps do), or whether `skip_abort` applies to it, was not explicitly confirmed.
- Coredump time and size for an H100/B200 job with `skip_global_memory` were not found.
- Official statements on Nsight Systems attach-to-running-process, and Compute Sanitizer and NVBit attach limits, were not fetched. The inferences above rely on general knowledge.

---

## Q6. DCGM/NVML signals during hangs: Xids, utilisation during NCCL spin, power

### Takeaway
NVML "GPU utilization" is the fraction of the sample period during which *a kernel was executing*. A GPU spinning in an NCCL kernel therefore reads about 100%, as many user reports of "stuck while GPU utilization is 100%" show. DCGM profiling metrics separate spin from work. SM_ACTIVE is averaged over all SMs and NCCL occupies only nChannels SMs. Tensor activity and NVLink/PCIe bytes fall to about 0. Xids identify hardware-induced hangs, but most hangs (desync) produce no Xid.

### Cited Findings
- The NVML `gpu` utilization field is the "Percent of time over the past sample period during which one or more kernels was executing on the GPU". The sample period is "between 1 second and 1/6 second, depending on the product". — [NVML nvmlUtilization_t](https://docs.nvidia.com/deploy/nvml-api/api/structnvmlUtilization__t.html); [Ubuntu man page](https://manpages.ubuntu.com/manpages/focal/man3/nvmlUtilization_t.3.html)
- DCGM definitions:
  - SM_ACTIVE (1002): "The fraction of time at least one warp was active on a multiprocessor, averaged over all multiprocessors" (warps waiting on memory count as active).
  - GR_ENGINE_ACTIVE (1001): "fraction of time any portion of the graphics or compute engines were active".
  - SM_OCCUPANCY (1003).
  - PIPE_TENSOR_ACTIVE (1004): "fraction of cycles the tensor (HMMA / IMMA) pipe was active".
  - DRAM_ACTIVE (1005).
  - PCIE_TX/RX_BYTES (1009/1010).
  - NVLINK_TX/RX_BYTES (1011/1012).
  - Default 1 Hz, minimum 100 ms, and higher frequencies may return zeroes because of multiplexing.

  — [DCGM feature overview](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)
- User reports of hung DDP/NCCL with ~100% utilization: [Lightning forum "DDP Training Stuck while GPU utilization is 100%"](https://lightning.ai/forums/t/ddp-training-stuck-while-gpu-utilization-is-100/1574); [PyTorch forum "Allreduce takes 100% gpu utilization..."](https://discuss.pytorch.org/t/allreduce-takes-100-gpu-utilization-if-it-is-getting/146871); [NVIDIA forum, DGX Spark all-reduce deadlock (reports ~96% util)](https://forums.developer.nvidia.com/t/nccl-all-reduce-deadlock-on-dual-dgx-spark-after-successful-channel-establishment-affects-both-vllm-and-trt-llm/366127). The last figure comes from a search snippet and was not fetched.
- Xid catalog entries relevant to hangs and collectives:
  - 8 "GPU stopped processing" (RESTART_APP).
  - 13 Graphics Engine Exception.
  - 31 GPU memory page fault.
  - 43 "GPU stopped processing" (app-induced; GPU healthy; IGNORE).
  - 46 "GPU stopped processing" (RESET_GPU).
  - 48 DBE (WORKFLOW_XID_48).
  - 62 micro-controller halt (RESET_GPU).
  - 63/64 row-remapping event/failure.
  - 74 NVLink error (A100/H100; WORKFLOW_NVLINK_ERR; "fault may originate at the remote end").
  - 79 "fallen off the bus" (RESTART_BM).
  - 94/95 contained/uncontained memory error (RESTART_APP / RESET_GPU).
  - 109 context-switch timeout (RESET_GPU).
  - 119/120 GSP RPC timeout / GSP error (RESET_GPU).
  - 136 link training failed (H100).
  - 144–150 NVLink5 errors (B100/GB200).
  - 154 recovery action changed.
  - 155 NVLink SW-defined error.
  - 158 GPU Fatal Timeout.

  — [NVIDIA Xid catalog](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)
- Meta: faulty GPU hardware "manifests the same as Category 2" (GPU hang). Diagnosis requires "a repeated pattern of failures for a given GPU ... or ... hardware signals (e.g., XIDs)". Transient network issues (link or port flaps) "constitute the bulk" of the 20–30% hardware/network share. — [PyTorch FR blog](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/)
- NCCL RAS diagnostics (2.31+) already scan Xid/SXid events, ECC and NVLink state across all job hosts on demand. — [RAS docs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html)
- NVRx ships an `NVLinkWindowHealthCheck` that "detects persistent NVLink replay and recovery counter growth across a configurable sampling window". — [NVRx release notes](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/main/docs/source/release-notes.md)

### Inferences
- Expected per-GPU signatures during a cross-rank hang. These are derived from the metric definitions, not measured.
  - **Victim ranks** (spinning in NCCL): NVML util ≈100%. SM_ACTIVE ≈ nChannels/nSMs (for example 16–32 channels on a 132-SM H100 gives roughly 0.1–0.25). Tensor ≈0, NVLink/PCIe bytes ≈0, DRAM ≈0. Power falls toward idle plus a spin floor.
  - **CPU-side culprit** (never enqueued): NVML util ≈0%, because no kernel is resident.
  - **Compute-hang culprit**: high SM_ACTIVE, often non-zero tensor or DRAM activity, and higher power than the victims.
  - **Network-path culprit**: looks like a victim. Separate it with the proxy dump, NIC counters and Xid 74/14x.
- So the "odd one out" in a fleet-wide 1 Hz DCGM snapshot (one GPU at 0% util, or one GPU with high SM_ACTIVE, while N−1 GPUs sit at 100% util with low SM_ACTIVE) is a cheap, framework-agnostic culprit signal. It needs no in-process hooks.
- Xids cover only the hardware minority. Absence of an Xid should not lower suspicion, because the >60% CPU-side causes produce none.

### Gaps
- No primary measurement of power or SM_ACTIVE during an NCCL spin hang was found. The signatures above should be validated empirically, for example by deliberately hanging all_reduce on H100/B200 and recording DCGM at 100 ms.
- The exact current NVML wording for the `gpu` field (R550+ docs) was not fetched. Older doc text and PyTorch's `torch.cuda.utilization` reuse the "one or more kernels was executing" definition.

---

## Q7. Which NVIDIA tool has `--llm-analyze`, and what does it do?

### Takeaway
The flag belonged to **NVIDIA nvidia-resiliency-ext (NVRx)**: the experimental Attribution module's PyTorch Flight Recorder analyzer `CollectiveAnalyzer` (`fr_attribution.py`, also shipped as the `fr-analysis` agent skill that mcpservers.org and skills.sh list). `-l/--llm-analyze` sent the deterministic cross-rank FR matching output to an LLM (default `nvidia/nemotron-3-super-120b-a12b` via NVIDIA's `integrate.api.nvidia.com` endpoint, through LangChain) for a short "hanging ranks: {...}" summary. The flag existed from v0.5.0 (Feb 2026) through v0.7.x. It was **removed from the packaged FR analyzer on 27 Aug 2026 and is absent from v0.8.0** (tag dated 15 Sept 2026). As of Nov 2026 the claim "already has a --llm-analyze flag" is stale. LLM use in NVRx now lives in the Restart Agent and in the source-only legacy LogSage log analyzer.

### Cited Findings
- `CollectiveAnalyzer` docstring (v0.7.0). It "analyzes the PyTorch Flight Recorder (FR) traces dumped at timeout or exceptions ... matches the collectives across ranks per process group and shows, which ranks are identified or missing". If the framework provides PG descriptions and their global ordering ("e.g.) Reduction should happen later than model parallel collectives. Default_pg should happen after all the collectives"), it "Returns the missing ranks of the wavefront process group". It uses group types TENSOR_MODEL, PIPELINE_MODEL and DATA_PARALLEL. — [fr_attribution.py @ v0.7.0-main](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/v0.7.0-main/src/nvidia_resiliency_ext/attribution/trace_analyzer/fr_attribution.py)
- v0.7.0 CLI: `--fr-path`, `-p/--pattern` (default `_dump_*`), `-v`, `-c/--health-check`, `-l/--llm-analyze` ("Use LLM to analyze the output"), `-m/--model` (default `DEFAULT_LLM_MODEL`) and `-b/--base_url`. `collective_analysis()` "sends the analysis output to an LLM service (NVIDIA AI Endpoints)" using `langchain_openai.ChatOpenAI`. Its prompt asks to "find the process groups with missing ranks" and return `'hanging ranks: <set of missing ranks>'`. It requires an LLM API key. — [fr_attribution.py @ v0.7.0-main](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/v0.7.0-main/src/nvidia_resiliency_ext/attribution/trace_analyzer/fr_attribution.py)
- `DEFAULT_LLM_MODEL = os.environ.get("NVRX_LLM_MODEL", "nvidia/nemotron-3-super-120b-a12b")`, `DEFAULT_LLM_BASE_URL = ... "https://integrate.api.nvidia.com/v1"`. — [orchestration/config.py @ v0.7.0-main](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/v0.7.0-main/src/nvidia_resiliency_ext/attribution/orchestration/config.py)
- History. Added in commit cd91156 (2025-08-29) "Flight Recorder Attribution module to find ranks interrupting the progress of the workload". The skill bundle (`nvrx-attr`, `fr-analysis`), with a flags table row "`--llm-analyze`, `-l` | off | Pass structured findings to the LLM for a narrative summary", was added in commit b2a035e (2026-04-22). The flag was removed (along with `--model` and `--base_url` from the FR analyzer and SKILL.md) in commit 27e4a0b (2026-08-27) "Fix wheel scan and isolate legacy LogSage deps". Tags containing the add: v0.5.0 (2026-02-05) to v0.8.0. The removal is contained only in v0.8.0-main (2026-09-15). — [commit cd91156](https://github.com/NVIDIA/nvidia-resiliency-ext/commit/cd911560f44fdf27c7f0ad7fa088b0475bc5b108); [commit b2a035e](https://github.com/NVIDIA/nvidia-resiliency-ext/commit/b2a035ebc6fefe007a36dd9b2595dfb26178569c); [commit 27e4a0b](https://github.com/NVIDIA/nvidia-resiliency-ext/commit/27e4a0b3614552bcfa20bf118d24a29225e19b2c)
- Current main CLI: `--fr-path`, `-p`, `-v`, `-c/--health-check`, `--debug` and `--emit-stdout`. No LLM options. Output is `{"analysis_text", "hanging_ranks"}`. — [fr_attribution.py @ main](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/main/src/nvidia_resiliency_ext/attribution/trace_analyzer/fr_attribution.py)
- MCP: `python -m nvidia_resiliency_ext.attribution.mcp_integration.server_launcher --modules restart_agent fr_analyzer` (needs `pip install 'nvidia-resiliency-ext[attribution]'`). Legacy LogSage MCP tools are source-only. — [mcp_integration/README.md](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/main/src/nvidia_resiliency_ext/attribution/mcp_integration/README.md)
- Directory listings: mcpservers.org lists NVIDIA "agent skills" `fr-analysis` and `nvrx-attr`. The page returned HTTP 403 to fetch, so the snapshot date and flags were not verifiable. — [mcpservers.org fr-analysis](https://mcpservers.org/agent-skills/nvidia/fr-analysis). The skills.sh mirror describes the wavefront analysis and returns "missing ranks ... as the root-cause suspects", with no LLM flag shown. — [skills.sh fr-analysis](https://www.skills.sh/nvidia/nvidia-resiliency-ext/fr-analysis)
- NVRx release notes: "Attribution and Restart Agent features are experimental". The Restart Agent "provides deterministic failure evidence and retry policy, with optional model-assisted enrichment". — [NVRx release notes](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/main/docs/source/release-notes.md)

### Inferences
- The LLM step was a thin narrative layer over a deterministic algorithm (cross-rank matching plus the PG-ordering "wavefront"). NVIDIA removed it from the FR path, which suggests the deterministic output was sufficient or the dependency was not worth it. A new tool should not count on "LLM analysis of FR" as a differentiator.
- The "wavefront" idea is the non-obvious part worth borrowing. Order process groups by the framework's known nesting (TP inside PP inside DP). The culprit is the set of missing ranks at the innermost PG where divergence first appears, not at the DP all-reduce where most ranks time out.

### Gaps
- Exactly which snapshot of the skill page the proposal author saw, and whether mcpservers.org still shows the pre-removal flags table, could not be verified (HTTP 403).
- Whether a v0.8.0 wheel is on PyPI (vs. only the git tag) was not checked.

---

## Q8. Verdicts on the proposal's three claims

### Takeaway
Claim 1 is **partly true but misleading**. Claim 2 is **mechanism true, applicability to NCCL hangs largely false or unproven, speed figure true only for a microbenchmark**. Claim 3 is **historically true (NVRx FR analyzer, v0.5–v0.7) but stale as of Nov 2026**.

### Cited Findings
- **Claim 1** ("NCCL RAS and Flight Recorder give you collective-level progress across all ranks"; trigger on "collective progress stops for N seconds").
  - RAS does give a live, cross-rank, per-communicator view of *launch* counts and dead or unresponsive processes. — [RAS docs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html). Those counts are host-side enqueue counters "independent of GPU completed-work counters". — [comm.h](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/include/comm.h). GPU-side counters arrived only in 2.32, opt-in. — [release notes](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2323/pdf/NCCL-Release-Notes.pdf)
  - FR is per-rank and dumped on timeout or on demand, not streamed cross-rank. Cross-rank assembly needs the debug server (PyTorch ≥2.10, experimental) or offline aggregation. "Started" needs `TORCH_NCCL_ENABLE_TIMING`. — [blog](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/); [debug/__init__.py](https://github.com/pytorch/pytorch/blob/main/torch/distributed/debug/__init__.py); [ProcessGroupNCCL.cpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp)
  - Sequence numbers: FR's are per PyTorch process group, while the NCCL profiler's `seqNumber` is per communicator per function type. — [types/source above](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/plugin/profiler.cc)
- **Claim 2** (bpftime runs eBPF in GPU kernels on NVIDIA and AMD; "3–10× faster than NVBit"; lets you see what a spinning NCCL kernel waits on; research-grade).
  - NVIDIA: yes (experimental). AMD: only an experimental ROCm example. — [bpftime GPU docs](https://eunomia.dev/bpftime/documents/gpu/)
  - The 3–10× comes from a vector-add timing-probe benchmark (P40 1.56× vs 3.37×; RTX 5090 2.0× vs 13.6×). — [benchmark README](https://github.com/eunomia-bpf/bpftime/blob/master/benchmark/gpu/README.md)
  - The PTX-rewrite mechanism hooks CUDA-runtime registration. — [nv_attach_impl README](https://github.com/eunomia-bpf/bpftime/blob/master/attach/nv_attach_impl/README.md). NCCL links cudart statically and ships PTX for only one arch. — [src/Makefile](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/Makefile), [common.mk](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/makefiles/common.mk)
  - The "what is it waiting on" question is already answered host-side for network paths. — [src/proxy.cc](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/proxy.cc), [profiler README](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/plugins/profiler/README.md)
- **Claim 3** ("NVIDIA's analyzer already has a --llm-analyze flag").
  - It is NVRx `fr_attribution.py` / CollectiveAnalyzer. The flag existed in v0.5.0 to v0.7.x and was removed 2026-08-27, so it is absent in v0.8.0. — [commit 27e4a0b](https://github.com/NVIDIA/nvidia-resiliency-ext/commit/27e4a0b3614552bcfa20bf118d24a29225e19b2c)

### Inferences
- **Claim 1 verdict**: partly true. RAS (live, cross-rank, but launch-count only) plus FR (rich, but per-rank and pull/dump-based) together do cover collective-level progress across ranks. "Progress stops for N seconds" must be defined carefully.
  - RAS counts freeze both in a CPU-side stall on some ranks (counts diverge) and in a GPU/network hang (counts equal and frozen).
  - Legitimate pauses (checkpointing, eval, data stalls) also freeze counts.
  - Sequence numbers from FR and from NCCL are different namespaces.
  - A better trigger: cross-rank launch-count *divergence* that persists, OR no completion anywhere (FR completed seq, Inspector silence, or 2.32 GPU counters) for N × the median step time.
- **Claim 2 verdict**: the mechanism exists and is research-grade (that part is correct). "3–10× faster than NVBit" holds only for a trivial entry/exit probe on vector-add. bpftime still adds 1.56–2.0×. "See what a spinning NCCL kernel is waiting on" is unproven and impractical for stock NCCL on H100/B200 (no matching PTX, static cudart, spin-loop instrumentation on the hot path, must be loaded before the hang). It is also largely unnecessary: NCCL's proxy dump and profiler ProxyStep wait states (network), plus 2.32 GPU progress counters (per-channel activity), give the peer and channel from the host.
- **Claim 3 verdict**: true for Feb–Sept 2026 releases. False for current NVRx main and v0.8.0. Even when present, it was an optional LLM summary over deterministic "missing ranks at the wavefront PG" output.

### Gaps
- None beyond those listed per question.

---

## Implications and opportunities for a hang-diagnosis tool

### Takeaway
Most "inside the GPU" visibility a 1,000+ GPU hang tool needs already exists host-side, if it is **pre-armed at job launch**. The differentiator is fusing cheap cross-rank signals into a wait-for graph and a single culprit, quickly and without restart. In-GPU eBPF is not the differentiator.

### Cited Findings
- Pre-arm-only mechanisms:
  - `TORCH_NCCL_DEBUG_INFO_PIPE_FILE` creates its FIFO at PG init. — [ProcessGroupNCCL.hpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp)
  - `NCCL_PROXY_DUMP_SIGNAL` is read when the proxy starts. — [proxy.cc](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/proxy.cc)
  - `NCCL_PROGRESS_COUNTERS=1`, opt-in. — [init.cc](https://github.com/NVIDIA/nccl/blob/v2.32.6-1/src/init.cc)
  - `CUDA_ENABLE_USER_TRIGGERED_COREDUMP=1`, which opens a pipe for "subsequently running" processes. — [CUDA-GDB docs](https://docs.nvidia.com/cuda/cuda-gdb/index.html)
  - Profiler masks set by RAS `CONTROL` apply only to newly enqueued work. — [RAS docs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html)
  - `PR_SET_PTRACER` or ptrace capability for gdb/cuda-gdb. — [NVRx timeout_dump.rst](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/main/docs/source/fault_tolerance/timeout_dump.rst)
- Production costs to plan for:
  - CUDA-GDB symbol loading is about 41 s on GB300 (NVRx QA).
  - Teardown races. — [NVRx release notes](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/main/docs/source/release-notes.md)
  - The first RAS query on a large or troubled job can take seconds. — [RAS docs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html)
  - Coredumps write global memory unless `skip_global_memory` is set. — [CUDA-GDB docs](https://docs.nvidia.com/cuda/cuda-gdb/index.html)
- Base rates: >60% of timeouts are CPU-side and 20–30% are network or hardware. "The rank that first raises the NCCL watchdog timeout is rarely the culprit". — [PyTorch FR blog](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/)

### Inferences
1. **Tiered evidence, cheapest first.** Each tier is reachable without restart.
   - T0, always-on and fleet-wide: DCGM at 1 Hz (util, SM_ACTIVE, tensor, NVLink/PCIe bytes, power, Xid), Inspector or "no completed collective" silence, RAS `MONITOR` for PEER_DEAD.
   - T1, on suspicion: one `ncclras -f json` query from any node gives per-comm per-func launch counts and missing or dead ranks. Then pull `fr_trace_json` and `pyspy_dump` from all ranks (torch debug server or per-rank worker handlers).
   - T2, if T1 shows equal launch counts (a GPU or network hang): SIGUSR2 all ranks for the NCCL proxy dump, and read the 2.32 progress-counter mirrors.
   - T3, last resort and only on the 1–3 suspect ranks: CUDA user-triggered coredump with `skip_global_memory`, or a cuda-gdb `info cuda kernels/threads` capture.
2. **Signals that uniquely identify the culprit rank.**
   - (a) RAS outlier group with *lower* launch count, or FR lowest last-enqueued seq on the innermost diverging PG (NVRx "wavefront"). These catch the CPU-side culprit, which is the >60% case.
   - (b) **The GPU that is *not* at ~100% NVML util while all its PG peers are.** Its CPU never enqueued: the cheapest culprit detector there is, and it needs no framework hooks.
   - (c) The GPU with high SM_ACTIVE or tensor activity while peers show NCCL-spin signatures (low SM_ACTIVE, zero NVLink bytes) is a compute-kernel hang.
   - (d) Proxy-dump wait-for graph: a recv in `R` from peer X, where X's send is in `G`, means X is behind. A send in `S` with the peer's recv in `R` means a link or NIC problem. Cross-check with Xid 74/136/144–150 or NIC counters.
   - (e) `collOpActive==0` on X while peers have an active channel for the same comm means X never launched the kernel (queued behind a hung compute kernel, or CPU-side).
3. **Normalise sequence namespaces once.** Map PyTorch PG to NCCL communicator (comm hash appears in NCCL debug and RAS output). Track (comm, func, seqNumber) for NCCL and (pg, collective_seq_id) for FR. Mixing them causes false "mismatches".
4. **Better trigger than "progress stops for N seconds".** Fire on persistent cross-rank launch-count divergence (catches CPU-side stalls in seconds, long before the 10-min watchdog), or on no completions anywhere for k × p95 step time. Suppress during known pauses: checkpoint, eval, and NVRx section markers such as `checkpointing`.
5. **Enable "started" cheaply.** Instead of `TORCH_NCCL_ENABLE_TIMING` (CPU cost plus watchdog-hang risk), use NCCL 2.32 GPU progress counters or profiler KernelCh events to learn whether the kernel is resident. Combined with DCGM util this distinguishes "queued behind a hung compute kernel" from "spinning in NCCL".
6. **Collect stacks on all ranks, then diff.** py-spy (CPU) plus the FR call stack at the divergent seq. Meta found call-stack comparison was the key to CPU-divergence cases, and noted PyTorch lacked a distributed CPU-stack view. The debug server's `/pyspy_dump` now provides the raw data.
7. **Skip in-GPU eBPF for v1.** Revisit only for NVLink-only hangs where (comm, channel) granularity is insufficient. Even then, prefer rebuilding NCCL with debug counters, or using its existing step-counter layout via a coredump, over PTX rewriting of vendor binaries.
8. **Don't rely on the NVRx LLM flag.** It was removed. Borrow the deterministic wavefront algorithm, and use an LLM only to narrate already-localised evidence.

### Gaps
- Empirical validation of the DCGM "odd-one-out" signatures and of proxy-dump wait-for-graph localisation at 1,000+ GPU scale is needed. No published measurements were found.
- The runtime cost of `NCCL_PROGRESS_COUNTERS=1` and of an always-on profiler plugin with ProxyStep events at scale is unknown.
