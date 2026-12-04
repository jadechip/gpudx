# Prior art: automated cross-rank hang and straggler diagnosis (HPC/MPI, then large-scale ML training), checked against the proposal's novelty claim

Claim under test: "Everything [existing] is either a performance profiler (aggregate flame graphs) or a single-layer hang tool: Flight Recorder only sees collectives, py-spy only sees one process. Nobody combines all layers across 1,000 ranks and outputs [a table grouping ranks by state] automatically, with the odd rank flagged." The proposed design: one agent per node; a rolling buffer that freezes when collective progress stops; an aggregator that groups ranks into equivalence classes (e.g. "998 ranks: in allreduce #8812, 100% util at 90 W" vs "1 rank: in dataloader.py:214, 0% util").

Research date: 2026-11-19. Each entry is labeled as **paper** (claims made in a publication), **shipped** (code or product you can get), or **internal** (described by a company but not released).

---

## Q1. HPC lineage: how directly do STAT, AutomaDeD/PRODOMETER, ParaStack, DDT/TotalView and MUST pre-empt the "equivalence-class table" idea?

### Takeaway
Directly. LLNL's STAT, published in 2007 and run at 208K processes on BG/L by 2008, does what the proposal's aggregator does. It collects a stack trace from every rank and merges them into a call-graph prefix tree. Each branch is labeled with the set of ranks that share that path (the "process equivalence classes"), so the odd rank shows up as a thin branch. It does this through a tree-based overlay network (one daemon per node), and HPE Cray's ATP runs it automatically on crash. Later LLNL work (STAT temporal ordering, AutomaDeD, PRODOMETER) adds the "flag the odd or least-progressed rank" step. Grouping ranks into a stack-state equivalence-class table is therefore about 19 years old. STAT never covered Python frames, NCCL state or GPU telemetry, and was not built for ML jobs.

### Cited Findings
- **STAT (LLNL/UW-Madison; shipped, open source BSD).** It gathers stack traces from all processes and merges them into call-graph prefix trees. Processes with similar call paths are grouped into equivalence classes, so one representative per class can be handed to a full debugger. — [LLNL STAT GitHub README](https://github.com/LLNL/STAT); [LLNL HPC STAT page](https://hpc.llnl.gov/software/development-environment-software/stat-stack-trace-analysis-tool)
- STAT samples stack traces over time from each task, merges them into a call-graph prefix tree, and reduces "exploration spaces from thousands of processes to a few". — [Arnold et al., "Stack Trace Analysis for Large Scale Debugging", IPDPS 2007](https://ftp1.cs.wisc.edu/par-distr-sys/papers/Arnold06STAT.pdf)
- STAT uses MRNet as a tree-based overlay network, so tool control and data reduction scale logarithmically. It uses LaunchMON for daemon launch and Dyninst for stack walking. — [LLNL HPC STAT page](https://hpc.llnl.gov/software/development-environment-software/stat-stack-trace-analysis-tool)
- Scale: results "up to 208K processes on BG/L" (208×1024 = 212,992). — [Lee et al., "Lessons Learned at 208K: Towards Debugging Millions of Cores", SC08](https://ftp1.cs.wisc.edu/par-distr-sys/papers/Lee08ScalingSTAT.pdf)
- GPU support: the LLNL project page says STAT "supports CUDA". STAT 4.0.0 added GDB and CUDA-GDB backends. In the man page, `-G` uses (cuda-)gdb to drive the daemons, and `-w` is needed to get CUDA thread stacks. CUDA frames show only the top of the stack. The latest listed release is 4.2.1, which adds Dyninst 12 support. — [LLNL STAT project page](https://computing.llnl.gov/projects/stat-discovering-computers-code-errors); [HPE Cray PE stat-cl man page](https://cpe.ext.hpe.com/docs/26.03/debugging-tools/stat/man/stat-cl.1.html); [STAT releases](https://github.com/LLNL/STAT/releases)
- STAT is still shipped in the HPE Cray Programming Environment (man pages exist for CPE 24.07 through 26.03). — [HPE CPE stat-cl man page 26.03](https://cpe.ext.hpe.com/docs/26.03/debugging-tools/stat/man/stat-cl.1.html)
- **STAT temporal-order analysis (paper, SC09).** It orders MPI tasks by logical execution progress, creating "a partial order across the task equivalence classes that corresponds to their relative logical progress". It combines static analysis of loop and control structure with lightweight runtime data, and it isolated a real hang in AMG2006. — [Ahn et al., "Scalable Temporal Order Analysis for Large Scale Debugging", SC09](https://ftp1.cs.wisc.edu/par-distr-sys/papers/Miller09ScalableDebugging.pdf)
- **Cray ATP (shipped, commercial; HPE Cray PE).** When an application takes a system trap, ATP runs STAT underneath and writes the merged backtrace tree of all processes to `atpMergedBT.dot`, plus a line-level `atpMergedBT_line.dot`. It is enabled with `ATP_ENABLED=1`. For hung jobs, `stat-cl` attaches and takes several samples. — [NERSC STAT/ATP docs](https://docs.nersc.gov/tools/debug/stat_atp/); [LUMI STAT/ATP docs](https://docs.lumi-supercomputer.eu/development/debugging/stat-atp)
- **AutomaDeD (paper, DSN 2010 / SC 2011; LLNL+Purdue).** It builds statistical control-flow and timing models (semi-Markov) of each task, clusters tasks by behavior, and flags deviations from the main groups as likely faulty. It reported about 90% accuracy at detecting when stalls and hangs first appeared. — [OSTI record, DSN'10](https://www.osti.gov/biblio/1010829); [LLNL AutomaDeD page](https://computing.llnl.gov/projects/automaded)
- AutomaDeD's SC11 scaling uses sampling-based clustering (CAPEK, O(log #tasks)) and finds anomalous tasks online in under 5 seconds at thousands of tasks. — [AutomaDeD SC11 slides](https://engineering.purdue.edu/dcsl/presentations1/2011/automaded_sc11.pdf); [TUM record, SC11](https://portal.fis.tum.de/en/publications/large-scale-debugging-of-parallel-tasks-with-automaded/)
- **PRODOMETER (paper, PLDI 2014, DOI 10.1145/2594291.2594336).** It is a loop-aware progress-dependence analysis that finds the least-progressed (LP) tasks of an MPI program through dynamic analysis. Progress is a partial order, so there can be several LP tasks. It was compared against AutomaDeD and STAT. — [Academia.edu copy of "Accurate application progress analysis for large scale parallel debugging"](https://www.academia.edu/8291864/Accurate_application_progress_analysis_for_large_scale_parallel_debugging)
- **ParaStack (paper, SC17, UC Riverside).** It detects hangs without a timeout by sampling stack traces from a constant number of processes (default 10) and applying a runs test to the "in MPI vs. out of MPI" pattern. It reports >99% accuracy at negligible overhead. For computation-induced hangs it pinpoints the faulty processes. Validated on Stampede under Slurm and Torque. — [ParaStack SC17 paper](https://www.cs.ucr.edu/~hli035/publications/papers/parastack_sc17_hli.pdf); [SC17 slides](https://www.cs.ucr.edu/~hli035/publications/slides/SC17_HLi.pdf)
- **Linaro DDT (shipped, commercial; formerly Allinea/Arm DDT).** Its Parallel Stack View "displays a tree of functions, merged from every process in the group". It can create process groups from code location and export the view as CSV/XML. DDT lists CUDA among its supported platforms. — [Linaro Forge 26.0 docs, View stacks in parallel](https://docs.linaroforge.com/26.0/html/forge/ddt/controlling_program_execution/viewing_stacks_in_parallel.html); [Wikipedia: Arm DDT](https://en.wikipedia.org/wiki/Arm_DDT)
- **TotalView (shipped, commercial).** Its Parallel Backtrace View groups processes and threads by common stack frames and "allows you to view thousands of processes at once". — [TotalView Parallel Backtrace View docs](https://help.totalview.io/classicTV/current/html/User_Guides/ParallelBacktraceView.html)
- **MUST (shipped, open source; RWTH/TUM/LLNL).** It does runtime MPI deadlock detection with a graph-based AND⊕OR wait-for model. Analysis time per operation is sub-linear, against O(p) for earlier approaches. A distributed wait-state tracking variant followed at SC13. — [Hilbrich et al., Scientific Programming 2013](https://content.iospress.com/articles/scientific-programming/spr368); [OSTI: MUST advances in deadlock detection](https://www.osti.gov/biblio/1197888)

### Inferences
- The proposal's aggregator output (a ranks-by-state table with outliers flagged) is functionally a flattened STAT prefix tree with rank-set labels. STAT also anticipates the per-node agent and tree-reduction architecture, and the "attach a heavy debugger only to one representative per class" trick.
- "Flag the odd rank" is likewise anticipated twice. AutomaDeD clusters tasks and flags outliers. STAT-TO and PRODOMETER go further and identify the *least-progressed* task, which is the right target when the odd rank causes a cascade.
- What HPC tools never did: Python frame reconstruction (STAT's docs only describe C/C++/Fortran), collective-library internal state (NCCL sequence numbers or proxy progress), GPU power and utilization telemetry, and integration with PyTorch/ML launchers. That is where any genuine ML-era novelty must lie.

### Gaps
- I found no source confirming STAT can reconstruct Python (CPython) frames. The README mentions Python only for the GUI and build. Whether STAT has been used on PyTorch/mpi4py jobs is unconfirmed.
- I did not verify PRODOMETER's demonstrated scale or whether it was merged into STAT releases.
- Scalasca's wait-state and root-cause (delay) analysis is relevant HPC prior art for stragglers but was not verified in this pass.

---

## Q2. Industry LLM-training systems (papers and internal tools): what layers do they cover, do they group ranks and flag outliers automatically, and at what scale?

### Takeaway
Several production systems published in 2024–2026 already do automated, cross-rank, multi-layer hang localization with outlier flagging:
- **ByteDance ByteRobust (SOSP'25)** clusters py-spy stacks of *all* training processes, including dataloader and checkpoint subprocesses, into dominant vs. outlier groups. It maps the outliers onto TP/PP/DP groups and evicts automatically.
- **ByteDance Mycroft** combines NCCL chunk-level state with py-spy stacks auto-dumped from all ranks. Identical stacks are colored the same on a topology grid.
- **Ant Group FLARE/XPUTimer (NSDI'26, open source)** compares call stacks across ranks for non-communication hangs and reads NCCL ring-step registers via CUDA-GDB for communication hangs.
- **Meta's NCCLX Fault Analyzer** traces per-collective kernel state and RDMA operations, and applies inter-collective dependency rules to find the first stalled collective and the faulty host.

Almost all of these are internal. None found joins GPU power/utilization into the per-class hang signature.

### Cited Findings
**ByteDance**
- **MegaScale (paper, NSDI'24; internal; >10,000 GPUs).** Heartbeats carry IP, pod, hardware info, training status, stdout/stderr (keyword-filtered on the fly) and RDMA traffic metrics. Abnormal status triggers self-check diagnostics and automatic eviction. — [MegaScale NSDI'24 PDF §4.1–4.2](https://www.usenix.org/system/files/nsdi24-jiang-ziheng.pdf)
- MegaScale's 3D-parallel visualization makes "each GPU worker log its own ongoing event upon communication timeout". Nodes with faulty GPUs "are hung and do not log any such information", so they are found by inspecting the logs and data-flow view. Isolation is manual. A CUDA-event timer heat map compares per-machine compute latency to find stragglers. — [MegaScale NSDI'24 PDF §5.1–5.2](https://www.usenix.org/system/files/nsdi24-jiang-ziheng.pdf)
- **ByteRobust (paper, SOSP'25; internal).** For implicit failures (hangs, MFU decline), its Runtime Analyzer:
  - parses each pod's process tree to find training-related processes (torchrun, dataloader, checkpoint);
  - captures stacks with py-spy, alongside PyTorch Flight Recorder;
  - clusters stacks by string matching, treating dominant groups as healthy and the rest as outliers;
  - finds the parallel groups shared by the outliers and evicts those machines.
  
  It triggers on, for example, zero RDMA traffic for 10 minutes, or sharp drops in RDMA or TensorCore utilization. For fail-slow it repeats aggregation every 10 s and over-evicts the group with the most flags over 5 rounds. — [ByteRobust arXiv 2509.16293 §4.1, §5.1, §7](https://arxiv.org/abs/2509.16293)
- ByteRobust's worked hang example: machine 15 (last PP stage) is stuck in `all_gather_into_tensor`, machine 14 in `isend`, machines 12–13 in `irecv`, while machines 0–11 have reached optimizer gradient sync. "The shared parallel group is one PP group (machines 12, 13, 14, and 15)" and is evicted. The design explicitly "favors rapid fault isolation over exhaustive localization". — [ByteRobust arXiv 2509.16293 §5.1, Fig. 7](https://arxiv.org/abs/2509.16293)
- ByteRobust scale: 9,600-GPU three-month dense job and 1-month MoE job, up to 97% ETTR, and 778,135 jobs analyzed. A secondary summary claims deployment on a platform of over 200,000 GPUs, but my fetch of arXiv v4 did not find that figure. — [ByteRobust arXiv](https://arxiv.org/abs/2509.16293); claim of 200k GPUs from [chatpaper summary](https://chatpaper.com/paper/190415)
- ByteRobust's inspections cover NIC state, packet loss and switches; DCGM status, PCIe bandwidth, row remapping and temperature; and dmesg Xid errors. No LLM component is described. Hangs from divergent control flow are not discussed, though 5 of 26 job-hang incidents were attributed to user code. — [ByteRobust arXiv §2.3, §4.1, Table 2](https://arxiv.org/abs/2509.16293)
- **Mycroft (paper, arXiv Sep 2025; internal; deployed since Oct 2024).** It instruments NCCL proxy threads. It logs per-op completion records plus real-time chunk state (`GPU_ready`, `RDMA_transmitted`, `RDMA_done`, `stuck_time`) every ~100 ms, with comm, channel and QP metadata. It flags a failure when no collective op completes in the window, then finds the minimum-progress rank or flow using chunk- and flow-level rules. — [Mycroft arXiv 2509.03018](https://arxiv.org/abs/2509.03018)
- Mycroft: "stack traces of all relevant Python programs are dumped automatically when Mycroft detects a trigger". Stacks are "grouped by process commands across all GPUs and mapped into a topology grid", where "identical call stacks will be marked in the same color". Flight Recorder dumps are integrated. Results: 90% of stuck cases detected in ~15 s and the root cause found within 20 s in ~60% of cases, on jobs of up to tens of thousands of GPUs. Stated limitation: "observability is confined to collective communication… cannot capture application-level intent". — [Mycroft arXiv 2509.03018 (HTML v1)](https://arxiv.org/html/2509.03018v1)
- **Minder (paper, NSDI'25; ByteDance/Tsinghua/Harvard; internal, >1 year in production).** It detects faulty machines from monitoring-metric similarity across machines and how long deviations persist, using per-metric denoising models. Reaction time averages 3.6 s, with precision 0.904 and F1 0.893. Telemetry only; no stacks or collective state. — [Minder NSDI'25](https://www.usenix.org/conference/nsdi25/presentation/deng); [arXiv 2411.01791](https://arxiv.org/abs/2411.01791)
- **"Understanding Stragglers… What-if Analysis" (paper, OSDI'25; NYU+ByteDance Seed).** A five-month trace shows 42.5% of jobs ran at least 10% slower because of stragglers, and computation slowdowns are more common causes than communication. Part of the pipeline became the SMon monitor used by on-call. It is offline straggler attribution, not hang diagnosis. — [USENIX OSDI'25](https://www.usenix.org/conference/osdi25/presentation/lin-jinkun); [arXiv 2505.05713v2](https://arxiv.org/html/2505.05713v2)

**Meta**
- **Llama 3 (paper, Jul 2024; internal tooling; 16,384 H100).** "We extensively use PyTorch's built-in NCCL flight recorder" to capture collective metadata and stack traces, and "automatically dump tracing data on NCCLX watchdog or heartbeat timeout". For stragglers, "we developed tools to prioritize potentially problematic communications from selected process groups". There were 466 interruptions in 54 days (419 unexpected; ~78% confirmed hardware), and >90% effective training time. — [Llama 3 Herd of Models, arXiv 2407.21783 §3.3.4](https://arxiv.org/abs/2407.21783)
- **NCCLX Fault Analyzer (paper, arXiv 2510.20171, Oct 2025, v4 Jan 2026; NCCLX code public in torchcomms).** CollTrace instruments NCCLX at per-collective and RDMA granularity. Analysis rules then detect the first stalled collective and localize the faulty host across multi-dimensional parallelism. It "provides real-time status for each collective kernel (not running, running, finished) on every host". In a model-code case, the analyzer found a TP rank that never joined the last collective while all others had entered the kernel; the cause was a bug that "made that rank hang before scheduling the latest collective". It also handled a NIC failure on an 8K-GPU job. — [NCCLX paper §7.3](https://arxiv.org/abs/2510.20171); code at [torchcomms/comms/ncclx](https://github.com/meta-pytorch/torchcomms/tree/main/comms/ncclx)
- NCCLX's critique of NCCL RAS: (1) it "does not adequately distinguish between original and cascaded failures"; (2) it "lacks the capability to monitor the start and end of collective kernels". — [NCCLX paper §7.3](https://arxiv.org/abs/2510.20171)
- **Meta FR visualization (internal; OSS proof-of-concept PR).** Aligned fr_trace records go to a tabular store. A grid of (rank×PG) × global collective order is color-coded by distinct {collective type, call stack}, and selecting cells shows icicle charts of call stacks. — [PyTorch blog, Flight Recorder (updated 2026-03-26)](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/); PoC [pytorch/pytorch#166095](https://github.com/pytorch/pytorch/pull/166095)
- Meta's observation: "almost all NCCL watchdog timeout errors are caused by collective desync (i.e., mismatch), not collective slowness/hang". CPU-side issues are >60% of root causes and network/hardware 20–30%. — [PyTorch FR blog](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/)

**Alibaba / Tencent / Ant Group / others**
- **C4 / C4D (paper, Alibaba, arXiv 2406.04594; HPCA'25 submission header).** It instruments ACCL at the communicator, operation and transport layers, and modifies CUDA comm kernels to log their own start and finish times. It distinguishes communication hang, non-communication hang, communication slow and non-communication slow. Slow links are localized with a source×destination delay matrix, and non-communication slow ranks from receiver wait chains. Evaluated on 2,400 GPUs; error-induced downtime fell from 31.19% to 1.16%. No stack traces or GPU telemetry. — [C4 arXiv 2406.04594v2](https://arxiv.org/html/2406.04594v2)
- **Greyhound (paper, ATC'25; HKUST+Alibaba; predecessor FALCON).** It detects fail-slow GPUs and links by intercepting communication, then localizes by stress test. It reports >99% accuracy in production and 1.58× throughput on 256 H800s. Slowdown only; no hang support. — [USENIX ATC'25](https://www.usenix.org/conference/atc25/presentation/wu-tianyuan); [FALCON arXiv](https://arxiv.org/html/2410.12588v1); hang limitation per [CCL-D §6.2](https://arxiv.org/abs/2605.04478)
- **Holmes (paper, NSDI'25; Fudan+Tencent).** It localizes "irregular iterations" in real time from communication operators, with cross-iteration analysis. Accuracy is 97.21% in trace simulation, with 30.3 s localization in a prototype. — [USENIX NSDI'25 Holmes](https://www.usenix.org/conference/nsdi25/presentation/yao)
- **Aegis (paper, NSDI'25; Alibaba Cloud; internal, 1 year in production).** A fault diagnosis system for the training service. It cut diagnosis idle time by >97%, restarts by 84% and performance degradation by 71%. Hang-specific mechanics not verified. — [USENIX NSDI'25 Aegis](https://www.usenix.org/conference/nsdi25/presentation/dong)
- **PerfTracker (paper, Alibaba Cloud, arXiv 2506.08528, Jun 2025, v4 Mar 2026; production service on O(10,000)-GPU clusters).** Online fine-grained profiling plus "differential observability" across workers localizes slowdowns to Python functions or GPU operations. It takes 3 min at 3,072 GPUs. Performance, not hang. — [PerfTracker arXiv](https://arxiv.org/abs/2506.08528)
- **FLARE (paper NSDI'26; arXiv 2502.05413 as XPUTimer; Ant Group+SJTU+NUS; open source as DLRover `xpu_timer`).**
  - Instrumentation: a per-process tracing daemon intercepts Python APIs (CPython `PyEval_SetProfile`) and C++ kernels (LD_PRELOAD). Call stacks are reconstructed from timestamp overlap.
  - Non-communication hang: "compare call stacks across ranks — non-communication hang ↔ the diverging rank is faulty".
  - Communication hang: "attach CUDA-GDB to halted processes, read ring-step registers from SASS in parallel — minimum step points to the faulty link". Sub-5-minute localization vs. >30 min for blind NCCL tests.
  - Deployment: 6,000 GPUs for 8–12 months, with 0.43% overhead.
  
  — [FLARE NSDI'26 slides](https://www.usenix.org/system/files/nsdi26_slides-cui.pdf); [arXiv 2502.05413v2](https://arxiv.org/html/2502.05413v2); [code](https://github.com/intelligent-machine-learning/dlrover/tree/master/xpu_timer)
- FLARE's own comparison slide claims "No existing tool spans the full stack" and positions FLARE as "Full-stack, non-intrusive", collecting runtime data "across Python, C++, CUDA, NCCL". The paper describes no explicit clustering or majority-vote algorithm for stack comparison, and no hardware telemetry (power or clocks); GPU underclocking is inferred from kernel FLOPS. CUDA-GDB localization took 29.4–309.2 s on 16 A100s. — [FLARE slides p.5, p.7](https://www.usenix.org/system/files/nsdi26_slides-cui.pdf); [arXiv v2](https://arxiv.org/html/2502.05413v2)
- **CCL-D (paper, PPoPP'26, Best Paper nominee; Ant Group+UCAS).**
  - Signals: in-kernel SendCount/RecvCount and Send/Recv rates, plus a per-rank "Operation Type Set" (algorithm, protocol, size, op name) for mismatch detection.
  - Results: 4,000 GPUs for 1 year; hangs localized in 6 min end to end and ~150 ms in analysis.
  - Its baseline table says "stack analysis covers all hang anomalies but fails to detect slow ones" and "depends on expert knowledge to compare stack differences". It also says RAS "can only identify Not-Entered-Hang".
  
  — [CCL-D arXiv 2605.04478](https://arxiv.org/abs/2605.04478); [PPoPP'26 listing](https://ppopp26.sigplan.org/details/PPoPP-2026-papers/19/CCL-D-A-High-Precision-Diagnostic-System-for-Slow-and-Hang-Anomalies-in-Large-Scale-)
- **Megatrace (paper, ICDCS'26; Beihang+Infrawaves+China Unicom; stated open source).** It instruments the NCCL "narrow waist", builds a runtime/trace graph from training configuration, and localizes hangs and slowdowns by critical-path analysis. It claims 100% hang-detection precision and 0.16% overhead. — [Megatrace ICDCS'26 PDF](https://zhangmenghao.github.io/papers/ICDCS2026-Megatrace.pdf)
- **ARGUS (paper, arXiv 2606.20374, Jun 2026; >10,000-GPU production for 6 months).**
  - Layers: py-spy CPU call stacks, CUDA events at framework phase boundaries, and CUPTI kernel activity.
  - Analysis: "parallelism-group-aware" comparison, with Wasserstein-distance kernel outliers.
  - Scope: fail-slow only. LLM-agent RCA is "under development".
  
  — [ARGUS summary page](https://www.emergentmind.com/papers/2606.20374)
- **L4 (paper, FSE'25; CUHK+Huawei Cloud).** It extracts failure-indicating log events and uses Isolation Forest over per-node log-event vectors to rank faulty nodes (top-1 65.8%, top-8 91.2%), on 100 failed jobs averaging 632 accelerators. No LLM. — [L4 arXiv 2503.20263](https://arxiv.org/html/2503.20263v1)
- **Huawei Ascend MindCluster FaultDiag (shipped).** It does log-based root-cause node analysis, fault events, device resources and network congestion. msProbe targets NaN/INF localization, not hangs. — [MindCluster FaultDiag intro](https://gitcode.com/Ascend/mind-cluster/blob/master/docs/en/faultdiag/introduction.md); [msProbe README](https://gitcode.com/Ascend/msprobe/blob/master/README_EN.md)

### Inferences
- The proposal's specific example (998 ranks in a collective, 1 rank in `dataloader.py`) is the canonical case that ByteRobust (with dataloader and checkpoint subprocess coverage) and FLARE (call-stack divergence) already handle automatically in production. Mycroft adds NCCL-progress-based triggering within ~15 s, the analogue of "freeze when collective progress stops".
- ByteRobust is the closest match to the whole proposal: an agent per pod, triggers on loss of RDMA/TensorCore activity, py-spy across all processes, clustering into dominant and outlier groups, topology mapping and automated action. It is internal-only and reports parallel groups and machines, not a human-readable class table with telemetry.
- No industrial system found puts GPU power or utilization *into the class signature* of a hang report (e.g. "100% util at 90 W"). Telemetry is used as a *trigger* (ByteRobust uses TensorCore utilization and RDMA traffic) or as a separate straggler signal (Minder, Megatron). This is a real but narrow gap.
- Note the convergence of four separate groups (ByteDance, Ant, Meta, Alibaba) on "compare per-rank state, find the minority or least-progressed". It signals the core idea is now table stakes, not a novelty.

### Gaps
- I could not confirm whether MegaScale itself collected py-spy stacks. The paper describes event logging on timeout, not stack dumps.
- Microsoft (SuperBench and related), Google internal Pathways/TPU hang tooling, Kuaishou and DeepSeek hang-diagnosis tooling were not found or verified. No public hang-diagnosis papers surfaced from them in this search.
- Whether Meta's Fault Analyzer analysis code (not just NCCLX) is in the public torchcomms repo is unverified.
- Megatrace's deployment scale and GitHub link were not extracted.

---

## Q3. Open-source and vendor tooling you can get today: what does each capture at hang time, and does it compare ranks automatically?

### Takeaway
The open-source pieces now cover every layer the proposal names, but in separate tools that do not cluster ranks:
- PyTorch's experimental `torch.distributed.debug` server (late 2025) fans out to all ranks and collects faulthandler Python stacks, py-spy Python+native stacks (with subprocesses), and CPU+NCCL Flight Recorder tables. It shows one block per rank, with no grouping.
- NCCL RAS (≥2.24) groups ranks by collective count and prints outlier groups.
- NVIDIA NVRx now captures py-spy, gdb and cuda-gdb per rank on hang (main branch, Oct–Nov 2026). Separately it analyzes FR dumps for the "wavefront" of missing ranks, with an optional LLM summary.

Commercial offerings (CoreWeave GPUSD, NVIDIA Mission Control/Recovery, Datadog) do NCCL-level hang and straggler rank attribution. Meta's own blog (Mar 2026) says PyTorch "does not currently provide any diagnostic tools" for distributed visualization of CPU call stacks to pair with FR.

### Cited Findings
**PyTorch (shipped, open source)**
- **Flight Recorder (FR).** It is "a per-rank, CPU-side ring buffer" recording collective type, state (not scheduled → scheduled → started → completed), dtype, sizes, a per-PG sequence ID, and "the CPU-side call stack *from which the NCCL collective was scheduled* (both Python and C++ call stacks can be recorded)". With `TORCH_NCCL_DUMP_ON_TIMEOUT`, a TCPStore side channel broadcasts the timeout so all ranks dump. Meta reports a "near 100%" full-dump rate. — [PyTorch FR blog](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/)
- **fr_trace.** It aligns records from all ranks per PG and "enumerates all NCCL collective mismatches, outputting the participating ranks…, collective metadata, and the collective call stack for one representative participating rank". Offline post-mortem analysis is deliberately preferred over real-time. — [PyTorch FR blog](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/)
- Meta's own gap statement: "FR needs to be coupled with a similar distributed visualization of CPU main thread call stacks… While PyTorch does not currently provide any diagnostic tools for this, the underlying telemetry could be collected using OSS tools like py-spy." — [PyTorch FR blog (updated 2026-03-26)](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/)
- **torch.distributed.debug server (experimental).** Announced 2025-11-27 by d4l3k, "tested… for 100k ranks with simple requests". The frontend runs on rank 0 and fans out to per-rank worker servers. — [PyTorch dev-discuss: Distributed Debug Server](https://dev-discuss.pytorch.org/t/distributed-debug-server/3274)
- Debug server endpoints and dumps (docs v2.15):
  - `/stacks` uses faulthandler and "displays a `<pre>` block per rank".
  - `/pyspy_dump` gives py-spy Python and optionally native stacks, with `native=1` and `subprocesses=1`.
  - FR CPU and NCCL tables, TorchComms FR, on-demand profiler, wait counters and TCPStore are also available.
  - Periodic dumps run every 60 s by default via `dump_dir`.
  
  No cross-rank grouping of stacks is described. — [PyTorch 2.15 distributed docs, torch.distributed.debug HTTP Server](https://docs.pytorch.org/docs/2.15/distributed.html)
- The FR+debug-server tutorial: "the frontend on rank 0 fetches FR data from all ranks and writes a human-readable table" with a `missing_ranks` column (e.g. `{1} ← MISMATCH`). Matching the stuck rank's stack to its cause is left to the reader via a "What to Look For" table. — [PyTorch tutorial: Debug hangs with Flight Recorder](https://docs.pytorch.org/tutorials/intermediate/debug_hangs_with_flight_recorder.html)
- **`TORCH_DISTRIBUTED_DEBUG=DETAIL`.** It wraps process groups to run `monitored_barrier` ("reports ranks which are stuck"), then checks "that all collective functions match and are called with consistent tensor shapes". A mismatch becomes an error instead of a hang. It "may impact the application performance". — [PyTorch 2.15 distributed docs](https://docs.pytorch.org/docs/2.15/distributed.html)

**NVIDIA (shipped, open source unless noted)**
- **NCCL RAS (since NCCL 2.24).**
  - A RAS thread in every process forms a side network; `ncclras` (or telnet to port 28028) returns job STATUS.
  - It "groups together the ranks with the same relevant property, such as the count of issued collective operations". Example warning: MISMATCH, 26 ranks at op 6650 vs. 6 at 6649. "If a group constitutes an outlier, RAS prints additional information about each group member". Dead processes show as INCOMPLETE/DEAD.
  - From 2.26, counts are broken down per op type. RCCL has ported it.
  
  — [NCCL RAS docs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html); [NVIDIA blog, NCCL 2.24](https://developer.nvidia.com/blog/networking-reliability-and-observability-at-scale-with-nccl-2-24); [RCCL RAS docs](https://rocm.docs.amd.com/projects/rccl/en/latest/userguide/source/troubleshooting/ras.html)
- **nvidia-resiliency-ext (NVRx), FR attribution** (trace_analyzer first committed Jul 2025; v0.4.1 Jul 2025). `CollectiveAnalyzer` groups FR collectives by PG and sequence ID, finds "the wavefront… the process group boundary where collectives diverge", and returns the missing ranks there as root-cause suspects. It also returns STOP/CONTINUE. Optional `--health-check`, and `--llm-analyze` ("LLM pass over the structured findings"; default model listed as `nvidia/nemotron-3-super-120b-a12b`, requires `LLM_API_KEY` and langchain-openai). — [NVRx fr_attribution.py](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/main/src/nvidia_resiliency_ext/attribution/trace_analyzer/fr_attribution.py); flags and model per [NVRx fr-analysis skill page](https://www.skills.sh/nvidia/nvidia-resiliency-ext/fr-analysis) and [mirror](https://mcpservers.org/agent-skills/nvidia/fr-analysis); [NVRx releases](https://github.com/NVIDIA/nvidia-resiliency-ext/releases)
- **NVRx attribution package, logs.** It ships restart-agent/attrsvc and FR analysis. The restart agent "builds deterministic log evidence, optionally asks an LLM for structured current-log interpretation", and emits STOP/RESTART. Legacy LogSage (an LLM log analyzer) and a `combined_log_fr` LLM-merge module are kept source-only. — [NVRx attribution README](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/main/src/nvidia_resiliency_ext/attribution/README.md); [restart-agent docs](https://nvidia.github.io/nvidia-resiliency-ext/_sources/attribution/features/restart-agent.rst.txt)
- **NVRx timeout dumps** (docs first committed 2026-10-22, updated 2026-11-16; on main after v0.7.0 of 2026-09-16).
  - Scope: "NVRx can capture Python, native CPU, and CUDA diagnostics when a selected workload section times out", via `--ft-timeout-dump-tools=pyspy,gdb,cuda-gdb`, with a 30 s total capture grace.
  - Output: dump blocks carry host, cycle, global_rank, local_rank and pid "so the aggregated file can be correlated with a rank".
  - Limitation: "Capture targets only the training worker PID… not… DataLoader workers or an async checkpoint-save worker".
  - No cross-rank clustering is described. — [NVRx timeout_dump.rst](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/main/docs/source/fault_tolerance/timeout_dump.rst)
- **NVRx straggler detection.** Per-section CPU scores and an optional GPU score from CUDA kernel timing. Scores are "relative" (best rank as reference) or "individual" (own best history), ranks below threshold are flagged, and results can be gathered on rank 0. No power or temperature. — [NVRx straggler usage guide](https://nvidia.github.io/nvidia-resiliency-ext/straggler_det/usage_guide.html)
- **NVRx hang detection** is section-based (with legacy heartbeats) inside InJob restart. Docs are v0.7.0. — [NVRx docs index](https://nvidia.github.io/nvidia-resiliency-ext/)
- **Megatron-LM `StragglerDetector`.** With `--log-straggler` it logs per-iteration min/max with rank for round-trip time, power, temperature, utilization and clock (`MnRtt/Rnk … MxPwr/Rnk … MnUtl/Rnk`). This is cross-rank GPU telemetry with the outlier rank named, but for stragglers, not hangs. — [DeepWiki summary of Megatron straggler utility (third-party)](https://deepwiki.com/JinjieNi/MegaDLMs/5.4-performance-utilities); [Megatron Core utils API docs](https://docs.nvidia.com/megatron-core/developer-guide/0.17.0/apidocs/core/core.utils.html)
- **NVIDIA Mission Control (commercial, GB200/GB300).** 2.0.0 added an autonomous recovery engine including straggler detection. Autonomous Job Recovery performs "anomaly detection, attribution, and isolation" for application stalls, persistent performance drops, stragglers and crashes, then restarts on healthy resources. An NVIDIA blog reports ~200 jobs/day, ~8,550 anomaly detections over Jul 9–Oct 9, and mean detection/recovery latencies of 69 s and 94 s. The year and relation to "NVIDIA Recovery" branding are unclear. — [Mission Control 2.0.0 release notes](https://docs.nvidia.com/mission-control/docs/systems-quick-start-guide/2.0.0/nmc-release-notes.html); [AJR overview 2.1.0](https://docs.nvidia.com/mission-control/docs/systems-quick-start-guide/2.1.0/ajr/ajr-overview.html); [NVIDIA developer blog](https://developer.nvidia.com/blog/?p=124491)

**Clouds and observability vendors (commercial)**
- **CoreWeave GPU Straggler Detection (GPUSD; SUNK/Mission Control).** It hooks NCCL through `NCCL_PROFILER_PLUGIN` (NCCL ≥2.28.2), flags the rank and node that fall out of sync "including ranks that stall outright", and shows Grafana tables (GPU Straggler; Slow NCCL Operations). It is on by default in SUNK ≥8.0.0. NCCL layer only. — [CoreWeave docs: enable GPU straggler detection](https://docs.coreweave.com/products/sunk/optimize_workloads/enable-gpu-straggler-detection); [CoreWeave straggler detection](https://docs.coreweave.com/products/sunk/manage_sunk/straggler-detection)
- **Datadog GPU Monitoring for training (Early Access Preview).** "Root-cause analysis for stalled or failed runs" is described as agentic, attributing to hardware, communication, memory bandwidth or scheduling. It captures CUDA and NCCL activity via the Datadog C SDK. No stack or per-rank grouping is documented. — [Datadog docs: training workloads](https://docs.datadoghq.com/gpu_monitoring/training/); [Datadog GPU Monitoring press release](https://www.datadoghq.com/about/latest-news/press-releases/datadog-gpu-monitoring-launch/)
- **Ray.** The dashboard "Stack Trace" uses py-spy per worker, with `native=1` on Linux and `subprocesses=1`. `ray stack` dumps all Ray workers on the *current node*. No cross-worker grouping. — [Ray docs: Debugging Hangs](https://docs.ray.io/en/latest/ray-observability/user-guides/debug-apps/debug-hangs.html)
- **Google Cloud TPU `cloud-tpu-diagnostics`.** It periodically collects Python stack traces on each TPU VM (default every 10 min) and an agent uploads them to Cloud Logging. MaxText's "Megascale hangs" playbook uses them to confirm an input-pipeline stall when a TPU's program counter is 0. No cross-host grouping. — [MaxText Megascale hang playbook](https://maxtext.readthedocs.io/en/latest/guides/monitoring_and_debugging/megascale_hang_playbook.html); [Google Cloud TPU debugging docs](https://docs.cloud.google.com/tpu/docs/troubleshooting/debugging?hl=en)

### Inferences
- The proposal's "py-spy only sees one process" premise is outdated. The PyTorch debug server (all ranks, including subprocesses), ByteRobust and Mycroft (all ranks) and Ray (per node) all fan py-spy out. "Flight Recorder only sees collectives" is accurate about state, but FR does record the Python and C++ *scheduling* stack for each collective.
- The open-source state of the art as of Nov 2026 can be pieced together: debug server (Python+native stacks, FR) + NCCL RAS (collective counts grouped) + NVRx (cuda-gdb, FR wavefront, LLM summary) + DCGM. No open-source tool fuses these into one per-rank signature and clusters it. That integration layer, presented as a STAT-style class table, is the most defensible remaining open-source niche.
- The "freeze a rolling buffer when progress stops" mechanism already exists: FR is a ring buffer dumped on watchdog timeout or TCPStore signal, and Mycroft triggers on "no Coll Op completes in the window". A progress-stall trigger far shorter than PyTorch's default 10-minute timeout is still a practical differentiator for open-source users.

### Gaps
- I did not verify whether DLRover's open-source `xpu_timer` ships the stack-comparison hang analysis or only the tracing daemon.
- Linaro DDT's Python support details and maximum demonstrated process counts were not retrieved.
- W&B, Anyscale, SkyPilot, Lambda, Together, Modal: no hang-localization features found in this pass (not searched exhaustively).
- Dynolog/Kineto/Holistic Trace Analysis were not re-verified here. They are generally performance-trace tools (on-demand profiling and trace analysis), not hang classifiers.

---

## Q4. Layer-by-layer comparison: who captures what, and who groups ranks and flags outliers?

### Takeaway
Across ~25 systems, the layers the proposal combines are each covered several times. Automated cross-rank grouping with outlier flagging exists in STAT (stacks), NCCL RAS (collective counts), ByteRobust and Mycroft (stacks + parallel topology / NCCL state), FLARE (stacks + kernel registers), the NCCLX Fault Analyzer (collective kernel state) and AutomaDeD (control-flow models). The missing combination is open-source + Python/native stacks + FR/NCCL state + kernel state + GPU power/util telemetry, merged into a single class table. No found system puts GPU power/util into the hang-class signature.

### Cited Findings
Legend: Y = covered, P = partial, — = not documented. Sources are per row.

| System (date) | Py stack | Native stack | CUDA kernel state | Collective/NCCL state | GPU telemetry | Network | Automated | Groups ranks / flags outlier | Scale shown | Availability | LLM | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| STAT (2007–; v4.2.1) | — | Y | P (top-of-stack via cuda-gdb) | — | — | — | P (merge automatic; launch manual or via ATP) | Y equivalence classes in prefix tree | 208K procs (BG/L, 2008) | OSS (BSD); in HPE Cray PE | No | [GitHub](https://github.com/LLNL/STAT), [SC08](https://ftp1.cs.wisc.edu/par-distr-sys/papers/Lee08ScalingSTAT.pdf), [man](https://cpe.ext.hpe.com/docs/26.03/debugging-tools/stat/man/stat-cl.1.html) |
| Cray ATP | — | Y | — | — | — | — | Y on crash | Y (merged tree) | HPC scale | Commercial | No | [NERSC](https://docs.nersc.gov/tools/debug/stat_atp/) |
| STAT-TO (SC09) / PRODOMETER (PLDI'14) | — | Y | — | — | — | — | Y analysis | Y least-progressed task | — | Research | No | [SC09](https://ftp1.cs.wisc.edu/par-distr-sys/papers/Miller09ScalableDebugging.pdf), [PLDI'14](https://www.academia.edu/8291864/Accurate_application_progress_analysis_for_large_scale_parallel_debugging) |
| AutomaDeD (DSN'10/SC'11) | — | P (MPI control flow) | — | P (MPI calls) | — | — | Y | Y clustering + outliers | thousands of tasks | Research (LLNL) | No | [OSTI](https://www.osti.gov/biblio/1010829), [SC11](https://portal.fis.tum.de/en/publications/large-scale-debugging-of-parallel-tasks-with-automaded/) |
| ParaStack (SC17) | — | Y (sampled) | — | P (in/out MPI) | — | — | Y timeout-free detection | Y faulty procs (compute hangs) | Stampede | Research | No | [paper](https://www.cs.ucr.edu/~hli035/publications/papers/parastack_sc17_hli.pdf) |
| DDT / TotalView | P | Y | Y (CUDA) | — | — | — | No (interactive) | P merged view w/ groups | "thousands" | Commercial | No | [DDT](https://docs.linaroforge.com/26.0/html/forge/ddt/controlling_program_execution/viewing_stacks_in_parallel.html), [TotalView](https://help.totalview.io/classicTV/current/html/User_Guides/ParallelBacktraceView.html) |
| PyTorch FR + fr_trace (2024–) | P (stack at scheduling) | P (C++ at scheduling) | P (started/completed via CUDA events) | Y | — | — | Y dump; offline analysis | Y missing ranks / mismatches | Meta fleet | OSS | No | [blog](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/) |
| torch.distributed.debug (Nov 2025–) | Y | Y (py-spy native) | — | Y (FR tables) | — | — | P (periodic dumps / on demand) | — (per-rank blocks; FR missing-ranks table) | 100k ranks (simple requests) | OSS, experimental | No | [docs](https://docs.pytorch.org/docs/2.15/distributed.html), [dev-discuss](https://dev-discuss.pytorch.org/t/distributed-debug-server/3274) |
| NCCL RAS (2.24+, 2025) | — | — | — | Y (op counts, comm state) | — | P (unreachable procs) | Y on query | Y groups by op count, outlier detail | job-wide | OSS (NCCL, RCCL) | No | [docs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html) |
| NVRx (v0.4–0.7, main Nov 2026) | Y (py-spy on timeout) | Y (gdb) | Y (cuda-gdb) | Y (FR wavefront) | P (health checks) | — | Y | P (FR missing ranks; no stack clustering) | — | OSS | Optional | [timeout dumps](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/main/docs/source/fault_tolerance/timeout_dump.rst), [fr_attribution](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/main/src/nvidia_resiliency_ext/attribution/trace_analyzer/fr_attribution.py) |
| Megatron StragglerDetector | — | — | P (timing) | — | Y (power/temp/util/clock) | — | Y | Y min/max rank (stragglers) | — | OSS | No | [DeepWiki](https://deepwiki.com/JinjieNi/MegaDLMs/5.4-performance-utilities) |
| MegaScale (NSDI'24) | — | — | P (CUDA-event timers) | P (ongoing op logged at timeout) | — | Y (RDMA traffic) | P | P (visual; manual isolation) | >10k GPUs | Internal | No | [paper](https://www.usenix.org/system/files/nsdi24-jiang-ziheng.pdf) |
| Llama 3 / Meta FR use (2024) | P | P | — | Y (FR, NCCLX) | — | — | Y dump on timeout | P (straggler prioritization) | 16k H100 | Internal | No | [arXiv](https://arxiv.org/abs/2407.21783) |
| Meta NCCLX Fault Analyzer (2025) | — | — | Y (kernel not-running/running/finished) | Y (CollTrace) | — | Y (RDMA ops) | Y | Y first stalled collective + faulty host | 8K GPU case; 100k+ framework | Internal analyzer; NCCLX code OSS | No | [arXiv](https://arxiv.org/abs/2510.20171) |
| Meta agentic FR debugging (@Scale, Jun 2026) | Y (per-rank stacks) | — | — | Y (FR) | — | — | Y (agent) | Y clusters ranks into behavioral groups | — | Internal | Yes | [@Scale](https://atscaleconference.com/leveraging-agents-to-debug-nccl-watchdog-timeouts/) |
| ByteRobust (SOSP'25) | Y (py-spy, incl. subprocs) | — | — | P (FR) | P (TensorCore util as trigger; DCGM) | Y (RDMA trigger, NIC) | Y incl. eviction | Y dominant vs outlier + parallel-group mapping | 9,600-GPU jobs | Internal | No | [arXiv](https://arxiv.org/abs/2509.16293) |
| Mycroft (2025) | Y (py-spy auto on trigger) | — | P (GPU_ready chunk counters) | Y (proxy/chunk/flow) | — | Y (RDMA/QP) | Y | Y identical stacks colored; min-progress rank | tens of thousands of GPUs | Internal | No | [arXiv](https://arxiv.org/html/2509.03018v1) |
| Minder (NSDI'25) | — | — | — | — | Y (machine metrics) | Y (e.g. PFC) | Y | Y machine-similarity outlier | production, >1 yr | Internal | No | [NSDI](https://www.usenix.org/conference/nsdi25/presentation/deng) |
| C4D (2024) | — | — | Y (kernel start/finish) | Y (ACCL) | — | Y (per-connection) | Y | Y delay matrix | 2,400 GPUs | Internal | No | [arXiv](https://arxiv.org/html/2406.04594v2) |
| FLARE/XPUTimer (NSDI'26) | Y (intercepted APIs) | P (hooked C++ kernels) | Y (CUDA events; cuda-gdb registers) | Y | — | P (RDMA error codes) | Y | Y stack divergence; min ring step | 6,000 GPUs | OSS (DLRover xpu_timer) | No | [slides](https://www.usenix.org/system/files/nsdi26_slides-cui.pdf), [arXiv](https://arxiv.org/html/2502.05413v2) |
| CCL-D (PPoPP'26) | — | — | Y (in-kernel send/recv counts) | Y | — | P | Y | Y faulty rank | 4,000 GPUs | Internal (Ant) | No | [arXiv](https://arxiv.org/abs/2605.04478) |
| Megatrace (ICDCS'26) | — | — | — | Y (NCCL narrow waist) | — | P | Y | Y critical path | production deployments | Stated OSS | No | [PDF](https://zhangmenghao.github.io/papers/ICDCS2026-Megatrace.pdf) |
| ARGUS (2026) | Y (py-spy) | — | Y (CUPTI) | P | P (TSDB metrics) | — | Y | Y group-aware outliers (fail-slow only) | >10k GPUs | — | Planned | [summary](https://www.emergentmind.com/papers/2606.20374) |
| CoreWeave GPUSD | — | — | — | Y (NCCL profiler plugin) | P (dashboards) | — | Y | Y rank+node causing hang | — | Commercial | No | [docs](https://docs.coreweave.com/products/sunk/optimize_workloads/enable-gpu-straggler-detection) |
| NVIDIA Mission Control AJR | — | — | — | — | P | — | Y | Y attribution/isolation (mechanism undocumented) | ~200 jobs/day | Commercial | — | [docs](https://docs.nvidia.com/mission-control/docs/systems-quick-start-guide/2.1.0/ajr/ajr-overview.html) |

### Inferences
- The proposal's layer set (Python stack + native stack + CUDA kernel + NCCL state + GPU telemetry + network) is fully covered only by *combinations* of tools. Among single systems, ByteRobust, Mycroft and FLARE each cover 3–5 layers. NVRx (open source) is closest in *capture* breadth (py-spy+gdb+cuda-gdb+FR) but lacks clustering. The PyTorch debug server is closest in *fan-out at scale* but lacks grouping.
- "Odd rank flagged automatically" is not novel in any layer taken alone. The integration with a joint signature and telemetry is the only part not documented anywhere.

### Gaps
- Several cells marked "—" mean "not documented in the sources read", not "proven absent".
- Scale figures are self-reported by the authors. No independent replication found.

---

## Q5. Does anyone already use LLMs for cross-rank hang diagnosis?

### Takeaway
Yes, but it is early. NVIDIA NVRx ships an optional LLM pass over FR analysis (`--llm-analyze`) and an LLM-assisted restart agent and log analyzer. Meta presented (Jun 2026) an agent that clusters ranks into behavioral groups from FR and stacks, walks back to the earliest divergence and maps stacks to code. Datadog markets "agentic" root-cause analysis for stalled runs, and ARGUS lists LLM-agent RCA as in development. None publishes accuracy numbers for LLM-based hang localization.

### Cited Findings
- NVRx FR attribution: optional LLM summarization of structured FR findings (default model listed as `nvidia/nemotron-3-super-120b-a12b`). — [NVRx fr-analysis skill page](https://www.skills.sh/nvidia/nvidia-resiliency-ext/fr-analysis); code comment "Uses LLM to analyze the output if requested" in [fr_attribution.py](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/main/src/nvidia_resiliency_ext/attribution/trace_analyzer/fr_attribution.py)
- NVRx restart agent "optionally asks an LLM for structured current-log interpretation". Legacy LogSage and `combined_log_fr/llm_merge.py` merge log and FR analyses via LLM (source-only). — [NVRx attribution README](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/main/src/nvidia_resiliency_ext/attribution/README.md)
- Meta @Scale 2026, "Leveraging Agents to Debug NCCL Watchdog Timeouts" (Phillip Liu et al., posted 2026-06-25). The agent (1) builds "a rank-aligned view of last-known progress", (2) "cluster[s] ranks into behavioral groups", (3) walks back to the earliest diverging sequence number, (4) maps stacks to code to identify "the rank-dependent condition", and (5) suggests minimal instrumentation. No metrics are reported. — [@Scale article](https://atscaleconference.com/leveraging-agents-to-debug-nccl-watchdog-timeouts/)
- Datadog training GPU monitoring: agentic root-cause analysis for stalled or failed runs (Early Access Preview). — [Datadog docs](https://docs.datadoghq.com/gpu_monitoring/training/)
- ARGUS: "LLM-based agent integration" for RCA is "under development". — [ARGUS summary](https://www.emergentmind.com/papers/2606.20374)
- L4 (Huawei Cloud/CUHK) does log-based failure diagnosis *without* LLMs, using Drain, Isolation Forest and DTW. — [L4 arXiv](https://arxiv.org/html/2503.20263v1)
- AidAI (arXiv 2506.01481) is an LLM-based incident diagnosis system for cloud AI workloads, not specific to training hangs (per search summary; not read in full). — [AidAI arXiv](https://arxiv.org/html/2506.01481v1)

### Inferences
- An "LLM explains the class table" feature would not be novel by itself in Nov 2026. Meta's agent workflow is nearly the proposal's aggregator with an LLM narrative on top. Feeding the LLM a *pre-clustered, multi-layer* signature table, rather than raw logs or FR, is a reasonable but incremental angle.

### Gaps
- No quantitative evaluation of LLM-based hang root-causing was found in any source.

---

## Q6. Divergent control flow (ranks take different branches and skip or reorder a collective): what detects it, statically or dynamically?

### Takeaway
HPC has dedicated static+dynamic checkers. PARCOACH flags rank-dependent branches that can lead to different collective sequences and inserts runtime checks; MUST covers MPI deadlocks. In PyTorch, detection is mostly dynamic and post hoc:
- `TORCH_DISTRIBUTED_DEBUG=DETAIL` checks collective type and shape at runtime, at a performance cost.
- FR and fr_trace detect missing ranks and mismatched type or call stack after a timeout.
- Meta's agent maps the divergence to the rank-dependent condition.

I found no static analyzer for rank-dependent collective participation in PyTorch/Python code. That is a genuine open niche.

### Cited Findings
- **PARCOACH (GCC/LLVM, Inria/CEA).** Static per-communicator CFG analysis finds conditionals ("flow divergences") whose branches could lead to different collective sequences. A filter removes divergences not dependent on process rank. Runtime checks are inserted where static proof fails, which "stop execution before processes block inside a mismatched collective" and pinpoint the responsible divergence. An interprocedural extension followed in 2018. — [Saillard, Carribault, Barthou (HAL)](https://www.labri.fr/perso/barthou/ps/hal-01078762.pdf); [SC18 Correctness workshop](https://sc18.supercomputing.org/proceedings/workshops/workshop_pages/ws_corr101.html)
- Meta's cause taxonomy for FR-diagnosed timeouts includes asymmetric PT2 compilation, cross-rank data imbalance (one rank exits the loop early), improper error handling (except-clauses with collectives) and cross-PG GPU reordering (mitigated by `NCCL_LAUNCH_ORDER_IMPLICIT` in NCCL 2.26). Divergence shows up as a missing rank or a mismatch in collective type or call stack. — [PyTorch FR blog](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/)
- Meta case study: metric-aggregation collectives were skipped by ranks meeting data-dependent conditions. They were found by comparing FR collective and CPU call stacks. — [PyTorch FR blog](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/)
- PT2 "compiler collectives" were introduced because data-dependent compile-time differences across ranks caused timeouts. — [PyTorch FR blog](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/)
- `TORCH_DISTRIBUTED_DEBUG=DETAIL` checks that "all collective functions match and are called with consistent tensor shapes", turning hangs into errors. — [PyTorch 2.15 distributed docs](https://docs.pytorch.org/docs/2.15/distributed.html)
- NCCLX Fault Analyzer localized a TP rank that never scheduled the last collective because of a model-code bug. — [NCCLX paper §7.3](https://arxiv.org/abs/2510.20171)
- CCL-D's "Operation Type Set" detects inconsistent operations ("IO" hangs) across ranks, which accounted for 2 of 18 captured production hang cases. — [CCL-D arXiv](https://arxiv.org/abs/2605.04478)
- Meta's agent suggests probes such as a per-rank step counter, a tensor-metadata hash before each collective, and asserting that a decision is identical across ranks. — [@Scale article](https://atscaleconference.com/leveraging-agents-to-debug-nccl-watchdog-timeouts/)

### Inferences
- A cross-rank stack-class table *naturally* surfaces control-flow divergence: the odd class sits at a different source line. That is the proposal's strongest use case, and also exactly the case ByteRobust and FLARE already target.
- A "PARCOACH for PyTorch" (a static or trace-based check that collective participation does not depend on rank-local data) appears unclaimed. So does a cheap always-on collective-fingerprint check, cheaper than `DETAIL`.

### Gaps
- No paper or tool was found that statically detects rank-dependent collective participation in Python/PyTorch programs. The search was not exhaustive (MLSys/ICSE proceedings were not combed).

---

## Q7. Verdict: is the proposal's gap real, partially real, or already filled?

### Takeaway
**Mostly filled; partially real in a narrow, integration-level sense.** The claim as worded is false in three ways:
- STAT has produced automatic equivalence-class stack tables across 100K+ ranks since 2007–2008.
- ByteRobust, Mycroft, FLARE and Meta's NCCLX Fault Analyzer already combine multiple layers across thousands of GPUs and automatically flag the odd rank or group in production.
- Open-source PyTorch, NCCL and NVRx tooling now collects every named layer from all ranks.

What remains unfilled:
- an open-source, framework-agnostic tool that fuses per-rank Python+native stacks, FR/NCCL progress, CUDA kernel state and GPU telemetry (power/util/clocks) into one joint signature;
- STAT-style merging of those signatures into a human-readable class table with least-progressed and outlier ranking;
- triggering on progress stall rather than a 10-minute timeout;
- static or dynamic prevention of divergent-control-flow collective mismatches in Python.

### Cited Findings
- STAT equivalence classes at 208K processes. — [Lee et al. SC08](https://ftp1.cs.wisc.edu/par-distr-sys/papers/Lee08ScalingSTAT.pdf); [STAT README](https://github.com/LLNL/STAT)
- ByteRobust clusters stacks into dominant vs. outlier and maps them to parallel groups automatically. — [ByteRobust arXiv §5.1](https://arxiv.org/abs/2509.16293)
- Mycroft auto-dumps and groups identical stacks across GPUs alongside NCCL progress state. — [Mycroft arXiv](https://arxiv.org/html/2509.03018v1)
- FLARE compares call stacks across ranks plus CUDA-GDB kernel registers, and claims "full-stack" (Python, C++, CUDA, NCCL) coverage; open source. — [FLARE slides](https://www.usenix.org/system/files/nsdi26_slides-cui.pdf); [arXiv v2](https://arxiv.org/html/2502.05413v2)
- NCCL RAS groups ranks by collective count and prints outlier groups (shipped). — [NCCL RAS docs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html)
- PyTorch's own blog concedes no OSS distributed CPU-stack visualization to pair with FR. — [PyTorch FR blog](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/)
- The PyTorch debug server shows per-rank stack blocks without grouping. — [PyTorch 2.15 docs](https://docs.pytorch.org/docs/2.15/distributed.html)
- NVRx captures py-spy, gdb and cuda-gdb per rank but does not cluster, and skips dataloader and checkpoint subprocesses. — [NVRx timeout_dump.rst](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/main/docs/source/fault_tolerance/timeout_dump.rst)
- CCL-D notes that stack analysis "depends on expert knowledge to compare stack differences" and "fails to detect slow ones, since stack states remain identical across ranks". — [CCL-D arXiv](https://arxiv.org/abs/2605.04478)

### Inferences
- **Claims the proposal should drop:** "nobody groups ranks by state" (STAT, RAS, ByteRobust, Mycroft); "single-layer only" (ByteRobust, Mycroft and FLARE are multi-layer); "py-spy only sees one process" (debug server, ByteRobust, Mycroft).
- **Claims the proposal can defend, with care:**
  1. *Open, vendor-neutral, zero-code-change* multi-layer capture plus clustering for PyTorch users outside hyperscalers. All the multi-layer production systems except FLARE are internal, and FLARE's tracer requires LD_PRELOAD/PyEval hooks and is tied to DLRover.
  2. *Joint signature* (stack frame + FR seq/state + kernel-in-flight + GPU power/util/SM clock + NIC counters) as the clustering key. No found system uses telemetry inside the hang class. Power/util could plausibly separate "spinning in an NCCL kernel waiting" (an inferred signature of reported-high util at modest power) from "idle, CPU-stuck" (0% util). That interpretation is my inference; no source found validates it, and it should be tested empirically.
  3. *A STAT-style readable verdict table* with least-progressed ranking across PGs (PRODOMETER/NCCLX-style dependency), versus ByteRobust's eviction-oriented output or fr_trace's mismatch list.
  4. *Progress-stall trigger plus pre-hang ring buffer of stacks and telemetry* (FR buffers collectives, not stacks or telemetry).
- Expect reviewers to cite ByteRobust (SOSP'25) and STAT (IPDPS'07/SC'08) first. The proposal should position itself as "STAT + ByteRobust-style clustering, open-sourced and extended with FR/RAS/cuda-gdb/DCGM layers".

### Gaps
- Whether ByteRobust's or Mycroft's internal UIs present a class table similar to the proposal's is unknown; the papers describe grouping, not the exact output format.
- Industrial adoption of the PyTorch debug server and NVRx timeout dumps (both very recent) is unknown.

---

## Q8. Implications and opportunities: which niches are genuinely unfilled, and which ideas are worth borrowing?

### Takeaway
Build the integration layer the field lacks: a joint-signature, STAT-merged, progress-aware class table on top of existing open probes (py-spy, FR/TorchComms FR, NCCL RAS, DCGM, cuda-gdb on class representatives only). Borrow STAT's tree merge and representative selection, PRODOMETER/STAT-TO progress ordering, ParaStack's timeout-free detection, NCCLX's original-vs-cascaded dependency rules, Mycroft/FLARE/CCL-D's sub-collective progress counters, and ByteRobust's process-tree and topology mapping. Add a PARCOACH-style divergence checker for PyTorch as a differentiated preventive feature.

### Cited Findings
- **STAT prefix-tree merge + TBON + representatives.** Merge stacks into a call-graph prefix tree labeled by rank sets, reduce through a tree overlay (MRNet, logarithmic), and send one representative per class to a full debugger. — [STAT README](https://github.com/LLNL/STAT); [LLNL STAT page](https://hpc.llnl.gov/software/development-environment-software/stat-stack-trace-analysis-tool). Relevant because cuda-gdb inspection is slow (29.4–309.2 s on 16 A100s in FLARE), so attaching it only to class representatives matters. — [FLARE arXiv v2](https://arxiv.org/html/2502.05413v2)
- **STAT 2D/3D trees.** Sampling stacks over time distinguishes "stuck" from "looping or progressing" classes. — [Arnold et al. IPDPS'07](https://ftp1.cs.wisc.edu/par-distr-sys/papers/Arnold06STAT.pdf)
- **Temporal order / progress dependence.** Order equivalence classes by logical progress, a partial order that permits multiple least-progressed tasks. — [STAT-TO SC09](https://ftp1.cs.wisc.edu/par-distr-sys/papers/Miller09ScalableDebugging.pdf); [PRODOMETER](https://www.academia.edu/8291864/Accurate_application_progress_analysis_for_large_scale_parallel_debugging). ML analogue: FR per-PG sequence IDs and NCCL RAS op counts are ready-made progress counters. — [PyTorch FR blog](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/); [NCCL RAS](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html)
- **Original vs. cascaded failure.** NCCLX's rule is "If A is active, and B and C are pending… B and C are blocked on A", plus kernel-start tracking to find the first failed collective across PGs. — [NCCLX §7.3](https://arxiv.org/abs/2510.20171)
- **Timeout-free hang detection.** ParaStack's sampled "in-MPI fraction" with a runs test avoids fixed timeouts. — [ParaStack SC17](https://www.cs.ucr.edu/~hli035/publications/papers/parastack_sc17_hli.pdf). Mycroft's "no Coll Op completes in window" trigger detects ~90% of stuck cases in ~15 s. — [Mycroft](https://arxiv.org/html/2509.03018v1)
- **Same-collective hangs, where stacks are identical everywhere.** Use sub-collective progress: Mycroft's chunk states (GPU_ready / RDMA_transmitted / RDMA_done), CCL-D's in-kernel Send/Recv counts, or FLARE's cuda-gdb ring-step registers ("minimum step points to the faulty link"). — [Mycroft](https://arxiv.org/html/2509.03018v1); [CCL-D](https://arxiv.org/abs/2605.04478); [FLARE slides](https://www.usenix.org/system/files/nsdi26_slides-cui.pdf)
- **Process-tree coverage and topology mapping.** ByteRobust includes dataloader and checkpoint subprocesses and maps outlier classes onto the TP/PP/DP groups they share. — [ByteRobust §5.1](https://arxiv.org/abs/2509.16293). NVRx explicitly does not capture DataLoader or async-checkpoint workers, a gap to fill. — [NVRx timeout_dump.rst](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/main/docs/source/fault_tolerance/timeout_dump.rst). The PyTorch debug server's py-spy handler supports `subprocesses=1`. — [PyTorch docs](https://docs.pytorch.org/docs/2.15/distributed.html)
- **Visualization.** Color cells by {collective type, call stack} across a rank×PG grid. — [PyTorch FR blog](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/). RAS prints the details of outlier groups only, the same "summarize the majority, expand the minority" layout as the proposal's table. — [NCCL RAS](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html)
- **Telemetry signals.** Megatron's StragglerDetector already gathers per-rank power, temperature, utilization and clock with min/max rank, so it can be reused for the telemetry columns. — [DeepWiki summary](https://deepwiki.com/JinjieNi/MegaDLMs/5.4-performance-utilities). Minder's similarity-plus-persistence approach to metric outliers reduces false positives. — [Minder](https://www.usenix.org/conference/nsdi25/presentation/deng)
- **Divergence prevention.** PARCOACH's static rank-dependence analysis plus inserted runtime checks. — [PARCOACH](https://www.labri.fr/perso/barthou/ps/hal-01078762.pdf). Meta's suggested probes: a metadata hash before each collective and cross-rank decision asserts. — [@Scale](https://atscaleconference.com/leveraging-agents-to-debug-nccl-watchdog-timeouts/)

### Inferences
Genuinely unfilled niches, ranked by defensibility:
1. **An open-source fusion and clustering layer.** One per-rank record (py-spy Python+native stack, including subprocesses; FR/TorchComms seq and state per PG; NCCL RAS counts; in-flight kernel; DCGM power/util/SM-clock; NIC counters), clustered STAT-style into a class table with least-progressed ordering across PGs. Pieces exist in PyTorch, NCCL and NVRx; the fusion does not.
2. **Telemetry-in-the-signature.** Using GPU power, utilization and clock to distinguish "waiting in NCCL kernel", "GPU compute hang" and "CPU-side stuck (GPU idle)" classes directly in the hang verdict. Not found anywhere.
3. **Pre-hang context.** A rolling buffer of *stacks and telemetry* (not just collectives) that freezes on a progress stall within seconds, versus FR's collective-only ring buffer and the 10-minute default watchdog.
4. **Proactive divergence detection for PyTorch.** Static or trace-based checking that collective participation is rank-independent (PARCOACH-style), or a cheap always-on collective fingerprint. Not found for Python.
5. **Non-hyperscaler and heterogeneous environments.** RCCL/AMD (RAS is ported) and TPU/JAX (only per-VM stack uploads) lack cross-rank class views.
6. **An LLM narrative grounded on the class table**, with evaluation. Meta and NVRx have agent/LLM pieces but publish no accuracy data. A benchmark of injected hang scenarios (CCL-D's taxonomy: process blocking, inconsistent ops, NIC/GPU failure, GC, throttling) would itself be a contribution.

Ideas *not* to claim as novel: per-node agents, rank equivalence classes, odd-rank flagging, py-spy fan-out, FR-based missing-rank detection, progress-stall triggering, and mapping outliers to parallel groups.

### Gaps
- No public dataset or benchmark of labeled multi-rank hang snapshots was found to evaluate a class-table tool against ByteRobust-, FLARE- or RAS-style baselines.
- The overhead of continuous py-spy plus telemetry ring buffering at 1,000+ ranks was not quantified in any open source. ARGUS reports <2% for its multi-layer tracing but measured only on 8–32 GPUs ([ARGUS](https://www.emergentmind.com/papers/2606.20374)).
