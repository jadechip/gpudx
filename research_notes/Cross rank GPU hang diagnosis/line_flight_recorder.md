# Line-by-line flight recorder for distributed PyTorch ranks via sys.monitoring (PEP 669): feasibility, cost, alternatives

Scope note: this covers the proposal to record `(file, line, timestamp)` per thread into a ring buffer using `sys.monitoring` LINE events, scoped to the training package, and to dump it on hang/crash/signal so ranks can be compared. Besides web sources, I ran **local benchmarks** (Apple M1 Max, macOS, CPython 3.12.0 / 3.13.12 / 3.14.3, PyTorch 2.13.0 CPU build on 3.12.0). Scripts are saved next to this file in `line_flight_recorder_bench/` (`bench_mon.py`, `ringrec.c` = C-extension ring-buffer callback, `torch_lines.py`, `compile_mon.py`, `fork_thread.py`). Local numbers come from a laptop CPU, not a GPU training node. They are labeled "[local benchmark]" and should be read as orders of magnitude.

---

## 1. sys.monitoring mechanics: can LINE events be scoped to chosen code only? Is BRANCH-only cheaper?

### Takeaway
Yes. `sys.monitoring` supports per-code-object ("local") events, and returning `DISABLE` turns an event off per location. A global `PY_START` callback can call `set_local_events(tool, code, LINE|BRANCH)` for code objects whose `co_filename` matches the training package and return `DISABLE` for everything else. Each out-of-scope function then pays the callback once, and after that it runs at about 1.00x speed [local benchmark]. BRANCH events carry the branch outcome (src→dst offset) directly. In real PyTorch code they are about 50–60% as frequent as LINE events, so BRANCH-only roughly halves the event count. It does not cut it by an order of magnitude.

### Cited Findings
- Local events (can be set per code object and disabled per location): `PY_START, PY_RESUME, PY_RETURN, PY_YIELD, CALL, LINE, INSTRUCTION, JUMP, BRANCH_LEFT, BRANCH_RIGHT, STOP_ITERATION`. `C_RETURN`/`C_RAISE` are ancillary and are only seen if `CALL` is monitored. `BRANCH` is deprecated. — [sys.monitoring docs (3.15)](https://docs.python.org/3.15/library/sys.monitoring.html)
- `set_local_events(tool_id, code, event_set)` "Activates all the local events for code which are set in event_set". "An event will trigger only once, even if it is turned on both globally and locally." `DISABLE` is "A special value that can be returned from a callback function to disable events for the current code location". For local events it "does not change which events are set, or any other code locations". — [sys.monitoring docs](https://docs.python.org/3.15/library/sys.monitoring.html)
- "The BRANCH event is deprecated in 3.14. Using BRANCH_LEFT and BRANCH_RIGHT events will give much better performance as they can be disabled independently." Signatures: LINE `func(code, line_number)`; BRANCH_LEFT/RIGHT and JUMP `func(code, instruction_offset, destination_offset)`; PY_START `func(code, instruction_offset)`. — [sys.monitoring docs](https://docs.python.org/3.15/library/sys.monitoring.html)
- Pre-defined tool IDs: `DEBUGGER_ID=0, COVERAGE_ID=1, PROFILER_ID=2, OPTIMIZER_ID=5`. IDs run 0–5, and "tools are completely independent and cannot be used to monitor each other". `clear_tool_id` was added in 3.14. — [sys.monitoring docs](https://docs.python.org/3.15/library/sys.monitoring.html)
- 3.15 change: PY_THROW/PY_UNWIND/RAISE/EXCEPTION_HANDLED/RERAISE "can now be turned on and disabled on a per code object basis". Returning DISABLE for them disables the event for the whole code object instead of raising ValueError. — [What's New in Python 3.15](https://docs.python.org/3.15/whatsnew/3.15.html)
- PEP 669 design: "events and callbacks are per interpreter, not per thread". "Local events add to global events, but do not mask them". Instrumentation works like quickening ("bytecodes are replaced with instrumented ones as needed"). When events change, "the VM will immediately update all code objects present on the call stack of any thread". Instrumentation "interferes with specialization". `set_local_events` costs "moderate", while `set_events`/`restart_events`/`use_tool_id` are "slow". — [PEP 669](https://peps.python.org/pep-0669/)
- `restart_events()` is not tool-specific, so tools "must be prepared to receive events that they have chosen to DISABLE". — [PEP 669](https://peps.python.org/pep-0669/)
- Debuggers are expected to use `PY_START`/`PY_RESUME` to insert breakpoints when code is first encountered and to return `DISABLE` for non-matching events. This is the same pattern as package scoping. — [PEP 669](https://peps.python.org/pep-0669/)
- BRANCH in 3.12/3.13: "disabling a branch event disables the source offset… You never hear about that source offset again, even when the destination offset is different". This is a coverage problem, and it is why 3.14 split the event. — [Ned Batchelder, "Pushing back on sys.monitoring"](https://nedbatchelder.com/blog/202407/pushing_back_on_sysmonitoring); fixed for coverage in "Python 3.14.0 after alpha 5" — [Faster branch coverage measurement](https://nedbatchelder.com/blog/202503/faster_branch_coverage_measurement)
- [local benchmark] Scoping via PY_START + DISABLE on a call-heavy workload of out-of-scope functions: 1.00x (3.12.0), 0.95x (3.13.12), 1.00x (3.14.3) vs. no monitoring. Global LINE with a no-op callback on the same code: 4.25x / 2.86x / 3.71x. — [bench_mon.py](line_flight_recorder_bench/bench_mon.py)
- [local benchmark] Event counts per training step (all Python code, PyTorch 2.13 CPU, 8-layer GPT): eager 10,476 LINE vs 6,435 BRANCH (61%). FSDP2 134,899 LINE vs 66,186 BRANCH (49%). User training script 86 LINE vs 43 BRANCH (50%). — [torch_lines.py](line_flight_recorder_bench/torch_lines.py)
- [local benchmark] Same verdicts on CPython 3.12, 3.13 and 3.14 (BRANCH on 3.12/3.13, BRANCH_LEFT|BRANCH_RIGHT on 3.14). The API works identically for a recorder that never returns DISABLE. — [bench_mon.py](line_flight_recorder_bench/bench_mon.py)

### Inferences
- A recorder never returns DISABLE for in-scope events, because it wants every execution. So the 3.12/3.13 BRANCH "disable both directions" problem does not matter for it. That problem only affects coverage-style "see once" tools. On 3.14+ use BRANCH_LEFT|BRANCH_RIGHT, since BRANCH is deprecated.
- Outcome recording: LINE implies the branch outcome only indirectly, through the next line seen. BRANCH/JUMP events give `(code, src_offset, dst_offset)`, which is exactly the "which way did the `if` go" bit. Recording BRANCH + PY_START (+ optionally PY_RETURN/PY_UNWIND) reconstructs the path at basic-block granularity with about half the events of LINE. The offsets can be mapped back to lines offline with `code.co_positions()` / `dis`.
- Scoping must allow for `restart_events()` called by another tool (coverage, pdb), which re-enables all DISABLEd PY_START sites. The PY_START callback should be cheap and idempotent.
- Generator expressions, lambdas and nested functions are separate code objects. PY_START catches them the first time they run. List comprehensions are inlined in 3.12 (my local count showed `Block.forward`'s list comprehension producing no separate PY_START).
- Use tool ID 3 or 4. PyTorch's own Dynamo bytecode debugger uses `DEBUGGER_ID` (local source: `torch/_dynamo/bytecode_debugger.py` in torch 2.13.0 calls `sys.monitoring.use_tool_id(sys.monitoring.DEBUGGER_ID, ...)`), and coverage uses `COVERAGE_ID`.

### Gaps
- I found no official statement on whether the 3.15 JIT or specializations are fully disabled for instrumented code objects. PEP 669 only says instrumentation "interferes with specialization".

---

## 2. Measured overhead: ns per event, Python vs C callbacks, cost per step for 1k–100k events

### Takeaway
In an isolated microbenchmark, a C-extension ring-buffer callback costs about **14–24 ns/event** on top of a ~15 ns baseline line. The equivalent pure-Python callback costs **~160 ns/event**, and legacy `sys.settrace` costs **~200–240 ns/event** [local benchmark]. Inside real PyTorch training steps, the **effective** cost was higher: about **115–135 ns/event for the C callback and ~240–360 ns/event for the Python callback** when all Python code is instrumented [local benchmark]. So 10k events/step costs roughly 1–4 ms, and 100k events/step costs roughly 12–36 ms of CPU time per step. Scoping to user code made the overhead unmeasurable (within ±5% noise).

### Cited Findings
- PEP 669 motivation: with profilers/debuggers "Slowdowns by an order of magnitude are common". With few events active, "the overhead of callbacks will be orders of magnitudes less than for sys.settrace()". "Coverage tools can be implemented at very low cost, by returning DISABLE in all callbacks". — [PEP 669](https://peps.python.org/pep-0669/)
- coverage.py's sys.monitoring core (`COVERAGE_CORE=sysmon`, coverage 7.4.0, Python 3.12) brings overhead "often lower than 5%". Line coverage got faster, but branch coverage did not at first. — [Ned Batchelder, Coverage.py with sys.monitoring (Dec 2023)](https://nedbatchelder.com/blog/202312/coveragepy_with_sysmonitoring.html). Branch coverage speedup needed 3.14's new events — [Faster branch coverage measurement (Mar 2025)](https://nedbatchelder.com/blog/202503/faster_branch_coverage_measurement)
- Caveat: coverage's low overhead comes from DISABLE-after-first-hit ("sys.monitoring lets a program disable an event after it fires, so repeated execution adds no overhead"). A recorder cannot do this, so coverage numbers are **not** transferable. — [Faster branch coverage measurement](https://nedbatchelder.com/blog/202503/faster_branch_coverage_measurement)
- One informal user timing: a small pure-Python library with branch coverage took about 3 s on the default core, 1.5 s with sysmon on coverage 7.6.11, and under 1 s with 7.7.0, against about 800 ms with no coverage. — [hugovk on Mastodon (via hackers.pub)](https://hackers.pub/@hugovk@mastodon.social/0195a9d7-f222-74f1-969c-a34e2ac32292/quotes)
- SlipCover (ISSTA 2023): coverage.py (settrace) median overhead 180% (range 30–260%) on CPython. SlipCover median 5%, from probes that remove themselves. It uses sys.monitoring on 3.12+. — [SlipCover paper, arXiv 2305.02886](https://arxiv.org/abs/2305.02886v3); [slipcover on PyPI](https://pypi.org/project/slipcover)
- **[local benchmark] Microbenchmark** (`work()` loop: 8 executed lines + 3 branch events per iteration, 200k iterations = 1.6M LINE / 600k BRANCH events; min of 7 runs; M1 Max). Baseline is 14.0 / 16.4 / 14.7 ns per executed line on 3.12.0 / 3.13.12 / 3.14.3. Added cost per event: — [bench_mon.py](line_flight_recorder_bench/bench_mon.py), [ringrec.c](line_flight_recorder_bench/ringrec.c)

  | Callback | 3.12.0 | 3.13.12 | 3.14.3 | Slowdown of pure-Python loop |
  |---|---|---|---|---|
  | LINE, Python no-op | 44.8 ns | 34.6 ns | 37.1 ns | 3.1–4.2x |
  | LINE, Python ring buffer `(code, line, perf_counter_ns())` | 165 ns | 163 ns | 158 ns | 10.9–12.8x |
  | LINE, Python ring buffer `(code, line)` (no timestamp) | 113 ns | 118 ns | 112 ns | 8.2–9.1x |
  | LINE, C builtin no-op (`slice`, allocates) | 56 ns | 42 ns | 51 ns | 3.5–5.0x |
  | LINE, C-ext ring buffer, no timestamp | 15.9 ns | 14.5 ns | 13.6 ns | 1.9–2.1x |
  | LINE, C-ext ring buffer + `clock_gettime_nsec_np` timestamp | 22.3 ns | 24.0 ns | 22.9 ns | 2.5–2.6x |
  | BRANCH(_LEFT/RIGHT), Python ring buffer + ts | 160 ns | 159 ns | 151 ns | 4.6–5.3x |
  | BRANCH, Python rolling hash (`hash((h,src,dst))`) | 117 ns | 105 ns | 104 ns | 3.4–4.1x |
  | BRANCH, C-ext ring buffer + ts | 27.3 ns | 22.9 ns | 22.1 ns | 1.5–1.7x |
  | BRANCH, C-ext FNV rolling hash (no buffer) | 19.8 ns | 16.6 ns | 14.5 ns | 1.4–1.5x |
  | legacy `sys.settrace` Python line tracer writing the same ring | 241 ns | 212 ns | 202 ns | 13.9–18.2x |

- **[local benchmark] In-context** (PyTorch 2.13.0, Python 3.12.0, CPU, 4 threads, 8-layer d=128 GPT, batch 8x64, AdamW `foreach=False`; median of 20 steps; recorder = global LINE on ALL Python code unless noted). Step-time noise is about ±1 ms. — [torch_lines.py](line_flight_recorder_bench/torch_lines.py)

  | Mode | LINE ev/step | Base step | C ring, all code | C ring, user-scoped | Python ring, all code |
  |---|---|---|---|---|---|
  | eager | 10,476 | 33.60 ms | 34.80 ms (+3.6%) | 33.86 ms (+0.8%) | 37.22 ms (+10.8%) |
  | DDP (gloo, ws=1) | 10,655 | 32.40 ms | 33.82 ms (+4.4%) | 33.71 ms (+4.1%, noise) | 34.95 ms (+7.9%) |
  | FSDP2 `fully_shard` per block (gloo, ws=1) | 134,899 | 48.71 ms | 64.67 ms (+32.8%) | 51.08 ms (+4.9%, noise) | 97.28 ms (+99.7%) |
  | `torch.compile` (inductor) | 11,190 | 31.50 ms | 36.49 ms (+15.9%) | 31.11 ms (−1.2%) | 38.96 ms (+23.7%) |

  Effective added cost per event, computed as (Δ step time) / (events per step): eager C = 1.20 ms / 10,476 ≈ **115 ns**, Python = 3.62 ms / 10,476 ≈ **345 ns**. DDP C ≈ 133 ns, Python ≈ 239 ns. FSDP2 C = 15.96 ms / 134,899 ≈ **118 ns**, Python = 48.57 ms / 134,899 ≈ **360 ns**. In compiled mode it was higher, about 446 ns (C) and 667 ns (Python), for unknown reasons (possibly instrumenting Inductor wrapper code, or noise).
- Viztracer, a function-entry/exit tracer with a C core and ring buffer, says overhead is "expected to be below 1x" for typical code and higher with many small calls. — [viztracer README/docs](https://viztracer.readthedocs.io/en/stable/basic_usage.html)

### Inferences
- **Estimate (cost per step = events × effective cost; in-context per-event costs from above):**
  - 1k events/step: C 1,000 × 120 ns = **0.12 ms**; Python 1,000 × 350 ns = **0.35 ms**.
  - 10k events/step: C **1.2 ms**; Python **3.5 ms**. Against a 300 ms GPU step, that is 0.4% / 1.2% of wall time **if** the CPU is on the critical path. Often it is not, because the CPU runs ahead of the GPU.
  - 100k events/step: C **12 ms**; Python **35 ms** (4% / 12% of a 300 ms step if on the critical path).
  - FSDP2 at scale: the measured 134,899 LINE/step was for **8** FSDP units. If the count scales linearly with units (my assumption), an 80-layer model gives ~1.35M events/step → C ~160 ms, Python ~470 ms of extra CPU per step. Unacceptable always-on unless scoped.
- The gap between microbenchmark (~20 ns) and in-context (~115 ns) costs for the C callback is consistent with PEP 669's note that instrumentation "interferes with specialization". Instrumented torch code loses specialized bytecodes, and cache pressure grows with many code objects. **Benchmark in context, never extrapolate from microbenchmarks.**
- The callback language matters more than the event type. A Python-level callback is 5–7x the cost of a C callback per event. A production recorder should be a small C/Rust extension (vectorcall/METH_FASTCALL function as the callback) with `_Thread_local` rings.
- The proposal's "cheap enough" assumption holds **only** if (a) the callback is native and (b) recording is scoped to user/training code, or FSDP/DTensor internals are excluded. Recording everything in a FSDP2/DTensor stack is 33% (C) to 100% (Python) overhead even on this small model.

### Gaps
- No published ns/event numbers for sys.monitoring LINE callbacks were found. The table above is my own measurement on Apple Silicon, so x86 server CPUs (Sapphire Rapids/EPYC) may differ.
- I could not measure on a GPU node, where the Python CPU time overlaps with GPU execution. Whether the added CPU time is hidden depends on how far the CPU runs ahead (see FSDP2 prefetch note in §3).

---

## 3. How many Python lines does a training step execute? (eager, DDP, FSDP2/DTensor, HF/Lightning, CUDA Graphs)

### Takeaway
Measured on a small 8-layer GPT (CPU, PyTorch 2.13), all Python code executes **~10.5k lines per step in eager or DDP**. About half of that is the non-foreach AdamW loop and a third is `nn.Module` call machinery. **FSDP2 runs ~135k lines and ~38k Python calls per step**, dominated by DTensor spec, FSDP hooks and dispatch. The user's own training script ran only **86 lines/step** [local benchmark]. So the proposed "last 500 lines" is ~6 steps of user code, but only 0.4–5% of one step if torch internals are included.

### Cited Findings
- [local benchmark] Eager, AdamW `foreach=False`: **10,476 LINE, 1,576 PY_START, 6,435 BRANCH per step**. Breakdown: `torch/optim` 5,140 lines; `torch/nn/modules` 3,284; `torch/utils` 444; `torch/compiler` 415 (208 calls, probably `is_compiling()` checks); `torch/_tensor.py` 347; `torch/_jit_internal.py` 323; `torch/autograd` 193; `nn/functional` 88; **user script 86 lines / 10 calls**. — [torch_lines.py](line_flight_recorder_bench/torch_lines.py)
- [local benchmark] Eager with `foreach=True` AdamW: 8,748 LINE/step (fewer optimizer lines). DDP (gloo, world_size 1): 10,655 LINE/step (`torch/nn/parallel` adds only 56 lines, since the reducer is C++). — [torch_lines.py](line_flight_recorder_bench/torch_lines.py)
- [local benchmark] FSDP2 (`fully_shard` on each of 8 blocks + root, CPU mesh, gloo, ws=1): **134,899 LINE, 38,026 PY_START, 66,186 BRANCH per step**. Top files: `torch/distributed/tensor/_dtensor_spec.py` 40,999 lines; `torch/distributed/fsdp/_fully_shard` 23,919; `torch/_opaque_base.py` 10,278; `torch/_dynamo` 8,156; `distributed/tensor/_dispatch.py` 7,708; `torch/_library` 5,768; `device_mesh.py` 3,505. — [torch_lines.py](line_flight_recorder_bench/torch_lines.py)
- FSDP2 is hook-driven: pre-forward/backward hooks all-gather parameters and convert DTensor ↔ plain tensors. PyTorch documents that the CPU fires the next module's pre-forward hook while the current forward runs, so the next all-gather is issued early. Where CPU overhead eats that lead, `set_modules_to_forward_prefetch` can be used. — [FSDP2 fully_shard docs](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html) (summarized via search)
- SimpleFSDP removes reliance on Python hooks and reports up to 68.67% throughput gain vs FSDP2-eager and 6.06% vs FSDP2-compile. This is indirect evidence that FSDP2-eager is Python/CPU-overhead sensitive. — [SimpleFSDP summary (emergentmind)](https://api.emergentmind.com/topics/simplefsdp) (secondary source)

### Inferences
- **Ring sizing estimate:** a 500-entry ring covers 500/86 ≈ 5.8 steps of user-only code, 500/10,476 ≈ 4.8% of one eager step with all code, and 500/134,899 ≈ 0.37% of one FSDP2 step. The "last 500 lines" figure is only meaningful when scoped. Recording all code needs ≥64k–256k entries per thread to cover one step. At 16–24 B/entry (code-index u32 + line/offset u32 + ts u64, optionally a dst offset), that is ~1.5–6 MB/thread. Memory is cheap; the per-event cost in §2 is the limit.
- HF Trainer and Lightning add per-step Python for the callback loop, logging, gradient accumulation and AMP context managers. I estimate a few hundred to a few thousand extra lines per step (unmeasured). That is the same order as the eager torch internals, so it is cheap if scoped.
- Line counts scale with **number of parameters/tensors** (optimizer loops, `foreach=False`) and **number of modules/FSDP units** (hooks). They do not scale with FLOPs. A 70B model on 1,000 GPUs does about the same Python work per FSDP unit as this toy, times the number of units.
- Python time does not equal GPU time. A 300 ms GPU step can still be CPU-bound in FSDP2 if Python hooks delay issuing collectives. Added recorder CPU cost then directly delays all-gathers and erodes overlap.

### Gaps
- I did not find a published measurement of "Python lines per step" or "Python overhead share of step time" for LLM training (HF Trainer, Lightning, torchtitan). The numbers above are from a toy model on CPU with world_size=1. Multi-GPU FSDP2 on CUDA may take different code paths, for example real all-gathers, streams and `torch.cuda` checks.
- I did not measure FSDP2 with `torch.compile`, which should remove much of the DTensor Python.

---

## 4. torch.compile and CUDA Graphs: do LINE/BRANCH events fire in compiled code? Does sys.monitoring interfere with Dynamo?

### Takeaway
In my tests, sys.monitoring (scoped or global, enabled before compilation) did **not** cause graph breaks or extra recompiles. But **source lines inside a Dynamo-compiled function never fire LINE/BRANCH events at runtime**: the frame runs Dynamo's transformed bytecode, and Python `if`s are resolved at trace time and turned into guards. A line/branch recorder is therefore **blind to control-flow divergence inside compiled regions**. There, divergence appears as a different guard/graph selection or a recompile. Inductor's generated wrapper code still runs as Python (~1.2k lines/step here). CUDA Graph replay runs no Python per step.

### Cited Findings
- [local benchmark] `compile_mon.py`: a module whose `forward` contains `if flag: h = h * 2`, compiled with `torch.compile`, monitoring enabled **before** first compile. Dynamo counters were identical with no monitoring, scoped monitoring and global LINE|BRANCH monitoring: `frames: total 2, ok 2; unique_graphs 2; graph_break: {}`. The 2 graphs come from bool specialization on `flag`. — [compile_mon.py](line_flight_recorder_bench/compile_mon.py)
- [local benchmark] Same test: across 6 steps alternating `flag`, LINE events attributed to `Net.forward` came only from line 18 (the `def` line, i.e. Dynamo's transformed-code prologue). Source lines 19–22, including the `if flag:` branch, produced **zero** LINE events and **zero** BRANCH events in `forward`. — [compile_mon.py](line_flight_recorder_bench/compile_mon.py)
- [local benchmark] In the GPT `torch.compile` run, the user script dropped from 86 to **11 LINE/step** (only `train_step` lines remained). Two Inductor-generated modules (hash-named `.py` files) executed **791 and 434 lines/step**. `torch/_functorch` added 771 and `torch/_dynamo` 162. Total Python stayed about the same (11,190 LINE/step), because the non-compiled AdamW loop dominates. — [torch_lines.py](line_flight_recorder_bench/torch_lines.py)
- PyTorch 2.13 itself ships a sys.monitoring-based Dynamo bytecode debugger (`torch/_dynamo/bytecode_debugger.py`, using `DEBUGGER_ID` and INSTRUCTION/PY_RETURN/RAISE events). Elsewhere, Dynamo does not consult `sys.monitoring` or `sys.gettrace()` (grep of local torch 2.13.0 install). — local source inspection (no URL; `site-packages/torch/_dynamo/bytecode_debugger.py`)
- Web search found no PyTorch issue reporting sys.monitoring-based coverage breaking torch.compile. The torch.compile troubleshooting docs do not mention sys.monitoring. — [torch.compiler troubleshooting](https://docs.pytorch.org/docs/2.3/torch.compiler_troubleshooting.html)

### Inferences
- For compiled models the recorder should log **which compiled artifact ran**, not lines. PY_START events on Inductor's generated wrapper module identify the graph variant that executed, because those files have unique hash names under the inductor cache dir. Add Dynamo recompile events (`TORCH_LOGS=recompiles`) per rank. A rank that took a different guard path, for example `flag=True` on one rank, runs a different graph. If that graph contains different collectives, for example in compiled FSDP2/SimpleFSDP, that is the compiled equivalent of "took a different if branch".
- Graph breaks bring back Python execution between graphs. The resume functions' lines are visible to the recorder.
- With CUDA Graphs (`mode="reduce-overhead"` or manual capture), per-step Python reduces to replay calls. Divergence inside the captured region cannot happen per step, because the graph is fixed. Divergence can only happen in the choice of which graph to replay, so record graph IDs at replay call sites.
- I tested only Python 3.12 + torch 2.13 on CPU. Dynamo has special handling per Python version. Re-verify on 3.13/3.14 with CUDA.

### Gaps
- I did not test `torch.compile` + sys.monitoring on CUDA, with compiled autograd, or with compiled FSDP2. I did not test whether global LINE monitoring slows Dynamo's guard evaluation (the higher per-event cost seen in compiled mode is unexplained).

---

## 5. Threads, GIL vs free-threaded build, and fork-based DataLoader workers

### Takeaway
Events are interpreter-wide, so callbacks fire on whatever thread executes the code: main, autograd engine threads running Python hooks, async-checkpoint threads, and the watchdog's Python threads. Buffers must be per-thread. A forked DataLoader worker **inherits the enabled instrumentation, the registered tool and the buffer contents** [local benchmark], so the recorder must be reset or disabled in `after_in_child`. Monitoring was made thread-safe for the free-threaded build. A Python-level shared ring buffer would race there.

### Cited Findings
- "events and callbacks are per interpreter, not per thread". — [PEP 669](https://peps.python.org/pep-0669/)
- [local benchmark] LINE events for a locally-instrumented function were delivered from 2 distinct threads, main plus a `threading.Thread`, with no per-thread setup. — [fork_thread.py](line_flight_recorder_bench/fork_thread.py)
- [local benchmark] After `os.fork()` (Python 3.14.3), the child still had local events set on the function, the tool was still registered (`get_tool(3) == 'fr'`), the child generated LINE events, and it held the parent's 2 pre-fork buffer entries. — [fork_thread.py](line_flight_recorder_bench/fork_thread.py)
- CPython gh-116818 made "sys.settrace, sys.setprofile, and monitoring generally thread-safe" for the free-threaded build (tracked under the PEP 703 issue). CPython has `test_free_threading/test_monitoring.py`, which toggles instrumentation while threads run. — [PEP 703 tracking issue #108219](https://github.com/python/cpython/issues/108219); [test_monitoring.py (3.14)](https://sources.debian.org/src/python3.14/3.14.3-5/Lib/test/test_free_threading/test_monitoring.py)
- Tachyon cannot attach across free-threaded and standard builds ("Free-threaded and standard builds cannot attach to each other"). — [profiling.sampling docs](https://docs.python.org/3.15/library/profiling.sampling.html)

### Inferences
- The `pos[0] += 1; buf[i & mask] = ...` Python pattern in a shared list can lose or overwrite entries when the GIL switches threads mid-callback. That is rare at a 5 ms switch interval, but in free-threaded builds it is a real data race (lost updates, not crashes). Use C `_Thread_local` rings, as in [ringrec.c](line_flight_recorder_bench/ringrec.c), or `threading.local`, which adds cost.
- Record a thread ID and a per-thread sequence number in each dump. Cross-rank comparison should compare the **main training thread** first, plus autograd threads for hook-heavy FSDP/DDP code. Thread interleavings differ across ranks and are not divergence.
- DataLoader `fork` workers would otherwise pay recording costs and dump misleading pre-fork history. Use `os.register_at_fork(after_in_child=...)` to `set_events(tool, 0)` and clear local events/rings, or start workers with spawn/forkserver. From background knowledge, not re-verified here: Python 3.14 changed the default multiprocessing start method on Linux from fork to forkserver, but PyTorch/DataLoader contexts may override it.
- Python-level signal handlers only run on the main thread between bytecodes. A main thread blocked in a native call (NCCL wait, CUDA sync) won't run a Python SIGUSR handler. Dump paths must therefore be native: a C signal handler, a dedicated native thread, or an external reader of a shared-memory ring.

### Gaps
- I did not test on a free-threaded (3.13t/3.14t) build. I found no doc stating whether instrumentation changes in free-threaded builds use stop-the-world pauses.

---

## 6. Prior art: existing flight recorders, execution tracers and distributed desync tooling

### Takeaway
PyTorch already ships the collective-level half of this idea. NCCL **Flight Recorder** keeps a circular buffer of collectives, each with Python frames, sequence IDs, sizes and state, plus an analyzer that finds the mismatched collective across ranks. `TORCH_DISTRIBUTED_DEBUG=DETAIL` synchronously checks op type and shape consistency on every collective, at a performance cost. A new `torch.distributed.debug` HTTP server collects stacks, py-spy dumps and FR traces from all ranks, with pluggable handlers. Nothing existing records **recent Python control flow** cheaply and always-on. viztracer has a ring buffer but traces function calls at roughly ≤1x overhead. magic-trace (Intel PT) is the closest analogue of a native "last N ms of control flow" snapshot.

### Cited Findings
- **Flight Recorder**: info kept in "an in-memory circular buffer". Per-entry fields include `pg_id, collective_seq_id, p2p_seq_id, op_id, profiling_name, time_created_ns, input/output sizes & dtypes, state, time_discovered_started/completed_ns, timeout_ms, is_p2p` and a `frames` list of Python frames (`name, filename, line`). `pg_status` tracks last enqueued/started/completed collective. Env: `TORCH_NCCL_TRACE_BUFFER_SIZE` (recommended 2000), `TORCH_NCCL_DUMP_ON_TIMEOUT`, `TORCH_FR_DUMP_TEMP_FILE`, `TORCH_NCCL_TRACE_CPP_STACK`, `TORCH_SYMBOLIZE_MODE`. Analyzer `fr_trace`/`torchfrtrace` reports culprits; its example shows "rank 1 did not join the 'all_reduce' collective". Requires PyTorch ≥2.5. — [Flight Recorder tutorial](https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html)
- `TORCH_NCCL_DESYNC_DEBUG`: "Control whether Desync Debug is enabled. This is helpful in figuring out the culprit rank of collective desync." `TORCH_NCCL_TRACE_CPP_STACK`: "Whether to collect cpp stack traces for flight recorder. Default value is False." `TORCH_NCCL_ENABLE_MONITORING` aborts the process if the watchdog has no heartbeat for `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC`. — [PyTorch NCCL env vars (2.15)](https://docs.pytorch.org/docs/2.15/torch_nccl_environment_variables.html)
- **TORCH_DISTRIBUTED_DEBUG=DETAIL** "will trigger additional consistency and synchronization checks on every collective call… by creating a wrapper process group… Currently, these checks include a torch.distributed.monitored_barrier()… Next, the collective itself is checked for consistency by ensuring all collective functions match and are called with consistent tensor shapes. If this is not the case, a detailed error report is included when the application crashes, rather than a hang". "DETAIL may impact the application performance and thus should only be used when debugging issues." Combine with `TORCH_SHOW_CPP_STACKTRACES=1` "to log the entire callstack when a collective desynchronization is detected". — [torch.distributed docs (2.15), Debugging section](https://docs.pytorch.org/docs/2.15/distributed.html)
- `ProcessGroupWrapper` was introduced as a wrapper that runs debug checks (op type, tensor shapes) before handing off to the underlying PG. With DETAIL, per-rank logs show collective fingerprints (sequence number, op type, shapes, dtypes). — [PG wrapper commit (mirror)](https://app.semanticdiff.com/gh/strisunshinewentingwang/pytorch/commit/f64e82381ae8c9a3a79b8730c5ab5ef18b46d41c); [forum example](https://discuss.pytorch.org/t/runtimeerror-detected-mismatch-between-collectives-on-ranks-sequencenumber-mismatch-on-multi-gpu-training/196684)
- **torch.distributed.debug HTTP server** (experimental): "inspect live distributed training jobs across all ranks from a single browser tab — collecting stack traces, flight-recorder events, NCCL traces, profiler captures, wait-counter metrics, and TCPStore contents". It offers `/stacks` (faulthandler.dump_traceback), `/pyspy_dump` (needs SYS_PTRACE), `/fr_trace`, periodic dumps (`dump_dir`, `dump_interval=60.0`) and custom `handlers: list[DebugHandler]`. — [torch.distributed docs (2.15)](https://docs.pytorch.org/docs/2.15/distributed.html)
- `torch.distributed.monitored_barrier()` "implements a host-side barrier using send / recv… allowing rank 0 to report which rank(s) failed to acknowledge the barrier in time". — [torch.distributed docs (2.15)](https://docs.pytorch.org/docs/2.15/distributed.html)
- **viztracer**: circular buffer, `tracer_entries` default 1,000,000. It "preallocates about tracer_entries * 100B RAM" and supports `@log_sparse` to trace only chosen functions. Overhead is "expected to be below 1x" for typical code. — [viztracer docs](https://viztracer.readthedocs.io/en/stable/basic_usage.html)
- **magic-trace** (Jane Street, Intel PT): continuously records control flow into a ring buffer and snapshots on a trigger symbol. Typical slowdown is 2–10%, and the app stalls "~10us" per snapshot. Overhead comes mostly from memory bandwidth ("hundreds of Mbps"). — [magic-trace wiki: Overhead](https://github.com/janestreet/magic-trace/wiki/Overhead). The blog cites 2–20% depending on program and notes full recording would be ~1 GB/s of trace. — [Jane Street blog](https://blog.janestreet.com/magic-trace/)
- **Meta Strobelight**: an eBPF-based fleet profiling orchestrator with profilers for Python and other languages, run at custom intervals and sampling rates. It is sampling-based, not an execution history. — [Meta engineering blog](https://engineering.fb.com/2025/01/21/production-engineering/strobelight-a-profiling-service-built-on-open-source-technology/)
- **SlipCover**: self-removing coverage probes, 5% median overhead (coverage, not history). — [arXiv 2305.02886](https://arxiv.org/abs/2305.02886v3)
- **TrainCheck** (OSDI '25): infers training invariants from traces and checks them online. It caught 18 of 20 reproduced silent errors within one iteration and found 6 unknown library bugs. — [USENIX OSDI '25](https://www.usenix.org/conference/osdi25/presentation/jiang); [arXiv 2506.14813](https://arxiv.org/abs/2506.14813v1)

### Inferences
- Flight Recorder already answers "**where** did each rank's collective sequence diverge" (call-site Python frames for each collective, aligned by `collective_seq_id`). The line/branch recorder adds "**why**", meaning the branch decisions between the last matching collective and the mismatching one. It is a complement to FR, not a replacement.
- PySnooper and Hunter are settrace-based. My settrace measurement (~200–240 ns/event in a microbenchmark) indicates they are unsuitable always-on. I found no published overhead numbers for them.
- The `torch.distributed.debug` server's `handlers` hook is a natural integration point. A "flightrec" DebugHandler could pull each rank's ring and segment hashes into the same browser view and periodic `dump_dir` as FR and stacks.

### Gaps
- I found no public description of TORCH_NCCL_DESYNC_DEBUG's algorithm beyond the one-line doc. I found no published overhead numbers for TORCH_DISTRIBUTED_DEBUG=DETAIL or Flight Recorder stack capture.
- I found no CodeTracer or pyrasite material relevant to low-overhead history recording in the time available. Memray is an allocation tracer and was not investigated further.

---

## 7. Alternatives and complements for detecting cross-rank divergence

### Takeaway
The cheapest high-value design records **a rolling hash of control flow per collective segment** plus a **bounded per-thread ring of branch events** in user/training code, and aligns these with Flight Recorder's `collective_seq_id`. High-rate external sampling (Tachyon) and Intel PT are complementary. Neither reliably reconstructs Python branch outcomes. Turning tracing on only after the watchdog fires **cannot recover a divergence that already happened**, though it helps on a deterministic re-run.

### Cited Findings
- (a) Collective call-site stacks: Flight Recorder records Python `frames` per collective entry. — [Flight Recorder tutorial](https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html)
- (b)/(c) Rolling hash or BRANCH-only cost: C-ext FNV hash over BRANCH events adds **14.5–19.8 ns/event** (microbenchmark). The Python version adds 104–117 ns/event. BRANCH events are about 50–61% as numerous as LINE in PyTorch code. — [bench_mon.py](line_flight_recorder_bench/bench_mon.py), [torch_lines.py](line_flight_recorder_bench/torch_lines.py) [local benchmark]
- (d) **Tachyon** (`profiling.sampling`, new in 3.15): reads stacks externally "directly from the process's memory while it continues to run". Default rate 1 kHz (`-r 20khz` etc.), and the What's New claims "sampling rates of up to 1,000,000 Hz" with "virtually zero overhead". It records line numbers and optionally opcodes, and has `attach PID`, `dump PID` and `-a` all threads. It needs ptrace rights on Linux (root/CAP_SYS_PTRACE/Yama). Profiler and target "must run the same Python minor version". The docs describe no rolling-window/ring-buffer mode; captures run for `-d` seconds. — [profiling.sampling docs](https://docs.python.org/3.15/library/profiling.sampling.html); [What's New 3.15](https://docs.python.org/3.15/whatsnew/3.15.html)
- (e) **Intel PT**: perf AUX "snapshot mode" captures nothing until SIGUSR2 is received (`perf record -S`). — [perf snapshot mode commit](https://lkml.iu.edu/hypermail/linux/kernel/1505.0/04323.html). magic-trace overhead is 2–10% typical. — [magic-trace wiki](https://github.com/janestreet/magic-trace/wiki/Overhead). On AWS, hardware event-based sampling is "not available in the AWS EC2 virtualized environment with an exception for the EC2 bare metal instances". — [Intel VTune cookbook: AWS](https://www.intel.com/content/www/us/en/docs/vtune-profiler/cookbook/2024-0/profiling-applications-in-aws-ec2-instances.html). The non-metal hypervisor "does not support precise events". — [Intel: VTune on AWS](https://intel.com/content/www/us/en/developer/articles/technical/intel-vtune-amplifier-functionality-on-aws-instances.html). A QEMU guest with the `intel-pt` flag warned the host lacked the feature. — [Intel community thread](https://community.intel.com/t5/Software-Tuning-Performance/Intel-Processor-Trace/m-p/1752033/highlight/true)
- (f) Late enablement: PEP 669 lets events be enabled at runtime ("the VM will immediately update all code objects present on the call stack of any thread"), but `set_events` is a "slow" operation. — [PEP 669](https://peps.python.org/pep-0669/)
- DETAIL-mode consistency checks are synchronous per collective and "may impact the application performance". — [torch.distributed docs](https://docs.pytorch.org/docs/2.15/distributed.html)

### Inferences
- **(a) Collective call-site stacks.** These already exist in FR, and they localize *which* collective mismatched. They do not show *which branch* caused it, especially when the divergent branch is far upstream (e.g., `if loss.isnan(): continue` 300 lines before the next collective).
- **(b) Rolling control-flow hash per segment.** I estimate this as the best always-on primitive. Hash `(code_id, src, dst)` for BRANCH events in scope and reset or emit at each collective issue. You get one 8-byte value per collective per rank, which is trivial to store next to FR entries and trivial to compare across 1,000s of ranks (group by value, find the minority). Estimated cost for 2,000 user-scope branch events/step: 2,000 × ~120 ns in-context (C) ≈ 0.24 ms/step.
- **(c) BRANCH-only ring.** This roughly halves events vs LINE and records outcomes explicitly. Use it as the "zoom-in" data behind the hash.
- **(d) Tachyon.** Treat it as an external stack sampler, not a branch recorder. Even at a claimed 1 MHz (1 sample/µs), it sees about 1 in 15–70 executed lines in tight Python code. That estimate uses my 14–16 ns/line baseline, and slower torch-heavy lines would be sampled more often. It also does not capture branch direction. It is 3.15-only and needs CAP_SYS_PTRACE in containers. Still useful as a zero-instrumentation "what was each rank doing in the last N seconds" sidecar, attached on suspicion or run continuously at a modest rate with binary output.
- **(e) Intel PT.** It gives native-level history, including C++ dispatcher and NCCL host code, at about 2–10%. But it is (1) usually unavailable in cloud VMs (only bare metal or PT-passthrough hosts) and (2) Intel-only. From background knowledge, not verified here: AMD EPYC hosts, common in GPU servers, have no full branch-trace equivalent, and Arm CoreSight ETE/TRBE (e.g., Grace) would be the Arm analogue. (3) PT records the CPython interpreter loop, and turning that into Python lines needs interpreter-aware decoding. It is best kept as a niche tool for C++-side hangs on bare-metal clusters.
- **(f) Enable-on-suspicion.** By the time the watchdog suspects a stall, the diverged rank is blocked in a collective and executes no further Python. Enabling recording then captures nothing about the divergence. It is useful only for (1) a deterministic **re-run** from checkpoint with recording on for steps [N−k, N], (2) livelock/slow-loop cases where the rank keeps executing Python, and (3) sampled always-on recording, e.g. full LINE on 1 of every 100 steps, which bounds the cost.
- **Pitfalls that cause false divergence** (inferred): legitimately rank-dependent branches (`if rank == 0:` logging/checkpointing), time-dependent branches, GC finalizers running at arbitrary points, and **set/dict iteration order over strings that differs across processes because of per-process hash randomization (PYTHONHASHSEED)**. That last one is also a real cause of collective-order desync. The comparator must mask known-asymmetric code and should report "majority vs minority" groups, not raw diffs.

### Gaps
- I did not verify the actual achievable Tachyon rate on Linux for a busy multi-threaded process. The 1 MHz figure is the CPython docs' own claim.
- I found no AWS/GCP/Azure documentation explicitly stating Intel PT availability on GPU instance types.

---

## 8. Record/replay: why rr doesn't work across GPUs, and what deterministic-replay alternatives exist

### Takeaway
The proposal's statement that rr-style record/replay is infeasible across GPUs and 1,000 nodes is right, though I found no explicit rr document about CUDA. rr's documented requirements (hardware performance counters, Linux ptrace, single-process-tree recording) and the GPU driver model (opaque ioctls, device DMA into mapped memory) make GPU processes unrecordable in practice. GPU-vendor replay tools are limited (TotalView ReplayEngine can't replay CUDA threads). Practical alternatives are **re-execution** (checkpoint + logged data order + seeds + deterministic algorithms), **single-rank control-flow replay** (feed rank r's logged batch to one process with a fake process group to reproduce its collective sequence), and **invariant checking** (TrainCheck).

### Cited Findings
- rr requires an Intel Nehalem+ CPU or certain AMD Zen / AArch64 (Neoverse N1, Apple M-series) cores and Linux ≥4.7. In VMs it needs "virtualization of hardware performance counters". "Some configurations of AWS and GCP VMs are known to work". "No configurations of Xen are known to work". — [rr README](https://github.com/rr-debugger/rr)
- TotalView ReplayEngine: recording works while debugging CUDA, but replay is not supported when focused on a CUDA thread, which produces a "Not Supported" error. — [TotalView: CUDA and ReplayEngine](https://help.totalview.io/current/HTML/TotalView/totalviewlhug-gpu-cuda.28.36.html)
- GPU runtimes talk to the driver via ioctls "e.g. to allocate GPU memory or to start a job". GPUReplay records the GPU stack's interactions for replay of client ML workloads. It is a deployment technique, not a debugging record/replay for datacenter CUDA. — [GPUReplay (arXiv 2105.05085)](https://ar5iv.labs.arxiv.org/html/2105.05085)
- PyTorch's distributed stack has a "fake" backend ("except the fake backend, which is always handled natively"), usable for running collectives without real peers. — [torch.distributed docs (2.15)](https://docs.pytorch.org/docs/2.15/distributed.html)
- TrainCheck infers invariants from traces and checks them during training. — [USENIX OSDI '25](https://www.usenix.org/conference/osdi25/presentation/jiang)

### Inferences
- Why rr can't work here (inferred from rr's design and the GPU driver model): rr makes execution deterministic by recording syscall results and nondeterministic inputs and by serializing threads. GPU state changes through DMA and pinned/UVM memory written by the device outside syscalls. Driver ioctls are opaque and stateful, and the GPU itself is not recorded. NCCL also uses shared memory and RDMA with peer processes outside the recorded tree. Across 1,000 nodes, a recording would also need every peer's nondeterminism (network timing, NIC RDMA writes).
- **Single-rank control-flow replay** (non-obvious and practical): most "different branch → skipped collective" hangs depend on that rank's **data** (e.g., empty batch, NaN loss, MoE expert with zero tokens, uneven dataset shard length) or on rank-specific config. Suppose each rank logs its data-order indices/sampler state and RNG seeds per step, which is cheap. Then you can re-run rank r's step N on one GPU (or on CPU/meta tensors) with the fake backend, with the line/branch recorder in full LINE mode, and diff the collective sequence against a healthy rank. This turns a 1,000-node hang into a single-process deterministic reproduction, with no record/replay of the GPU needed.
- Checkpoint-and-reproduce works when the divergence is data- or state-dependent. It fails for timing-dependent divergence (races between threads, timeouts, async checkpoint interactions). For those, the always-on hash + ring in §7/§9 is the only evidence.

### Gaps
- No rr documentation or issue explicitly stating "CUDA/GPU unsupported" was found in this session. The rr/GPU conclusion is an inference.
- I found no GPU-aware record/replay system for multi-node CUDA training.

---

## Implications and opportunities

### Verdict on the proposal
- **Technically sound, with two corrections.**
  1. "Last 500 lines" is the wrong unit. Scoped to user code (~86 lines/step in my toy, likely hundreds to low thousands in HF/Lightning stacks), 500 lines is a few steps. Unscoped, it is <5% of one step, and in FSDP2 <0.4%. Size the ring by time or steps, and record **branches plus function entries** rather than lines.
  2. The cost claim holds only for a **native callback + scoped** recorder. Measured in context: ~115–135 ns/event with C, ~240–360 ns/event with a Python callback. Recording all of torch under FSDP2 cost +33% (C) to +100% (Python) step time on CPU [local benchmark].
- **Blind spots:** compiled regions (Dynamo turns `if`s into guards; zero LINE/BRANCH events from compiled source lines), CUDA Graph replays, C++/NCCL-side hangs (stuck kernels, NVLink/IB faults, driver issues), and divergence caused by timing races.

### Recommended design
1. **Tier 0, always on, already exists:** Flight Recorder (`TORCH_NCCL_TRACE_BUFFER_SIZE=2000`, `TORCH_NCCL_DUMP_ON_TIMEOUT=1`), plus stacks and py-spy via the `torch.distributed.debug` server. This gives the first mismatched `collective_seq_id` and per-rank call sites.
2. **Tier 1, always on, new (target <1% CPU):** a small C extension registered as a sys.monitoring tool (ID 3 or 4).
   - **Scope:** a PY_START callback enables `BRANCH_LEFT|BRANCH_RIGHT` (3.14+) or `BRANCH` (3.12/13), plus `PY_START`/`PY_RETURN`/`PY_UNWIND` for function boundaries, only on code objects whose module matches an allowlist. The allowlist is the training package, the trainer framework loop, and optionally `torch/distributed/*.py` wrappers that issue collectives. It excludes DTensor/FSDP internals by default. Everything else gets `DISABLE`.
   - **Per-thread ring** of 16–24 B records `(code_idx u32, src u32, dst u32, ts u64)`, about 64k entries/thread (~1.5 MB). Put it in an **mmap'ed file under /dev/shm**, so a sidecar or the launcher can read it even after the watchdog SIGABRTs or the scheduler SIGKILLs the process, and so no dump code needs to run inside a wedged process.
   - **Segment hash:** a rolling 64-bit hash of branch events, finalized at each collective issue point on the main thread. Hook the Python collective wrappers, or use FR's sequence number per process group. Store `(pg, seq, segment_hash, ring_pos)` in a small side table. Estimated cost: ~0.2–1 ms/step for 2k–8k scoped branch events at ~120 ns.
   - **Fork safety:** `os.register_at_fork(after_in_child=disable_and_clear)`.
   - **Compiled code:** log PY_START of Inductor-generated wrapper modules (graph identity) and Dynamo recompile events, so guard-path divergence is visible. Log CUDA-graph replay IDs at call sites.
3. **Cross-rank comparison at hang time:**
   1. Use FR to find the first `collective_seq_id` where ranks disagree (op, call site, or missing).
   2. For the segment just before it, **group ranks by segment hash** (O(ranks)). The minority group or groups are the suspects. At 1,000 ranks this is a dictionary group-by, not pairwise diffs.
   3. Diff one representative ring per group from the last common segment boundary. Report the first differing `(file:line, branch direction)` with its function-entry context.
   4. Mask branches learned to be rank-asymmetric. During the first N steps, mark branch sites whose outcome distribution differs by rank (e.g., `if rank == 0`), or let users annotate them.
4. **Online early detection, beyond the proposal:** every K steps, compare per-rank hashes with **one tiny all-reduce of (MIN, MAX) over the step's control-flow hash**. Two int64s can be packed into the loss/metrics all-reduce most trainers already do. MIN≠MAX means divergence was detected *before* it becomes a hang, and you can dump rings immediately with all ranks still alive. This is cheaper and asynchronous compared with `TORCH_DISTRIBUTED_DEBUG=DETAIL`'s per-collective synchronous checks. A collective-sequence hash (op, dtype, shape, call-site per PG) is the minimal version and catches precisely the hang-inducing desyncs.
5. **Tier 2, on demand:**
   - **Full LINE recording on a replay.** After a hang, restart from checkpoint with full LINE recording, unscoped (including torch.distributed/FSDP), for steps [N−k, N]. Use logged data-order and seeds.
   - **Single-rank replay with the fake backend.** Alternatively, replay the suspect rank alone with the fake backend to reproduce its collective sequence on one device.
   - **Sampled unscoped recording.** Optionally record unscoped lines on 1-in-M steps to build per-rank "golden" paths.
6. **Complements:** Tachyon (3.15) as an external high-rate stack sampler sidecar when CAP_SYS_PTRACE is available. Intel PT/magic-trace snapshot only on bare-metal Intel hosts, for C++-side mysteries.

### Non-obvious ideas and cautions
- **The hash is the product; the ring is the evidence.** An 8-byte per-segment hash per rank is cheap to store, ship and compare at 1,000+ ranks. The ring is only pulled for the 1–2 representative ranks per hash group.
- **Hash randomization** (`PYTHONHASHSEED`) makes set and dict iteration over strings differ across ranks. It can cause real collective-order desyncs and will also show up as branch-hash divergence. Recommend fixing PYTHONHASHSEED across ranks, and treat a divergence there as a real finding.
- **Benchmark in context:** the C callback cost ~20 ns in a microbenchmark but ~115 ns per event in real torch code. Specialization loss and cache effects dominate.
- **Coverage numbers don't transfer:** coverage.py's and SlipCover's ~5% overhead relies on disabling each site after its first hit, which a recorder cannot do.
- **Coexistence:** use a tool ID other than 0 (PyTorch's Dynamo bytecode debugger uses DEBUGGER_ID), 1 (coverage) or 2 (profilers). Tolerate `restart_events()` from other tools.
- **Dump path must not depend on the hung thread:** no Python signal handlers on a main thread blocked in NCCL/CUDA. Use shared memory read by a sidecar, or a native handler.
