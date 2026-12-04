#!/usr/bin/env python3
"""Generate small synthetic Flight Recorder dumps for gpudx tests (internal/fr).

  python3 testdata/synthetic/fr/gen.py   # rewrites the sub-directories next to this file

desync/  4 ranks, values stored as Python repr strings (as some PyTorch versions do);
         at seq 11 rank 2 calls all_gather while the others call all_reduce; nobody finishes.
nodump/  pg_config lists ranks 0-3 but rank 2 wrote no dump; 0,1,3 are stuck in #20.
multipg/ 4 ranks, three process groups: default_pg in sync, tp_group_0 in sync,
         tp_group_1 (ranks 2,3): rank 3 never joined #49. Real ints/lists.
"""
import os
import pickle

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = 1_795_000_000_000_000_000


def entry(seq, op, numel, state, pg=("0", "default_pg"), dtype="Float", rec=None, p2p=False, repr_values=False):
    e = {
        "record_id": rec if rec is not None else seq - 1,
        "pg_id": int(pg[0]),
        "process_group": pg,
        "collective_seq_id": 0 if p2p else seq,
        "p2p_seq_id": seq if p2p else 0,
        "op_id": seq,
        "profiling_name": "nccl:" + op,
        "time_created_ns": T0 + seq * 1_000_000,
        "input_sizes": [[numel]],
        "input_dtypes": [dtype],
        "output_sizes": [[numel]],
        "output_dtypes": [dtype],
        "state": state,
        "time_discovered_started_ns": None if state == "scheduled" else T0 + seq * 1_000_000 + 10,
        "time_discovered_completed_ns": T0 + seq * 1_000_000 + 500 if state == "completed" else None,
        "retired": state == "completed",
        "timeout_ms": 600000,
        "is_p2p": p2p,
        "frames": [{"name": "train_step", "filename": "/work/train.py", "line": 120}],
        "thread_name": "pt_autograd_0",
        "thread_id": "1407",
    }
    if state == "completed":
        e["duration_ms"] = 0.25
    if repr_values:
        e = {k: repr(v) for k, v in e.items()}
    return e


def dump(path, pgs, status, entries, repr_values=False):
    d = {
        "version": "2.10",
        "pg_config": {k: {"name": k, "desc": desc, "ranks": repr(ranks) if repr_values else ranks} for k, (desc, ranks) in pgs.items()},
        "comm_lib_version": "2.21.5",
        "pg_status": {k: {"last_enqueued_collective": a, "last_started_collective": b, "last_completed_collective": c} for k, (a, b, c) in status.items()},
        "entries": entries,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(d, f, protocol=2)


def desync():
    for r in range(4):
        es = [entry(s, "all_reduce", 1024, "completed", repr_values=True) for s in range(1, 11)]
        if r == 2:
            es.append(entry(11, "all_gather", 512, "started", repr_values=True))
        else:
            es.append(entry(11, "all_reduce", 1024, "started", repr_values=True))
        dump(f"{HERE}/desync/nccl_trace_rank_{r}", {"0": ("default_pg", [0, 1, 2, 3])}, {"0": (11, 11, 10)}, es, repr_values=True)


def nodump():
    for r in (0, 1, 3):
        es = [entry(s, "all_reduce", 4096, "completed") for s in range(1, 20)]
        es.append(entry(20, "all_reduce", 4096, "started"))
        dump(f"{HERE}/nodump/nccl_trace_rank_{r}", {"0": ("default_pg", [0, 1, 2, 3])}, {"0": (20, 20, 19)}, es)


def multipg():
    pgs = {"0": ("default_pg", [0, 1, 2, 3]), "1": ("tp_group_0", [0, 1]), "2": ("tp_group_1", [2, 3])}
    for r in range(4):
        es, st = [], {}
        rec = 0
        for s in range(1, 31):
            es.append(entry(s, "broadcast", 8, "completed", pg=("0", "default_pg"), dtype="Long", rec=rec))
            rec += 1
        st["0"] = (30, 30, 30)
        if r in (0, 1):
            for s in range(1, 51):
                es.append(entry(s, "all_reduce", 65536, "completed", pg=("1", "tp_group_0"), dtype="BFloat16", rec=rec))
                rec += 1
            st["1"] = (50, 50, 50)
        else:
            last = 48 if r == 3 else 49
            for s in range(1, last + 1):
                state = "started" if (r == 2 and s == 49) else "completed"
                es.append(entry(s, "all_reduce", 65536, state, pg=("2", "tp_group_1"), dtype="BFloat16", rec=rec))
                rec += 1
            if r == 2:
                es.append(entry(50, "reduce_scatter", 131072, "scheduled", pg=("2", "tp_group_1"), dtype="BFloat16", rec=rec))
                rec += 1
                st["2"] = (50, 49, 48)
            else:
                st["2"] = (48, 48, 48)
        dump(f"{HERE}/multipg/nccl_trace_rank_{r}", pgs, st, es)


if __name__ == "__main__":
    desync()
    nodump()
    multipg()
