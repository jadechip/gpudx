# vast-hang (derived)

`nvidia-smi -q -x` from `testdata/vast-a100x2`, edited to the state measured during the
real data-loader hang reproduced on that box (Prometheus/DCGM at 07:41:30 UTC, 2026-11-19):

| GPU | Rank | Utilization | Power | What it was doing |
|---|---|---|---|---|
| 0 (GPU-bf8b2e46) | 0 | 100% | ~89 W | spinning in the stuck NCCL all-reduce (victim) |
| 1 (GPU-6161e0f3) | 1 | 0% | ~68 W | idle: rank stuck in its data loader (culprit) |

Healthy training on the same GPUs drew ~325–390 W at 100% utilization.
Pair it with `../../vast-a100x2/fr` and `../../vast-a100x2/logs/hang-timeout-restarts.log`:

    GPUDX_FIXTURES=testdata/synthetic/vast-hang gpudx hang testdata/vast-a100x2/fr testdata/vast-a100x2/logs/hang-timeout-restarts.log
