Synthetic, modelled on testdata/vast-a100x2 (2x A100-SXM4-80GB NV12, DCGM 4.8, driver 570):
copied real recordings plus --query-gpu answers re-expressed from the real nvidia-smi -q.
The all_reduce_perf fixture is the real 8M-128M partial run joined with the real P2P transport lines.
Replace with real recordings (GPUDX_RECORD) when the box is back.
