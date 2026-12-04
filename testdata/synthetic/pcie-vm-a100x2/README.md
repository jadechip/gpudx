Synthetic: healthy-a100x2 reshaped into the PCIe-only cloud VM from crucible's doctor reports
(Verda, 2x A100-SXM4-80GB, driver 580.178.04 / CUDA 13.0, nvcc 13.4, DCGM 4.8, systemd, root).
What it exercises (three false alarms fixed on 2026-11-21):
- /dev/nvidia-nvswitchctl exists but DCGM sees 0 NVSwitches and the GPUs report fabric state N/A:
  no fabric manager needed.
- nvcc 13.4 on a CUDA 13.0 driver: fine (minor-version compatibility).
- DCGM installed without the -proprietary packages: profiling module missing; the fix is
  `gpudx setup dcgm`, not a container flag.
