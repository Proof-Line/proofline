# Community Calibration Evidence: NVIDIA A10 (150 W Power-Capped) vs. Proofline v3.0.0

- **Date:** 2026-12-30 (community desensitized calibration report; open a PR or comment to add contributor handle attribution)
- **Proofline commit:** `34b92e3ab0de` (v3.0.0)
- **Environment:** Ubuntu 22.04.5 LTS, Driver `580.196.07` (CUDA 13.0), PyTorch `2.11.0+cu128`, Triton `3.6.0`
- **GPU:** NVIDIA A10 (`sm86`, `72` SMs, `100 KiB` SMEM/SM, `6 MiB` L2, `24 GB` nominal / `22.06 GiB` CUDA visible, `150 W` TDP)
- **Reusable config overlay:** [a10_150w_profile.json](a10_150w_profile.json)

## Key Findings

1. **Proofline native calibration matches standalone `cublasGemmEx` within `1.1%` on 7/9 sustained cases** (8,192 and 12,288 BF16/FP16/FP32 GEMMs), with no systematic throughput underestimation.
2. **Sustained dense GEMM on A10 is 150 W power-capped (`SW Power Cap` active on `9,629 / 9,629` telemetry samples, mean `149.33 W`, max `68 C`, `0` thermal throttle events).** SM clock drops from `1,695 MHz` boost to `1,033–1,076 MHz` under sustained load:
   - BF16 `8,192`: `77.21 TFLOPS` (`97.3%` of clock-scaled `79.33 TF` peak vs. `61.8%` of boost `125 TF`).
   - FP16 `8,192`: `74.64 TFLOPS` (`98.0%` of clock-scaled `76.19 TF` peak vs. `59.7%` of boost `125 TF`).
   - Strict IEEE FP32 (`allow_tf32=False`): `12.66 TFLOPS` at `4,096` (`73.2%` of clock-scaled `17.30 TF`) rising to `14.86 TFLOPS` at `8,192` (`78.4%` of `18.94 TF`, `+17.3%`).
3. **Soundness fix motivated by this report:** Proofline previously probed CUDA strict FP32 only at `N = gemm_size // 2` (`4,096`), causing calibrated `F_fp32 = 12.86 TF` to overestimate `8,192` FP32 runtime by `+15.5%` (`85.52 ms` vs. `74.02 ms`). Proofline now probes `max(gemm_size // 2, gemm_size)` on CUDA auto-calibration and optionally records NVML power-cap / clock telemetry via `nvidia-smi`.
4. **Built-in presets added:** `devices.json` now ships both the nominal `a10` spec (`72` SMs, `6 MiB` L2, `125 TF` BF16, `600 GB/s`) and `a10_measured` (calibrated `79.02 TF` BF16, `487.50 GB/s` HBM, `14.86 TF` 8,192-order FP32 envelope peak).

## Summary Comparison (`a10` Spec vs. `a10_measured` vs. `cublasGemmEx`)

| Workload | Standalone Measured | `a10` Spec Pred (Err) | `a10_measured` Pred (Err) |
|---|---:|---:|---:|
| BF16 GEMM `8,192` | `14.240 ms` (`77.21 TF`) | `8.796 ms` (`-38.2%`) | `13.914 ms` (`-2.3%`) |
| FP16 GEMM `8,192` | `14.732 ms` (`74.64 TF`) | `8.796 ms` (`-40.3%`) | `14.317 ms` (`-2.8%`) |
| FP32 GEMM `4,096` (strict) | `10.854 ms` (`12.66 TF`) | `4.405 ms` (`-59.4%`) | `9.249 ms` (`-14.8%`, sound floor) |
| FP32 GEMM `8,192` (strict) | `74.016 ms` (`14.86 TF`) | `35.241 ms` (`-52.4%`) | `74.016 ms` (`0.0%`, envelope peak) |
| Single-layer Decode `S=1` (FP16) | `0.986 ms` | `0.761 ms` (`-22.8%`) | `0.937 ms` (`-5.0%`) |
| Single-layer Prefill `S=4,096` (FP16) | `28.149 ms` | `14.964 ms` (`-46.8%`) | `24.356 ms` (`-13.5%`) |
