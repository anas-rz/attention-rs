Measured 2026-12-01 on GPU: NVIDIA GeForce GTX 1050 (CUDA), host Intel(R) Core(TM) i7-7700HQ CPU @ 2.80GHz, torch 2.14.0+cu126, rustc 1.99.0 (b940084d7 2026-09-28). GPU, f32, batch 1, `dim = 512`, 8 heads × 64 (FLASH: one head). Times are medians of a forward pass. A **speed-up** above 1 means Rust is faster.

| Case | Module | n | PyTorch (ms) | Rust (ms) | Speed-up | Same output |
|---|---|---:|---:|---:|---:|---|
| `mha` | `mha` | 256 | 9.95 | 2.30 | 4.32× | ✅ |
| `mha` | `mha` | 1024 | 10.06 | 10.54 | 0.95× | ✅ |
| `mha` | `mha` | 4096 | 77.51 | 128.32 | 0.60× | ✅ |
| `mha_causal_gqa` | `mha` | 256 | 7.71 | 4.74 | 1.63× | ✅ |
| `mha_causal_gqa` | `mha` | 1024 | 12.76 | 48.11 | 0.27× | ✅ |
| `mha_causal_gqa` | `mha` | 4096 | 102.89 | 459.03 | 0.22× | ✅ |
| `memory_efficient` | `memory_efficient` | 256 | 5.80 | 4.07 | 1.43× | ✅ |
| `memory_efficient` | `memory_efficient` | 1024 | 8.38 | 45.50 | 0.18× | ✅ |
| `memory_efficient` | `memory_efficient` | 4096 | 60.93 | 495.74 | 0.12× | ✅ |
| `linear` | `linear` | 256 | 1.66 | 1.62 | 1.02× | ✅ |
| `linear` | `linear` | 1024 | 2.41 | 6.13 | 0.39× | ✅ |
| `linear` | `linear` | 4096 | 8.50 | 23.16 | 0.37× | ✅ |
| `linear_causal` | `linear` | 256 | 3.90 | 26.48 | 0.15× | ✅ |
| `linear_causal` | `linear` | 1024 | 12.75 | 138.11 | 0.09× | ✅ |
| `linear_causal` | `linear` | 4096 | 50.05 | 1142.06 | 0.04× | ✅ |
| `performer` | `performer` | 256 | 6.96 | 5.04 | 1.38× | ✅ |
| `performer` | `performer` | 1024 | 6.45 | 19.23 | 0.34× | ✅ |
| `performer` | `performer` | 4096 | 20.13 | 81.93 | 0.25× | ✅ |
| `linformer` | `linformer` | 256 | 1.85 | 1.31 | 1.41× | ✅ |
| `linformer` | `linformer` | 1024 | 3.15 | 4.50 | 0.70× | ✅ |
| `linformer` | `linformer` | 4096 | 10.39 | 16.46 | 0.63× | ✅ |
| `nystrom` | `nystrom` | 256 | 11.10 | 21.23 | 0.52× | ✅ |
| `nystrom` | `nystrom` | 1024 | 10.43 | 33.72 | 0.31× | ✅ |
| `nystrom` | `nystrom` | 4096 | 24.19 | 97.76 | 0.25× | ✅ |
| `local_mha` | `local_mha` | 256 | 5.40 | 4.37 | 1.24× | ✅ |
| `local_mha` | `local_mha` | 1024 | 6.58 | 14.43 | 0.46× | ✅ |
| `local_mha` | `local_mha` | 4096 | 17.09 | 57.03 | 0.30× | ✅ |
| `flash` | `flash` | 256 | 4.25 | 3.84 | 1.11× | ✅ |
| `flash` | `flash` | 1024 | 5.86 | 10.21 | 0.57× | ✅ |
| `flash` | `flash` | 4096 | 18.26 | 43.34 | 0.42× | ✅ |
| `h_transformer` | `h_transformer` | 256 | 3.06 | 2.11 | 1.45× | ✅ |
| `h_transformer` | `h_transformer` | 1024 | 6.29 | 9.01 | 0.70× | ✅ |
| `h_transformer` | `h_transformer` | 4096 | 20.93 | 38.70 | 0.54× | ✅ |
| `reformer` | `reformer` | 256 | 6.92 | 11.43 | 0.61× | — |
| `reformer` | `reformer` | 1024 | 11.15 | 44.21 | 0.25× | — |
| `reformer` | `reformer` | 4096 | 40.67 | 184.01 | 0.22× | — |
| `nsa` | `nsa` | 256 | 22.18 | 77.08 | 0.29× | ✅ |
| `nsa` | `nsa` | 1024 | 80.28 | 315.78 | 0.25× | ✅ |
| `nsa` | `nsa` | 4096 | — | — | — | error: torch: OutOfMemoryError: CUDA out of memory. Tried to allocate 2.50 GiB. GPU 0 has a total capacity of 3.94 GiB of which 1.05 GiB is free. Includ; rust: Error: DriverError(CUDA_ERROR_OUT_OF_MEMORY, "out of memory") |
| `char_lm (whole model)` | `mha` | 128 | 9.39 | 2.45 | 3.84× | — |
