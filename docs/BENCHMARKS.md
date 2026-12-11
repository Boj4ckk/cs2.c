# Benchmarks, Fidelity, & Hardware Roofline

All measurements below were recorded on **1x NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 188 SMs, 3,090 MHz boost, 97.9 GB GDDR7 @ 1,792 GB/s) on real baked maps (`de_dust2`: 4,620,226 vis tris; `de_inferno`: 8,840,677 vis tris; 492 packed 3D models).

## 1. Multi-Resolution Fast Backend Throughput & Parity (`out/bin/cs2_bench`, 1 SPP, baked shadows)

| Resolution / Backend | Dust2 (FPS) | Inferno (FPS) | Parity vs Native (dB) |
| --- | --- | --- | --- |
| 64x64 Native Low | 106956 | 88672 | inf (reference) |
| 64x64 CUDA Fast (`opt=1`) | 333810 | 234093 | inf (bit-exact) |
| 64x64 OptiX Fast (`opt=2`) | 944606 | 743471 | 48.52 / 56.33 |
| 128x128 Native Low | 31724 | 27006 | inf (reference) |
| 128x128 CUDA Fast (`opt=1`) | 107990 | 78366 | 50.23 / 64.85 |
| 128x128 OptiX Fast (`opt=2`) | 305424 | 250572 | 49.20 / 56.29 |
| 256x256 Native Low | 9355 | 7975 | inf (reference) |
| 256x256 CUDA Fast (`opt=1`) | 33668 | 24123 | 49.99 / 64.26 |
| 256x256 OptiX Fast (`opt=2`) | 90899 | 76474 | 48.88 / 56.13 |

- Fast-vs-native parity: on `de_inferno` at 64x64, OptiX Fast achieves **56.33 dB** (0.0063 MAE, 99.95% of pixels within 2 RGB levels); on `de_dust2`, **48.52 dB** (0.0243 MAE, 99.92% within 2 RGB levels).
- At 32 Hz (`ticks_per_frame = 2` at 64 Hz physics), one GPU sustains **29,519 real-time `de_dust2` games** simultaneously at 64x64 (23,233 on `de_inferno`), using 16.1 KB VRAM per live environment plus 3.89 GB shared map and model memory.

## 2. Native Backend Quality Scaling (`de_dust2`)

| Settings | 64x64 (FPS) | 128x128 (FPS) | 720p (FPS) |
| --- | --- | --- | --- |
| Low (baked shd) | 106848 | 31654 | 792.2 |
| Medium (+shd+fog) | 87022 | 26215 | 653.7 |
| High (+SSAO+bloom) | 84536 | 25161 | 618.9 |
| Epic (+2xAA+skel) | 5441 | 3910 | 441.4 |

## 3. Practical Hardware Roofline (`ncu --csv`, OptiX Fast @ 64x64 on `de_dust2`)

| Stage | Time (ms) | L2 / DRAM (%) | LongSB (%) |
| --- | --- | --- | --- |
| CPU launch | 0.015 | 0 / 0 | 0 |
| `fast_prep_envs_par` | 0.21 | 8.3 / 8.0 | 49.9 |
| `optixLaunch` (RT) | 2.02 | 36.9 / 11.0 | 48.5 |
| `fast_shade_optix` | 1.95 | 43.2 / 14.3 | 56.9 |

- CPU overhead is under 0.3% (~0.015 ms).
- Peak DRAM usage is 14.3% (244 GB/s of 1,792 GB/s); texture throttle is 0.00%.
- The practical ceiling is GPU L2 cache throughput (37% to 43%) and dependent-fetch L2 latency (49% to 57% long scoreboard), placing OptiX Fast at ~75% to 80% of the single-GPU raytracing ceiling.

## 4. Live-CS2 Visual Audit & 5-Gate Certification (`scripts/certify_100pct.py`)

- **Native Full PostFX + Live Skinning vs Live CS2 Gameplay Frames (CS1K 1280x720 2xAA, 187 to 246 FPS):** `de_dust2` p08 `20.55 dB` (`21.15 dB` world, depth p90 `7.1 in`), `de_dust2` p03 `18.56 dB`, `de_mirage` `18.24 dB`, `de_inferno` `18.20 dB`, `de_nuke` `17.65 dB`. Note that live-gameplay pixel PSNR is bounded by HUD overlays, dynamic map lighting, and demo-to-frame timing alignment, and is distinct from the fast-vs-native renderer parity metric in Section 1.
- **5/5 Certification Gates PASS:** `test_game` 126/126, `test_renderer` 0 failures, `gradcheck` 217/217, 7-map live Valve movement `0.0033` to `0.0144 in`, 1,563 live gunfires `0.000000`.
