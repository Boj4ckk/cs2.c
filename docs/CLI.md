# CLI, Configuration (`config.yaml`), & C ABI Reference

## 1. Configuration (`config.yaml`)

All simulation and rendering knobs live in the root `config.yaml` with no forced Low/Medium/High/Epic tier presets. Key knobs:

- `sim.ticks_per_frame`: 64 Hz physics ticks per rendered frame (`2` = 32 Hz matching CS1K; `3` = 21.3 Hz).
- `render.backend`:
  - `native` (`CS2_WM_BACKEND_NATIVE = 0`): Full-fidelity CUDA raytracer supporting all post-processing passes (SSAO, bloom, `.vpost` tonemap/fog, 64 local lights, 3D LUT), 2x SSAA, cosmetic skins/knives, and continuous GPU bone skinning.
  - `cuda_fast` (`CS2_WM_BACKEND_CUDA_FAST = 1`): Wavefront pure-CUDA fast path (324k FPS on `de_dust2` @ 64x64, bit-exact 0.0000 MAE vs native single-pass).
  - `optix` (`CS2_WM_BACKEND_OPTIX = 2`): OptiX 9 hardware RT-Core fast path (964k FPS on `de_dust2` / 743k FPS on `de_inferno` @ 64x64, 48.5 / 56.3 dB PSNR).
- `render.shadows`, `render.aa_samples`, `render.ssao_strength`, `render.bloom_scale`, `render.use_vpost_tonemap`, `render.use_vpost_fog`, `render.use_local_lights`, `render.lut_strength`, `render.continuous_skinning`, `render.knife_id`, `render.weapon_skin`, `render.glove_skin`: individual toggles passed directly via `CS2RenderConfig`.

## 2. Binaries

```bash
# Fast 64x64 benchmark + pixel-fidelity audit (Native vs CUDA Fast vs OptiX)
CUDA_VISIBLE_DEVICES=0 ./out/bin/cs2_bench data/cache/de_dust2.cs2map

# Interactive playable live server (streams JPEG + receives WASD/mouse over WebSocket)
CUDA_VISIBLE_DEVICES=0 ./out/bin/play_server data/cache/de_dust2.cs2map 8765

# CS1K 1280x720 2xAA visual parity audit
CUDA_VISIBLE_DEVICES=0 uv run python scripts/run_cs1k_render_audit.py

# Full 5-gate certification suite (sim unit, render unit, gradcheck, live Valve movement, gunfire)
CUDA_VISIBLE_DEVICES=0 uv run python scripts/certify_100pct.py
```

## 3. Zero-Copy C ABI (`src/engine/cs2.h`, `out/bin/libcs2.so`)

Link any C++/CUDA RL trainer, world model, or VPT data farmer directly against `out/bin/libcs2.so`:

```c
#include "cs2_wm_api.h"

void* h = cs2_wm_create("data/cache/de_dust2.cs2map", 4096, 64, 64, 0, 4, 42);
cs2_wm_load_visual_assets(h, NULL, NULL, NULL, "out/obj/optix_device.optixir");

CS2RenderConfig cfg = {0};
cfg.width = 64; cfg.height = 64;
cfg.draw_viewmodel = 1; cfg.draw_players = 1; cfg.aa_samples = 1;
cs2_wm_load_config_yaml(h, "config.yaml"); // or cs2_wm_set_render_config(h, &cfg, CS2_WM_BACKEND_OPTIX);

// All *_into calls enqueue asynchronously on your CUDA stream with zero host copies
cs2_wm_step_continuous_into(h, d_actions_f32_6, /*ticks_per_step=*/2, /*auto_reset=*/1,
                            d_rgb_u8, d_depth_u16, d_legal_obs, d_priv_obs,
                            d_rewards, d_dones, (uint64_t)stream);
```
