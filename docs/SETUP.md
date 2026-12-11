# Setup & Reproduction Recipe

This document gives the end-to-end recipe to reproduce `cs2.c` from a clean Linux/CUDA machine with NVIDIA RTX GPUs (tested on RTX PRO 6000 Blackwell, `sm_120`, CUDA 13.3, driver 620.70.06) and a local Counter-Strike 2 installation (`pak01_dir.vpk`).

## 1. Prerequisites

- CUDA Toolkit 12.x/13.x (`nvcc`, `libcublas`, `libnvjpeg`)
- NVIDIA driver with `libnvoptix.so.1` (for the OptiX 9 hardware RT-Core fast path)
- Official NVIDIA OptiX headers (header-only, no SDK installer required):

```bash
mkdir -p third_party
git clone --depth 1 https://github.com/NVIDIA/optix-dev.git third_party/optix-dev
```

- Local Counter-Strike 2 game files (`game/csgo/pak01_dir.vpk` and `maps/*.vpk`) from Steam.

## 2. Build Core Binaries & Shared Library

```bash
make -j16
```

Key targets built into `out/bin/` and `out/obj/`:
- `out/obj/optix_device.optixir` — OptiX 9 hardware-RT device module
- `out/bin/cs2` — Batched GPU simulator, benchmark, and native C++/CUDA PPO trainer
- `out/bin/libcs2.so` — Zero-copy C ABI shared library (native + CUDA fast + OptiX backends)
- `out/bin/play_server` — Interactive live WebSocket/JPEG server (playable from macOS/browser)
- `out/bin/cs2_bench` — 64x64 throughput & PSNR fidelity benchmark (Native vs CUDA Fast vs OptiX)
- `out/bin/test_renderer` / `out/bin/test_game` — Hardware unit tests

## 3. Asset Baking Recipe (Valve VPK -> Native Binary Packs)

All assets are extracted offline from Valve's `.vpk` files without launching Steam. Default output directory is `data/cache/` (or any directory pointed to by `config.yaml`).

### 3a. Bake Static Maps (`.cs2map`)
Builds collision BVH, visual triangle soup + SAH BVH2, mipmapped 512x512 sRGB albedo textures, and Valve 2048x2048 GI lightmaps + sun shadow masks for each Active Duty map (`de_dust2`, `de_mirage`, `de_inferno`, `de_nuke`, `de_ancient`, `de_anubis`, `de_train`):

```bash
./out/bin/map_compiler /path/to/cs2/game/csgo/maps/de_dust2.vpk data/cache/de_dust2.cs2map
```

### 3b. Bake 3D Character, Weapon & Cosmetic Knife Pack (`.cs2mdl` v7, 492 models)
Packs CT SAS / T Phoenix rigs, all weapons, viewmodel arms, and all 8 cosmetic knives (`500` Bayonet, `507` Karambit, `508` M9, `509` Tactical, `515` Butterfly, `518` Canis, `522` Stiletto, `523` Talon) with PBR normal/roughness/metallic maps:

```bash
./out/bin/model_compiler /path/to/cs2/game/csgo/pak01_dir.vpk data/cache/cs2_models.cs2mdl
./out/bin/test_assets data/cache/cs2_models.cs2mdl
```

### 3c. Export Continuous GPU Skeleton Pack (`cs2_skel.bin`, 6.24 MB)
Extracts Valve's 11 animation tracks and bone weights for live GPU linear-blend skinning + 14-level BVH refit:

```bash
uv run python scripts/export_skeleton.py --out data/cache/cs2_skel.bin
```

### 3d. Export Per-Map Valve `.vpost` Profiles & 32^3 3D LUTs
Extracts Valve's exact per-map tonemap parameters, bloom settings, `env_cubemap_fog`, `post_processing_volume` auto-exposure bounds, up to 64 local lights, and 32x32x32 RGBA8 color-correction LUTs:

```bash
uv run python scripts/parse_lighting.py --vpk-dir /path/to/cs2/game/csgo --out data/oracle/map_visual_profiles.json
uv run python scripts/export_lighting.py --in data/oracle/map_visual_profiles.json --out-dir data/vpost
```

## 4. Verification & Certification

```bash
CUDA_VISIBLE_DEVICES=0 ./out/bin/test_game
CUDA_VISIBLE_DEVICES=0 ./out/bin/test_renderer --no-bench
CUDA_VISIBLE_DEVICES=0 ./out/bin/cs2_bench data/cache/de_dust2.cs2map
CUDA_VISIBLE_DEVICES=0 uv run python scripts/certify_100pct.py
```
