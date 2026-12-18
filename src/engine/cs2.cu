/* cs2_wm_api.cu -- zero-copy C ABI over the batched CS2 sim + renderer (Zero-Crutch V2) for PyTorch.
 *
 * Every *_into call takes caller-owned DEVICE pointers (e.g. torch tensor.data_ptr()) and a raw
 * cudaStream_t (torch.cuda.current_stream().cuda_stream). All work is enqueued asynchronously on
 * that stream; nothing is copied to the host and no call synchronizes after create().
 * Any output pointer may be NULL (that output is skipped). Returns 0 on success, else cudaError_t.
 *
 * V2: the map upload (cs2_map_upload_gpu) already builds the trilinear sRGB=1 layered texture, the
 * Valve GI lightmap textures and the 3D model pack (CT SAS, T Phoenix, 6 weapons), so the renderer
 * reads dmap directly. Modes 0..4 (4 = full-map real-spawn competitive 1v1). Continuous actions
 * carry the full 11-bit CS2_BTN_* mask (bits 7..10 = HE / flash / smoke / molotov throws).
 *
 * Build:
 *   nvcc -O3 -arch=sm_120 -std=c++17 --fmad=false --compiler-options '-fPIC' -shared \
 *        -I csrc/common -I csrc/sim -I csrc/render csrc/api/cs2_wm_api.cu csrc/common/cs2_map_io.cu \
 *        csrc/common/miniz.c csrc/sim/cs2_sim.cu csrc/render/cs2_render.cu -o out/bin/libcs2sim.so
 */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <vector>
#include <cuda_runtime.h>
#include "engine/types.h"
#include "engine/map_loader.h"
#include "game/sim.h"
#include "renderer/raytracer.h"
#include "renderer/wavefront.h"
#include "renderer/optix.h"
#include "engine/cs2.h"
#include "engine/config.h"

#define CS2WM_EXPORT extern "C" __attribute__((visibility("default")))
#define CS2WM_BTN_MASK 0x7FFu /* bits 0..10: attack..throw_molotov */

typedef struct {
    CS2Map hmap;          /* host map (file buffer + model pack) */
    CS2Map dmap;          /* device arrays, mipmapped textures, lightmaps, models */
    CS2EnvState* d_envs;
    CS2Action* d_acts;    /* scratch for continuous action conversion */
    CS2RenderConfig cfg;
    int num_envs;
    int mode;
    int backend;
    int optix_ready;
    uint32_t seed;
} CS2WM;

static char g_err[512];
CS2WM_EXPORT const char* cs2_wm_last_error(void) { return g_err; }
CS2WM_EXPORT int cs2_wm_api_version(void) { return 3; }

static int set_err(int code, const char* what) {
    snprintf(g_err, sizeof g_err, "%s: %s", what,
             code > 0 ? cudaGetErrorString((cudaError_t)code) : "error");
    return code;
}

/* [N, 6] float32 -> CS2Action. buttons (CS2_BTN_* mask, 11 bits) and weapon_req arrive as floats
 * holding small integers. */
__global__ void cs2wm_k_actions(const float* __restrict__ a6, CS2Action* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* a = a6 + (size_t)i * 6;
    CS2Action r;
    r.move_fwd = fminf(fmaxf(a[0], -1.0f), 1.0f);
    r.move_right = fminf(fmaxf(a[1], -1.0f), 1.0f);
    r.delta_yaw = a[2];
    r.delta_pitch = a[3];
    float b = fminf(fmaxf(a[4], 0.0f), (float)CS2WM_BTN_MASK);
    r.buttons = (uint32_t)__float2int_rn(b) & CS2WM_BTN_MASK;
    int w = __float2int_rn(a[5]);
    r.weapon_req = w < 0 ? 0 : (w > 7 ? 7 : w);
    out[i] = r;
}

static inline cudaStream_t S(uint64_t p) { return (cudaStream_t)(uintptr_t)p; }

CS2WM_EXPORT void cs2_wm_destroy(void* handle) {
    CS2WM* w = (CS2WM*)handle;
    if (!w) return;
    cudaDeviceSynchronize();
    cudaFree(w->d_envs);
    cudaFree(w->d_acts);
    cs2_map_free_gpu(&w->dmap);
    cs2_map_free_host(&w->hmap);
    free(w);
}

CS2WM_EXPORT void* cs2_wm_create(const char* cs2map_path, int num_envs, int width, int height, int shadows,
                                 int mode, uint32_t seed) {
    g_err[0] = 0;
    if (!cs2map_path || num_envs <= 0 || width <= 0 || height <= 0 || mode < 0 || mode > 4) {
        set_err(-1, "cs2_wm_create: invalid arguments (mode must be 0..4)");
        return NULL;
    }
    CS2WM* w = (CS2WM*)calloc(1, sizeof(CS2WM));
    if (!w) return NULL;
    w->num_envs = num_envs;
    w->mode = mode;
    w->seed = seed;
    if (cs2_map_load_host(cs2map_path, &w->hmap) != CS2_MAP_OK) {
        snprintf(g_err, sizeof g_err, "load: %s", cs2_map_last_error());
        free(w);
        return NULL;
    }
    if (cs2_map_upload_gpu(&w->hmap, &w->dmap) != CS2_MAP_OK) {
        snprintf(g_err, sizeof g_err, "upload: %s", cs2_map_last_error());
        cs2_map_free_host(&w->hmap);
        free(w);
        return NULL;
    }
    int e = (int)cudaMalloc(&w->d_envs, sizeof(CS2EnvState) * (size_t)num_envs);
    if (!e) e = (int)cudaMalloc(&w->d_acts, sizeof(CS2Action) * (size_t)num_envs);
    if (e) { set_err(e, "cudaMalloc"); cs2_wm_destroy(w); return NULL; }
    w->cfg.width = width;
    w->cfg.height = height;
    w->cfg.fov_deg = 90.0f;
    w->cfg.shadows = shadows ? 1 : 0;
    w->cfg.draw_viewmodel = 1;
    w->cfg.draw_players = 1;
    w->cfg.output_depth = 0;
    e = cs2_sim_reset_gpu(w->d_envs, num_envs, &w->dmap, seed, (uint8_t)w->mode, 0);
    if (!e) e = (int)cudaDeviceSynchronize();
    if (e) { set_err(e, "initial reset"); cs2_wm_destroy(w); return NULL; }
    return w;
}


/* ---------------------------------------------------------------------------
 * Arene synthetique : une map minimale construite en memoire (sol + 4 murs),
 * sans aucun fichier .cs2map ni asset Steam. Adaptee de src/tools/bench.cu.
 * ------------------------------------------------------------------------- */
static void cs2wm_build_synthetic_map(CS2Map* hm) {
    memset(hm, 0, sizeof(*hm));
    hm->hdr.magic = CS2_MAP_MAGIC;
    hm->hdr.version = CS2_MAP_VERSION;
    snprintf(hm->hdr.map_name, sizeof(hm->hdr.map_name), "synthetic_arena");
    hm->hdr.world_min[0] = -512.f; hm->hdr.world_min[1] = -512.f; hm->hdr.world_min[2] = 0.f;
    hm->hdr.world_max[0] =  512.f; hm->hdr.world_max[1] =  512.f; hm->hdr.world_max[2] = 256.f;
    hm->hdr.sun_dir[0] = 0.45f; hm->hdr.sun_dir[1] = 0.35f; hm->hdr.sun_dir[2] = 0.82f;
    hm->hdr.sun_color[0] = 1.0f; hm->hdr.sun_color[1] = 0.95f; hm->hdr.sun_color[2] = 0.85f;
    hm->hdr.sky_top[0] = 0.25f; hm->hdr.sky_top[1] = 0.48f; hm->hdr.sky_top[2] = 0.88f;
    hm->hdr.sky_horizon[0] = 0.62f; hm->hdr.sky_horizon[1] = 0.76f; hm->hdr.sky_horizon[2] = 0.92f;
    hm->hdr.tex_size = 64;

    std::vector<CS2TriGeom> tris;
    std::vector<CS2PhysTri> ptris;
    std::vector<CS2VisTriAttr> attrs;
    auto push_quad = [&](float ax, float ay, float az, float bx, float by, float bz,
                         float cx, float cy, float cz, float dx, float dy, float dz,
                         float nx, float ny, float nz, uint32_t mat_id) {
        auto add = [&](float x0, float y0, float z0, float x1, float y1, float z1, float x2, float y2, float z2,
                       float u0, float v0, float u1, float v1, float u2, float v2) {
            CS2TriGeom g{};
            g.v0[0] = x0; g.v0[1] = y0; g.v0[2] = z0;
            g.e1[0] = x1 - x0; g.e1[1] = y1 - y0; g.e1[2] = z1 - z0;
            g.e2[0] = x2 - x0; g.e2[1] = y2 - y0; g.e2[2] = z2 - z0;
            tris.push_back(g);
            CS2PhysTri pt{};
            for (int k = 0; k < 3; ++k) { pt.v0[k] = g.v0[k]; pt.e1[k] = g.e1[k]; pt.e2[k] = g.e2[k]; }
            pt.normal[0] = nx; pt.normal[1] = ny; pt.normal[2] = nz; pt.area = 100.f;
            ptris.push_back(pt);
            CS2VisTriAttr a{};
            a.normal[0] = nx; a.normal[1] = ny; a.normal[2] = nz;
            a.mat_id = mat_id;
            a.uv0[0] = u0; a.uv0[1] = v0; a.uv1[0] = u1; a.uv1[1] = v1; a.uv2[0] = u2; a.uv2[1] = v2;
            a.color_rgba8 = 0xFFFFFFFFu;
            attrs.push_back(a);
        };
        add(ax, ay, az, bx, by, bz, cx, cy, cz, 0.f, 0.f, 4.f, 0.f, 4.f, 4.f);
        add(ax, ay, az, cx, cy, cz, dx, dy, dz, 0.f, 0.f, 4.f, 4.f, 0.f, 4.f);
    };
    const float R = 512.f, H = 256.f;
    push_quad(-R, -R, 0,  R, -R, 0,  R,  R, 0, -R,  R, 0,  0,  0, 1, 0);
    push_quad(-R, -R, 0,  R, -R, 0,  R, -R, H, -R, -R, H,  0,  1, 0, 1);
    push_quad( R, -R, 0,  R,  R, 0,  R,  R, H,  R, -R, H, -1,  0, 0, 1);
    push_quad( R,  R, 0, -R,  R, 0, -R,  R, H,  R,  R, H,  0, -1, 0, 1);
    push_quad(-R,  R, 0, -R, -R, 0, -R, -R, H, -R,  R, H,  1,  0, 0, 1);

    const uint32_t nt = (uint32_t)tris.size();
    CS2BVHNode root{};
    root.bmin[0] = -R; root.bmin[1] = -R; root.bmin[2] = -1.f; root.left_first = -1;
    root.bmax[0] =  R; root.bmax[1] =  R; root.bmax[2] = H + 1.f; root.count = (int32_t)nt;

    hm->hdr.num_phys_nodes = 1; hm->hdr.num_phys_tris = nt;
    hm->hdr.num_vis_nodes = 1;  hm->hdr.num_vis_tris = nt;
    hm->hdr.num_materials = 2;  hm->hdr.num_textures = 2;
    hm->hdr.num_ct_spawns = 1;  hm->hdr.num_t_spawns = 1;

    CS2BVHNode* pn = (CS2BVHNode*)malloc(sizeof(CS2BVHNode)); pn[0] = root; hm->phys_nodes = pn;
    CS2PhysTri* pt = (CS2PhysTri*)malloc(nt * sizeof(CS2PhysTri)); memcpy(pt, ptris.data(), nt * sizeof(CS2PhysTri)); hm->phys_tris = pt;
    CS2BVHNode* vn = (CS2BVHNode*)malloc(sizeof(CS2BVHNode)); vn[0] = root; hm->vis_nodes = vn;
    CS2TriGeom* vt = (CS2TriGeom*)malloc(nt * sizeof(CS2TriGeom)); memcpy(vt, tris.data(), nt * sizeof(CS2TriGeom)); hm->vis_tris = vt;
    CS2VisTriAttr* va = (CS2VisTriAttr*)malloc(nt * sizeof(CS2VisTriAttr)); memcpy(va, attrs.data(), nt * sizeof(CS2VisTriAttr)); hm->vis_attrs = va;

    CS2Material* mats = (CS2Material*)calloc(2, sizeof(CS2Material));
    mats[0].tex_layer = 0; mats[0].pbr_layer = -1; mats[0].tex_layer2 = -1;
    mats[0].base_color[0] = 0.78f; mats[0].base_color[1] = 0.70f; mats[0].base_color[2] = 0.56f; mats[0].base_color[3] = 1.f;
    mats[0].uv_scale[0] = 1.f; mats[0].uv_scale[1] = 1.f; mats[0].roughness = 0.85f;
    mats[1].tex_layer = 1; mats[1].pbr_layer = -1; mats[1].tex_layer2 = -1;
    mats[1].base_color[0] = 0.65f; mats[1].base_color[1] = 0.42f; mats[1].base_color[2] = 0.32f; mats[1].base_color[3] = 1.f;
    mats[1].uv_scale[0] = 1.f; mats[1].uv_scale[1] = 1.f; mats[1].roughness = 0.80f;
    hm->materials = mats;

    const size_t tsz = 2 * 64 * 64 * 4;
    uint8_t* tex = (uint8_t*)malloc(tsz);
    for (int t = 0; t < 2; ++t) {
        for (int y = 0; y < 64; ++y) for (int x = 0; x < 64; ++x) {
            uint8_t* p = tex + ((t * 64 + y) * 64 + x) * 4;
            int chk = ((x >> 3) ^ (y >> 3)) & 1;
            p[0] = (uint8_t)(t == 0 ? (chk ? 205 : 180) : (chk ? 175 : 140));
            p[1] = (uint8_t)(t == 0 ? (chk ? 185 : 160) : (chk ? 115 : 95));
            p[2] = (uint8_t)(t == 0 ? (chk ? 145 : 125) : (chk ? 90 : 75));
            p[3] = 255;
        }
    }
    hm->textures_host = tex;
    hm->file_buf = tex;
    hm->hdr.ct_spawns[0].pos[0] = -256.f; hm->hdr.ct_spawns[0].pos[1] = 0.f; hm->hdr.ct_spawns[0].pos[2] = 2.f; hm->hdr.ct_spawns[0].yaw = 0.f;
    hm->hdr.t_spawns[0].pos[0] =  256.f; hm->hdr.t_spawns[0].pos[1] = 0.f; hm->hdr.t_spawns[0].pos[2] = 2.f; hm->hdr.t_spawns[0].yaw = 180.f;
}

CS2WM_EXPORT void* cs2_wm_create_synthetic(int num_envs, int width, int height, int shadows,
                                           int mode, uint32_t seed) {
    g_err[0] = 0;
    if (num_envs <= 0 || width <= 0 || height <= 0 || mode < 0 || mode > 4) {
        set_err(-1, "cs2_wm_create_synthetic: invalid arguments (mode must be 0..4)");
        return NULL;
    }
    CS2WM* w = (CS2WM*)calloc(1, sizeof(CS2WM));
    if (!w) return NULL;
    w->num_envs = num_envs;
    w->mode = mode;
    w->seed = seed;
    cs2wm_build_synthetic_map(&w->hmap);
    if (cs2_map_upload_gpu(&w->hmap, &w->dmap) != CS2_MAP_OK) {
        snprintf(g_err, sizeof g_err, "upload: %s", cs2_map_last_error());
        cs2_map_free_host(&w->hmap);
        free(w);
        return NULL;
    }
    int e = (int)cudaMalloc(&w->d_envs, sizeof(CS2EnvState) * (size_t)num_envs);
    if (!e) e = (int)cudaMalloc(&w->d_acts, sizeof(CS2Action) * (size_t)num_envs);
    if (e) { set_err(e, "cudaMalloc"); cs2_wm_destroy(w); return NULL; }
    w->cfg.width = width;
    w->cfg.height = height;
    w->cfg.fov_deg = 90.0f;
    w->cfg.shadows = shadows ? 1 : 0;
    w->cfg.draw_viewmodel = 0;   /* pas de modeles dans l'arene */
    w->cfg.draw_players = 0;
    w->cfg.output_depth = 0;
    e = cs2_sim_reset_gpu(w->d_envs, num_envs, &w->dmap, seed, (uint8_t)w->mode, 0);
    if (!e) e = (int)cudaDeviceSynchronize();
    if (e) { set_err(e, "initial reset"); cs2_wm_destroy(w); return NULL; }
    return w;
}

CS2WM_EXPORT int cs2_wm_reset(void* handle, uint32_t seed, uint64_t stream_ptr) {
    CS2WM* w = (CS2WM*)handle;
    if (!w) return -1;
    w->seed = seed;
    int e = cs2_sim_reset_gpu(w->d_envs, w->num_envs, &w->dmap, seed, (uint8_t)w->mode, S(stream_ptr));
    return e ? set_err(e, "cs2_wm_reset") : 0;
}

/* Toggle viewmodel / third-person players (both default on). */
CS2WM_EXPORT int cs2_wm_load_config_yaml(void* handle, const char* yaml_path) {
    CS2WM* w = (CS2WM*)handle;
    if (!w || !yaml_path) return -1;
    CS2AppConfig app{};
    cs2_config_defaults(&app);
    if (cs2_config_load_yaml(yaml_path, &app) != 0)
        return set_err(-1, "cs2_config_load_yaml");
    w->cfg = app.render;
    w->backend = (app.backend >= 0 && app.backend <= 2) ? app.backend : 0;
    if (w->backend == CS2_WM_BACKEND_OPTIX && !w->optix_ready && app.optix_ir[0]) {
        if (cs2_optix_world_init(&w->dmap, app.optix_ir) == 0) w->optix_ready = 1;
    }
    return 0;
}

CS2WM_EXPORT int cs2_wm_set_render_config(void* handle, const CS2RenderConfig* cfg, int backend) {
    CS2WM* w = (CS2WM*)handle;
    if (!w || !cfg) return -1;
    w->cfg = *cfg;
    if (backend < 0 || backend > 2) backend = 0;
    w->backend = backend;
    return 0;
}

CS2WM_EXPORT int cs2_wm_load_visual_assets(void* handle, const char* vprof_path, const char* lut32_path,
                                           const char* skel_path, const char* optixir_path) {
    CS2WM* w = (CS2WM*)handle;
    if (!w) return -1;
    if (vprof_path && *vprof_path && cs2_render_load_visual_profile(vprof_path) != 0)
        return set_err(-1, "cs2_render_load_visual_profile");
    if (lut32_path && *lut32_path && cs2_render_load_lut32(lut32_path) != 0)
        return set_err(-1, "cs2_render_load_lut32");
    if (skel_path && *skel_path && cs2_render_load_skeleton(skel_path) != 0)
        return set_err(-1, "cs2_render_load_skeleton");
    if (optixir_path && *optixir_path) {
        int rc = cs2_optix_world_init(&w->dmap, optixir_path);
        if (rc != 0) return set_err(rc, "cs2_optix_world_init");
        w->optix_ready = 1;
    }
    return 0;
}

CS2WM_EXPORT void cs2_wm_set_render_flags(void* handle, int draw_viewmodel, int draw_players, int shadows) {
    CS2WM* w = (CS2WM*)handle;
    if (!w) return;
    w->cfg.draw_viewmodel = draw_viewmodel ? 1 : 0;
    w->cfg.draw_players = draw_players ? 1 : 0;
    w->cfg.shadows = shadows ? 1 : 0;
}

CS2WM_EXPORT int cs2_wm_render_into(void* handle, void* d_rgb_u8, void* d_depth_u16, uint64_t stream_ptr) {
    CS2WM* w = (CS2WM*)handle;
    if (!w) return -1;
    if (!d_rgb_u8 && !d_depth_u16) return 0;
    CS2RenderConfig cfg = w->cfg;
    cfg.output_depth = d_depth_u16 ? 1 : 0;
    uint8_t* rgb = (uint8_t*)d_rgb_u8;
    uint8_t* tmp = NULL;
    if (!rgb) { /* renderer always writes RGB; depth-only callers get a scratch buffer */
        int e = (int)cudaMallocAsync((void**)&tmp, (size_t)w->num_envs * cfg.width * cfg.height * 3, S(stream_ptr));
        if (e) return set_err(e, "render scratch");
        rgb = tmp;
    }
    int e = 0;
    if (w->backend == CS2_WM_BACKEND_OPTIX && w->optix_ready) {
        e = cs2_render_fast_batch_gpu(w->d_envs, w->num_envs, &w->dmap, &cfg, 2, rgb, (uint16_t*)d_depth_u16, S(stream_ptr));
    } else if (w->backend == CS2_WM_BACKEND_CUDA_FAST) {
        e = cs2_render_fast_batch_gpu(w->d_envs, w->num_envs, &w->dmap, &cfg, 1, rgb, (uint16_t*)d_depth_u16, S(stream_ptr));
    } else {
        e = cs2_render_batch_gpu(w->d_envs, w->num_envs, &w->dmap, &cfg, rgb, (uint16_t*)d_depth_u16, S(stream_ptr));
    }
    if (tmp) cudaFreeAsync(tmp, S(stream_ptr));
    return e ? set_err(e, "cs2_render_batch_gpu") : 0;
}

CS2WM_EXPORT int cs2_wm_get_obs_into(void* handle, void* d_legal_obs_f32, void* d_priv_obs_f32, uint64_t stream_ptr) {
    CS2WM* w = (CS2WM*)handle;
    if (!w) return -1;
    if (!d_legal_obs_f32 && !d_priv_obs_f32) return 0;
    int e = cs2_sim_extract_obs_gpu(w->d_envs, (float*)d_legal_obs_f32, (float*)d_priv_obs_f32, w->num_envs,
                                    &w->dmap, S(stream_ptr));
    return e ? set_err(e, "cs2_sim_extract_obs_gpu") : 0;
}

static int post_step(CS2WM* w, void* rgb, void* depth, void* legal, void* priv, uint64_t stream_ptr) {
    int e = cs2_wm_get_obs_into(w, legal, priv, stream_ptr);
    if (e) return e;
    return cs2_wm_render_into(w, rgb, depth, stream_ptr);
}

CS2WM_EXPORT int cs2_wm_step_continuous_into(void* handle, const void* d_actions_f32_6, int ticks_per_step, int auto_reset,
                                             void* d_rgb_u8, void* d_depth_u16, void* d_legal_obs_f32,
                                             void* d_priv_obs_f32, void* d_rew_f32, void* d_done_u8,
                                             uint64_t stream_ptr) {
    CS2WM* w = (CS2WM*)handle;
    if (!w || !d_actions_f32_6) return -1;
    int n = w->num_envs;
    cs2wm_k_actions<<<(n + 127) / 128, 128, 0, S(stream_ptr)>>>((const float*)d_actions_f32_6, w->d_acts, n);
    int e = (int)cudaGetLastError();
    if (e) return set_err(e, "action convert");
    e = cs2_sim_step_gpu(w->d_envs, w->d_acts, (float*)d_rew_f32, (uint8_t*)d_done_u8, n, &w->dmap,
                         ticks_per_step, auto_reset, S(stream_ptr));
    if (e) return set_err(e, "cs2_sim_step_gpu");
    return post_step(w, d_rgb_u8, d_depth_u16, d_legal_obs_f32, d_priv_obs_f32, stream_ptr);
}

CS2WM_EXPORT int cs2_wm_step_discrete_into(void* handle, const void* d_act_i32, int ticks_per_step, int auto_reset,
                                           void* d_rgb_u8, void* d_depth_u16, void* d_legal_obs_f32,
                                           void* d_priv_obs_f32, void* d_rew_f32, void* d_done_u8,
                                           uint64_t stream_ptr) {
    CS2WM* w = (CS2WM*)handle;
    if (!w || !d_act_i32) return -1;
    int e = cs2_sim_step_discrete_gpu(w->d_envs, (const int32_t*)d_act_i32, (float*)d_rew_f32, (uint8_t*)d_done_u8,
                                      w->num_envs, &w->dmap, ticks_per_step, auto_reset, S(stream_ptr));
    if (e) return set_err(e, "cs2_sim_step_discrete_gpu");
    return post_step(w, d_rgb_u8, d_depth_u16, d_legal_obs_f32, d_priv_obs_f32, stream_ptr);
}

CS2WM_EXPORT void cs2_wm_get_map_info(void* handle, int* out_phys_tris, int* out_vis_tris, int* out_textures) {
    CS2WM* w = (CS2WM*)handle;
    if (out_phys_tris) *out_phys_tris = w ? (int)w->hmap.hdr.num_phys_tris : 0;
    if (out_vis_tris) *out_vis_tris = w ? (int)w->hmap.hdr.num_vis_tris : 0;
    if (out_textures) *out_textures = w ? (int)w->hmap.hdr.num_textures : 0;
}

/* V2 map info: out_i32[10] = {map_version, phys_tris, vis_tris, textures, tex_size, lm_size, nav_areas,
 * num_models, model_tris, mode}; out_name receives map_name (>= 32 bytes). */
CS2WM_EXPORT int cs2_wm_get_map_info_v2(void* handle, int* out_i32, char* out_name) {
    CS2WM* w = (CS2WM*)handle;
    if (!w || !out_i32) return -1;
    const CS2MapHeader& H = w->hmap.hdr;
    out_i32[0] = (int)H.version;
    out_i32[1] = (int)H.num_phys_tris;
    out_i32[2] = (int)H.num_vis_tris;
    out_i32[3] = (int)H.num_textures;
    out_i32[4] = (int)H.tex_size;
    out_i32[5] = (int)H.lm_size;
    out_i32[6] = (int)H.num_nav_areas;
    out_i32[7] = (int)w->hmap.models.hdr.num_models;
    out_i32[8] = (int)w->hmap.models.hdr.total_tris;
    out_i32[9] = w->mode;
    if (out_name) { memcpy(out_name, H.map_name, 32); out_name[31] = 0; }
    return 0;
}

/* Extras for Python: sizes and raw env-state access (device pointer, read-only by convention). */
CS2WM_EXPORT int cs2_wm_num_envs(void* handle) { return handle ? ((CS2WM*)handle)->num_envs : 0; }
CS2WM_EXPORT int cs2_wm_env_state_bytes(void) { return (int)sizeof(CS2EnvState); }
CS2WM_EXPORT void* cs2_wm_env_states_ptr(void* handle) { return handle ? ((CS2WM*)handle)->d_envs : NULL; }
CS2WM_EXPORT int cs2_wm_num_discrete_actions(void) { return CS2_NUM_DISCRETE_ACTIONS; }
CS2WM_EXPORT int cs2_wm_legal_obs_dim(void) { return CS2_LEGAL_OBS_DIM; }
CS2WM_EXPORT int cs2_wm_priv_obs_dim(void) { return CS2_PRIV_OBS_DIM; }
