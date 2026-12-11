/* Benchmark & pixel-fidelity verification for fast CUDA (opt=1) and OptiX RT (opt=2) vs native.
 * Reads config.yaml by default (override via --config, --w, --h, --n, --shadows, --aa, --synthetic). */
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include "engine/types.h"
#include "engine/config.h"
#include "engine/map_loader.h"
#include "renderer/raytracer.h"
#include "renderer/wavefront.h"
#include "renderer/optix.h"
#include "game/sim.h"

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 2; } } while (0)

__global__ void diff_stats_kernel(const uint8_t* a, const uint8_t* b, size_t n,
                                  unsigned long long* sum_abs, unsigned long long* sum_sq,
                                  unsigned int* max_diff, unsigned long long* diff_px) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long la = 0, lq = 0, lpx = 0;
    unsigned int lmax = 0;
    for (size_t i = idx; i < n; i += stride) {
        int d = abs((int)a[i] - (int)b[i]);
        la += (unsigned long long)d;
        lq += (unsigned long long)(d * d);
        if ((unsigned int)d > lmax) lmax = (unsigned int)d;
        if (d > 2) ++lpx;
    }
    atomicAdd(sum_abs, la);
    atomicAdd(sum_sq, lq);
    atomicMax(max_diff, lmax);
    atomicAdd(diff_px, lpx);
}

static void eval_fidelity(const uint8_t* d_ref, const uint8_t* d_got, size_t nbytes,
                          double* out_psnr, double* out_mae, unsigned int* out_max, double* out_gt2_pct) {
    unsigned long long *d_sa, *d_sq, *d_dp;
    unsigned int *d_mx;
    cudaMalloc(&d_sa, sizeof(unsigned long long));
    cudaMalloc(&d_sq, sizeof(unsigned long long));
    cudaMalloc(&d_dp, sizeof(unsigned long long));
    cudaMalloc(&d_mx, sizeof(unsigned int));
    cudaMemset(d_sa, 0, sizeof(unsigned long long));
    cudaMemset(d_sq, 0, sizeof(unsigned long long));
    cudaMemset(d_dp, 0, sizeof(unsigned long long));
    cudaMemset(d_mx, 0, sizeof(unsigned int));
    diff_stats_kernel<<<256, 256>>>(d_ref, d_got, nbytes, d_sa, d_sq, d_mx, d_dp);
    cudaDeviceSynchronize();
    unsigned long long sa = 0, sq = 0, dp = 0;
    unsigned int mx = 0;
    cudaMemcpy(&sa, d_sa, sizeof(sa), cudaMemcpyDeviceToHost);
    cudaMemcpy(&sq, d_sq, sizeof(sq), cudaMemcpyDeviceToHost);
    cudaMemcpy(&dp, d_dp, sizeof(dp), cudaMemcpyDeviceToHost);
    cudaMemcpy(&mx, d_mx, sizeof(mx), cudaMemcpyDeviceToHost);
    cudaFree(d_sa); cudaFree(d_sq); cudaFree(d_dp); cudaFree(d_mx);
    double mse = (double)sq / (double)nbytes;
    *out_mae = (double)sa / (double)nbytes;
    *out_psnr = (mse <= 1e-12) ? 99.99 : 10.0 * log10((255.0 * 255.0) / mse);
    *out_max = mx;
    *out_gt2_pct = 100.0 * (double)dp / (double)nbytes;
}

/* Build a tiny self-contained synthetic arena (zero Steam VPKs required) for smoke verification. */
static void build_synthetic_map(CS2Map* hm) {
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

int main(int argc, char** argv) {
    CS2AppConfig app{};
    cs2_config_defaults(&app);
    const char* cfg_path = "config.yaml";
    const char* map_override = nullptr;
    int synthetic = 0;
    int iters = 20;
    int w_ov = 0, h_ov = 0, n_ov = 0, sh_ov = -1, aa_ov = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--config") == 0 && i + 1 < argc) cfg_path = argv[++i];
        else if (strcmp(argv[i], "--synthetic") == 0) synthetic = 1;
        else if (strcmp(argv[i], "--w") == 0 && i + 1 < argc) w_ov = atoi(argv[++i]);
        else if (strcmp(argv[i], "--h") == 0 && i + 1 < argc) h_ov = atoi(argv[++i]);
        else if (strcmp(argv[i], "--n") == 0 && i + 1 < argc) n_ov = atoi(argv[++i]);
        else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--shadows") == 0 && i + 1 < argc) sh_ov = atoi(argv[++i]);
        else if (strcmp(argv[i], "--aa") == 0 && i + 1 < argc) aa_ov = atoi(argv[++i]);
        else if (argv[i][0] != '-') map_override = argv[i];
    }

    int loaded_yaml = (cs2_config_load_yaml(cfg_path, &app) == 0);
    if (map_override) snprintf(app.map_path, sizeof(app.map_path), "%s", map_override);
    if (w_ov > 0) app.render.width = w_ov;
    if (h_ov > 0) app.render.height = h_ov;
    if (n_ov > 0) app.num_envs = n_ov;
    if (sh_ov >= 0) app.render.shadows = sh_ov;
    if (aa_ov > 0) app.render.aa_samples = aa_ov;
    if (synthetic && n_ov == 0) { app.num_envs = 64; iters = 3; }
    if (synthetic) { app.render.draw_viewmodel = 0; app.render.draw_players = 0; }

    const int W = app.render.width, H = app.render.height, N = app.num_envs;

    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s (sm_%d%d, %d SMs) | config: %s (%s)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           cfg_path, loaded_yaml ? "loaded" : "defaults");

    CS2Map hm{}, dm{};
    if (synthetic) {
        build_synthetic_map(&hm);
    } else {
        if (cs2_map_load_host(app.map_path, &hm) != 0) {
            fprintf(stderr, "load_host(%s) failed: %s\n", app.map_path, cs2_map_last_error());
            return 2;
        }
    }
    if (cs2_map_upload_gpu(&hm, &dm) != 0) { fprintf(stderr, "upload_gpu failed\n"); return 2; }
    int optix_ok = (cs2_optix_world_init(&dm, app.optix_ir) == 0);
    printf("Map: %s (vis=%u tris, models=%u), N=%d @ %dx%d (shadows=%d, aa=%d)\n\n",
           hm.hdr.map_name, hm.hdr.num_vis_tris, hm.models.hdr.num_models, N, W, H,
           app.render.shadows, app.render.aa_samples);

    CS2EnvState* d_envs = nullptr;
    CK(cudaMalloc(&d_envs, (size_t)N * sizeof(CS2EnvState)));
    cs2_sim_reset_gpu(d_envs, N, &dm, app.mode, app.seed, 0);
    CK(cudaDeviceSynchronize());

    const size_t nbytes = (size_t)N * W * H * 3;
    uint8_t *d_ref = nullptr, *d_got = nullptr;
    CK(cudaMalloc(&d_ref, nbytes));
    CK(cudaMalloc(&d_got, nbytes));

    CS2RenderConfig cfg = app.render;
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);

    for (int w = 0; w < 3; ++w) cs2_render_batch_gpu(d_envs, N, &dm, &cfg, d_ref, nullptr, 0);
    CK(cudaDeviceSynchronize());
    cudaEventRecord(t0);
    for (int it = 0; it < iters; ++it) cs2_render_batch_gpu(d_envs, N, &dm, &cfg, d_ref, nullptr, 0);
    cudaEventRecord(t1);
    CK(cudaEventSynchronize(t1));
    float ms_ref = 0.f;
    cudaEventElapsedTime(&ms_ref, t0, t1);
    double fps_ref = (double)(N * iters) / ((double)ms_ref * 1e-3);

    char res_hdr[32];
    snprintf(res_hdr, sizeof(res_hdr), "%dx%d FPS", W, H);
    printf("%-22s | %10s | %7s | %8s | %7s | %6s | %7s\n",
           "Backend", res_hdr, "Speedup", "PSNR dB", "MAE", "MaxDif", ">2px %");
    printf("-----------------------|------------|---------|----------|---------|--------|--------\n");
    printf("%-22s | %10.0f | %6.2fx | %8s | %7s | %6s | %7s\n",
           "Native (ref)", fps_ref, 1.0, "inf", "0.000", "0", "0.000");

    const char* names[] = {"CUDA Fast (Wavefront)", "OptiX Fast (RT Cores)"};
    int fail = 0;
    for (int lvl = 1; lvl <= 2; ++lvl) {
        if (lvl == 2 && !optix_ok) continue;
        CK(cudaMemset(d_got, 0, nbytes));
        for (int w = 0; w < 3; ++w) {
            if (cs2_render_fast_batch_gpu(d_envs, N, &dm, &cfg, lvl, d_got, nullptr, 0) != 0) {
                fprintf(stderr, "fast lvl %d failed\n", lvl); return 2;
            }
        }
        CK(cudaDeviceSynchronize());
        cudaEventRecord(t0);
        for (int it = 0; it < iters; ++it) {
            cs2_render_fast_batch_gpu(d_envs, N, &dm, &cfg, lvl, d_got, nullptr, 0);
        }
        cudaEventRecord(t1);
        CK(cudaEventSynchronize(t1));
        float ms = 0.f;
        cudaEventElapsedTime(&ms, t0, t1);
        double fps = (double)(N * iters) / ((double)ms * 1e-3);
        double psnr = 0, mae = 0, gt2 = 0;
        unsigned int mx = 0;
        eval_fidelity(d_ref, d_got, nbytes, &psnr, &mae, &mx, &gt2);
        printf("%-22s | %10.0f | %6.2fx | %8.2f | %7.4f | %6u | %7.3f\n",
               names[lvl - 1], fps, fps / fps_ref, psnr, mae, mx, gt2);
        fflush(stdout);
        if (synthetic && psnr < 45.0) { fprintf(stderr, "FAIL: synthetic parity PSNR %.2f < 45 dB\n", psnr); fail = 1; }
    }
    return fail;
}
