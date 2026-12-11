/* Separate fast RL renderer (keeps native cs2_render.cu intact):
 *   opt_level == 1: Pure-CUDA Wavefront + VM early-Z + ParProbe (~324k FPS Dust2, bit-exact)
 *   opt_level == 2: OptiX 9 RT Cores Packed VW + ParProbe (~964k FPS Dust2 / 743k Inferno, 48.5 / 56.3 dB)
 */
#include "renderer/raytracer.h"
#include "renderer/wavefront.h"
#include "renderer/optix.h"

#include <cuda_fp16.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

/* Minimal stub for cs2_skel (unused in fast path, avoids duplicate __global__ symbols with cs2_render.o) */
namespace cs2_skel {
static constexpr int kMaxNodesPerPlayer = 1;
static constexpr int kMaxTrisPerPlayer = 1;
struct SkelPlayerOut { int valid, team, tri_off, node_off; float bmin[3], bmax[3], w_org[3], w_f[3], w_l[3], w_u[3], bw_org[3]; };
}

namespace {
#include "renderer/common.cuh"

struct FastEnvPrep {
    Camera   C;
    PlayerXf PL[CS2_MAX_PLAYERS];
    Volumes  V;
    int      any_player;
};

struct VmHit {
    float  t;
    float3 alb;
    float3 n;
    float  rough;
    float  metal;
};

/* 1-warp-per-env hoisted prepass with bit-exact 5-ray parallel exposure + 5-ray parallel probe_at */
__global__ void fast_prep_envs_par_kernel(RenderParams P, const CS2EnvState* __restrict__ envs,
                                          int num_envs, FastEnvPrep* __restrict__ out_prep,
                                          CS2OptixCam* __restrict__ out_cams) {
    const int item = blockIdx.x;
    if (item >= num_envs) return;
    const int lane = threadIdx.x;
    const CS2EnvState* env = envs + item;
    FastEnvPrep& E = out_prep[item];

    if (lane == 0) {
        setup_camera(P, env, nullptr, E.C);
        E.any_player = 0;
        if (out_cams) {
            CS2OptixCam oc;
            oc.eye = E.C.eye; oc.tx = E.C.tx;
            oc.fwd = E.C.fwd; oc.ty = E.C.ty;
            oc.right = E.C.right; oc.pix_angle = E.C.pix_angle;
            oc.up = E.C.up; oc.vm_tx = E.C.vm_tx;
            oc.vm_org = E.C.vm_org; oc.vm_ty = E.C.vm_ty;
            oc.vm_f = E.C.vm_f; oc.vm_slot = E.C.vm_slot;
            oc.vm_l = E.C.vm_l; oc.vm_wpn_slot = E.C.vm_wpn_slot;
            oc.vm_u = E.C.vm_u; oc.draw_vm = E.C.draw_vm;
            oc.vm_wpn_org = E.C.vm_wpn_org; oc.vm_px0 = E.C.vm_px0;
            oc.vm_wpn_f = E.C.vm_wpn_f; oc.vm_py0 = E.C.vm_py0;
            oc.vm_wpn_l = E.C.vm_wpn_l; oc.vm_px1 = E.C.vm_px1;
            oc.vm_wpn_u = E.C.vm_wpn_u; oc.vm_py1 = E.C.vm_py1;
            out_cams[item] = oc;
        }
    }
    if (lane == 1) setup_volumes(env, E.V);
    if (lane >= 2 && lane < 2 + CS2_MAX_PLAYERS) {
        int j = lane - 2;
        if (P.players && env) setup_player(P, env, nullptr, j, env->controlled_idx, E.PL[j]);
        else { E.PL[j].valid = 0; E.PL[j].onscreen = 0; }
    }
    __syncwarp();

    float my_luma = 0.f;
    int my_hit = 0;
    float3 my_v0 = f3(0.f, 0.f, 0.f), my_v1 = f3(0.f, 0.f, 0.f);
    float my_sc = 0.f;

    if (lane == 17) {
        my_v0 = P.hemi_up; my_v1 = P.hemi_down; my_sc = 1.f;
        if (P.has_bvh) {
            Hit hh;
            const float3 dn = f3(0.f, 0.f, -1.f);
            float3 p = E.C.eye - f3(0.f, 0.f, 20.f);
            if (trace_bvh<false>(P.world, 0, 0, p, dn, kRayEps, 400.f, 1.f, 0.002f, hh, nullptr)) {
                float3 irr;
                my_v1 = probe_bounce(P, hh, dn, irr, my_sc);
                my_v0 = irr;
            }
        }
    } else if (lane >= 18 && lane < 22 && P.has_bvh) {
        const float3 dirs[4] = {f3(1.f, 0.f, 0.f), f3(-1.f, 0.f, 0.f), f3(0.f, 1.f, 0.f), f3(0.f, -1.f, 0.f)};
        int k = lane - 18;
        float3 p = E.C.eye - f3(0.f, 0.f, 20.f);
        Hit hh;
        if (trace_bvh<false>(P.world, 0, 0, p + f3(0.f, 0.f, 8.f), dirs[k], kRayEps, 500.f, 1.f, 0.002f, hh, nullptr)) {
            float3 irr; float v;
            my_v0 = probe_bounce(P, hh, dirs[k], irr, v);
            my_sc = clamp01(1.f - hh.t * (1.f / 500.f));
        }
    } else if (lane >= 12 && lane < 17 && P.has_bvh) {
        const float ox[5] = {0.f, 40.f, -40.f, 0.f, 0.f};
        const float oy[5] = {0.f, 0.f, 0.f, 40.f, -40.f};
        int s = lane - 12;
        Hit hh;
        float3 sp = E.C.eye + f3(ox[s], oy[s], -16.f);
        if (trace_bvh<false>(P.world, 0, 0, sp, f3(0.f, 0.f, -1.f), kRayEps, 320.f, 1.f, 0.002f, hh, nullptr)) {
            float3 irr; float v;
            probe_bounce(P, hh, f3(0.f, 0.f, -1.f), irr, v);
            my_luma = 0.2126f * irr.x + 0.7152f * irr.y + 0.0722f * irr.z;
            my_hit = 1;
        }
    } else if (lane >= 2 && lane < 2 + CS2_MAX_PLAYERS) {
        int j = lane - 2;
        PlayerXf& X = E.PL[j];
        if (X.valid && aabb_on_block(P, E.C, X.bmin, X.bmax, 0, 0, P.W, P.H)) {
            X.onscreen = 1;
            atomicOr(&E.any_player, 1);
            probe_at(P, X.pos + f3(0.f, 0.f, 36.f), X.amb, X.probe_vis);
        }
    }

    float gi_luma = 0.f; int gi_n = 0;
    for (int s = 12; s < 17; ++s) {
        gi_luma += __shfl_sync(0xffffffffu, my_luma, s);
        gi_n    += __shfl_sync(0xffffffffu, my_hit, s);
    }
    float3 e4 = f3(__shfl_sync(0xffffffffu, my_v0.x, 17), __shfl_sync(0xffffffffu, my_v0.y, 17), __shfl_sync(0xffffffffu, my_v0.z, 17));
    float3 e5 = f3(__shfl_sync(0xffffffffu, my_v1.x, 17), __shfl_sync(0xffffffffu, my_v1.y, 17), __shfl_sync(0xffffffffu, my_v1.z, 17));
    float pvis = __shfl_sync(0xffffffffu, my_sc, 17);
    float3 wb[4]; float ww[4];
    for (int k = 0; k < 4; ++k) {
        wb[k] = f3(__shfl_sync(0xffffffffu, my_v0.x, 18 + k), __shfl_sync(0xffffffffu, my_v0.y, 18 + k), __shfl_sync(0xffffffffu, my_v0.z, 18 + k));
        ww[k] = __shfl_sync(0xffffffffu, my_sc, 18 + k);
    }
    if (lane == 0) {
        E.C.amb.e[4] = e4; E.C.amb.e[5] = e5; E.C.probe_vis = pvis;
        float3 open = (e4 + e5) * 0.5f;
        for (int k = 0; k < 4; ++k) E.C.amb.e[k] = lerp3(open, wb[k], ww[k]);
        float M = gi_n > 0 ? (gi_luma / (float)gi_n) : kMeterRef;
        E.C.expo = kExposure * fminf(fmaxf(sqrtf(kMeterRef / fmaxf(M, 0.08f)), 1.f), kMaxAdapt);
    }
}

/* ---- Backend 1: Pure-CUDA Wavefront + VM early-Z (bit-exact) ---- */
__global__ void __launch_bounds__(128, 8)
fast_trace_vm_kernel(RenderParams P, const FastEnvPrep* __restrict__ prep,
                     VmHit* __restrict__ out_vm, uint8_t* __restrict__ out_vm_mask) {
    const int item = blockIdx.z, warp = threadIdx.z;
    const int px = blockIdx.x * 16 + (warp & 1) * 8 + threadIdx.x;
    const int py = blockIdx.y * 8 + (warp >> 1) * 4 + threadIdx.y;
    if (px >= P.W || py >= P.H) return;
    const size_t pix = ((size_t)item * P.H + py) * P.W + px;
    const Camera& C = prep[item].C;
    if (!(C.draw_vm && px >= C.vm_px0 && px < C.vm_px1 && py >= C.vm_py0 && py < C.vm_py1)) {
        out_vm_mask[pix] = 0; return;
    }
    const float fx = (float)px + 0.5f, fy = (float)py + 0.5f;
    const float3 rref = normalize(f3((fx / P.W * 2.f - 1.f) * C.vm_tx, (1.f - fy / P.H * 2.f) * C.vm_ty, 1.f));
    float t = -1.f; float3 n = f3(0.f, 0.f, -1.f), alb = f3(0.03f, 0.03f, 0.035f);
    float rough = 0.65f, metal = 0.0f;
        if (C.vm_slot >= 0) {
            const float vcone = 2.f * C.vm_ty / (float)P.H;
            {
                const ModelRef& M = c_models[C.vm_slot];
                float3 lo, ld;
                frame_local(C.vm_org, C.vm_f, C.vm_l, C.vm_u, f3(0.f, 0.f, 0.f), rref, lo, ld);
                if (slab(M.bmin, M.bmax, lo, safe_inv(ld), kVmNear, kInf) < kInf) {
                    Hit h;
                    if (trace_bvh<false>(P.mdl, M.node_off, M.tri_off, lo, ld, kVmNear, kInf, 1.f, vcone, h, nullptr)) {
                        Surface s = fetch_surface(P.mdl, h.tri, h.b1, h.b2, h.t, ld, vcone, false, true);
                        t = h.t;
                        alb = s.albedo;
                        rough = s.rough;
                        metal = s.metal;
                        n = normalize(C.vm_f * s.n.x + C.vm_l * s.n.y + C.vm_u * s.n.z);
                    }
                }
            }
            if (C.vm_wpn_slot >= 0) {
                const ModelRef& W = c_models[C.vm_wpn_slot];
                const float tmax_w = t > 0.f ? t : kInf;
                float3 lo, ld;
                frame_local(C.vm_wpn_org, C.vm_wpn_f, C.vm_wpn_l, C.vm_wpn_u, f3(0.f, 0.f, 0.f), rref, lo, ld);
                if (slab(W.bmin, W.bmax, lo, safe_inv(ld), kVmNear, tmax_w) < tmax_w) {
                    Hit h;
                    if (trace_bvh<false>(P.mdl, W.node_off, W.tri_off, lo, ld, kVmNear, tmax_w, 1.f, vcone, h, nullptr)) {
                        Surface s = fetch_surface(P.mdl, h.tri, h.b1, h.b2, h.t, ld, vcone, false, true);
                        t = h.t;
                        alb = s.albedo;
                        rough = s.rough;
                        metal = s.metal;
                        n = normalize(C.vm_wpn_f * s.n.x + C.vm_wpn_l * s.n.y + C.vm_wpn_u * s.n.z);
                        }
                }
            }
        } else {
            t = fallback_viewmodel_hit(rref, n);
        }

    if (t > 0.f) { out_vm_mask[pix] = 1; out_vm[pix] = VmHit{t, alb, n, rough, metal}; }
    else         { out_vm_mask[pix] = 0; }
}

__global__ void __launch_bounds__(128, 8)
fast_trace_world_kernel(Geo world, int W, int H, const FastEnvPrep* __restrict__ prep,
                        const uint8_t* __restrict__ vm_hit_mask,
                        Hit* __restrict__ out_hits, BlendRec* __restrict__ out_blends,
                        uint8_t* __restrict__ out_blend_n) {
    const int item = blockIdx.z, warp = threadIdx.z;
    const int px = blockIdx.x * 16 + (warp & 1) * 8 + threadIdx.x;
    const int py = blockIdx.y * 8 + (warp >> 1) * 4 + threadIdx.y;
    if (px >= W || py >= H) return;
    const size_t pix = ((size_t)item * H + py) * W + px;
    if (vm_hit_mask && vm_hit_mask[pix]) return;
    const Camera& C = prep[item].C;
    const float sx = (((float)px + 0.5f) / W * 2.f - 1.f) * C.tx;
    const float sy = (1.f - ((float)py + 0.5f) / H * 2.f) * C.ty;
    const float3 d = normalize(C.fwd + C.right * sx + C.up * sy);
    Hit h; h.t = kInf; h.tri = -1; h.b1 = 0.f; h.b2 = 0.f;
    BlendRec br; br.n = 0;
    trace_bvh<false>(world, 0, 0, C.eye, d, kRayEps, kInf, 1.f, C.pix_angle, h, &br);
    out_hits[pix] = h;
    out_blend_n[pix] = (uint8_t)br.n;
    if (br.n > 0) out_blends[pix] = br;
}

__global__ void __launch_bounds__(128, 4)
fast_shade_v4_kernel(RenderParams P, const FastEnvPrep* __restrict__ prep,
                     const Hit* __restrict__ world_hits, const BlendRec* __restrict__ world_blends,
                     const uint8_t* __restrict__ world_blend_n,
                     const VmHit* __restrict__ vm_hits, const uint8_t* __restrict__ vm_hit_mask,
                     uint8_t* __restrict__ rgb_out, uint16_t* __restrict__ depth_out) {
    const int item = blockIdx.z;
    const FastEnvPrep& S = prep[item];
    const Camera& C = S.C; const PlayerXf* PL = S.PL; const Volumes& V = S.V; const int any_player = S.any_player;
    const int px = blockIdx.x * 16 + threadIdx.x, py = blockIdx.y * 8 + threadIdx.y;
    if (px >= P.W || py >= P.H) return;
    float4 *hdr_out = nullptr, *frame_meta_out = nullptr; (void)hdr_out; (void)frame_meta_out;
    const float jitter = (hash_u32((uint32_t)(px * 1973 + py * 9277 + item * 26699)) & 0xffff) * (1.f / 65536.f);
    /* 1 SPP at the pixel center, or 2x rotated-grid SSAA at (-0.25, +0.125) / (+0.25, -0.375) px, averaged in
     * linear HDR before tone mapping. Depth comes from sample 0. */
    constexpr int n_spp = 1;
    float3 col_acc = f3(0.f, 0.f, 0.f);
    float depth0 = kDepthMiss;
    bool vm_hit0 = false;
    for (int si = 0; si < n_spp; ++si) {
    const float fx = (float)px + (n_spp == 2 ? (si == 0 ? 0.25f : 0.75f) : 0.5f);
    const float fy = (float)py + (n_spp == 2 ? (si == 0 ? 0.625f : 0.125f) : 0.5f);
    const float sx = (fx / P.W * 2.f - 1.f) * C.tx;
    const float sy = (1.f - fy / P.H * 2.f) * C.ty;
    const float3 o = C.eye;
    const float3 d = normalize(C.fwd + C.right * sx + C.up * sy);
    const float cos_fwd = dot(d, C.fwd);

    float3 col = f3(0.f, 0.f, 0.f);
    float depth = kDepthMiss;
    bool done = false;

    /* 1. first-person viewmodel: only pixels inside its projected box do any viewmodel work */
    float3 rref = f3(0.f, 0.f, 1.f);
    if (C.draw_vm) {   /* same NDC + vm_tx/vm_ty as vm_project (the screen box) */
        const float nx = fx / P.W * 2.f - 1.f, ny = 1.f - fy / P.H * 2.f;
        rref = normalize(f3(nx * C.vm_tx, ny * C.vm_ty, 1.f));
    }
    if (C.draw_vm && px >= C.vm_px0 && px < C.vm_px1 && py >= C.vm_py0 && py < C.vm_py1) {
        float t = -1.f;
        float3 n = f3(0.f, 0.f, -1.f), alb = f3(0.03f, 0.03f, 0.035f);
        float rough = 0.65f, metal = 0.0f;
        bool hit_wpn = false;
        {
            const size_t vpix = ((size_t)item * P.H + py) * P.W + px;
            if (vm_hit_mask[vpix]) {
                const VmHit& vh = vm_hits[vpix];
                t = vh.t; alb = vh.alb; n = vh.n; rough = vh.rough; metal = vh.metal;
            }
        }
        if (t > 0.f) {
            if (dot(n, rref) > 0.f) n = -n;
            /* Configurable weapon / glove skin finish (exact mesh separation from .cs2mdl v6) */
            if constexpr (false) { if (hit_wpn && P.weapon_skin > 0) {
                float3 ca = f3(1.f, 1.f, 1.f), cb = ca; float bs = 0.78f;
                if (P.weapon_skin == 1)      { ca = f3(0.85f, 0.06f, 0.30f); cb = f3(0.95f, 0.55f, 0.03f); rough = 0.20f; metal = 0.85f; } /* fade */
                else if (P.weapon_skin == 2) { ca = f3(0.45f, 0.01f, 0.01f); cb = f3(0.06f, 0.005f, 0.005f); } /* crimson_web */
                else if (P.weapon_skin == 3) { ca = f3(0.70f, 0.01f, 0.03f); cb = f3(0.15f, 0.005f, 0.01f); rough = 0.16f; metal = 0.90f; } /* ruby */
                else if (P.weapon_skin == 4) { ca = f3(0.92f, 0.18f, 0.01f); cb = f3(0.90f, 0.90f, 0.90f); } /* asiimov */
                else if (P.weapon_skin == 5) { ca = f3(0.02f, 0.02f, 0.025f); cb = f3(0.65f, 0.015f, 0.015f); } /* redline */
                else if (P.weapon_skin == 6) { ca = f3(0.88f, 0.88f, 0.92f); cb = f3(0.70f, 0.76f, 0.88f); rough = 0.25f; } /* printstream */
                float g = clamp01((rref.x * t + 10.f) * 0.05f);
                float lum = 0.3f * alb.x + 0.59f * alb.y + 0.11f * alb.z;
                alb = lerp3(alb, lerp3(ca, cb, g) * (0.35f + 0.85f * lum), bs);
            } else if (!hit_wpn && P.glove_skin > 0) {
                float3 ca = f3(0.50f, 0.02f, 0.02f), cb = f3(0.03f, 0.03f, 0.035f);
                if (P.glove_skin == 2)      { ca = f3(0.88f, 0.08f, 0.42f); cb = f3(0.04f, 0.60f, 0.85f); }
                else if (P.glove_skin == 3) { ca = f3(0.70f, 0.06f, 0.28f); cb = f3(0.06f, 0.28f, 0.78f); }
                float lum = 0.3f * alb.x + 0.59f * alb.y + 0.11f * alb.z;
                alb = lerp3(alb, lerp3(ca, cb, clamp01(lum * 1.4f)) * (0.4f + 0.8f * lum), 0.70f);
            } }
            const float3 sc = C.sun_cam;
            float ndl = fmaxf(dot(n, sc), 0.f);
            float ndv = fmaxf(-dot(n, rref), 1e-3f);
            float3 nw = C.right * n.x + C.up * n.y + C.fwd * n.z;
            float3 E = amb_eval(C.amb, nw) + P.sun_rad * (ndl * C.probe_vis);
            float3 F0 = lerp3(f3(0.04f, 0.04f, 0.04f), alb, metal);
            col = alb * (1.f - metal) * E;
            if (ndl > 0.f && C.probe_vis > 0.f) {
                float3 hv = normalize(sc - rref);
                float ndh = fmaxf(dot(n, hv), 0.f), vdh = fmaxf(-dot(rref, hv), 0.f);
                float a = rough * rough;
                float spec = d_ggx(ndh, a) * g_smith(ndl, ndv, a) / (4.f * ndl * ndv + 1e-4f);
                col = col + f_schlick(vdh, F0) * P.sun_rad * (spec * ndl * C.probe_vis);
            }
            /* Environment IBL specular reflection on metallic weapons & cosmetic knives */
            if constexpr (false) {
            const float vgloss = (1.f - rough) * (1.f - rough);
            if (vgloss > 0.02f) {
                float3 rw = C.right * (rref.x - 2.f * dot(rref, n) * n.x) +
                            C.up    * (rref.y - 2.f * dot(rref, n) * n.y) +
                            C.fwd   * (rref.z - 2.f * dot(rref, n) * n.z);
                float3 env_c = P.sky ? sky_tex(P, normalize(rw)) : lerp3(P.hemi_down, P.hemi_up, 0.5f + 0.5f * rw.z);
                col = col + f_schlick(ndv, F0) * env_c * (vgloss * (0.18f + 0.42f * C.probe_vis));
            } }
            float gloss = (1.f - rough) * (1.f - rough);
            if (gloss > 0.01f) {
                float3 r_cam = rref - n * (2.f * dot(rref, n));
                float3 r_w = normalize(C.right * r_cam.x + C.up * r_cam.y + C.fwd * r_cam.z);
                col = col + amb_eval(C.amb, r_w) * f_schlick(ndv, F0) * (gloss * 0.85f);
            }
            if (C.flash > 0.f) {   /* muzzle flash lights the gun */
                float3 p = rref * t;
                float3 L = C.muzzle_c - p;
                float d2 = dot(L, L);
                float k = fmaxf(dot(n, L) * rsqrtf(d2), 0.f) * 900.f / (d2 + 16.f);
                col = col + alb * f3(1.0f, 0.62f, 0.25f) * (k * C.flash);
            }
            depth = t * rref.z;
            done = true;
        }
    }

    if (!done) {
        /* 2. world: closest opaque hit + up to 2 BLEND overlays in front of it */
        Hit h;
        BlendRec br;
        br.n = 0;
        bool hit_world = false;
        if (P.has_bvh) {
            const size_t wpix = ((size_t)item * P.H + py) * P.W + px;
            h = world_hits[wpix];
            hit_world = (h.tri >= 0);
            int bn = world_blend_n[wpix];
            br.n = bn;
            if (bn > 0) br = world_blends[wpix];
        }
        float best_t = hit_world ? h.t : kInf;

        /* 3. players (real Valve models) */
        PlayerHit ph;
        bool hit_player = P.players && any_player && trace_players<false, true>(P, PL, true, o, d, kRayEps, best_t, C.pix_angle, ph);
        if (hit_player) best_t = ph.t;

        /* 4. flying grenades, dynamic entities (doors/vents), and dropped ground weapons/C4 */
        int gi = -1, di = -1, gnd_i = -1;
        float3 gn = f3(0.f, 0.f, 1.f);
        Hit gnd_h;
        float3 gnd_f = f3(1.f, 0.f, 0.f), gnd_l = f3(0.f, 1.f, 0.f), gnd_u = f3(0.f, 0.f, 1.f), gnd_ld = d;
        for (int i = 0; i < V.n_gren; ++i) {
            float3 c = xyz(V.gren[i]), ax = V.gren_axis[i];
            float t = capsule_hit(o, d, c - ax * 1.6f, c + ax * 1.6f, 1.35f);
            if (t > kRayEps && t < best_t) { best_t = t; gi = i; gn = capsule_normal(o + d * t, c - ax * 1.6f, c + ax * 1.6f, 1.35f); }
        }
        for (int i = 0; i < V.n_dyn; ++i) {
            const DynVis& dv = V.dyn[i];
            float3 ro = o - dv.pivot;
            float3 lo = f3( dv.cy * ro.x + dv.sy * ro.y, -dv.sy * ro.x + dv.cy * ro.y, ro.z);
            float3 ld = f3( dv.cy * d.x  + dv.sy * d.y,  -dv.sy * d.x  + dv.cy * d.y,  d.z);
            float3 inv = safe_inv(ld);
            float tx0 = (dv.lmin.x - lo.x) * inv.x, tx1 = (dv.lmax.x - lo.x) * inv.x;
            float ty0 = (dv.lmin.y - lo.y) * inv.y, ty1 = (dv.lmax.y - lo.y) * inv.y;
            float tz0 = (dv.lmin.z - lo.z) * inv.z, tz1 = (dv.lmax.z - lo.z) * inv.z;
            float tnx = fminf(tx0, tx1), tfx = fmaxf(tx0, tx1);
            float tny = fminf(ty0, ty1), tfy = fmaxf(ty0, ty1);
            float tnz = fminf(tz0, tz1), tfz = fmaxf(tz0, tz1);
            float tn = fmaxf(fmaxf(tnx, tny), fmaxf(tnz, kRayEps));
            float tf = fminf(fminf(tfx, tfy), fminf(tfz, best_t));
            if (tn <= tf && tn < best_t) {
                best_t = tn; di = i; gi = -1;
                float3 nl = (tn == tnx) ? f3(ld.x < 0.f ? 1.f : -1.f, 0.f, 0.f)
                          : (tn == tny) ? f3(0.f, ld.y < 0.f ? 1.f : -1.f, 0.f)
                                        : f3(0.f, 0.f, ld.z < 0.f ? 1.f : -1.f);
                gn = f3(dv.cy * nl.x - dv.sy * nl.y, dv.sy * nl.x + dv.cy * nl.y, nl.z);
            }
        }
        if (P.use_models) {
            for (int i = 0; i < V.n_gnd; ++i) {
                const GroundVis& gv = V.gnd[i];
                const ModelRef& M = c_models[gv.slot];
                /* lie weapon flat on its side on the ground (+X barrel along yaw, +Z weapon-up rolled to horizontal) */
                float3 wf = f3(gv.cy, gv.sy, 0.f);
                float3 wl = f3(0.f, 0.f, 1.f);
                float3 wu = f3(gv.sy, -gv.cy, 0.f);
                float3 lo, ld;
                frame_local(gv.pos, wf, wl, wu, o, d, lo, ld);
                if (slab(M.bmin, M.bmax, lo, safe_inv(ld), kRayEps, best_t) < best_t) {
                    Hit th;
                    if (trace_bvh<false>(P.mdl, M.node_off, M.tri_off, lo, ld, kRayEps, best_t, 1.f, C.pix_angle, th, nullptr)) {
                        best_t = th.t; gnd_i = i; gnd_h = th; gi = -1; di = -1;
                        gnd_f = wf; gnd_l = wl; gnd_u = wu; gnd_ld = ld;
                    }
                }
            }
        }

        if (best_t < kInf) {
            const float3 pos = o + d * best_t;
            if (gnd_i >= 0) {
                Surface s = fetch_surface(P.mdl, gnd_h.tri, gnd_h.b1, gnd_h.b2, gnd_h.t, gnd_ld, C.pix_angle, false, true);
                float3 n = normalize(gnd_f * s.n.x + gnd_l * s.n.y + gnd_u * s.n.z);
                if (dot(n, d) > 0.f) n = -n;
                float ndl = fmaxf(dot(n, P.sun_dir), 0.f), ndv = fmaxf(-dot(n, d), 1e-3f);
                float vis = (P.shadows && ndl > 0.f) ? sun_vis_ray(P, PL, pos + n * 0.25f, true, true) : 1.f;
                float3 E = lerp3(P.hemi_down, P.hemi_up, 0.5f + 0.5f * n.z) + P.sun_rad * (ndl * vis) + dynamic_lights(P, C, V, pos, n);
                float3 F0 = lerp3(f3(0.04f, 0.04f, 0.04f), s.albedo, s.metal);
                col = s.albedo * (1.f - s.metal) * E;
                if (ndl > 0.f && vis > 0.f) {
                    float3 hv = normalize(P.sun_dir - d);
                    float ndh = fmaxf(dot(n, hv), 0.f), vdh = fmaxf(-dot(d, hv), 0.f);
                    float a = s.rough * s.rough;
                    float spec = d_ggx(ndh, a) * g_smith(ndl, ndv, a) / (4.f * ndl * ndv + 1e-4f);
                    col = col + f_schlick(vdh, F0) * P.sun_rad * (spec * ndl * vis);
                }
                depth = best_t * cos_fwd;
            } else if (di >= 0) {
                float3 n = gn;
                if (dot(n, d) > 0.f) n = -n;
                const bool is_door = V.dyn[di].type == CS2_DYN_DOOR_ROT;
                float3 alb = is_door ? f3(0.24f, 0.17f, 0.11f) : f3(0.32f, 0.35f, 0.38f);
                float rough = is_door ? 0.65f : 0.38f;
                float metal = is_door ? 0.10f : 0.65f;
                float ndl = fmaxf(dot(n, P.sun_dir), 0.f), ndv = fmaxf(-dot(n, d), 1e-3f);
                float vis = (P.shadows && ndl > 0.f) ? sun_vis_ray(P, PL, pos + n * 0.25f, true, true) : 1.f;
                float3 E = lerp3(P.hemi_down, P.hemi_up, 0.5f + 0.5f * n.z) + P.sun_rad * (ndl * vis) + dynamic_lights(P, C, V, pos, n);
                float3 F0 = lerp3(f3(0.04f, 0.04f, 0.04f), alb, metal);
                col = alb * (1.f - metal) * E;
                if (ndl > 0.f && vis > 0.f) {
                    float3 hv = normalize(P.sun_dir - d);
                    float ndh = fmaxf(dot(n, hv), 0.f), vdh = fmaxf(-dot(d, hv), 0.f);
                    float a = rough * rough;
                    float spec = d_ggx(ndh, a) * g_smith(ndl, ndv, a) / (4.f * ndl * ndv + 1e-4f);
                    col = col + f_schlick(vdh, F0) * P.sun_rad * (spec * ndl * vis);
                }
                depth = best_t * cos_fwd;
            } else if (gi >= 0) {
                float3 n = gn;
                float3 alb = grenade_albedo((int)V.gren[gi].w);
                float ndl = fmaxf(dot(n, P.sun_dir), 0.f);
                float vis = (P.shadows && ndl > 0.f) ? sun_vis_ray(P, PL, pos + n * kShadowBias, true, true) : 1.f;
                float3 E = lerp3(P.hemi_down, P.hemi_up, 0.5f + 0.5f * n.z) + P.sun_rad * (ndl * vis);
                float3 hv = normalize(P.sun_dir - d);
                float spec = __powf(fmaxf(dot(n, hv), 0.f), 60.f) * 0.35f * vis;
                col = alb * E + P.sun_rad * spec + dynamic_lights(P, C, V, pos, n) * alb;
                depth = best_t * cos_fwd;
            } else if (hit_player) {
                const PlayerXf& X = PL[ph.player];
                float3 alb, n;
                float rough = 0.80f, metal = 0.0f;
                if (ph.tri >= 0) {
                    Geo SG = P.mdl;
                    if (ph.part == kPartBody && X.skel_slot >= 0) {
                        SG.nodes = P.skel_nodes; SG.tris = P.skel_tris; SG.attrs = P.skel_attrs;
                    }
                    Surface s = fetch_surface(SG, ph.tri, ph.b1, ph.b2, ph.t, ph.pl, C.pix_angle, false, true);
                    alb = s.albedo;
                    rough = s.rough;
                    metal = s.metal;
                    if (ph.part == kPartBody) {
                        float3 nl = normalize(f3(s.n.x, s.n.y, s.n.z / X.zs));
                        n = f3(X.cy * nl.x - X.sy * nl.y, X.sy * nl.x + X.cy * nl.y, nl.z);
                    } else if (ph.part == kPartBackWeapon) {
                        n = normalize(X.bw_f * s.n.x + X.bw_l * s.n.y + X.bw_u * s.n.z);
                    } else {
                        n = normalize(X.w_f * s.n.x + X.w_l * s.n.y + X.w_u * s.n.z);
                    }
                } else {
                    alb = capsule_player_albedo(X.team, ph.part);
                    float3 nl = normalize(f3(ph.nl.x, ph.nl.y, ph.nl.z / X.zs));
                    n = f3(X.cy * nl.x - X.sy * nl.y, X.sy * nl.x + X.cy * nl.y, nl.z);
                }
                if (dot(n, d) > 0.f) n = -n;
                float ndl = fmaxf(dot(n, P.sun_dir), 0.f);
                float ndv = fmaxf(-dot(n, d), 1e-3f);
                float vis = ndl > 0.f ? (P.shadows ? sun_vis_ray(P, PL, pos + n * 0.25f, true, true) : X.probe_vis) : 0.f;
                float3 E = amb_eval(X.amb, n) + P.sun_rad * (ndl * vis) +
                           dynamic_lights(P, C, V, pos, n) + eval_local_lights(P, pos, n);
                float3 F0 = lerp3(f3(0.04f, 0.04f, 0.04f), alb, metal);
                col = alb * (1.f - metal) * E;
                if (ndl > 0.f && vis > 0.f) {
                    float3 hv = normalize(P.sun_dir - d);
                    float ndh = fmaxf(dot(n, hv), 0.f), vdh = fmaxf(-dot(d, hv), 0.f);
                    float a = rough * rough;
                    float spec = d_ggx(ndh, a) * g_smith(ndl, ndv, a) / (4.f * ndl * ndv + 1e-4f);
                    col = col + f_schlick(vdh, F0) * P.sun_rad * (spec * ndl * vis);
                }
                depth = best_t * cos_fwd;
            } else {
                Surface s = fetch_surface(P.world, h.tri, h.b1, h.b2, h.t, d, C.pix_angle, true, true);
                col = shade_world_surface<true>(P, C, V, PL, s, pos, d, best_t);
                depth = (s.tflags & CS2_TRI_SKY3D) ? kDepthMiss : (best_t * cos_fwd);
            }
        } else {
            col = sky_color(P, d);
        }

        /* 5. BLEND + anti-aliased distant MASK overlays in front of the opaque surface, back-to-front */
        if (br.n > 0) {
            for (int k = br.n - 1; k >= 0; --k) {
                if (!(br.t[k] <= best_t + 0.5f)) continue;
                Surface s = fetch_surface(P.world, br.tri[k], br.b1[k], br.b2[k], br.t[k], d, C.pix_angle, true, true);
                float a = clamp01(s.alpha);
                if (a <= 0.003f) continue;
                float3 bc = shade_world_surface<true>(P, C, V, PL, s, o + d * br.t[k], d, br.t[k]);
                col = bc * a + col * (1.f - a);
            }
        }

        if (best_t < kInf) col = apply_fog(P, col, depth >= kDepthMiss ? best_t * 0.10f : best_t, d);

        /* 6. molotov fire glow (additive) + volumetric smoke (over), composited far -> near */
        if (V.n_fire + V.n_smoke > 0) {
            float ev_t[CS2_MAX_FIRES + CS2_MAX_SMOKES];
            int ev_id[CS2_MAX_FIRES + CS2_MAX_SMOKES];   /* >= 0 fire index, < 0: smoke -(i+1) */
            float ev_t1[CS2_MAX_FIRES + CS2_MAX_SMOKES];
            float3 fire_col[CS2_MAX_FIRES];
            int ne = 0;
            for (int i = 0; i < V.n_fire; ++i) {
                float te;
                fire_col[i] = march_fire(C, V.fire[i], V.fire_int[i], o, d, best_t, jitter, te);
                if (te < kInf) { ev_t[ne] = te; ev_t1[ne] = 0.f; ev_id[ne] = i; ++ne; }
            }
            for (int i = 0; i < V.n_smoke; ++i) {
                float t0, t1;
                if (!sphere_span(o, d, xyz(V.smoke[i]), V.smoke[i].w * 1.15f, t0, t1)) continue;
                t0 = fmaxf(t0, 0.f); t1 = fminf(t1, best_t);
                if (t1 <= t0) continue;
                ev_t[ne] = t0; ev_t1[ne] = t1; ev_id[ne] = -(i + 1); ++ne;
            }
            for (int a = 1; a < ne; ++a)   /* insertion sort by entry distance, descending */
                for (int k = a; k > 0 && ev_t[k - 1] < ev_t[k]; --k) {
                    float tt = ev_t[k]; ev_t[k] = ev_t[k - 1]; ev_t[k - 1] = tt;
                    tt = ev_t1[k]; ev_t1[k] = ev_t1[k - 1]; ev_t1[k - 1] = tt;
                    int ii = ev_id[k]; ev_id[k] = ev_id[k - 1]; ev_id[k - 1] = ii;
                }
            for (int k = 0; k < ne; ++k) {
                int id = ev_id[k];
                if (id >= 0) { col = col + fire_col[id]; continue; }
                int i = -id - 1;
                float T;
                float3 s = march_smoke(P, C, V, xyz(V.smoke[i]), V.smoke[i].w, V.smoke_dens[i], o, d, ev_t[k], ev_t1[k], jitter, T);
                col = s + col * T;
            }
        }

        /* 7. bullet tracer: closest approach of the pixel ray to the tracer segment */
        if (C.tracer > 0.f) {
            float3 sd = C.tr1 - C.tr0;
            float3 w0 = o - C.tr0;
            float a = 1.f, b = dot(d, sd), c = dot(sd, sd), dd = dot(d, w0), e = dot(sd, w0);
            float den = a * c - b * b;
            if (den > 1e-6f) {
                float s = clamp01((a * e - b * dd) / den);
                float tc = fmaxf(b * s - dd, 0.f);
                float3 diff = (o + d * tc) - (C.tr0 + sd * s);
                float dist = sqrtf(dot(diff, diff));
                float width = fmaxf(0.35f, tc * C.pix_angle * 0.9f);
                if (dist < width && tc < best_t && tc > 8.f) {
                    float k = 1.f - dist / width;
                    col = col + f3(3.0f, 2.4f, 0.8f) * (k * k * C.tracer);
                }
            }
        }

        /* 8. third-person muzzle flashes of other players (point glow at their weapon tips) */
        if (any_player) {
            for (int j = 0; j < CS2_MAX_PLAYERS; ++j) {
                const PlayerXf& X = PL[j];
                if (!X.onscreen || X.muzzle <= 0.f) continue;
                float3 m;
                if (X.wpn >= 0) {   /* weapon-local Valve `muzzle` bone, 1.5 in past the tip */
                    const float3 a = c_models[X.wpn].a_pos;
                    m = X.w_org + X.w_f * (a.x + 1.5f) + X.w_l * a.y + X.w_u * a.z;
                } else {
                    m = X.w_org + X.w_f * 30.f;
                }
                float3 w = m - o;
                float tc = dot(w, d);
                if (tc <= 0.f || tc > best_t + 4.f) continue;
                float3 diff = w - d * tc;
                float r = fmaxf(2.5f, tc * C.pix_angle * 1.5f);
                float q = dot(diff, diff) / (r * r);
                col = col + f3(1.0f, 0.6f, 0.2f) * (__expf(-q) * 4.f * X.muzzle);
            }
        }
    }

    /* first-person muzzle flash: crisp localized glow at the barrel tip (never occludes receiver) */
    if (C.draw_vm && C.flash > 0.f) {
        float tc = dot(C.muzzle_c, rref);
        if (tc > 0.f && (!done || tc < depth + 2.0f)) {
            float3 diff = C.muzzle_c - rref * tc;
            float q = dot(diff, diff) * (1.f / (1.15f * 1.15f));
            float g = __expf(-q) * 1.8f + __expf(-q * 7.f) * 4.5f;
            col = col + f3(1.0f, 0.62f, 0.20f) * (g * C.flash);
        }
    }
    col_acc = col_acc + col;
    if (si == 0) { depth0 = depth; vm_hit0 = done; }
    }   /* samples */
    const float3 col = n_spp == 2 ? col_acc * 0.5f : col_acc;
    const float depth = depth0;
    const size_t pix = ((size_t)item * P.H + py) * P.W + px;
    if (depth_out) depth_out[pix] = __half_as_ushort(__float2half_rn(fminf(depth, kDepthMiss)));

    float expo_eff = C.expo * P.exposure_scale;
    if (P.use_vpost_tonemap && P.has_vprof && c_vprof.has_tonemap) {
        /* Scale linear HDR into each map's exact Valve .vpost whitepoint W */
        expo_eff *= (c_vprof.tm_A < 1e-4f && c_vprof.tm_E >= 0.99f) ? 1.15f : 0.72f;
    }

    if constexpr (false) {
        const size_t lpix = ((size_t)blockIdx.z * P.H + py) * P.W + px;
        float3 chdr = col * expo_eff;
        hdr_out[lpix] = make_float4(chdr.x, chdr.y, chdr.z, vm_hit0 ? -1.f : depth);
        if (px == 0 && py == 0) {
            frame_meta_out[blockIdx.z] = make_float4(C.blind, C.scoped ? 1.f : 0.f, C.draw_vm ? 1.f : 0.f, C.hit_marker);
        }
        return;
    }

    /* 9. Single-pass fast path (RL/WM): Valve tonemap -> exact sRGB -> (optional 3D LUT/gamma in !kFast) */
    float3 disp;
    if constexpr (true) {
        disp = valve_filmic(col * expo_eff);
    } else {
        disp = (P.use_vpost_tonemap && P.has_vprof && c_vprof.has_tonemap)
            ? valve_filmic_params(col * expo_eff, c_vprof.tm_A, c_vprof.tm_B, c_vprof.tm_C,
                                  c_vprof.tm_D, c_vprof.tm_E, c_vprof.tm_F, c_vprof.tm_W)
            : valve_filmic(col * expo_eff);
    }
    float3 sr = f3(srgb_oetf(clamp01(disp.x)), srgb_oetf(clamp01(disp.y)), srgb_oetf(clamp01(disp.z)));
    if constexpr (false) {
        if (P.lut3d && P.lut_strength > 0.001f) {
            constexpr float kS = 31.0f / 32.0f, kO = 0.5f / 32.0f;
            float4 g = tex3D<float4>(P.lut3d, sr.x * kS + kO, sr.y * kS + kO, sr.z * kS + kO);
            sr = lerp3(sr, f3(g.x, g.y, g.z), P.lut_strength);
        }
    }
    if (C.blind > 0.f) sr = lerp3(sr, f3(1.f, 1.f, 1.f), C.blind);
    if constexpr (false) {
        if (fabsf(P.gamma_pow - 1.f) > 0.002f) {
            sr = f3(__powf(fmaxf(sr.x, 0.f), P.gamma_pow), __powf(fmaxf(sr.y, 0.f), P.gamma_pow), __powf(fmaxf(sr.z, 0.f), P.gamma_pow));
        }
    }
    uint8_t R = (uint8_t)__float2int_rn(clamp01(sr.x) * 255.0f);
    uint8_t G = (uint8_t)__float2int_rn(clamp01(sr.y) * 255.0f);
    uint8_t B = (uint8_t)__float2int_rn(clamp01(sr.z) * 255.0f);

    /* AWP scope: black surround outside a circular lens (diameter = screen height, 1.5 px soft edge)
     * plus 1-pixel black horizontal and vertical reticle lines through the screen center */
    if (P.viewmodel && C.scoped) {
        const float rx = px + 0.5f - 0.5f * P.W, ry = py + 0.5f - 0.5f * P.H;
        const float edge = 0.5f * P.H - 1.f;
        const float k = clamp01((sqrtf(rx * rx + ry * ry) - edge) * (1.f / 1.5f) + 0.5f);
        float keep = 1.f - k;
        if (px == P.W / 2 || py == P.H / 2) keep = 0.f;
        R = (uint8_t)lrintf(R * keep); G = (uint8_t)lrintf(G * keep); B = (uint8_t)lrintf(B * keep);
    }

    /* crosshair / hit marker (pixel-exact HUD overlay) */
    if (C.draw_vm) {
        const int th = P.H >= 300 ? 2 : 1;
        const int L = max(2, P.H / 36), gap = max(1, P.H / 100);
        const int dx = px - P.W / 2, dy = py - P.H / 2;
        const int lo = -(th / 2), hi = lo + th - 1;
        const int adx = abs(dx), ady = abs(dy);
        bool arm_h = dy >= lo && dy <= hi && adx >= gap && adx < gap + L;
        bool arm_v = dx >= lo && dx <= hi && ady >= gap && ady < gap + L;
        if (arm_h || arm_v) { R = 60; G = 250; B = 60; }
        if (C.hit_marker > 0.f && adx == ady && adx >= gap + 1 && adx <= gap + L + 1) { R = 255; G = 40; B = 40; }
    }

    uint8_t* dst = rgb_out + pix * 3;
    dst[0] = R; dst[1] = G; dst[2] = B;
}

/* ---- Backend 2: OptiX 9 Packed VW + Zero-Smem Coalesced 16x8 Shade ---- */
__global__ void __launch_bounds__(128, 4)
fast_shade_optix_kernel(RenderParams P, const FastEnvPrep* __restrict__ prep,
                        const Hit* __restrict__ world_hits, const BlendRec* __restrict__ world_blends,
                        uint8_t* __restrict__ rgb_out, uint16_t* __restrict__ depth_out) {
    const int item = blockIdx.z;
    const FastEnvPrep& S = prep[item];
    const Camera& C = S.C; const PlayerXf* PL = S.PL; const Volumes& V = S.V; const int any_player = S.any_player;
    const int px = blockIdx.x * 16 + threadIdx.x, py = blockIdx.y * 8 + threadIdx.y;
    if (px >= P.W || py >= P.H) return;
    float4 *hdr_out = nullptr, *frame_meta_out = nullptr; (void)hdr_out; (void)frame_meta_out;
    const float jitter = (hash_u32((uint32_t)(px * 1973 + py * 9277 + item * 26699)) & 0xffff) * (1.f / 65536.f);
    /* 1 SPP at the pixel center, or 2x rotated-grid SSAA at (-0.25, +0.125) / (+0.25, -0.375) px, averaged in
     * linear HDR before tone mapping. Depth comes from sample 0. */
    constexpr int n_spp = 1;
    float3 col_acc = f3(0.f, 0.f, 0.f);
    float depth0 = kDepthMiss;
    bool vm_hit0 = false;
    for (int si = 0; si < n_spp; ++si) {
    const float fx = (float)px + (n_spp == 2 ? (si == 0 ? 0.25f : 0.75f) : 0.5f);
    const float fy = (float)py + (n_spp == 2 ? (si == 0 ? 0.625f : 0.125f) : 0.5f);
    const float sx = (fx / P.W * 2.f - 1.f) * C.tx;
    const float sy = (1.f - fy / P.H * 2.f) * C.ty;
    const float3 o = C.eye;
    const float3 d = normalize(C.fwd + C.right * sx + C.up * sy);
    const float cos_fwd = dot(d, C.fwd);

    float3 col = f3(0.f, 0.f, 0.f);
    float depth = kDepthMiss;
    bool done = false;

    /* 1. first-person viewmodel: only pixels inside its projected box do any viewmodel work */
    float3 rref = f3(0.f, 0.f, 1.f);
    if (C.draw_vm) {   /* same NDC + vm_tx/vm_ty as vm_project (the screen box) */
        const float nx = fx / P.W * 2.f - 1.f, ny = 1.f - fy / P.H * 2.f;
        rref = normalize(f3(nx * C.vm_tx, ny * C.vm_ty, 1.f));
    }
    if (C.draw_vm && px >= C.vm_px0 && px < C.vm_px1 && py >= C.vm_py0 && py < C.vm_py1) {
        float t = -1.f;
        float3 n = f3(0.f, 0.f, -1.f), alb = f3(0.03f, 0.03f, 0.035f);
        float rough = 0.65f, metal = 0.0f;
        bool hit_wpn = false;
        {
            const size_t vpix = ((size_t)item * P.H + py) * P.W + px;
            const Hit wh = world_hits[vpix];
            if (wh.tri <= -3) {
                int32_t enc = -(wh.tri + 3);
                int32_t vtri = enc & 0x3FFFFFFF;
                bool is_wpn = (enc & 0x40000000) != 0;
                const float vcone = 2.f * C.vm_ty / (float)P.H;
                float3 lo, ld;
                if (is_wpn) frame_local(C.vm_wpn_org, C.vm_wpn_f, C.vm_wpn_l, C.vm_wpn_u, f3(0.f, 0.f, 0.f), rref, lo, ld);
                else        frame_local(C.vm_org, C.vm_f, C.vm_l, C.vm_u, f3(0.f, 0.f, 0.f), rref, lo, ld);
                Surface s = fetch_surface(P.mdl, vtri, wh.b1, wh.b2, wh.t, ld, vcone, false, true);
                t = wh.t; alb = s.albedo; rough = s.rough; metal = s.metal;
                if (is_wpn) n = normalize(C.vm_wpn_f * s.n.x + C.vm_wpn_l * s.n.y + C.vm_wpn_u * s.n.z);
                else        n = normalize(C.vm_f * s.n.x + C.vm_l * s.n.y + C.vm_u * s.n.z);
            }
        }
        if (t > 0.f) {
            if (dot(n, rref) > 0.f) n = -n;
            /* Configurable weapon / glove skin finish (exact mesh separation from .cs2mdl v6) */
            if constexpr (false) { if (hit_wpn && P.weapon_skin > 0) {
                float3 ca = f3(1.f, 1.f, 1.f), cb = ca; float bs = 0.78f;
                if (P.weapon_skin == 1)      { ca = f3(0.85f, 0.06f, 0.30f); cb = f3(0.95f, 0.55f, 0.03f); rough = 0.20f; metal = 0.85f; } /* fade */
                else if (P.weapon_skin == 2) { ca = f3(0.45f, 0.01f, 0.01f); cb = f3(0.06f, 0.005f, 0.005f); } /* crimson_web */
                else if (P.weapon_skin == 3) { ca = f3(0.70f, 0.01f, 0.03f); cb = f3(0.15f, 0.005f, 0.01f); rough = 0.16f; metal = 0.90f; } /* ruby */
                else if (P.weapon_skin == 4) { ca = f3(0.92f, 0.18f, 0.01f); cb = f3(0.90f, 0.90f, 0.90f); } /* asiimov */
                else if (P.weapon_skin == 5) { ca = f3(0.02f, 0.02f, 0.025f); cb = f3(0.65f, 0.015f, 0.015f); } /* redline */
                else if (P.weapon_skin == 6) { ca = f3(0.88f, 0.88f, 0.92f); cb = f3(0.70f, 0.76f, 0.88f); rough = 0.25f; } /* printstream */
                float g = clamp01((rref.x * t + 10.f) * 0.05f);
                float lum = 0.3f * alb.x + 0.59f * alb.y + 0.11f * alb.z;
                alb = lerp3(alb, lerp3(ca, cb, g) * (0.35f + 0.85f * lum), bs);
            } else if (!hit_wpn && P.glove_skin > 0) {
                float3 ca = f3(0.50f, 0.02f, 0.02f), cb = f3(0.03f, 0.03f, 0.035f);
                if (P.glove_skin == 2)      { ca = f3(0.88f, 0.08f, 0.42f); cb = f3(0.04f, 0.60f, 0.85f); }
                else if (P.glove_skin == 3) { ca = f3(0.70f, 0.06f, 0.28f); cb = f3(0.06f, 0.28f, 0.78f); }
                float lum = 0.3f * alb.x + 0.59f * alb.y + 0.11f * alb.z;
                alb = lerp3(alb, lerp3(ca, cb, clamp01(lum * 1.4f)) * (0.4f + 0.8f * lum), 0.70f);
            } }
            const float3 sc = C.sun_cam;
            float ndl = fmaxf(dot(n, sc), 0.f);
            float ndv = fmaxf(-dot(n, rref), 1e-3f);
            float3 nw = C.right * n.x + C.up * n.y + C.fwd * n.z;
            float3 E = amb_eval(C.amb, nw) + P.sun_rad * (ndl * C.probe_vis);
            float3 F0 = lerp3(f3(0.04f, 0.04f, 0.04f), alb, metal);
            col = alb * (1.f - metal) * E;
            if (ndl > 0.f && C.probe_vis > 0.f) {
                float3 hv = normalize(sc - rref);
                float ndh = fmaxf(dot(n, hv), 0.f), vdh = fmaxf(-dot(rref, hv), 0.f);
                float a = rough * rough;
                float spec = d_ggx(ndh, a) * g_smith(ndl, ndv, a) / (4.f * ndl * ndv + 1e-4f);
                col = col + f_schlick(vdh, F0) * P.sun_rad * (spec * ndl * C.probe_vis);
            }
            /* Environment IBL specular reflection on metallic weapons & cosmetic knives */
            if constexpr (false) {
            const float vgloss = (1.f - rough) * (1.f - rough);
            if (vgloss > 0.02f) {
                float3 rw = C.right * (rref.x - 2.f * dot(rref, n) * n.x) +
                            C.up    * (rref.y - 2.f * dot(rref, n) * n.y) +
                            C.fwd   * (rref.z - 2.f * dot(rref, n) * n.z);
                float3 env_c = P.sky ? sky_tex(P, normalize(rw)) : lerp3(P.hemi_down, P.hemi_up, 0.5f + 0.5f * rw.z);
                col = col + f_schlick(ndv, F0) * env_c * (vgloss * (0.18f + 0.42f * C.probe_vis));
            } }
            float gloss = (1.f - rough) * (1.f - rough);
            if (gloss > 0.01f) {
                float3 r_cam = rref - n * (2.f * dot(rref, n));
                float3 r_w = normalize(C.right * r_cam.x + C.up * r_cam.y + C.fwd * r_cam.z);
                col = col + amb_eval(C.amb, r_w) * f_schlick(ndv, F0) * (gloss * 0.85f);
            }
            if (C.flash > 0.f) {   /* muzzle flash lights the gun */
                float3 p = rref * t;
                float3 L = C.muzzle_c - p;
                float d2 = dot(L, L);
                float k = fmaxf(dot(n, L) * rsqrtf(d2), 0.f) * 900.f / (d2 + 16.f);
                col = col + alb * f3(1.0f, 0.62f, 0.25f) * (k * C.flash);
            }
            depth = t * rref.z;
            done = true;
        }
    }

    if (!done) {
        /* 2. world: closest opaque hit + up to 2 BLEND overlays in front of it */
        Hit h;
        BlendRec br;
        br.n = 0;
        bool hit_world = false;
        if (P.has_bvh) {
            const size_t wpix = ((size_t)item * P.H + py) * P.W + px;
            h = world_hits[wpix];
            if (h.tri >= 0) {
                bool has_bl = (h.tri & 0x40000000) != 0;
                h.tri &= 0x3FFFFFFF;
                hit_world = true;
                if (has_bl) br = world_blends[wpix];
                else br.n = 0;
            } else if (h.tri == -2) {
                h.tri = -1;
                br = world_blends[wpix];
            } else {
                br.n = 0;
            }
        }
        float best_t = hit_world ? h.t : kInf;

        /* 3. players (real Valve models) */
        PlayerHit ph;
        bool hit_player = P.players && any_player && trace_players<false, true>(P, PL, true, o, d, kRayEps, best_t, C.pix_angle, ph);
        if (hit_player) best_t = ph.t;

        /* 4. flying grenades, dynamic entities (doors/vents), and dropped ground weapons/C4 */
        int gi = -1, di = -1, gnd_i = -1;
        float3 gn = f3(0.f, 0.f, 1.f);
        Hit gnd_h;
        float3 gnd_f = f3(1.f, 0.f, 0.f), gnd_l = f3(0.f, 1.f, 0.f), gnd_u = f3(0.f, 0.f, 1.f), gnd_ld = d;
        for (int i = 0; i < V.n_gren; ++i) {
            float3 c = xyz(V.gren[i]), ax = V.gren_axis[i];
            float t = capsule_hit(o, d, c - ax * 1.6f, c + ax * 1.6f, 1.35f);
            if (t > kRayEps && t < best_t) { best_t = t; gi = i; gn = capsule_normal(o + d * t, c - ax * 1.6f, c + ax * 1.6f, 1.35f); }
        }
        for (int i = 0; i < V.n_dyn; ++i) {
            const DynVis& dv = V.dyn[i];
            float3 ro = o - dv.pivot;
            float3 lo = f3( dv.cy * ro.x + dv.sy * ro.y, -dv.sy * ro.x + dv.cy * ro.y, ro.z);
            float3 ld = f3( dv.cy * d.x  + dv.sy * d.y,  -dv.sy * d.x  + dv.cy * d.y,  d.z);
            float3 inv = safe_inv(ld);
            float tx0 = (dv.lmin.x - lo.x) * inv.x, tx1 = (dv.lmax.x - lo.x) * inv.x;
            float ty0 = (dv.lmin.y - lo.y) * inv.y, ty1 = (dv.lmax.y - lo.y) * inv.y;
            float tz0 = (dv.lmin.z - lo.z) * inv.z, tz1 = (dv.lmax.z - lo.z) * inv.z;
            float tnx = fminf(tx0, tx1), tfx = fmaxf(tx0, tx1);
            float tny = fminf(ty0, ty1), tfy = fmaxf(ty0, ty1);
            float tnz = fminf(tz0, tz1), tfz = fmaxf(tz0, tz1);
            float tn = fmaxf(fmaxf(tnx, tny), fmaxf(tnz, kRayEps));
            float tf = fminf(fminf(tfx, tfy), fminf(tfz, best_t));
            if (tn <= tf && tn < best_t) {
                best_t = tn; di = i; gi = -1;
                float3 nl = (tn == tnx) ? f3(ld.x < 0.f ? 1.f : -1.f, 0.f, 0.f)
                          : (tn == tny) ? f3(0.f, ld.y < 0.f ? 1.f : -1.f, 0.f)
                                        : f3(0.f, 0.f, ld.z < 0.f ? 1.f : -1.f);
                gn = f3(dv.cy * nl.x - dv.sy * nl.y, dv.sy * nl.x + dv.cy * nl.y, nl.z);
            }
        }
        if (P.use_models) {
            for (int i = 0; i < V.n_gnd; ++i) {
                const GroundVis& gv = V.gnd[i];
                const ModelRef& M = c_models[gv.slot];
                /* lie weapon flat on its side on the ground (+X barrel along yaw, +Z weapon-up rolled to horizontal) */
                float3 wf = f3(gv.cy, gv.sy, 0.f);
                float3 wl = f3(0.f, 0.f, 1.f);
                float3 wu = f3(gv.sy, -gv.cy, 0.f);
                float3 lo, ld;
                frame_local(gv.pos, wf, wl, wu, o, d, lo, ld);
                if (slab(M.bmin, M.bmax, lo, safe_inv(ld), kRayEps, best_t) < best_t) {
                    Hit th;
                    if (trace_bvh<false>(P.mdl, M.node_off, M.tri_off, lo, ld, kRayEps, best_t, 1.f, C.pix_angle, th, nullptr)) {
                        best_t = th.t; gnd_i = i; gnd_h = th; gi = -1; di = -1;
                        gnd_f = wf; gnd_l = wl; gnd_u = wu; gnd_ld = ld;
                    }
                }
            }
        }

        if (best_t < kInf) {
            const float3 pos = o + d * best_t;
            if (gnd_i >= 0) {
                Surface s = fetch_surface(P.mdl, gnd_h.tri, gnd_h.b1, gnd_h.b2, gnd_h.t, gnd_ld, C.pix_angle, false, true);
                float3 n = normalize(gnd_f * s.n.x + gnd_l * s.n.y + gnd_u * s.n.z);
                if (dot(n, d) > 0.f) n = -n;
                float ndl = fmaxf(dot(n, P.sun_dir), 0.f), ndv = fmaxf(-dot(n, d), 1e-3f);
                float vis = (P.shadows && ndl > 0.f) ? sun_vis_ray(P, PL, pos + n * 0.25f, true, true) : 1.f;
                float3 E = lerp3(P.hemi_down, P.hemi_up, 0.5f + 0.5f * n.z) + P.sun_rad * (ndl * vis) + dynamic_lights(P, C, V, pos, n);
                float3 F0 = lerp3(f3(0.04f, 0.04f, 0.04f), s.albedo, s.metal);
                col = s.albedo * (1.f - s.metal) * E;
                if (ndl > 0.f && vis > 0.f) {
                    float3 hv = normalize(P.sun_dir - d);
                    float ndh = fmaxf(dot(n, hv), 0.f), vdh = fmaxf(-dot(d, hv), 0.f);
                    float a = s.rough * s.rough;
                    float spec = d_ggx(ndh, a) * g_smith(ndl, ndv, a) / (4.f * ndl * ndv + 1e-4f);
                    col = col + f_schlick(vdh, F0) * P.sun_rad * (spec * ndl * vis);
                }
                depth = best_t * cos_fwd;
            } else if (di >= 0) {
                float3 n = gn;
                if (dot(n, d) > 0.f) n = -n;
                const bool is_door = V.dyn[di].type == CS2_DYN_DOOR_ROT;
                float3 alb = is_door ? f3(0.24f, 0.17f, 0.11f) : f3(0.32f, 0.35f, 0.38f);
                float rough = is_door ? 0.65f : 0.38f;
                float metal = is_door ? 0.10f : 0.65f;
                float ndl = fmaxf(dot(n, P.sun_dir), 0.f), ndv = fmaxf(-dot(n, d), 1e-3f);
                float vis = (P.shadows && ndl > 0.f) ? sun_vis_ray(P, PL, pos + n * 0.25f, true, true) : 1.f;
                float3 E = lerp3(P.hemi_down, P.hemi_up, 0.5f + 0.5f * n.z) + P.sun_rad * (ndl * vis) + dynamic_lights(P, C, V, pos, n);
                float3 F0 = lerp3(f3(0.04f, 0.04f, 0.04f), alb, metal);
                col = alb * (1.f - metal) * E;
                if (ndl > 0.f && vis > 0.f) {
                    float3 hv = normalize(P.sun_dir - d);
                    float ndh = fmaxf(dot(n, hv), 0.f), vdh = fmaxf(-dot(d, hv), 0.f);
                    float a = rough * rough;
                    float spec = d_ggx(ndh, a) * g_smith(ndl, ndv, a) / (4.f * ndl * ndv + 1e-4f);
                    col = col + f_schlick(vdh, F0) * P.sun_rad * (spec * ndl * vis);
                }
                depth = best_t * cos_fwd;
            } else if (gi >= 0) {
                float3 n = gn;
                float3 alb = grenade_albedo((int)V.gren[gi].w);
                float ndl = fmaxf(dot(n, P.sun_dir), 0.f);
                float vis = (P.shadows && ndl > 0.f) ? sun_vis_ray(P, PL, pos + n * kShadowBias, true, true) : 1.f;
                float3 E = lerp3(P.hemi_down, P.hemi_up, 0.5f + 0.5f * n.z) + P.sun_rad * (ndl * vis);
                float3 hv = normalize(P.sun_dir - d);
                float spec = __powf(fmaxf(dot(n, hv), 0.f), 60.f) * 0.35f * vis;
                col = alb * E + P.sun_rad * spec + dynamic_lights(P, C, V, pos, n) * alb;
                depth = best_t * cos_fwd;
            } else if (hit_player) {
                const PlayerXf& X = PL[ph.player];
                float3 alb, n;
                float rough = 0.80f, metal = 0.0f;
                if (ph.tri >= 0) {
                    Geo SG = P.mdl;
                    if (ph.part == kPartBody && X.skel_slot >= 0) {
                        SG.nodes = P.skel_nodes; SG.tris = P.skel_tris; SG.attrs = P.skel_attrs;
                    }
                    Surface s = fetch_surface(SG, ph.tri, ph.b1, ph.b2, ph.t, ph.pl, C.pix_angle, false, true);
                    alb = s.albedo;
                    rough = s.rough;
                    metal = s.metal;
                    if (ph.part == kPartBody) {
                        float3 nl = normalize(f3(s.n.x, s.n.y, s.n.z / X.zs));
                        n = f3(X.cy * nl.x - X.sy * nl.y, X.sy * nl.x + X.cy * nl.y, nl.z);
                    } else if (ph.part == kPartBackWeapon) {
                        n = normalize(X.bw_f * s.n.x + X.bw_l * s.n.y + X.bw_u * s.n.z);
                    } else {
                        n = normalize(X.w_f * s.n.x + X.w_l * s.n.y + X.w_u * s.n.z);
                    }
                } else {
                    alb = capsule_player_albedo(X.team, ph.part);
                    float3 nl = normalize(f3(ph.nl.x, ph.nl.y, ph.nl.z / X.zs));
                    n = f3(X.cy * nl.x - X.sy * nl.y, X.sy * nl.x + X.cy * nl.y, nl.z);
                }
                if (dot(n, d) > 0.f) n = -n;
                float ndl = fmaxf(dot(n, P.sun_dir), 0.f);
                float ndv = fmaxf(-dot(n, d), 1e-3f);
                float vis = ndl > 0.f ? (P.shadows ? sun_vis_ray(P, PL, pos + n * 0.25f, true, true) : X.probe_vis) : 0.f;
                float3 E = amb_eval(X.amb, n) + P.sun_rad * (ndl * vis) +
                           dynamic_lights(P, C, V, pos, n) + eval_local_lights(P, pos, n);
                float3 F0 = lerp3(f3(0.04f, 0.04f, 0.04f), alb, metal);
                col = alb * (1.f - metal) * E;
                if (ndl > 0.f && vis > 0.f) {
                    float3 hv = normalize(P.sun_dir - d);
                    float ndh = fmaxf(dot(n, hv), 0.f), vdh = fmaxf(-dot(d, hv), 0.f);
                    float a = rough * rough;
                    float spec = d_ggx(ndh, a) * g_smith(ndl, ndv, a) / (4.f * ndl * ndv + 1e-4f);
                    col = col + f_schlick(vdh, F0) * P.sun_rad * (spec * ndl * vis);
                }
                depth = best_t * cos_fwd;
            } else {
                Surface s = fetch_surface(P.world, h.tri, h.b1, h.b2, h.t, d, C.pix_angle, true, true);
                col = shade_world_surface<true>(P, C, V, PL, s, pos, d, best_t);
                depth = (s.tflags & CS2_TRI_SKY3D) ? kDepthMiss : (best_t * cos_fwd);
            }
        } else {
            col = sky_color(P, d);
        }

        /* 5. BLEND + anti-aliased distant MASK overlays in front of the opaque surface, back-to-front */
        if (br.n > 0) {
            for (int k = br.n - 1; k >= 0; --k) {
                if (!(br.t[k] <= best_t + 0.5f)) continue;
                Surface s = fetch_surface(P.world, br.tri[k], br.b1[k], br.b2[k], br.t[k], d, C.pix_angle, true, true);
                float a = clamp01(s.alpha);
                if (a <= 0.003f) continue;
                float3 bc = shade_world_surface<true>(P, C, V, PL, s, o + d * br.t[k], d, br.t[k]);
                col = bc * a + col * (1.f - a);
            }
        }

        if (best_t < kInf) col = apply_fog(P, col, depth >= kDepthMiss ? best_t * 0.10f : best_t, d);

        /* 6. molotov fire glow (additive) + volumetric smoke (over), composited far -> near */
        if (V.n_fire + V.n_smoke > 0) {
            float ev_t[CS2_MAX_FIRES + CS2_MAX_SMOKES];
            int ev_id[CS2_MAX_FIRES + CS2_MAX_SMOKES];   /* >= 0 fire index, < 0: smoke -(i+1) */
            float ev_t1[CS2_MAX_FIRES + CS2_MAX_SMOKES];
            float3 fire_col[CS2_MAX_FIRES];
            int ne = 0;
            for (int i = 0; i < V.n_fire; ++i) {
                float te;
                fire_col[i] = march_fire(C, V.fire[i], V.fire_int[i], o, d, best_t, jitter, te);
                if (te < kInf) { ev_t[ne] = te; ev_t1[ne] = 0.f; ev_id[ne] = i; ++ne; }
            }
            for (int i = 0; i < V.n_smoke; ++i) {
                float t0, t1;
                if (!sphere_span(o, d, xyz(V.smoke[i]), V.smoke[i].w * 1.15f, t0, t1)) continue;
                t0 = fmaxf(t0, 0.f); t1 = fminf(t1, best_t);
                if (t1 <= t0) continue;
                ev_t[ne] = t0; ev_t1[ne] = t1; ev_id[ne] = -(i + 1); ++ne;
            }
            for (int a = 1; a < ne; ++a)   /* insertion sort by entry distance, descending */
                for (int k = a; k > 0 && ev_t[k - 1] < ev_t[k]; --k) {
                    float tt = ev_t[k]; ev_t[k] = ev_t[k - 1]; ev_t[k - 1] = tt;
                    tt = ev_t1[k]; ev_t1[k] = ev_t1[k - 1]; ev_t1[k - 1] = tt;
                    int ii = ev_id[k]; ev_id[k] = ev_id[k - 1]; ev_id[k - 1] = ii;
                }
            for (int k = 0; k < ne; ++k) {
                int id = ev_id[k];
                if (id >= 0) { col = col + fire_col[id]; continue; }
                int i = -id - 1;
                float T;
                float3 s = march_smoke(P, C, V, xyz(V.smoke[i]), V.smoke[i].w, V.smoke_dens[i], o, d, ev_t[k], ev_t1[k], jitter, T);
                col = s + col * T;
            }
        }

        /* 7. bullet tracer: closest approach of the pixel ray to the tracer segment */
        if (C.tracer > 0.f) {
            float3 sd = C.tr1 - C.tr0;
            float3 w0 = o - C.tr0;
            float a = 1.f, b = dot(d, sd), c = dot(sd, sd), dd = dot(d, w0), e = dot(sd, w0);
            float den = a * c - b * b;
            if (den > 1e-6f) {
                float s = clamp01((a * e - b * dd) / den);
                float tc = fmaxf(b * s - dd, 0.f);
                float3 diff = (o + d * tc) - (C.tr0 + sd * s);
                float dist = sqrtf(dot(diff, diff));
                float width = fmaxf(0.35f, tc * C.pix_angle * 0.9f);
                if (dist < width && tc < best_t && tc > 8.f) {
                    float k = 1.f - dist / width;
                    col = col + f3(3.0f, 2.4f, 0.8f) * (k * k * C.tracer);
                }
            }
        }

        /* 8. third-person muzzle flashes of other players (point glow at their weapon tips) */
        if (any_player) {
            for (int j = 0; j < CS2_MAX_PLAYERS; ++j) {
                const PlayerXf& X = PL[j];
                if (!X.onscreen || X.muzzle <= 0.f) continue;
                float3 m;
                if (X.wpn >= 0) {   /* weapon-local Valve `muzzle` bone, 1.5 in past the tip */
                    const float3 a = c_models[X.wpn].a_pos;
                    m = X.w_org + X.w_f * (a.x + 1.5f) + X.w_l * a.y + X.w_u * a.z;
                } else {
                    m = X.w_org + X.w_f * 30.f;
                }
                float3 w = m - o;
                float tc = dot(w, d);
                if (tc <= 0.f || tc > best_t + 4.f) continue;
                float3 diff = w - d * tc;
                float r = fmaxf(2.5f, tc * C.pix_angle * 1.5f);
                float q = dot(diff, diff) / (r * r);
                col = col + f3(1.0f, 0.6f, 0.2f) * (__expf(-q) * 4.f * X.muzzle);
            }
        }
    }

    /* first-person muzzle flash: crisp localized glow at the barrel tip (never occludes receiver) */
    if (C.draw_vm && C.flash > 0.f) {
        float tc = dot(C.muzzle_c, rref);
        if (tc > 0.f && (!done || tc < depth + 2.0f)) {
            float3 diff = C.muzzle_c - rref * tc;
            float q = dot(diff, diff) * (1.f / (1.15f * 1.15f));
            float g = __expf(-q) * 1.8f + __expf(-q * 7.f) * 4.5f;
            col = col + f3(1.0f, 0.62f, 0.20f) * (g * C.flash);
        }
    }
    col_acc = col_acc + col;
    if (si == 0) { depth0 = depth; vm_hit0 = done; }
    }   /* samples */
    const float3 col = n_spp == 2 ? col_acc * 0.5f : col_acc;
    const float depth = depth0;
    const size_t pix = ((size_t)item * P.H + py) * P.W + px;
    if (depth_out) depth_out[pix] = __half_as_ushort(__float2half_rn(fminf(depth, kDepthMiss)));

    float expo_eff = C.expo * P.exposure_scale;
    if (P.use_vpost_tonemap && P.has_vprof && c_vprof.has_tonemap) {
        /* Scale linear HDR into each map's exact Valve .vpost whitepoint W */
        expo_eff *= (c_vprof.tm_A < 1e-4f && c_vprof.tm_E >= 0.99f) ? 1.15f : 0.72f;
    }

    if constexpr (false) {
        const size_t lpix = ((size_t)blockIdx.z * P.H + py) * P.W + px;
        float3 chdr = col * expo_eff;
        hdr_out[lpix] = make_float4(chdr.x, chdr.y, chdr.z, vm_hit0 ? -1.f : depth);
        if (px == 0 && py == 0) {
            frame_meta_out[blockIdx.z] = make_float4(C.blind, C.scoped ? 1.f : 0.f, C.draw_vm ? 1.f : 0.f, C.hit_marker);
        }
        return;
    }

    /* 9. Single-pass fast path (RL/WM): Valve tonemap -> exact sRGB -> (optional 3D LUT/gamma in !kFast) */
    float3 disp;
    if constexpr (true) {
        disp = valve_filmic(col * expo_eff);
    } else {
        disp = (P.use_vpost_tonemap && P.has_vprof && c_vprof.has_tonemap)
            ? valve_filmic_params(col * expo_eff, c_vprof.tm_A, c_vprof.tm_B, c_vprof.tm_C,
                                  c_vprof.tm_D, c_vprof.tm_E, c_vprof.tm_F, c_vprof.tm_W)
            : valve_filmic(col * expo_eff);
    }
    float3 sr = f3(srgb_oetf(clamp01(disp.x)), srgb_oetf(clamp01(disp.y)), srgb_oetf(clamp01(disp.z)));
    if constexpr (false) {
        if (P.lut3d && P.lut_strength > 0.001f) {
            constexpr float kS = 31.0f / 32.0f, kO = 0.5f / 32.0f;
            float4 g = tex3D<float4>(P.lut3d, sr.x * kS + kO, sr.y * kS + kO, sr.z * kS + kO);
            sr = lerp3(sr, f3(g.x, g.y, g.z), P.lut_strength);
        }
    }
    if (C.blind > 0.f) sr = lerp3(sr, f3(1.f, 1.f, 1.f), C.blind);
    if constexpr (false) {
        if (fabsf(P.gamma_pow - 1.f) > 0.002f) {
            sr = f3(__powf(fmaxf(sr.x, 0.f), P.gamma_pow), __powf(fmaxf(sr.y, 0.f), P.gamma_pow), __powf(fmaxf(sr.z, 0.f), P.gamma_pow));
        }
    }
    uint8_t R = (uint8_t)__float2int_rn(clamp01(sr.x) * 255.0f);
    uint8_t G = (uint8_t)__float2int_rn(clamp01(sr.y) * 255.0f);
    uint8_t B = (uint8_t)__float2int_rn(clamp01(sr.z) * 255.0f);

    /* AWP scope: black surround outside a circular lens (diameter = screen height, 1.5 px soft edge)
     * plus 1-pixel black horizontal and vertical reticle lines through the screen center */
    if (P.viewmodel && C.scoped) {
        const float rx = px + 0.5f - 0.5f * P.W, ry = py + 0.5f - 0.5f * P.H;
        const float edge = 0.5f * P.H - 1.f;
        const float k = clamp01((sqrtf(rx * rx + ry * ry) - edge) * (1.f / 1.5f) + 0.5f);
        float keep = 1.f - k;
        if (px == P.W / 2 || py == P.H / 2) keep = 0.f;
        R = (uint8_t)lrintf(R * keep); G = (uint8_t)lrintf(G * keep); B = (uint8_t)lrintf(B * keep);
    }

    /* crosshair / hit marker (pixel-exact HUD overlay) */
    if (C.draw_vm) {
        const int th = P.H >= 300 ? 2 : 1;
        const int L = max(2, P.H / 36), gap = max(1, P.H / 100);
        const int dx = px - P.W / 2, dy = py - P.H / 2;
        const int lo = -(th / 2), hi = lo + th - 1;
        const int adx = abs(dx), ady = abs(dy);
        bool arm_h = dy >= lo && dy <= hi && adx >= gap && adx < gap + L;
        bool arm_v = dx >= lo && dx <= hi && ady >= gap && ady < gap + L;
        if (arm_h || arm_v) { R = 60; G = 250; B = 60; }
        if (C.hit_marker > 0.f && adx == ady && adx >= gap + 1 && adx <= gap + L + 1) { R = 255; G = 40; B = 40; }
    }

    uint8_t* dst = rgb_out + pix * 3;
    dst[0] = R; dst[1] = G; dst[2] = B;
}

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
float3 host_color_linear(const float* c, float3 fallback_srgb) {
    float3 v = f3(c[0], c[1], c[2]);
    float m = fmaxf(v.x, fmaxf(v.y, v.z));
    if (!(m > 0.f) || !isfinite(m)) v = fallback_srgb;
    else if (m > 2.f) v = v * (1.f / 255.f);
    return f3(srgb_eotf(clamp01(v.x)), srgb_eotf(clamp01(v.y)), srgb_eotf(clamp01(v.z)));
}

static cudaTextureObject_t g_lut3d_tex = 0;
static bool                g_vprof_loaded = false;

int build_params(const CS2Map* map, const CS2RenderConfig* cfg, RenderParams& P) {
    if (!map || !cfg || cfg->width <= 0 || cfg->height <= 0) return -1;
    memset(&P, 0, sizeof(P));
    const CS2MapHeader& h = map->hdr;
    P.world.nodes = reinterpret_cast<const float4*>(map->vis_nodes);
    P.world.tris  = reinterpret_cast<const float4*>(map->vis_tris);
    P.world.attrs = map->vis_attrs;
    P.world.mats  = map->materials;
    P.world.tex   = (cudaTextureObject_t)map->tex_obj;
    P.world.pbr   = h.num_pbr_textures ? (cudaTextureObject_t)map->pbr_tex_obj : 0;
    P.world.num_mats = map->materials ? (int)h.num_materials : 0;
    P.world.tex_size = (float)(h.tex_size ? h.tex_size : CS2_TEX_SIZE);
    P.has_bvh = (map->vis_nodes && map->vis_tris && map->vis_attrs && h.num_vis_nodes > 0) ? 1 : 0;

    const CS2ModelPack& mp = map->models;
    P.use_models = (mp.hdr.num_models >= 2 && mp.nodes && mp.tris && mp.attrs) ? 1 : 0;
    P.mdl.nodes = reinterpret_cast<const float4*>(mp.nodes);
    P.mdl.tris  = reinterpret_cast<const float4*>(mp.tris);
    P.mdl.attrs = mp.attrs;
    P.mdl.mats  = mp.materials;
    P.mdl.tex   = (cudaTextureObject_t)mp.tex_obj;
    P.mdl.pbr   = mp.hdr.num_pbr_textures ? (cudaTextureObject_t)mp.pbr_tex_obj : 0;
    P.mdl.num_mats = mp.materials ? (int)mp.hdr.num_materials : 0;
    P.mdl.tex_size = (float)(mp.hdr.tex_size ? mp.hdr.tex_size : CS2_TEX_SIZE);
    {
        ModelRef host_models[CS2_NUM_MODELS];
        for (int i = 0; i < CS2_NUM_MODELS; ++i) {
            if (!mp.descs) { memset(&host_models[i], 0, sizeof(ModelRef)); continue; }
            const CS2ModelDesc& d = mp.descs[i];
            ModelRef& M = host_models[i];
            M.bmin = ld3(d.bmin); M.bmax = ld3(d.bmax);
            M.a_pos = ld3(d.attach_pos); M.a_fwd = ld3(d.attach_fwd); M.a_left = ld3(d.attach_left); M.a_up = ld3(d.attach_up);
            M.node_off = (int)d.node_offset; M.tri_off = (int)d.tri_offset;
            M.ok = P.use_models && d.num_nodes > 0 && d.num_tris > 0 && d.node_offset + d.num_nodes <= mp.hdr.total_nodes && d.tri_offset + d.num_tris <= mp.hdr.total_tris;
        }
        static ModelRef cached_models[CS2_NUM_MODELS];
        static int cached_dev = -1;
        static bool cached_valid = false;
        int cur_dev = 0;
        cudaGetDevice(&cur_dev);
        if (!cached_valid || cur_dev != cached_dev || memcmp(cached_models, host_models, sizeof(host_models)) != 0) {
            cudaError_t ce = cudaMemcpyToSymbol(c_models, host_models, sizeof(host_models));
            if (ce != cudaSuccess) return (int)ce;
            memcpy(cached_models, host_models, sizeof(host_models));
            cached_dev = cur_dev;
            cached_valid = true;
        }
    }

    P.has_lm = (map->lm_irr_obj && map->lm_shd_obj && h.lm_size > 0) ? 1 : 0;
    P.lm_irr = (cudaTextureObject_t)map->lm_irr_obj;
    P.lm_shd = (cudaTextureObject_t)map->lm_shd_obj;
    P.sky = (h.sky_w && h.sky_h) ? (cudaTextureObject_t)map->sky_obj : 0;    P.sky_yaw = h.sky_yaw_deg * 0.017453292f;
    P.aa = cfg->aa_samples >= 2 ? 2 : 1;

    float3 sd = f3(h.sun_dir[0], h.sun_dir[1], h.sun_dir[2]);
    P.sun_dir = dot(sd, sd) > 1e-6f ? normalize(sd) : normalize(f3(0.35f, 0.25f, 0.9f));
    if (P.sun_dir.z < 0.f) P.sun_dir = -P.sun_dir;   /* accept "light travels" convention too */
    P.sun_rad = host_color_linear(h.sun_color, f3(1.0f, 0.95f, 0.85f)) * kSunIntensity;
    P.sky_top = host_color_linear(h.sky_top, f3(0.45f, 0.65f, 0.90f));
    P.sky_hor = host_color_linear(h.sky_horizon, f3(0.80f, 0.84f, 0.88f));
    P.ground  = P.sky_hor * f3(0.45f, 0.38f, 0.30f);
    /* fallback hemisphere irradiance with the lightmaps' typical magnitude, tinted by the sky */
    float3 sky_avg = lerp3(P.sky_hor, P.sky_top, 0.5f);
    float lum = 0.2126f * sky_avg.x + 0.7152f * sky_avg.y + 0.0722f * sky_avg.z;
    P.hemi_up = sky_avg * (kFallbackIrr / fmaxf(lum, 1e-3f));
    P.hemi_down = P.sun_rad * (0.30f * 0.25f * fmaxf(P.sun_dir.z, 0.f)) + P.hemi_up * 0.12f;   /* sand-albedo bounce */

    float3 ext = f3(h.world_max[0] - h.world_min[0], h.world_max[1] - h.world_min[1], h.world_max[2] - h.world_min[2]);
    float diag = sqrtf(dot(ext, ext));
    if (!(diag > 100.f) || !isfinite(diag)) diag = 6000.f;
    P.fog_density = 0.20f / diag;
    P.fog_max = 0.40f;

    P.W = cfg->width; P.H = cfg->height;
    /* Default Hor+ FOV matching Valve CS2 (fov 90 on 4:3 -> 106.2602 deg horizontal on 16:9) */
    P.fov_deg = cfg->fov_deg > 1.f ? cfg->fov_deg : (2.f * atanf(0.75f * (float)P.W / (float)P.H) * 57.2957795f);
    P.shadows = cfg->shadows; P.players = cfg->draw_players; P.viewmodel = cfg->draw_viewmodel;
    P.depth = cfg->output_depth;
    P.exposure_scale = cfg->exposure_override > 0.f ? cfg->exposure_override : 1.0f;
    P.gamma_pow = cfg->gamma > 0.1f ? (cfg->gamma * 0.45454544f) : 1.0f;
    P.vm_fov_deg = cfg->vm_fov_deg > 10.f ? cfg->vm_fov_deg : kVmFovDeg;
    P.vm_off = cfg->vm_off_custom ? f3(cfg->vm_off_x, cfg->vm_off_z, cfg->vm_off_y) : f3(kVmOffX, kVmOffY, kVmOffZ);
    P.lut3d = g_lut3d_tex;
    P.lut_strength = clamp01(cfg->lut_strength);
    P.contact_ao = clamp01(cfg->contact_ao);
    P.weapon_skin = cfg->weapon_skin;
    P.glove_skin = cfg->glove_skin;
    P.has_vprof = g_vprof_loaded ? 1 : 0;
    P.ssao_strength = clamp01(cfg->ssao_strength);
    P.ssao_radius = cfg->ssao_radius > 0.5f ? cfg->ssao_radius : 16.0f;
    P.bloom_scale = cfg->bloom_scale > 0.f ? cfg->bloom_scale : 0.f;
    P.use_vpost_tonemap = cfg->use_vpost_tonemap;
    P.use_vpost_fog = cfg->use_vpost_fog;
    P.use_local_lights = cfg->use_local_lights;
    P.knife_id = cfg->knife_id;
    P.skel_active = 0;
    return 0;
}

#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

static FastEnvPrep* g_fast_prep = nullptr;
static CS2OptixCam* g_optix_cams = nullptr;
static int g_fast_prep_cap = 0;
static Hit* g_wf_hits = nullptr;
static BlendRec* g_wf_blends = nullptr;
static uint8_t* g_wf_blend_n = nullptr;
static VmHit* g_wf_vm = nullptr;
static uint8_t* g_wf_vm_mask = nullptr;
static size_t g_wf_pix_cap = 0;
static bool g_carveout_set = false;

}  // namespace

extern "C" int cs2_render_fast_batch_gpu(const CS2EnvState* d_envs, int num_envs, const CS2Map* dev_map,
                                         const CS2RenderConfig* cfg, int opt_level,
                                         uint8_t* d_rgb_out, uint16_t* d_depth_out, cudaStream_t stream) {
    if (!d_envs || num_envs <= 0 || !d_rgb_out) return -1;
    RenderParams P;
    if (build_params(dev_map, cfg, P)) return -1;

    if (!g_carveout_set) {
        cudaFuncSetAttribute(fast_trace_world_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1);
        cudaFuncSetAttribute(fast_trace_vm_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1);
        cudaFuncSetAttribute(fast_shade_v4_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1);
        cudaFuncSetAttribute(fast_shade_optix_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1);
        g_carveout_set = true;
    }
    if (num_envs > g_fast_prep_cap) {
        if (g_fast_prep) cudaFree(g_fast_prep);
        if (g_optix_cams) cudaFree(g_optix_cams);
        cudaError_t ce = cudaMalloc(&g_fast_prep, (size_t)num_envs * sizeof(FastEnvPrep));
        if (ce == cudaSuccess) ce = cudaMalloc(&g_optix_cams, (size_t)num_envs * sizeof(CS2OptixCam));
        if (ce != cudaSuccess) { g_fast_prep_cap = 0; return (int)ce; }
        g_fast_prep_cap = num_envs;
    }
    size_t npix = (size_t)num_envs * P.W * P.H;
    if (npix > g_wf_pix_cap) {
        if (g_wf_hits) cudaFree(g_wf_hits);
        if (g_wf_blends) cudaFree(g_wf_blends);
        if (g_wf_blend_n) cudaFree(g_wf_blend_n);
        if (g_wf_vm) cudaFree(g_wf_vm);
        if (g_wf_vm_mask) cudaFree(g_wf_vm_mask);
        cudaError_t ce = cudaMalloc(&g_wf_hits, npix * sizeof(Hit));
        if (ce == cudaSuccess) ce = cudaMalloc(&g_wf_blends, npix * sizeof(BlendRec));
        if (ce == cudaSuccess) ce = cudaMalloc(&g_wf_blend_n, npix * sizeof(uint8_t));
        if (ce == cudaSuccess) ce = cudaMalloc(&g_wf_vm, npix * sizeof(VmHit));
        if (ce == cudaSuccess) ce = cudaMalloc(&g_wf_vm_mask, npix * sizeof(uint8_t));
        if (ce != cudaSuccess) { g_wf_pix_cap = 0; return (int)ce; }
        g_wf_pix_cap = npix;
    }

    fast_prep_envs_par_kernel<<<dim3(num_envs, 1, 1), dim3(32, 1, 1), 0, stream>>>(P, d_envs, num_envs, g_fast_prep, g_optix_cams);

    dim3 grid((P.W + 15) / 16, (P.H + 7) / 8, num_envs);
    uint16_t* d_dep = (cfg && cfg->output_depth) ? d_depth_out : nullptr;
    if (opt_level <= 1) {
        fast_trace_vm_kernel<<<grid, dim3(8, 4, 4), 0, stream>>>(P, g_fast_prep, g_wf_vm, g_wf_vm_mask);
        if (P.has_bvh) {
            fast_trace_world_kernel<<<grid, dim3(8, 4, 4), 0, stream>>>(P.world, P.W, P.H, g_fast_prep, g_wf_vm_mask, g_wf_hits, g_wf_blends, g_wf_blend_n);
        }
        fast_shade_v4_kernel<<<grid, dim3(16, 8, 1), 0, stream>>>(P, g_fast_prep, g_wf_hits, g_wf_blends, g_wf_blend_n, g_wf_vm, g_wf_vm_mask, d_rgb_out, d_dep);
    } else {
        int orc = cs2_optix_launch(4, g_optix_cams, nullptr, nullptr, num_envs, P.W, P.H,
                                   nullptr, nullptr,
                                   reinterpret_cast<CS2OptixHit*>(g_wf_hits),
                                   reinterpret_cast<CS2OptixBlendRec*>(g_wf_blends),
                                   nullptr, nullptr, stream);
        if (orc != 0) return orc;
        fast_shade_optix_kernel<<<grid, dim3(16, 8, 1), 0, stream>>>(P, g_fast_prep, g_wf_hits, g_wf_blends, d_rgb_out, d_dep);
    }
    return (int)cudaGetLastError();
}
