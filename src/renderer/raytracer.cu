/* cs2sim Lane C: batched textured BVH2 raytracer for sm_120 (Zero-Crutch V2). See cs2_render.h.
 *
 * Pipeline per pixel (everything in linear light until the final encode):
 *   viewmodel (real Valve weapon BVH, screen-box + AABB early-out)
 *   -> world BVH2 closest hit with in-traversal alpha test (mat.alpha_cutoff) and up to 2 BLEND hits
 *   -> real Valve player models (CT SAS / T Phoenix + held weapon), flying grenades
 *   -> lighting: baked Valve GI irradiance + baked sun shadow mask (lightmapped tris) or
 *      sun + shadow ray + baked-GI irradiance probe (players / unlightmapped props)
 *   -> BLEND overlays back-to-front -> fog -> molotov fire glow -> volumetric smoke -> tracer
 *   -> ACES filmic (Hill RRT+ODT fit) -> flashbang whiteout -> exact sRGB OETF -> uint8.
 */
#include "renderer/raytracer.h"
#include "renderer/skinning.cuh"

#include <cuda_fp16.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <thread>
#include <vector>

/* static linkage so other lanes may also embed stb without duplicate symbols; unused writers
 * (jpg/bmp/tga/hdr) would otherwise warn at end of TU, so silence that one diagnostic here. */
#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace {
#include "renderer/common.cuh"
/* Main kernel: grid (ceil(W/16), ceil(H/8), items); one camera per blockIdx.z                  */
/* ------------------------------------------------------------------------------------------ */
/* NSPP is a template parameter, not a runtime loop bound: a runtime 1-or-2 loop around the whole primary path
 * cost 27% of 1 SPP throughput (64x64 mode 4: 130.2k vs 165.3k fps, GPU 1, 2 runs). */
template <int NSPP, bool kPostMode, bool kFast>
__global__ void __launch_bounds__(kBlockX * kBlockY, 4)
render_kernel(RenderParams P, const CS2EnvState* __restrict__ envs, const CS2Camera* __restrict__ cams,
              int item_offset, uint8_t* __restrict__ rgb_out, uint16_t* __restrict__ depth_out,
              float4* __restrict__ hdr_out, float4* __restrict__ frame_meta_out) {
    __shared__ Camera C;
    __shared__ PlayerXf PL[CS2_MAX_PLAYERS];
    __shared__ Volumes V;
    __shared__ int any_player;

    const int item = blockIdx.z + item_offset;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const CS2EnvState* env = cams ? envs : envs + item;   /* camera mode: optional env 0 */
    const CS2Camera* cam = cams ? cams + item : nullptr;
    const int bx0 = blockIdx.x * kBlockX, by0 = blockIdx.y * kBlockY;
    const int bx1 = bx0 + kBlockX, by1 = by0 + kBlockY;

    if (tid == 0) { setup_camera(P, env, cam, C); any_player = 0; }
    if (tid == 32) setup_volumes(env, V);
    if (tid >= 64 && tid < 64 + CS2_MAX_PLAYERS) {
        int j = tid - 64;
        if (P.players && env) setup_player(P, env, cam, j, cam ? -1 : env->controlled_idx, PL[j]);
        else { PL[j].valid = 0; PL[j].onscreen = 0; }
    }
    __syncthreads();
    /* per-block culling + baked-GI irradiance probes (only for players / viewmodel touching this tile) */
    if (tid >= 64 && tid < 64 + CS2_MAX_PLAYERS) {
        PlayerXf& X = PL[tid - 64];
        if (X.valid && aabb_on_block(P, C, X.bmin, X.bmax, bx0, by0, bx1, by1)) {
            X.onscreen = 1;
            any_player = 1;
            probe_at(P, X.pos + f3(0.f, 0.f, 36.f), X.amb, X.probe_vis);
        }
    }
    if (tid == 0) {
        /* Smooth 5-point spatial eye probe (eliminates single-ray shadow/prop exposure strobing):
         * average baked GI irradiance across an 80 in disc, clamp gentle indoor boost to [1, kMaxAdapt],
         * and ignore binary sun visibility when metering world exposure. */
        probe_at(P, C.eye - f3(0.f, 0.f, 20.f), C.amb, C.probe_vis);
        float gi_luma = 0.f;
        int gi_n = 0;
        const float ox[5] = {0.f, 40.f, -40.f, 0.f, 0.f};
        const float oy[5] = {0.f, 0.f, 0.f, 40.f, -40.f};
        if (P.has_bvh) {
            for (int s = 0; s < 5; ++s) {
                Hit hh;
                float3 sp = C.eye + f3(ox[s], oy[s], -16.f);
                if (trace_bvh<false>(P.world, 0, 0, sp, f3(0.f, 0.f, -1.f), kRayEps, 320.f, 1.f, 0.002f, hh, nullptr)) {
                    float3 irr; float v;
                    probe_bounce(P, hh, f3(0.f, 0.f, -1.f), irr, v);
                    gi_luma += 0.2126f * irr.x + 0.7152f * irr.y + 0.0722f * irr.z;
                    ++gi_n;
                }
            }
        }
        float M = gi_n > 0 ? (gi_luma / (float)gi_n) : kMeterRef;
        if (P.has_vprof && c_vprof.min_exposure > 0.05f && c_vprof.max_exposure > 0.05f) {
            float lo_e = fminf(c_vprof.min_exposure, c_vprof.max_exposure);
            float hi_e = fmaxf(c_vprof.min_exposure, c_vprof.max_exposure);
            float adapt = fminf(fmaxf(sqrtf(kMeterRef / fmaxf(M, 0.08f)), lo_e), hi_e);
            C.expo = 0.96f * adapt;
        } else {
            C.expo = kExposure * fminf(fmaxf(sqrtf(kMeterRef / fmaxf(M, 0.08f)), 1.f), kMaxAdapt);
        }
        bool vm_here = C.draw_vm && C.vm_px0 < bx1 && C.vm_px1 > bx0 && C.vm_py0 < by1 && C.vm_py1 > by0;
        if (vm_here && P.shadows && P.has_bvh) {
            /* 5-ray soft sun visibility around the eye so viewmodel lighting glides across shadows */
            float vis_sum = 0.f;
            const float vx[5] = {0.f, 10.f, -10.f, 0.f, 0.f};
            const float vy[5] = {0.f, 0.f, 0.f, 10.f, -10.f};
            for (int s = 0; s < 5; ++s) {
                Hit h;
                if (!trace_bvh<true>(P.world, 0, 0, C.eye + f3(vx[s], vy[s], 0.f), P.sun_dir, kRayEps, kInf, 1.f, 0.f, h, nullptr))
                    vis_sum += 0.2f;
            }
            C.probe_vis = vis_sum;
        }
    }
    __syncthreads();

    const int px = bx0 + threadIdx.x;
    const int py = by0 + threadIdx.y;
    if (px >= P.W || py >= P.H) return;

    const float jitter = (hash_u32((uint32_t)(px * 1973 + py * 9277 + item * 26699)) & 0xffff) * (1.f / 65536.f);
    /* 1 SPP at the pixel center, or 2x rotated-grid SSAA at (-0.25, +0.125) / (+0.25, -0.375) px, averaged in
     * linear HDR before tone mapping. Depth comes from sample 0. */
    constexpr int n_spp = NSPP;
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
                        hit_wpn = true;
                    }
                }
            }
        } else {
            t = fallback_viewmodel_hit(rref, n);
        }
        if (t > 0.f) {
            if (dot(n, rref) > 0.f) n = -n;
            /* Configurable weapon / glove skin finish (exact mesh separation from .cs2mdl v6) */
            if constexpr (!kFast) { if (hit_wpn && P.weapon_skin > 0) {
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
            if constexpr (!kFast) {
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
        bool hit_world = P.has_bvh && trace_bvh<false>(P.world, 0, 0, o, d, kRayEps, kInf, 1.f, C.pix_angle, h, &br);
        float best_t = hit_world ? h.t : kInf;

        /* 3. players (real Valve models) */
        PlayerHit ph;
        bool hit_player = P.players && any_player && trace_players<false, kFast>(P, PL, true, o, d, kRayEps, best_t, C.pix_angle, ph);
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
                col = shade_world_surface<kFast>(P, C, V, PL, s, pos, d, best_t);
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
                float3 bc = shade_world_surface<kFast>(P, C, V, PL, s, o + d * br.t[k], d, br.t[k]);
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

    if constexpr (kPostMode) {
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
    if constexpr (kFast) {
        disp = valve_filmic(col * expo_eff);
    } else {
        disp = (P.use_vpost_tonemap && P.has_vprof && c_vprof.has_tonemap)
            ? valve_filmic_params(col * expo_eff, c_vprof.tm_A, c_vprof.tm_B, c_vprof.tm_C,
                                  c_vprof.tm_D, c_vprof.tm_E, c_vprof.tm_F, c_vprof.tm_W)
            : valve_filmic(col * expo_eff);
    }
    float3 sr = f3(srgb_oetf(clamp01(disp.x)), srgb_oetf(clamp01(disp.y)), srgb_oetf(clamp01(disp.z)));
    if constexpr (!kFast) {
        if (P.lut3d && P.lut_strength > 0.001f) {
            constexpr float kS = 31.0f / 32.0f, kO = 0.5f / 32.0f;
            float4 g = tex3D<float4>(P.lut3d, sr.x * kS + kO, sr.y * kS + kO, sr.z * kS + kO);
            sr = lerp3(sr, f3(g.x, g.y, g.z), P.lut_strength);
        }
    }
    if (C.blind > 0.f) sr = lerp3(sr, f3(1.f, 1.f, 1.f), C.blind);
    if constexpr (!kFast) {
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

/* ---- Stage 2a: Quarter-Res HDR Bloom (Extract + 9-Tap Separable Gaussian H/V Blur) ---- */
__global__ void bloom_extract_kernel(const float4* hdr, float4* out_q, int W, int H, int bw, int bh,
                                     float thr, float thr_w) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= bw || y >= bh) return;
    const int b = blockIdx.z;
    const int sx0 = (x * W) / bw, sy0 = (y * H) / bh;
    const int sx1 = min(W, max(sx0 + 1, ((x + 1) * W) / bw));
    const int sy1 = min(H, max(sy0 + 1, ((y + 1) * H) / bh));
    float3 acc = f3(0.f, 0.f, 0.f);
    int cnt = 0;
    const float4* img = hdr + (size_t)b * W * H;
    for (int sy = sy0; sy < sy1; ++sy) {
        for (int sx = sx0; sx < sx1; ++sx) {
            float4 v = img[(size_t)sy * W + sx];
            acc = acc + f3(v.x, v.y, v.z);
            ++cnt;
        }
    }
    acc = acc * (1.f / fmaxf((float)cnt, 1.f));
    float lum = 0.2126f * acc.x + 0.7152f * acc.y + 0.0722f * acc.z;
    float w = clamp01((lum - thr) / fmaxf(thr_w, 0.05f));
    float3 res = acc * (w * w);
    out_q[((size_t)b * bh + y) * bw + x] = make_float4(res.x, res.y, res.z, 0.f);
}

template <int kVert>
__global__ void bloom_blur_kernel(const float4* src, float4* dst, int bw, int bh) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= bw || y >= bh) return;
    const int b = blockIdx.z;
    const float4* img = src + (size_t)b * bw * bh;
    constexpr float kW[5] = {0.227027f, 0.1945946f, 0.1216216f, 0.054054f, 0.016216f};
    float4 c0 = img[(size_t)y * bw + x];
    float3 acc = f3(c0.x, c0.y, c0.z) * kW[0];
    #pragma unroll
    for (int k = 1; k <= 4; ++k) {
        int x1 = kVert ? x : min(bw - 1, x + k), y1 = kVert ? min(bh - 1, y + k) : y;
        int x2 = kVert ? x : max(0, x - k),      y2 = kVert ? max(0, y - k) : y;
        float4 a = img[(size_t)y1 * bw + x1], bb = img[(size_t)y2 * bw + x2];
        acc = acc + f3(a.x + bb.x, a.y + bb.y, a.z + bb.z) * kW[k];
    }
    dst[((size_t)b * bh + y) * bw + x] = make_float4(acc.x, acc.y, acc.z, 0.f);
}

/* ---- Stage 2b: Isolated Full-Res Post-Process (12-Tap Depth SSAO + Bloom + Valve Tonemap + 32^3 LUT + HUD) ---- */
__global__ void post_process_kernel(RenderParams P, int item_offset, const float4* hdr, const float4* bloom_q,
                                    const float4* frame_meta, int bw, int bh, uint8_t* rgb_out) {
    const int px = blockIdx.x * blockDim.x + threadIdx.x;
    const int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= P.W || py >= P.H) return;
    const int b = blockIdx.z;
    const int item = item_offset + b;
    const float4* img = hdr + (size_t)b * P.W * P.H;
    const float4 h0 = img[(size_t)py * P.W + px];
    float3 col = f3(h0.x, h0.y, h0.z);
    const float wdep = h0.w;

    /* 1. Symmetric Horizon-Pair Depth SSAO (6 opposing pairs = 12 taps; 0.00 occlusion on any flat plane!) */
    if (P.ssao_strength > 0.001f && wdep > 0.5f && wdep < 6000.f) {
        const float focal_px = 0.5f * (float)P.W / tanf(P.fov_deg * 0.5f * 0.017453292f);
        const float r_px = fminf(fmaxf(P.ssao_radius * focal_px / wdep, 2.f), 24.f);
        const float ang0 = fmodf((float)(px * 73 + py * 151), 180.f) * 0.017453292f;
        const float max_dz = P.ssao_radius * 1.25f;
        float occ = 0.f;
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            float rad = ((float)(i & 1) * 0.45f + 0.55f) * r_px;
            float ang = ang0 + (float)i * 0.52359878f; /* 30 deg steps across 180 deg */
            int ox = __float2int_rn(cosf(ang) * rad);
            int oy = __float2int_rn(sinf(ang) * rad);
            int x1 = min(P.W - 1, max(0, px + ox)), y1 = min(P.H - 1, max(0, py + oy));
            int x2 = min(P.W - 1, max(0, px - ox)), y2 = min(P.H - 1, max(0, py - oy));
            float d1 = img[(size_t)y1 * P.W + x1].w;
            float d2 = img[(size_t)y2 * P.W + x2].w;
            if (d1 > 0.5f && d2 > 0.5f) {
                float dz1 = wdep - d1, dz2 = wdep - d2;
                /* Reject foreground silhouette discontinuities where one side jumps > max_dz */
                if (fabsf(dz1) < max_dz && fabsf(dz2) < max_dz) {
                    /* Linear plane curvature: 0 on any tilted floor/wall, positive ONLY in concave corners! */
                    float curv = 0.5f * (dz1 + dz2);
                    if (curv > 0.6f) {
                        occ += clamp01((curv - 0.6f) / (P.ssao_radius * 0.55f));
                    }
                }
            }
        }
        col = col * (1.f - P.ssao_strength * (occ * (1.f / 6.f)));
    }

    /* 2. Quarter-res bilinear HDR bloom sample */
    float3 bl = f3(0.f, 0.f, 0.f);
    float bl_add = 0.f, bl_scr = 0.f;
    if (P.bloom_scale > 0.001f && bloom_q) {
        const float4* bimg = bloom_q + (size_t)b * bw * bh;
        float fx = ((float)px + 0.5f) * ((float)bw / (float)P.W) - 0.5f;
        float fy = ((float)py + 0.5f) * ((float)bh / (float)P.H) - 0.5f;
        int x0 = min(bw - 1, max(0, (int)floorf(fx))), y0 = min(bh - 1, max(0, (int)floorf(fy)));
        int x1 = min(bw - 1, x0 + 1), y1 = min(bh - 1, y0 + 1);
        float tx = clamp01(fx - (float)x0), ty = clamp01(fy - (float)y0);
        float4 q00 = bimg[(size_t)y0 * bw + x0], q10 = bimg[(size_t)y0 * bw + x1];
        float4 q01 = bimg[(size_t)y1 * bw + x0], q11 = bimg[(size_t)y1 * bw + x1];
        float3 r0 = lerp3(f3(q00.x, q00.y, q00.z), f3(q10.x, q10.y, q10.z), tx);
        float3 r1 = lerp3(f3(q01.x, q01.y, q01.z), f3(q11.x, q11.y, q11.z), tx);
        bl = lerp3(r0, r1, ty);
        bl_add = (P.has_vprof ? c_vprof.bloom_add_strength : 0.0f) * P.bloom_scale;
        bl_scr = (P.has_vprof ? c_vprof.bloom_screen_strength : 0.12f) * P.bloom_scale;
        col = col + bl * bl_add;
    }

    /* 3. Valve tonemap -> screen bloom -> exact sRGB -> 32^3 3D LUT -> flash -> gamma */
    float3 disp = (P.use_vpost_tonemap && P.has_vprof && c_vprof.has_tonemap)
        ? valve_filmic_params(col, c_vprof.tm_A, c_vprof.tm_B, c_vprof.tm_C,
                              c_vprof.tm_D, c_vprof.tm_E, c_vprof.tm_F, c_vprof.tm_W)
        : valve_filmic(col);
    if (bl_scr > 0.0005f) {
        float3 bs = f3(clamp01(bl.x * bl_scr), clamp01(bl.y * bl_scr), clamp01(bl.z * bl_scr));
        disp = f3(1.f - (1.f - disp.x) * (1.f - bs.x),
                  1.f - (1.f - disp.y) * (1.f - bs.y),
                  1.f - (1.f - disp.z) * (1.f - bs.z));
    }
    float3 sr = f3(srgb_oetf(clamp01(disp.x)), srgb_oetf(clamp01(disp.y)), srgb_oetf(clamp01(disp.z)));
    if (P.lut3d && P.lut_strength > 0.001f) {
        constexpr float kS = 31.0f / 32.0f, kO = 0.5f / 32.0f;
        float4 g = tex3D<float4>(P.lut3d, sr.x * kS + kO, sr.y * kS + kO, sr.z * kS + kO);
        sr = lerp3(sr, f3(g.x, g.y, g.z), P.lut_strength);
    }
    const float4 fm = frame_meta[b];
    if (fm.x > 0.f) sr = lerp3(sr, f3(1.f, 1.f, 1.f), fm.x);
    if (fabsf(P.gamma_pow - 1.f) > 0.002f) {
        sr = f3(__powf(fmaxf(sr.x, 0.f), P.gamma_pow), __powf(fmaxf(sr.y, 0.f), P.gamma_pow), __powf(fmaxf(sr.z, 0.f), P.gamma_pow));
    }
    uint8_t R = (uint8_t)__float2int_rn(clamp01(sr.x) * 255.0f);
    uint8_t G = (uint8_t)__float2int_rn(clamp01(sr.y) * 255.0f);
    uint8_t B = (uint8_t)__float2int_rn(clamp01(sr.z) * 255.0f);

    if (P.viewmodel && fm.y > 0.5f) {
        const float rx = px + 0.5f - 0.5f * P.W, ry = py + 0.5f - 0.5f * P.H;
        const float edge = 0.5f * P.H - 1.f;
        const float k = clamp01((sqrtf(rx * rx + ry * ry) - edge) * (1.f / 1.5f) + 0.5f);
        float keep = 1.f - k;
        if (px == P.W / 2 || py == P.H / 2) keep = 0.f;
        R = (uint8_t)lrintf(R * keep); G = (uint8_t)lrintf(G * keep); B = (uint8_t)lrintf(B * keep);
    }
    if (fm.z > 0.5f) {
        const int th = P.H >= 300 ? 2 : 1;
        const int L = max(2, P.H / 36), gap = max(1, P.H / 100);
        const int dx = px - P.W / 2, dy = py - P.H / 2;
        const int lo = -(th / 2), hi = lo + th - 1;
        const int adx = abs(dx), ady = abs(dy);
        bool arm_h = dy >= lo && dy <= hi && adx >= gap && adx < gap + L;
        bool arm_v = dx >= lo && dx <= hi && ady >= gap && ady < gap + L;
        if (arm_h || arm_v) { R = 60; G = 250; B = 60; }
        if (fm.w > 0.f && adx == ady && adx >= gap + 1 && adx <= gap + L + 1) { R = 255; G = 40; B = 40; }
    }

    const size_t pix = ((size_t)item * P.H + py) * P.W + px;
    uint8_t* dst = rgb_out + pix * 3;
    dst[0] = R; dst[1] = G; dst[2] = B;
}

/* ------------------------------------------------------------------------------------------ */
/* Host side                                                                                    */
/* ------------------------------------------------------------------------------------------ */
/* Entity colors are artist sRGB (0..1 or 0..255) -> linear. */
float3 host_color_linear(const float* c, float3 fallback_srgb) {
    float3 v = f3(c[0], c[1], c[2]);
    float m = fmaxf(v.x, fmaxf(v.y, v.z));
    if (!(m > 0.f) || !isfinite(m)) v = fallback_srgb;
    else if (m > 2.f) v = v * (1.f / 255.f);
    return f3(srgb_eotf(clamp01(v.x)), srgb_eotf(clamp01(v.y)), srgb_eotf(clamp01(v.z)));
}

static cudaTextureObject_t g_lut3d_tex = 0;
static cudaArray_t         g_lut3d_arr = nullptr;
static bool                g_vprof_loaded = false;
static CS2MapVisualProfile g_vprof_host{};

struct PostScratch {
    float4* hdr = nullptr;       size_t hdr_cap = 0;
    float4* bl_a = nullptr;      float4* bl_b = nullptr; size_t bl_cap = 0;
    float4* meta = nullptr;      size_t meta_cap = 0;
    int ensure(size_t npix, size_t nbl, size_t nmeta) {
        if (npix > hdr_cap) {
            if (hdr) cudaFree(hdr);
            if (cudaMalloc(&hdr, npix * sizeof(float4)) != cudaSuccess) { hdr = nullptr; hdr_cap = 0; return -1; }
            hdr_cap = npix;
        }
        if (nbl > bl_cap) {
            if (bl_a) cudaFree(bl_a); if (bl_b) cudaFree(bl_b);
            if (cudaMalloc(&bl_a, nbl * sizeof(float4)) != cudaSuccess ||
                cudaMalloc(&bl_b, nbl * sizeof(float4)) != cudaSuccess) { bl_cap = 0; return -1; }
            bl_cap = nbl;
        }
        if (nmeta > meta_cap) {
            if (meta) cudaFree(meta);
            if (cudaMalloc(&meta, nmeta * sizeof(float4)) != cudaSuccess) { meta = nullptr; meta_cap = 0; return -1; }
            meta_cap = nmeta;
        }
        return 0;
    }
};
static PostScratch g_post;
static cs2_skel::SkelRuntime g_skel;
static int g_num_decals_host = 0;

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
    P.skel_active = (cfg->continuous_skinning && g_skel.loaded && P.use_models) ? 1 : 0;
    return 0;
}

int launch(const RenderParams& P_in, const CS2EnvState* envs, const CS2Camera* cams, int n,
           uint8_t* rgb, uint16_t* depth, cudaStream_t stream) {
    RenderParams P = P_in;
    dim3 block(kBlockX, kBlockY, 1);
    const bool use_post = (P.ssao_strength > 0.001f || P.bloom_scale > 0.001f);
    const bool use_skel = (P.skel_active && envs != nullptr);
    const bool is_fast = (!use_post && !use_skel && !P.use_local_lights && !P.use_vpost_tonemap &&
                          P.lut_strength <= 0.001f && P.contact_ao <= 0.001f &&
                          P.weapon_skin == 0 && P.glove_skin == 0 && g_num_decals_host == 0 &&
                          fabsf(P.gamma_pow - 1.f) <= 0.002f);
    if (!use_post && !use_skel) {
        const int max_z = 65535;
        for (int off = 0; off < n; off += max_z) {
            int cnt = n - off < max_z ? n - off : max_z;
            dim3 grid((P.W + kBlockX - 1) / kBlockX, (P.H + kBlockY - 1) / kBlockY, cnt);
            if (P.aa >= 2) {
                if (is_fast) render_kernel<2, false, true><<<grid, block, 0, stream>>>(P, envs, cams, off, rgb, depth, nullptr, nullptr);
                else render_kernel<2, false, false><<<grid, block, 0, stream>>>(P, envs, cams, off, rgb, depth, nullptr, nullptr);
            } else {
                if (is_fast) render_kernel<1, false, true><<<grid, block, 0, stream>>>(P, envs, cams, off, rgb, depth, nullptr, nullptr);
                else render_kernel<1, false, false><<<grid, block, 0, stream>>>(P, envs, cams, off, rgb, depth, nullptr, nullptr);
            }
        }
        return (int)cudaGetLastError();
    }
    /* Isolated multi-pass HDR + Bloom + Depth-SSAO + Continuous GPU Skinning (chunked to keep scratch bounded) */
    const int bw = max(P.W / 4, 8), bh = max(P.H / 4, 8);
    const size_t px = (size_t)P.W * (size_t)P.H;
    int chunk = max(1, min(n, (int)(32 * 1280ULL * 720ULL / max(px, (size_t)1))));
    if (use_skel) chunk = min(chunk, 8); /* <= 80 live skinned player BVHs in flight (~210 MB) */
    if (use_post && g_post.ensure((size_t)chunk * px, (size_t)chunk * bw * bh, (size_t)chunk) != 0) return -1;
    const float bl_thr = g_vprof_loaded ? g_vprof_host.bloom_threshold : 1.1f;
    const float bl_tw  = g_vprof_loaded ? g_vprof_host.bloom_threshold_width : 1.5f;
    for (int off = 0; off < n; off += chunk) {
        int cnt = min(chunk, n - off);
        if (use_skel) {
            if (cs2_skel::run_skinning_chunk(g_skel, envs, off, cnt, stream) != 0) return -1;
            P.skel_nodes = (const float4*)g_skel.d_nodes;
            P.skel_tris  = (const float4*)g_skel.d_tris;
            P.skel_attrs = g_skel.d_attrs;
            P.skel_pout  = g_skel.d_pout;
        }
        dim3 grid((P.W + kBlockX - 1) / kBlockX, (P.H + kBlockY - 1) / kBlockY, cnt);
        if (use_post) {
            if (P.aa >= 2) render_kernel<2, true, false><<<grid, block, 0, stream>>>(P, envs, cams, off, rgb, depth, g_post.hdr, g_post.meta);
            else render_kernel<1, true, false><<<grid, block, 0, stream>>>(P, envs, cams, off, rgb, depth, g_post.hdr, g_post.meta);
            if (P.bloom_scale > 0.001f) {
                dim3 bgrid((bw + kBlockX - 1) / kBlockX, (bh + kBlockY - 1) / kBlockY, cnt);
                bloom_extract_kernel<<<bgrid, block, 0, stream>>>(g_post.hdr, g_post.bl_a, P.W, P.H, bw, bh, bl_thr, bl_tw);
                bloom_blur_kernel<0><<<bgrid, block, 0, stream>>>(g_post.bl_a, g_post.bl_b, bw, bh);
                bloom_blur_kernel<1><<<bgrid, block, 0, stream>>>(g_post.bl_b, g_post.bl_a, bw, bh);
            }
            post_process_kernel<<<grid, block, 0, stream>>>(P, off, g_post.hdr, P.bloom_scale > 0.001f ? g_post.bl_a : nullptr,
                                                            g_post.meta, bw, bh, rgb);
        } else {
            if (P.aa >= 2) render_kernel<2, false, false><<<grid, block, 0, stream>>>(P, envs, cams, off, rgb, depth, nullptr, nullptr);
            else render_kernel<1, false, false><<<grid, block, 0, stream>>>(P, envs, cams, off, rgb, depth, nullptr, nullptr);
        }
    }
    return (int)cudaGetLastError();
}

/* ---- host mip chain: box filter in LINEAR light, exact sRGB transfer; alpha = linear coverage average
 *      (the hashed alpha test consumes it as a probability) ---- */
struct SrgbLut {
    float to_lin[256];
    SrgbLut() { for (int i = 0; i < 256; ++i) to_lin[i] = srgb_eotf(i / 255.f); }
};
const SrgbLut& srgb_lut() { static const SrgbLut l; return l; }
inline uint8_t lin_to_srgb8(float l) { return (uint8_t)lrintf(clamp01(srgb_oetf(clamp01(l))) * 255.f); }

/* src n x n -> dst m x m (m = max(1, n/2)); each dst texel averages its exact source footprint, so odd
 * and non-power-of-two sizes are handled. */
void downsample_linear(const uint8_t* src, int n, uint8_t* dst, int m) {
    const SrgbLut& L = srgb_lut();
    for (int y = 0; y < m; ++y) {
        int y0 = (int)((int64_t)y * n / m), y1 = std::max(y0 + 1, (int)((int64_t)(y + 1) * n / m));
        for (int x = 0; x < m; ++x) {
            int x0 = (int)((int64_t)x * n / m), x1 = std::max(x0 + 1, (int)((int64_t)(x + 1) * n / m));
            float acc[3] = {0.f, 0.f, 0.f}, a = 0.f;
            for (int yy = y0; yy < y1; ++yy)
                for (int xx = x0; xx < x1; ++xx) {
                    const uint8_t* p = src + ((size_t)yy * n + xx) * 4;
                    acc[0] += L.to_lin[p[0]]; acc[1] += L.to_lin[p[1]]; acc[2] += L.to_lin[p[2]];
                    a += p[3];
                }
            float inv = 1.f / (float)((y1 - y0) * (x1 - x0));
            uint8_t* o = dst + ((size_t)y * m + x) * 4;
            o[0] = lin_to_srgb8(acc[0] * inv); o[1] = lin_to_srgb8(acc[1] * inv); o[2] = lin_to_srgb8(acc[2] * inv);
            o[3] = (uint8_t)lrintf(fminf(a * inv, 255.f));
        }
    }
}

/* Same footprint box filter on raw 8-bit channels (V3 PBR layers: normal xy, roughness, metallic). */
void downsample_raw(const uint8_t* src, int n, uint8_t* dst, int m) {
    for (int y = 0; y < m; ++y) {
        int y0 = (int)((int64_t)y * n / m), y1 = std::max(y0 + 1, (int)((int64_t)(y + 1) * n / m));
        for (int x = 0; x < m; ++x) {
            int x0 = (int)((int64_t)x * n / m), x1 = std::max(x0 + 1, (int)((int64_t)(x + 1) * n / m));
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            for (int yy = y0; yy < y1; ++yy)
                for (int xx = x0; xx < x1; ++xx)
                    for (int c = 0; c < 4; ++c) acc[c] += src[((size_t)yy * n + xx) * 4 + c];
            float inv = 1.f / (float)((y1 - y0) * (x1 - x0));
            for (int c = 0; c < 4; ++c) dst[((size_t)y * m + x) * 4 + c] = (uint8_t)lrintf(fminf(acc[c] * inv, 255.f));
        }
    }
}

/* Layered RGBA8 texture with a full host-built mip chain: srgb = 1 -> sRGB albedo (linear-light box filter,
 * hardware decode); srgb = 0 -> plain linear data (raw box filter, no decode). */
int create_layered_mipmapped(const uint8_t* host_rgba, int num_layers, int tex_size, bool srgb,
                             uint64_t* out_tex_obj, void** out_array) {
    if (!host_rgba || num_layers <= 0 || tex_size <= 0 || !out_tex_obj || !out_array) return -1;
    int levels = 1;
    while ((tex_size >> (levels - 1)) > 1) ++levels;   /* full chain down to 1x1 (floor halving) */

    cudaChannelFormatDesc fmt = cudaCreateChannelDesc<uchar4>();
    cudaMipmappedArray_t mip = nullptr;
    cudaError_t e = cudaMallocMipmappedArray(&mip, &fmt, make_cudaExtent(tex_size, tex_size, num_layers),
                                             levels, cudaArrayLayered);
    if (e != cudaSuccess) return (int)e;

    /* build every level on the host in parallel over layers */
    std::vector<int> dims(levels);
    std::vector<size_t> lvl_off(levels);
    size_t total = 0;
    for (int lv = 0; lv < levels; ++lv) {
        dims[lv] = std::max(1, tex_size >> lv);
        lvl_off[lv] = total;
        total += (size_t)dims[lv] * dims[lv] * 4 * num_layers;
    }
    std::vector<uint8_t> buf;
    try { buf.resize(total); } catch (...) { cudaFreeMipmappedArray(mip); return -1; }
    memcpy(buf.data(), host_rgba, (size_t)tex_size * tex_size * 4 * num_layers);
    auto work = [&](int l0, int l1) {
        for (int l = l0; l < l1; ++l) {
            for (int lv = 1; lv < levels; ++lv) {
                int n = dims[lv - 1], m = dims[lv];
                const uint8_t* src = buf.data() + lvl_off[lv - 1] + (size_t)l * n * n * 4;
                uint8_t* dst = buf.data() + lvl_off[lv] + (size_t)l * m * m * 4;
                if (srgb) downsample_linear(src, n, dst, m);
                else downsample_raw(src, n, dst, m);
            }
        }
    };
    unsigned nt = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    nt = std::min<unsigned>(nt, (unsigned)num_layers);
    {
        std::vector<std::thread> th;
        int per = (num_layers + (int)nt - 1) / (int)nt;
        for (unsigned t = 1; t < nt; ++t) {
            int a = (int)t * per, b = std::min(num_layers, a + per);
            if (a < b) th.emplace_back(work, a, b);
        }
        work(0, std::min(num_layers, per));
        for (auto& t : th) t.join();
    }
    for (int lv = 0; lv < levels && e == cudaSuccess; ++lv) {
        cudaArray_t level = nullptr;
        if ((e = cudaGetMipmappedArrayLevel(&level, mip, lv)) != cudaSuccess) break;
        int n = dims[lv];
        cudaMemcpy3DParms cp;
        memset(&cp, 0, sizeof(cp));
        cp.srcPtr = make_cudaPitchedPtr(buf.data() + lvl_off[lv], (size_t)n * 4, n, n);
        cp.dstArray = level;
        cp.extent = make_cudaExtent(n, n, num_layers);
        cp.kind = cudaMemcpyHostToDevice;
        e = cudaMemcpy3D(&cp);
    }
    if (e != cudaSuccess) { cudaFreeMipmappedArray(mip); return (int)e; }

    cudaResourceDesc rd;
    memset(&rd, 0, sizeof(rd));
    rd.resType = cudaResourceTypeMipmappedArray;
    rd.res.mipmap.mipmap = mip;
    cudaTextureDesc td;
    memset(&td, 0, sizeof(td));
    td.addressMode[0] = cudaAddressModeWrap;
    td.addressMode[1] = cudaAddressModeWrap;
    td.filterMode = cudaFilterModeLinear;
    td.mipmapFilterMode = cudaFilterModeLinear;
    td.maxMipmapLevelClamp = (float)(levels - 1);
    td.readMode = cudaReadModeNormalizedFloat;
    td.normalizedCoords = 1;
    td.sRGB = srgb ? 1 : 0;   /* sRGB: hardware sRGB -> linear decode before filtering */
    cudaTextureObject_t tex = 0;
    if ((e = cudaCreateTextureObject(&tex, &rd, &td, nullptr)) != cudaSuccess) { cudaFreeMipmappedArray(mip); return (int)e; }
    *out_tex_obj = (uint64_t)tex;
    *out_array = (void*)mip;
    return 0;
}

}  // namespace

/* ============================================================================================ */
/* Public API                                                                                   */
/* ============================================================================================ */
extern "C" int cs2_render_batch_gpu(const CS2EnvState* d_envs, int num_envs, const CS2Map* dev_map,
                                    const CS2RenderConfig* cfg, uint8_t* d_rgb_out, uint16_t* d_depth_out,
                                    cudaStream_t stream) {
    if (!d_envs || num_envs <= 0 || !d_rgb_out) return -1;
    RenderParams P;
    if (build_params(dev_map, cfg, P)) return -1;
    return launch(P, d_envs, nullptr, num_envs, d_rgb_out, cfg->output_depth ? d_depth_out : nullptr, stream);
}

extern "C" int cs2_render_cameras_gpu(const CS2Camera* d_cams, int num_cams, const CS2EnvState* d_env_optional,
                                      const CS2Map* dev_map, const CS2RenderConfig* cfg, uint8_t* d_rgb_out,
                                      uint16_t* d_depth_out, cudaStream_t stream) {
    if (!d_cams || num_cams <= 0 || !d_rgb_out) return -1;
    RenderParams P;
    if (build_params(dev_map, cfg, P)) return -1;
    if (!d_env_optional) P.players = 0;
    return launch(P, d_env_optional, d_cams, num_cams, d_rgb_out, cfg->output_depth ? d_depth_out : nullptr, stream);
}

extern "C" void cs2_render_clear_skeleton(void) { g_skel.clear(); }

extern "C" int cs2_render_load_skeleton(const char* skel_bin_path) {
    return cs2_skel::load_bin(g_skel, skel_bin_path);
}

extern "C" int cs2_render_set_decals(const CS2Decal* decals, int count) {
    int n = (decals && count > 0) ? (count < kMaxDecals ? count : kMaxDecals) : 0;
    if (n > 0) {
        cudaError_t e = cudaMemcpyToSymbol(c_decals, decals, (size_t)n * sizeof(CS2Decal));
        if (e != cudaSuccess) return (int)e;
    }
    g_num_decals_host = n;
    return (int)cudaMemcpyToSymbol(c_num_decals, &n, sizeof(int));
}

extern "C" void cs2_render_clear_visual_profile(void) {
    g_vprof_loaded = false;
    memset(&g_vprof_host, 0, sizeof(g_vprof_host));
}

extern "C" int cs2_render_load_visual_profile(const char* vprof_bin_path) {
    cs2_render_clear_visual_profile();
    if (!vprof_bin_path || !*vprof_bin_path) return -1;
    FILE* f = fopen(vprof_bin_path, "rb");
    if (!f) return -1;
    CS2MapVisualProfile vp{};
    size_t nr = fread(&vp, 1, sizeof(vp), f);
    fclose(f);
    if (nr != sizeof(vp) || vp.magic != 0x50563243u || vp.version != 1u) return -1;
    cudaError_t e = cudaMemcpyToSymbol(c_vprof, &vp, sizeof(vp));
    if (e != cudaSuccess) return (int)e;
    g_vprof_host = vp;
    g_vprof_loaded = true;
    return 0;
}

extern "C" void cs2_render_clear_lut32(void) {
    if (g_lut3d_tex) { cudaDestroyTextureObject(g_lut3d_tex); g_lut3d_tex = 0; }
    if (g_lut3d_arr) { cudaFreeArray(g_lut3d_arr); g_lut3d_arr = nullptr; }
}

extern "C" int cs2_render_load_lut32(const char* lut32_bin_path) {
    cs2_render_clear_lut32();
    if (!lut32_bin_path || !*lut32_bin_path) return -1;
    FILE* f = fopen(lut32_bin_path, "rb");
    if (!f) return -1;
    std::vector<uint8_t> buf(32 * 32 * 32 * 4);
    size_t nr = fread(buf.data(), 1, buf.size(), f);
    fclose(f);
    if (nr != buf.size()) return -1;
    cudaChannelFormatDesc ch = cudaCreateChannelDesc<uchar4>();
    cudaExtent ext = make_cudaExtent(32, 32, 32);
    cudaError_t e = cudaMalloc3DArray(&g_lut3d_arr, &ch, ext);
    if (e != cudaSuccess) { g_lut3d_arr = nullptr; return (int)e; }
    cudaMemcpy3DParms cp{};
    cp.srcPtr = make_cudaPitchedPtr(buf.data(), 32 * 4, 32, 32);
    cp.dstArray = g_lut3d_arr;
    cp.extent = ext;
    cp.kind = cudaMemcpyHostToDevice;
    e = cudaMemcpy3D(&cp);
    if (e != cudaSuccess) { cs2_render_clear_lut32(); return (int)e; }
    cudaResourceDesc rd{};
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = g_lut3d_arr;
    cudaTextureDesc td{};
    td.addressMode[0] = td.addressMode[1] = td.addressMode[2] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModeLinear;
    td.readMode = cudaReadModeNormalizedFloat;
    td.normalizedCoords = 1;
    e = cudaCreateTextureObject(&g_lut3d_tex, &rd, &td, nullptr);
    if (e != cudaSuccess) { cs2_render_clear_lut32(); return (int)e; }
    return 0;
}

extern "C" int cs2_render_create_texture_array(const uint8_t* host_rgba, int num_layers, int tex_size,
                                               uint64_t* out_tex_obj, void** out_array) {
    return create_layered_mipmapped(host_rgba, num_layers, tex_size, true, out_tex_obj, out_array);
}

extern "C" int cs2_render_create_linear_texture_array(const uint8_t* host_rgba, int num_layers, int tex_size,
                                                      uint64_t* out_tex_obj, void** out_array) {
    return create_layered_mipmapped(host_rgba, num_layers, tex_size, false, out_tex_obj, out_array);
}

extern "C" int cs2_render_create_sky_texture(const uint16_t* host_rgba16f, int w, int h,
                                             uint64_t* out_tex_obj, void** out_array) {
    if (!host_rgba16f || w <= 0 || h <= 0 || !out_tex_obj || !out_array) return -1;
    *out_tex_obj = 0; *out_array = nullptr;
    cudaChannelFormatDesc ch = cudaCreateChannelDescHalf4();
    cudaArray_t arr = nullptr;
    cudaError_t e = cudaMallocArray(&arr, &ch, w, h);
    if (e == cudaSuccess) e = cudaMemcpy2DToArray(arr, 0, 0, host_rgba16f, (size_t)w * 8, (size_t)w * 8, h, cudaMemcpyHostToDevice);
    cudaTextureObject_t tex = 0;
    if (e == cudaSuccess) {
        cudaResourceDesc rd;
        memset(&rd, 0, sizeof(rd));
        rd.resType = cudaResourceTypeArray;
        rd.res.array.array = arr;
        cudaTextureDesc td;
        memset(&td, 0, sizeof(td));
        td.addressMode[0] = cudaAddressModeWrap;    /* azimuth */
        td.addressMode[1] = cudaAddressModeClamp;   /* zenith .. nadir */
        td.filterMode = cudaFilterModeLinear;
        td.readMode = cudaReadModeElementType;
        td.normalizedCoords = 1;
        e = cudaCreateTextureObject(&tex, &rd, &td, nullptr);
    }
    if (e != cudaSuccess) { if (arr) cudaFreeArray(arr); return (int)e; }
    *out_tex_obj = (uint64_t)tex;
    *out_array = arr;
    return 0;
}

extern "C" void cs2_render_destroy_texture_array(uint64_t tex_obj, void* array) {
    if (tex_obj) cudaDestroyTextureObject((cudaTextureObject_t)tex_obj);
    if (array) cudaFreeMipmappedArray((cudaMipmappedArray_t)array);
}

extern "C" int cs2_render_create_lightmaps(const uint16_t* host_irr_rgba16f, const uint8_t* host_shd_rgba8, int lm_size,
                                           uint64_t* out_irr_obj, void** out_irr_array,
                                           uint64_t* out_shd_obj, void** out_shd_array) {
    if (!host_irr_rgba16f || !host_shd_rgba8 || lm_size <= 0 || !out_irr_obj || !out_irr_array || !out_shd_obj || !out_shd_array)
        return -1;
    *out_irr_obj = *out_shd_obj = 0; *out_irr_array = *out_shd_array = nullptr;
    cudaChannelFormatDesc fi = cudaCreateChannelDescHalf4();
    cudaChannelFormatDesc fs = cudaCreateChannelDesc<uchar4>();
    cudaArray_t ai = nullptr, as = nullptr;
    cudaError_t e = cudaMallocArray(&ai, &fi, lm_size, lm_size);
    if (e == cudaSuccess) e = cudaMallocArray(&as, &fs, lm_size, lm_size);
    if (e == cudaSuccess) e = cudaMemcpy2DToArray(ai, 0, 0, host_irr_rgba16f, (size_t)lm_size * 8, (size_t)lm_size * 8, lm_size, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMemcpy2DToArray(as, 0, 0, host_shd_rgba8, (size_t)lm_size * 4, (size_t)lm_size * 4, lm_size, cudaMemcpyHostToDevice);
    cudaTextureObject_t ti = 0, ts = 0;
    for (int k = 0; k < 2 && e == cudaSuccess; ++k) {
        cudaResourceDesc rd;
        memset(&rd, 0, sizeof(rd));
        rd.resType = cudaResourceTypeArray;
        rd.res.array.array = k == 0 ? ai : as;
        cudaTextureDesc td;
        memset(&td, 0, sizeof(td));
        td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
        td.filterMode = cudaFilterModeLinear;
        td.readMode = k == 0 ? cudaReadModeElementType : cudaReadModeNormalizedFloat;  /* half -> float; mask 0..1 */
        td.normalizedCoords = 1;
        e = cudaCreateTextureObject(k == 0 ? &ti : &ts, &rd, &td, nullptr);
    }
    if (e != cudaSuccess) {
        if (ti) cudaDestroyTextureObject(ti);
        if (ts) cudaDestroyTextureObject(ts);
        if (ai) cudaFreeArray(ai);
        if (as) cudaFreeArray(as);
        return (int)e;
    }
    *out_irr_obj = (uint64_t)ti; *out_irr_array = ai;
    *out_shd_obj = (uint64_t)ts; *out_shd_array = as;
    return 0;
}

extern "C" void cs2_render_destroy_lightmaps(uint64_t irr_obj, void* irr_array, uint64_t shd_obj, void* shd_array) {
    if (irr_obj) cudaDestroyTextureObject((cudaTextureObject_t)irr_obj);
    if (shd_obj) cudaDestroyTextureObject((cudaTextureObject_t)shd_obj);
    if (irr_array) cudaFreeArray((cudaArray_t)irr_array);
    if (shd_array) cudaFreeArray((cudaArray_t)shd_array);
}

extern "C" int cs2_save_rgb_png(const char* path, const uint8_t* rgb, int w, int h) {
    if (!path || !rgb || w <= 0 || h <= 0) return -1;
    return stbi_write_png(path, w, h, 3, rgb, w * 3) ? 0 : -1;
}

extern "C" int cs2_save_contact_sheet_png(const char* path, const uint8_t* batch_rgb, int n, int w, int h, int cols) {
    if (!path || !batch_rgb || n <= 0 || w <= 0 || h <= 0) return -1;
    if (cols <= 0) cols = 1;
    if (cols > n) cols = n;
    const int rows = (n + cols - 1) / cols;
    const int SW = cols * w, SH = rows * h;
    uint8_t* sheet = (uint8_t*)malloc((size_t)SW * SH * 3);
    if (!sheet) return -1;
    memset(sheet, 24, (size_t)SW * SH * 3);
    for (int i = 0; i < n; ++i) {
        int r = i / cols, c = i % cols;
        for (int y = 0; y < h; ++y)
            memcpy(sheet + (((size_t)(r * h + y) * SW) + (size_t)c * w) * 3,
                   batch_rgb + (((size_t)i * h + y) * w) * 3, (size_t)w * 3);
    }
    int rc = cs2_save_rgb_png(path, sheet, SW, SH);
    free(sheet);
    return rc;
}
