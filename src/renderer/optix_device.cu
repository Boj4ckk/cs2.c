#include <optix.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include "renderer/optix.h"

extern "C" {
__constant__ CS2OptixLaunchParams params;
}

static __forceinline__ __device__ float3 f3(float x, float y, float z) { return make_float3(x, y, z); }
static __forceinline__ __device__ float3 operator+(float3 a, float3 b) { return f3(a.x + b.x, a.y + b.y, a.z + b.z); }
static __forceinline__ __device__ float3 operator-(float3 a, float3 b) { return f3(a.x - b.x, a.y - b.y, a.z - b.z); }
static __forceinline__ __device__ float3 operator*(float3 a, float s) { return f3(a.x * s, a.y * s, a.z * s); }
static __forceinline__ __device__ float  dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static __forceinline__ __device__ float3 cross3(float3 a, float3 b) {
    return f3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static __forceinline__ __device__ float3 norm3(float3 v) {
    float l = sqrtf(dot3(v, v));
    return l > 1e-12f ? v * (1.f / l) : f3(0.f, 0.f, 1.f);
}
static __forceinline__ __device__ float3 safe_inv(float3 d) {
    return f3(fabsf(d.x) > 1e-12f ? 1.f / d.x : 1e12f,
              fabsf(d.y) > 1e-12f ? 1.f / d.y : 1e12f,
              fabsf(d.z) > 1e-12f ? 1.f / d.z : 1e12f);
}
static __forceinline__ __device__ float slab(float3 bmin, float3 bmax, float3 o, float3 inv, float tmin, float tmax) {
    float x0 = (bmin.x - o.x) * inv.x, x1 = (bmax.x - o.x) * inv.x;
    float y0 = (bmin.y - o.y) * inv.y, y1 = (bmax.y - o.y) * inv.y;
    float z0 = (bmin.z - o.z) * inv.z, z1 = (bmax.z - o.z) * inv.z;
    float lo = fmaxf(fmaxf(fminf(x0, x1), fminf(y0, y1)), fmaxf(fminf(z0, z1), tmin));
    float hi = fminf(fminf(fmaxf(x0, x1), fmaxf(y0, y1)), fminf(fmaxf(z0, z1), tmax));
    return hi >= lo ? lo : 1e30f;
}
static __forceinline__ __device__ void frame_local(float3 org, float3 f, float3 l, float3 u,
                                                   float3 o, float3 d, float3& lo, float3& ld) {
    float3 p = o - org;
    lo = f3(dot3(p, f), dot3(p, l), dot3(p, u));
    ld = f3(dot3(d, f), dot3(d, l), dot3(d, u));
}
static __forceinline__ __device__ void body_local(const CS2OptixPlayer& X, float3 o, float3 d, float3& lo, float3& ld) {
    float3 p = o - X.pos;
    float iz = 1.f / X.zs;
    lo = f3(p.x * X.cy + p.y * X.sy, -p.x * X.sy + p.y * X.cy, p.z * iz);
    ld = f3(d.x * X.cy + d.y * X.sy, -d.x * X.sy + d.y * X.cy, d.z * iz);
}

struct RayPayload {
    CS2OptixHit      hit;
    CS2OptixHit      sky_h;
    CS2OptixBlendRec br;
    float            cone;
};

static __forceinline__ __device__ void pack_ptr(void* ptr, uint32_t& p0, uint32_t& p1) {
    const uint64_t u = reinterpret_cast<uint64_t>(ptr);
    p0 = (uint32_t)(u >> 32);
    p1 = (uint32_t)(u & 0xFFFFFFFFull);
}

static __forceinline__ __device__ RayPayload* unpack_ptr(uint32_t p0, uint32_t p1) {
    const uint64_t u = ((uint64_t)p0 << 32) | (uint64_t)p1;
    return reinterpret_cast<RayPayload*>(u);
}

static __forceinline__ __device__ void blend_insert(CS2OptixBlendRec* blend, float t, float b1, float b2, int tri) {
    int k = blend->n < kCS2OptixMaxBlend ? blend->n++ : kCS2OptixMaxBlend;
    if (k == kCS2OptixMaxBlend && t >= blend->t[kCS2OptixMaxBlend - 1]) return;
    if (k == kCS2OptixMaxBlend) k = kCS2OptixMaxBlend - 1;
    while (k > 0 && t < blend->t[k - 1]) {
        blend->t[k] = blend->t[k - 1];
        blend->b1[k] = blend->b1[k - 1];
        blend->b2[k] = blend->b2[k - 1];
        blend->tri[k] = blend->tri[k - 1];
        --k;
    }
    blend->t[k] = t; blend->b1[k] = b1; blend->b2[k] = b2; blend->tri[k] = tri;
}

static __forceinline__ __device__ void eval_alpha_lod(int tri, float b1, float b2, float t_world,
                                                      float3 d, float cone, float& out_alpha,
                                                      float& out_lod, float& out_cutoff) {
    const float4* ap = reinterpret_cast<const float4*>(&params.attrs[tri]);
    float4 a0 = __ldg(ap + 0);
    float4 a1 = __ldg(ap + 1);
    float4 a2 = __ldg(ap + 2);
    float4 g1 = __ldg(&params.tris[3 * tri + 1]);
    float4 g2 = __ldg(&params.tris[3 * tri + 2]);
    uint32_t mat_id = __float_as_uint(a0.w);
    uint32_t color  = __float_as_uint(a2.z);
    uint32_t tflags = __float_as_uint(a2.w);

    float3 gn = cross3(f3(g1.x, g1.y, g1.z), f3(g2.x, g2.y, g2.z));
    float area2 = sqrtf(dot3(gn, gn));
    float3 n = f3(a0.x, a0.y, a0.z);
    n = norm3(dot3(n, n) < 0.25f ? gn : n);

    float b0 = 1.f - b1 - b2;
    float u = b0 * a1.x + b1 * a1.z + b2 * a2.x;
    float v = b0 * a1.y + b1 * a1.w + b2 * a2.y;
    float valpha = (float)(color >> 24) * (1.f / 255.f);
    float alpha = valpha;
    float lod = 0.f;
    float cutoff = 0.5f;

    if (params.num_mats > 0) {
        const CS2Material& m = params.mats[mat_id < (uint32_t)params.num_mats ? mat_id : 0];
        if (m.alpha_cutoff > 0.f) cutoff = m.alpha_cutoff;
        float a = m.base_color[3];
        if (m.tex_layer >= 0 && params.tex != 0) {
            float du1 = (a1.z - a1.x) * m.uv_scale[0], dv1 = (a1.w - a1.y) * m.uv_scale[1];
            float du2 = (a2.x - a1.x) * m.uv_scale[0], dv2 = (a2.y - a1.y) * m.uv_scale[1];
            float uv_area2 = fabsf(du1 * dv2 - du2 * dv1);
            float dl = sqrtf(dot3(d, d));
            float cosv = fmaxf(fabsf(dot3(d, n)) / dl, 0.15f);
            float texels = (float)params.tex_size * sqrtf(uv_area2 / fmaxf(area2, 1e-12f)) * (t_world * dl * cone / cosv);
            lod = fmaxf(__log2f(fmaxf(texels, 1e-6f)), 0.f);
            if (tflags & CS2_TRI_ALPHA_TEST) lod = fmaxf(lod - 0.75f, 0.f);
            float tu = u * m.uv_scale[0] + m.uv_offset[0];
            float tv = v * m.uv_scale[1] + m.uv_offset[1];
            float4 tx = tex2DLayeredLod<float4>((cudaTextureObject_t)params.tex, tu, tv, m.tex_layer, lod);
            a *= tx.w;
        }
        alpha = a * valpha;
    }
    out_alpha = alpha;
    out_lod = lod;
    out_cutoff = cutoff;
}

/* Helper: trace an opaque model GAS (uses sbt offset 0 -> DISABLE_ANYHIT, 0 anyhit overhead!) */
static __forceinline__ __device__ bool trace_model_gas(int slot, float3 lo, float3 ld, float tmin, float tmax,
                                                       CS2OptixHit& out_h) {
    uint64_t gas = __ldg(&params.model_gas[slot]);
    if (!gas) return false;
    RayPayload rp;
    rp.hit.t = tmax; rp.hit.tri = -1; rp.hit.b1 = 0.f; rp.hit.b2 = 0.f;
    uint32_t p0, p1;
    pack_ptr(&rp, p0, p1);
    optixTrace((OptixTraversableHandle)gas, lo, ld, tmin, tmax, 0.f,
               OptixVisibilityMask(255), OPTIX_RAY_FLAG_DISABLE_ANYHIT,
               0, 1, 0, p0, p1);
    if (rp.hit.tri >= 0) {
        out_h.t = rp.hit.t;
        out_h.b1 = rp.hit.b1;
        out_h.b2 = rp.hit.b2;
        out_h.tri = (int32_t)__ldg(&params.model_tri_off[slot]) + rp.hit.tri;
        return true;
    }
    return false;
}

static __forceinline__ __device__ bool trace_vm_pixel(const CS2OptixCam& C, int px, int py, CS2OptixVmHit& vh) {
    if (!(C.draw_vm && px >= C.vm_px0 && px < C.vm_px1 && py >= C.vm_py0 && py < C.vm_py1 && C.vm_slot >= 0))
        return false;
    const float fx = (float)px + 0.5f;
    const float fy = (float)py + 0.5f;
    const float nx = fx / (float)params.W * 2.f - 1.f, ny = 1.f - fy / (float)params.H * 2.f;
    const float3 rref = norm3(f3(nx * C.vm_tx, ny * C.vm_ty, 1.f));
    constexpr float kVmNear = 0.5f;

    bool any = false;
    vh.t = 1e30f; vh.tri = -1; vh.hit_wpn = 0;

    {
        float3 lo, ld;
        frame_local(C.vm_org, C.vm_f, C.vm_l, C.vm_u, f3(0.f, 0.f, 0.f), rref, lo, ld);
        float4 b0 = __ldg(&params.model_bmin[C.vm_slot]);
        float4 b1 = __ldg(&params.model_bmax[C.vm_slot]);
        if (slab(f3(b0.x, b0.y, b0.z), f3(b1.x, b1.y, b1.z), lo, safe_inv(ld), kVmNear, 1e30f) < 1e30f) {
            CS2OptixHit h;
            if (trace_model_gas(C.vm_slot, lo, ld, kVmNear, 1e30f, h)) {
                vh.t = h.t; vh.b1 = h.b1; vh.b2 = h.b2; vh.tri = h.tri; vh.hit_wpn = 0;
                any = true;
            }
        }
    }
    if (C.vm_wpn_slot >= 0) {
        const float tmax_w = any ? vh.t : 1e30f;
        float3 lo, ld;
        frame_local(C.vm_wpn_org, C.vm_wpn_f, C.vm_wpn_l, C.vm_wpn_u, f3(0.f, 0.f, 0.f), rref, lo, ld);
        float4 b0 = __ldg(&params.model_bmin[C.vm_wpn_slot]);
        float4 b1 = __ldg(&params.model_bmax[C.vm_wpn_slot]);
        if (slab(f3(b0.x, b0.y, b0.z), f3(b1.x, b1.y, b1.z), lo, safe_inv(ld), kVmNear, tmax_w) < tmax_w) {
            CS2OptixHit h;
            if (trace_model_gas(C.vm_wpn_slot, lo, ld, kVmNear, tmax_w, h)) {
                vh.t = h.t; vh.b1 = h.b1; vh.b2 = h.b2; vh.tri = h.tri; vh.hit_wpn = 1;
                any = true;
            }
        }
    }
    return any;
}

static __forceinline__ __device__ void trace_players_pixel(int item, float3 o, float3 d, float best_t,
                                                           CS2OptixPlayerHit& ph) {
    ph.t = best_t; ph.tri = -1; ph.player = -1; ph.part = 0; ph.b1 = 0.f; ph.b2 = 0.f;
    if (!params.any_player || !params.any_player[item]) return;
    const CS2OptixPlayer* PL = params.players + (size_t)item * CS2_MAX_PLAYERS;
    const float3 inv = safe_inv(d);
    for (int j = 0; j < CS2_MAX_PLAYERS; ++j) {
        const CS2OptixPlayer& X = PL[j];
        if (!X.valid || !X.onscreen) continue;
        if (slab(X.bmin, X.bmax, o, inv, 0.02f, ph.t) >= ph.t) continue;
        if (X.body >= 0) {
            float3 lo, ld;
            body_local(X, o, d, lo, ld);
            float4 b0 = __ldg(&params.model_bmin[X.body]);
            float4 b1 = __ldg(&params.model_bmax[X.body]);
            if (slab(f3(b0.x, b0.y, b0.z), f3(b1.x, b1.y, b1.z), lo, safe_inv(ld), 0.02f, ph.t) < ph.t) {
                CS2OptixHit h;
                if (trace_model_gas(X.body, lo, ld, 0.02f, ph.t, h)) {
                    ph.t = h.t; ph.b1 = h.b1; ph.b2 = h.b2; ph.tri = h.tri; ph.player = j; ph.part = 10;
                }
            }
        }
        if (X.wpn >= 0) {
            float3 lo, ld;
            frame_local(X.w_org, X.w_f, X.w_l, X.w_u, o, d, lo, ld);
            float4 b0 = __ldg(&params.model_bmin[X.wpn]);
            float4 b1 = __ldg(&params.model_bmax[X.wpn]);
            if (slab(f3(b0.x, b0.y, b0.z), f3(b1.x, b1.y, b1.z), lo, safe_inv(ld), 0.02f, ph.t) < ph.t) {
                CS2OptixHit h;
                if (trace_model_gas(X.wpn, lo, ld, 0.02f, ph.t, h)) {
                    ph.t = h.t; ph.b1 = h.b1; ph.b2 = h.b2; ph.tri = h.tri; ph.player = j; ph.part = 11;
                }
            }
        }
    }
}

extern "C" __global__ void __raygen__rg() {
    const uint3 idx = optixGetLaunchIndex();
    const int px = (int)idx.x;
    const int py = (int)idx.y;
    const int item = (int)idx.z;
    if (px >= params.W || py >= params.H || item >= params.num_envs) return;
    const size_t pix = ((size_t)item * params.H + py) * params.W + px;

    /* Mode 1: Viewmodel-only OptiX pass (v7) */
    if (params.mode == 1) {
        const CS2OptixCam C = params.cams[item];
        CS2OptixVmHit vh;
        if (trace_vm_pixel(C, px, py, vh)) {
            params.vm_hit_mask[pix] = 1;
            params.out_vm[pix] = vh;
        } else {
            params.vm_hit_mask[pix] = 0;
        }
        return;
    }

    /* Mode 2: Players-only OptiX pass (v8) */
    if (params.mode == 2) {
        if (params.vm_hit_mask && params.vm_hit_mask[pix]) return;
        const CS2OptixCam C = params.cams[item];
        const float fx = (float)px + 0.5f, fy = (float)py + 0.5f;
        const float sx = (fx / (float)params.W * 2.f - 1.f) * C.tx;
        const float sy = (1.f - fy / (float)params.H * 2.f) * C.ty;
        const float3 o = C.eye;
        const float3 d = norm3(C.fwd + C.right * sx + C.up * sy);
        const float best_t = params.out_hits[pix].tri >= 0 ? params.out_hits[pix].t : 1e30f;
        CS2OptixPlayerHit ph;
        trace_players_pixel(item, o, d, best_t, ph);
        params.out_pl[pix] = ph;
        return;
    }

    /* Mode 4: Fused Single-Launch OptiX (VM -> World) with 16-byte packed hit!
     * Encoding in out_hits[pix].tri:
     *   >= 0         : world triangle index
     *   -1           : sky miss
     *   <= -2        : viewmodel hit! bit 30 of (-(tri+2)) = hit_wpn, low 30 bits = vm_tri */
    if (params.mode == 4) {
        const CS2OptixCam C = params.cams[item];
        CS2OptixVmHit vh;
        if (trace_vm_pixel(C, px, py, vh)) {
            int32_t enc = (vh.tri & 0x3FFFFFFF) | (vh.hit_wpn ? 0x40000000 : 0);
            params.out_hits[pix] = CS2OptixHit{vh.t, vh.b1, vh.b2, -(enc + 3)};
            return;
        }
        const float fx = (float)px + 0.5f;
        const float fy = (float)py + 0.5f;
        const float sx = (fx / (float)params.W * 2.f - 1.f) * C.tx;
        const float sy = (1.f - fy / (float)params.H * 2.f) * C.ty;
        const float3 o = C.eye;
        const float3 d = norm3(C.fwd + C.right * sx + C.up * sy);
        RayPayload rp;
        rp.hit.t = 1e30f; rp.hit.tri = -1; rp.hit.b1 = 0.f; rp.hit.b2 = 0.f;
        rp.sky_h.t = 1e30f; rp.sky_h.tri = -1; rp.sky_h.b1 = 0.f; rp.sky_h.b2 = 0.f;
        rp.br.n = 0;
        rp.cone = C.pix_angle;
        uint32_t p0, p1;
        pack_ptr(&rp, p0, p1);
        optixTrace((OptixTraversableHandle)params.gas, o, d,
                   0.02f, 1e30f, 0.f,
                   OptixVisibilityMask(255), OPTIX_RAY_FLAG_NONE,
                   0, 1, 0, p0, p1);
        if (rp.hit.tri < 0 && rp.sky_h.tri >= 0) rp.hit = rp.sky_h;
        /* Pack blend flag into bit 30 of hit.tri (eliminates out_blend_n 16.8 MB write+read!) */
        if (rp.br.n > 0) {
            if (rp.hit.tri >= 0) rp.hit.tri |= 0x40000000;
            else rp.hit.tri = -2; /* unused sentinel: sky miss with blend (rare -> fallback below) */
            params.out_blends[pix] = rp.br;
        }
        params.out_hits[pix] = rp.hit;
        return;
    }

    /* Mode 3: Fused Single-Launch OptiX RT (VM -> World -> Players) (v9) */
    const CS2OptixCam C = params.cams[item];
    if (params.mode == 3) {
        CS2OptixVmHit vh;
        if (trace_vm_pixel(C, px, py, vh)) {
            params.vm_hit_mask[pix] = 1;
            params.out_vm[pix] = vh;
            return;
        }
        params.vm_hit_mask[pix] = 0;
    } else {
        /* Mode 0: World-only pass (v6/v7/v8) */
        if (params.vm_hit_mask && params.vm_hit_mask[pix]) return;
    }

    const float fx = (float)px + 0.5f;
    const float fy = (float)py + 0.5f;
    const float sx = (fx / (float)params.W * 2.f - 1.f) * C.tx;
    const float sy = (1.f - fy / (float)params.H * 2.f) * C.ty;
    const float3 o = C.eye;
    const float3 d = norm3(C.fwd + C.right * sx + C.up * sy);

    RayPayload rp;
    rp.hit.t = 1e30f; rp.hit.tri = -1; rp.hit.b1 = 0.f; rp.hit.b2 = 0.f;
    rp.sky_h.t = 1e30f; rp.sky_h.tri = -1; rp.sky_h.b1 = 0.f; rp.sky_h.b2 = 0.f;
    rp.br.n = 0;
    rp.cone = C.pix_angle;

    uint32_t p0, p1;
    pack_ptr(&rp, p0, p1);
    optixTrace((OptixTraversableHandle)params.gas, o, d,
               0.02f, 1e30f, 0.f,
               OptixVisibilityMask(255), OPTIX_RAY_FLAG_NONE,
               0, 1, 0, p0, p1);

    if (rp.hit.tri < 0 && rp.sky_h.tri >= 0) rp.hit = rp.sky_h;
    params.out_hits[pix] = rp.hit;
    params.out_blend_n[pix] = (uint8_t)rp.br.n;
    if (rp.br.n > 0) params.out_blends[pix] = rp.br;

    if (params.mode == 3) {
        if (params.any_player && params.any_player[item]) {
            const float best_t = rp.hit.tri >= 0 ? rp.hit.t : 1e30f;
            CS2OptixPlayerHit ph;
            trace_players_pixel(item, o, d, best_t, ph);
            params.out_pl[pix] = ph;
        }
    }
}

extern "C" __global__ void __closesthit__ch() {
    RayPayload* rp = unpack_ptr(optixGetPayload_0(), optixGetPayload_1());
    const float2 bary = optixGetTriangleBarycentrics();
    rp->hit.t   = optixGetRayTmax();
    rp->hit.b1  = bary.x;
    rp->hit.b2  = bary.y;
    rp->hit.tri = (int32_t)optixGetPrimitiveIndex();
}

extern "C" __global__ void __anyhit__ah() {
    const int tri = (int)optixGetPrimitiveIndex();
    const uint32_t fl = __ldg(&params.attrs[tri].flags);
    const float t = optixGetRayTmax();
    const float2 bary = optixGetTriangleBarycentrics();
    RayPayload* rp = unpack_ptr(optixGetPayload_0(), optixGetPayload_1());
    const float3 d = optixGetWorldRayDirection();

    if (fl & CS2_TRI_SKY3D) {
        if ((fl & CS2_TRI_ALPHA_BLEND) == 0 && t < rp->sky_h.t) {
            if (fl & CS2_TRI_ALPHA_TEST) {
                float alpha, lod, cutoff;
                eval_alpha_lod(tri, bary.x, bary.y, t, d, rp->cone, alpha, lod, cutoff);
                if (alpha < cutoff) { optixIgnoreIntersection(); return; }
            }
            rp->sky_h.t = t; rp->sky_h.b1 = bary.x; rp->sky_h.b2 = bary.y; rp->sky_h.tri = tri;
        }
        optixIgnoreIntersection();
        return;
    }

    if (fl & CS2_TRI_ALPHA_BLEND) {
        blend_insert(&rp->br, t, bary.x, bary.y, tri);
        optixIgnoreIntersection();
        return;
    }

    if (fl & CS2_TRI_ALPHA_TEST) {
        float alpha, lod, cutoff;
        eval_alpha_lod(tri, bary.x, bary.y, t, d, rp->cone, alpha, lod, cutoff);
        if (lod > 0.35f) {
            if (alpha <= 0.03f) { optixIgnoreIntersection(); return; }
            if (alpha < 0.85f) {
                blend_insert(&rp->br, t, bary.x, bary.y, tri);
                optixIgnoreIntersection();
                return;
            }
        } else {
            if (alpha < cutoff) { optixIgnoreIntersection(); return; }
        }
    }
}
