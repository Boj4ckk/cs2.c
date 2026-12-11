// cs2_bake_test: verify baked .cs2map files on host and GPU 0.
//
//   cs2_bake_test [map.cs2map ...]     (default: /scratch/cs2sim/cache/de_dust2.cs2map)
//
// Checks per map:
//  1. host load time (< 100 ms warm), header + full BVH structural validation
//  2. GPU upload (all arrays + layered texture object)
//  3. every CT/T spawn: ray down from the spawn origin must hit walkable physics
//     floor at distance in [2, 80] (CPU), headroom >= 72 in above the floor
//  4. GPU traversal reproduces the CPU spawn hits (same tri, |dt| < 1e-3)
//  5. GPU texture fetches at texel centers reproduce host texels (<= 1/255)
//  6. visual vs physics alignment: spawn floors and a 64x64 grid of vertical rays
//  7. GPU visual-BVH closest-hit throughput (random rays from spawn eyes)
//  v2:
//  8. world texture 512^2 sRGB=1 (fetches == exact sRGB->linear decode of host texels)
//  9. lightmap texture descriptors, texel-center exactness, lightmap-UV coverage,
//     GPU sun-ray vs baked shadow mask agreement, non-zero HDR irradiance at centroids
// 10. BLEND overlay tris (flags consistent with materials); de_nuke skyline tris > 0
// 11. nav: O(1) grid lookup + next_hop walks on GPU, CT<->T spawn and spawn->site >= 95%
// 12. model pack (once): 8 BVHs valid, GPU==CPU rays, frames, sRGB=1 texture fetches
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>
#include <vector>

#include "engine/map_loader.h"

#define CK(x)                                                                              \
    do {                                                                                   \
        cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                           \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            exit(1);                                                                       \
        }                                                                                  \
    } while (0)

static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// ------------------------------------------------------------------ traversal
struct Hit { float t; int tri; };

template <class TRI>
CS2_HD inline bool ray_tri(const TRI& tr, const float o[3], const float d[3], float tmax, float* t_out) {
    const float* e1 = tr.e1;
    const float* e2 = tr.e2;
    float p[3] = {d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]};
    float det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
    if (fabsf(det) < 1e-12f) return false;
    float inv = 1.0f / det;
    float s[3] = {o[0] - tr.v0[0], o[1] - tr.v0[1], o[2] - tr.v0[2]};
    float u = (s[0] * p[0] + s[1] * p[1] + s[2] * p[2]) * inv;
    if (u < 0.0f || u > 1.0f) return false;
    float q[3] = {s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]};
    float v = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) * inv;
    if (v < 0.0f || u + v > 1.0f) return false;
    float t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv;
    if (t <= 1e-4f || t >= tmax) return false;
    *t_out = t;
    return true;
}

CS2_HD inline bool tri_skip(const CS2PhysTri& t, uint32_t mask) { return (mask >> t.surf_type) & 1u; }
CS2_HD inline bool tri_skip(const CS2TriGeom&, uint32_t) { return false; }

CS2_HD inline bool ray_box(const CS2BVHNode& n, const float o[3], const float inv[3], float tmax, float* tnear) {
    float t0 = 0.0f, t1 = tmax;
    for (int k = 0; k < 3; ++k) {
        float a = (n.bmin[k] - o[k]) * inv[k], b = (n.bmax[k] - o[k]) * inv[k];
        t0 = fmaxf(t0, fminf(a, b));
        t1 = fminf(t1, fmaxf(a, b));
    }
    *tnear = t0;
    return t0 <= t1;
}

template <class TRI>
CS2_HD inline Hit bvh_closest(const CS2BVHNode* nodes, const TRI* tris, uint32_t nnodes, const float o[3], const float d[3], float tmax,
                              uint32_t skip_surf_mask = 0) {
    Hit h{tmax, -1};
    if (!nnodes) return h;
    float inv[3];
    for (int k = 0; k < 3; ++k) inv[k] = 1.0f / (fabsf(d[k]) > 1e-20f ? d[k] : copysignf(1e-20f, d[k]));
    int stack[64];
    int sp = 0;
    stack[sp++] = 0;
    while (sp) {
        const CS2BVHNode& n = nodes[stack[--sp]];
        float tn;
        if (!ray_box(n, o, inv, h.t, &tn)) continue;
        if (n.count > 0) {
            int first = -(n.left_first + 1);
            for (int i = 0; i < n.count; ++i) {
                float t;
                if (tri_skip(tris[first + i], skip_surf_mask)) continue;
                if (ray_tri(tris[first + i], o, d, h.t, &t)) { h.t = t; h.tri = first + i; }
            }
        } else {
            int l = n.left_first, r = l + 1;
            float tl, tr;
            bool hl = ray_box(nodes[l], o, inv, h.t, &tl), hr = ray_box(nodes[r], o, inv, h.t, &tr);
            if (hl && hr) {
                if (tl > tr) { int x = l; l = r; r = x; }
                stack[sp++] = r;
                stack[sp++] = l;
            } else if (hl) stack[sp++] = l;
            else if (hr) stack[sp++] = r;
        }
    }
    return h;
}

// ------------------------------------------------------------------ GPU kernels
__global__ void k_rays(CS2Map m, const float* ro, const float* rd, float tmax, int n, int phys, Hit* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = phys ? bvh_closest(m.phys_nodes, m.phys_tris, m.hdr.num_phys_nodes, ro + 3 * i, rd + 3 * i, tmax)
                  : bvh_closest(m.vis_nodes, m.vis_tris, m.hdr.num_vis_nodes, ro + 3 * i, rd + 3 * i, tmax);
}

__global__ void k_tex(cudaTextureObject_t tex, const int* q, int n, int S, float4* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int x = q[3 * i], y = q[3 * i + 1], l = q[3 * i + 2];
    out[i] = tex2DLayered<float4>(tex, (x + 0.5f) / S, (y + 0.5f) / S, l);
}

// V3 sky RGBA16F tex2D fetch at texel centers (q = integer x, y pairs).
__global__ void k_sky(cudaTextureObject_t tex, const float* q, int n, float W, float H, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4 c = tex2D<float4>(tex, (q[2 * i] + 0.5f) / W, (q[2 * i + 1] + 0.5f) / H);
    out[4 * i] = c.x; out[4 * i + 1] = c.y; out[4 * i + 2] = c.z; out[4 * i + 3] = c.w;
}

// 2D lightmap fetches at arbitrary normalized coords.
__global__ void k_lm(cudaTextureObject_t irr, cudaTextureObject_t shd, const float2* uv, int n, float4* oi, float4* os) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    oi[i] = tex2D<float4>(irr, uv[i].x, uv[i].y);
    os[i] = tex2D<float4>(shd, uv[i].x, uv[i].y);
}

// Sun visibility from a lightmapped triangle centroid (physics BVH, clip ignored) vs the
// baked shadow mask sampled through the GPU texture object at the centroid lightmap UV.
// out[i]: bit0 = ray says lit, bit1 = mask says lit (R < 0.5), bit2 = irradiance rgb > 0.
__global__ void k_sun(CS2Map m, const uint32_t* tri_ids, int n, int* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t t = tri_ids[i];
    const CS2TriGeom& g = m.vis_tris[t];
    const CS2VisTriAttr& a = m.vis_attrs[t];
    float o[3];
    for (int k = 0; k < 3; ++k) o[k] = g.v0[k] + (g.e1[k] + g.e2[k]) / 3.0f + a.normal[k];
    Hit h = bvh_closest(m.phys_nodes, m.phys_tris, m.hdr.num_phys_nodes, o, m.hdr.sun_dir, 30000.0f, 1u << CS2_SURF_CLIP);
    float u = (a.lmuv0[0] + a.lmuv1[0] + a.lmuv2[0]) / 3.0f, v = (a.lmuv0[1] + a.lmuv1[1] + a.lmuv2[1]) / 3.0f;
    float shadow = tex2D<float4>((cudaTextureObject_t)m.lm_shd_obj, u, v).x;
    float4 irr = tex2D<float4>((cudaTextureObject_t)m.lm_irr_obj, u, v);
    out[i] = (h.tri < 0 ? 1 : 0) | (shadow < 0.5f ? 2 : 0) | (irr.x + irr.y + irr.z > 0.0f ? 4 : 0);
}

// O(1) nav lookup through the 128^2 grid, then a next_hop walk (what a GPU bot does).
__device__ int nav_grid_area(const CS2Map& m, const float* p) {
    const int R = (int)m.hdr.nav_grid_res;
    int cx = (int)floorf((p[0] - m.hdr.nav_grid_min[0]) / (m.hdr.nav_grid_max[0] - m.hdr.nav_grid_min[0]) * R);
    int cy = (int)floorf((p[1] - m.hdr.nav_grid_min[1]) / (m.hdr.nav_grid_max[1] - m.hdr.nav_grid_min[1]) * R);
    if (cx < 0 || cy < 0 || cx >= R || cy >= R) return -1;
    return m.nav_grid[cy * R + cx];
}
// pairs: [src xyz, dst xyz]; out[i] = hops (>= 0) or -1 unresolved area, -2 unreachable.
__global__ void k_nav(CS2Map m, const float* pairs, int n, int* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int N = (int)m.hdr.num_nav_areas;
    int s = nav_grid_area(m, pairs + 6 * i), t = nav_grid_area(m, pairs + 6 * i + 3);
    if (s < 0 || t < 0) { out[i] = -1; return; }
    int cur = s, hops = 0;
    while (cur != t) {
        uint16_t nx = m.nav_next_hop[(size_t)cur * N + t];
        if (nx == 0xFFFF || ++hops > N) { out[i] = -2; return; }
        cur = nx;
    }
    out[i] = hops;
}

// Closest hit against one model sub-BVH (local node / tri indices).
__global__ void k_model_rays(const CS2BVHNode* nodes, const CS2TriGeom* tris, CS2ModelDesc d, const float* ro, const float* rd, int n, Hit* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = bvh_closest(nodes + d.node_offset, tris + d.tri_offset, d.num_nodes, ro + 3 * i, rd + 3 * i, 1e4f);
}

static float srgb_eotf(float c) { return c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f); }
static float half_bits_to_float(uint16_t h) {
    __half_raw r;
    r.x = h;
    return __half2float(__half(r));
}

static float srgb_oetf(float c) {
    c = std::min(std::max(c, 0.0f), 1.0f);
    return c <= 0.0031308f ? c * 12.92f : 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}
// Layered sRGB=1 fetch at a texel center vs the host byte. Returns the max error in 8-bit
// code units after re-encoding the (hardware-decoded, linear) GPU value back to sRGB;
// *lin_err gets the max linear-space error vs the exact EOTF for reference.
static float max_srgb_err(const uint8_t* host, const std::vector<int>& q, const std::vector<float4>& o, int S, float* lin_err) {
    float max_code = 0, max_lin = 0;
    for (size_t i = 0; i < o.size(); ++i) {
        const uint8_t* px = host + (((size_t)q[3 * i + 2] * S + q[3 * i + 1]) * S + q[3 * i]) * 4;
        float g[4] = {o[i].x, o[i].y, o[i].z, o[i].w};
        for (int k = 0; k < 4; ++k) {
            float code = k < 3 ? srgb_oetf(g[k]) * 255.0f : g[k] * 255.0f;
            max_code = std::max(max_code, fabsf(code - px[k]));
            if (k < 3) max_lin = std::max(max_lin, fabsf(g[k] - srgb_eotf(px[k] / 255.0f)));
        }
    }
    *lin_err = max_lin;
    return max_code;
}

// ------------------------------------------------------------------ helpers
static uint32_t rng_u32(uint64_t* s) {
    *s = *s * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t)(*s >> 32);
}
static float rng_f(uint64_t* s) { return (rng_u32(s) >> 8) * (1.0f / 16777216.0f); }

struct Check {
    int fails = 0;
    void expect(bool ok, const char* fmt, ...) {
        if (ok) return;
        ++fails;
        va_list ap;
        va_start(ap, fmt);
        printf("    FAIL: ");
        vprintf(fmt, ap);
        printf("\n");
        va_end(ap);
    }
};

template <class TRI>
static void validate_bvh(const char* name, const CS2BVHNode* nodes, uint32_t nn, const TRI* tris, uint32_t nt, Check& ck,
                         uint32_t* depth_out, uint32_t* leaves_out) {
    std::vector<uint8_t> covered(nt, 0);
    std::vector<uint8_t> visited(nn, 0);
    struct It { uint32_t n, depth; };
    std::vector<It> st{{0, 0}};
    uint32_t maxd = 0, leaves = 0, bad_box = 0, bad_ref = 0, dup = 0;
    const float eps = 1e-3f;
    while (!st.empty() && nn) {
        It it = st.back();
        st.pop_back();
        if (it.n >= nn || visited[it.n]) { ++bad_ref; continue; }
        visited[it.n] = 1;
        maxd = std::max(maxd, it.depth);
        const CS2BVHNode& n = nodes[it.n];
        if (n.count > 0) {
            ++leaves;
            int64_t first = -(int64_t)n.left_first - 1;
            if (n.left_first >= 0 || n.count > 4 || first + n.count > nt) { ++bad_ref; continue; }
            for (int i = 0; i < n.count; ++i) {
                const TRI& t = tris[first + i];
                if (covered[first + i]++) ++dup;
                for (int c = 0; c < 3; ++c) {
                    float v[3] = {t.v0[0], t.v0[1], t.v0[2]};
                    for (int k = 0; k < 3; ++k) v[k] += c == 1 ? t.e1[k] : c == 2 ? t.e2[k] : 0.0f;
                    for (int k = 0; k < 3; ++k)
                        if (v[k] < n.bmin[k] - eps || v[k] > n.bmax[k] + eps) { ++bad_box; c = 3; break; }
                }
            }
        } else {
            uint32_t l = (uint32_t)n.left_first;
            if (n.left_first < 1 || l + 1 >= nn || (l & 1u) == 0) { ++bad_ref; continue; }
            for (uint32_t c = l; c <= l + 1; ++c)
                for (int k = 0; k < 3; ++k)
                    if (nodes[c].bmin[k] < n.bmin[k] - eps || nodes[c].bmax[k] > n.bmax[k] + eps) { ++bad_box; break; }
            st.push_back({l, it.depth + 1});
            st.push_back({l + 1, it.depth + 1});
        }
    }
    uint32_t uncovered = 0, unvisited = 0;
    for (uint32_t i = 0; i < nt; ++i) uncovered += covered[i] == 0;
    for (uint32_t i = 0; i < nn; ++i) unvisited += visited[i] == 0;
    ck.expect(bad_ref == 0 && bad_box == 0 && dup == 0 && uncovered == 0 && unvisited == 0,
              "%s BVH invalid: bad_ref %u bad_box %u dup %u uncovered %u unvisited %u", name, bad_ref, bad_box, dup, uncovered, unvisited);
    *depth_out = maxd;
    *leaves_out = leaves;
}

static double percentile(std::vector<float> v, double p) {
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t)(p * (v.size() - 1) + 0.5))];
}

// ------------------------------------------------------------------ per map
static int test_map(const char* path) {
    Check ck;
    printf("== %s\n", path);
    CS2Map hm;
    // cold-ish (first) + warm loads; report best warm.
    auto t0 = std::chrono::steady_clock::now();
    if (cs2_map_load_host(path, &hm) != CS2_MAP_OK) {
        printf("    FAIL: load: %s\n", cs2_map_last_error());
        return 1;
    }
    double first_ms = ms_since(t0), best_ms = 1e30;
    for (int r = 0; r < 3; ++r) {
        cs2_map_free_host(&hm);
        t0 = std::chrono::steady_clock::now();
        if (cs2_map_load_host(path, &hm) != CS2_MAP_OK) { printf("    FAIL: reload\n"); return 1; }
        best_ms = std::min(best_ms, ms_since(t0));
    }
    const CS2MapHeader& H = hm.hdr;
    printf("  map %s: file %.1f MB, load first %.1f ms, warm best %.1f ms\n", H.map_name, hm.file_size / 1048576.0, first_ms, best_ms);
    ck.expect(best_ms < 100.0, "warm load %.1f ms >= 100 ms", best_ms);
    printf("  phys: %u tris, %u nodes | vis: %u tris, %u nodes | %u materials, %u textures | spawns CT %u T %u\n", H.num_phys_tris,
           H.num_phys_nodes, H.num_vis_tris, H.num_vis_nodes, H.num_materials, H.num_textures, H.num_ct_spawns, H.num_t_spawns);
    printf("  sun_dir (%.3f %.3f %.3f) sun_color (%.3f %.3f %.3f) sky_top (%.3f %.3f %.3f)\n", H.sun_dir[0], H.sun_dir[1], H.sun_dir[2],
           H.sun_color[0], H.sun_color[1], H.sun_color[2], H.sky_top[0], H.sky_top[1], H.sky_top[2]);
    ck.expect(H.sun_dir[2] > 0.2f && fabsf(sqrtf(H.sun_dir[0] * H.sun_dir[0] + H.sun_dir[1] * H.sun_dir[1] + H.sun_dir[2] * H.sun_dir[2]) - 1) < 1e-4f,
              "sun_dir not unit / not above horizon");
    ck.expect(H.num_textures > 0 && H.num_ct_spawns > 0 && H.num_t_spawns > 0, "missing textures or spawns");

    // --- V3: PBR layers, material PBR params, HDR sky
    {
        ck.expect(H.version == CS2_MAP_VERSION, "version %u != %u", H.version, CS2_MAP_VERSION);
        ck.expect(H.num_pbr_textures > 0 && H.pbr_tex_size == CS2_PBR_TEX_SIZE && hm.pbr_textures_host, "no PBR layers (%u @ %u)",
                  H.num_pbr_textures, H.pbr_tex_size);
        uint32_t bad_mat = 0, with_pbr = 0;
        for (uint32_t m = 0; m < H.num_materials; ++m) {
            const CS2Material& M = hm.materials[m];
            if (M.pbr_layer < -1 || M.pbr_layer >= (int32_t)H.num_pbr_textures || !(M.roughness > 0.f && M.roughness <= 1.f) ||
                !(M.metallic >= 0.f && M.metallic <= 1.f) || !(M.normal_scale > 0.f && M.normal_scale <= 4.f))
                ++bad_mat;
            with_pbr += M.pbr_layer >= 0;
        }
        ck.expect(bad_mat == 0, "%u materials with out-of-range pbr_layer/roughness/metallic/normal_scale", bad_mat);
        ck.expect(with_pbr > 0, "no material references a PBR layer");
        // mean decoded tangent-space normal must point out of the surface (+Z map, not a height or object-space map)
        double snx = 0, sny = 0, snz = 0;
        const size_t texels = (size_t)H.num_pbr_textures * H.pbr_tex_size * H.pbr_tex_size;
        for (size_t i = 0; hm.pbr_textures_host && i < texels; i += 7) {
            const uint8_t* p = hm.pbr_textures_host + 4 * i;
            const double x = p[0] / 127.5 - 1, y = p[1] / 127.5 - 1;
            snx += x; sny += y; snz += sqrt(std::max(0.0, 1 - x * x - y * y));
        }
        const double ns = (double)((texels + 6) / 7);
        ck.expect(snz / ns > 0.8 && fabs(snx / ns) < 0.1 && fabs(sny / ns) < 0.1, "PBR mean normal (%.3f %.3f %.3f) not +Z", snx / ns,
                  sny / ns, snz / ns);
        ck.expect(H.sky_w == CS2_SKY_W && H.sky_h == CS2_SKY_H && hm.sky_host && fabsf(H.sky_yaw_deg) < 360.f, "sky %ux%u yaw %.2f",
                  H.sky_w, H.sky_h, H.sky_yaw_deg);
        uint32_t bad_sky = 0;
        double lum = 0, peak = 0;
        const size_t sky_px = (size_t)H.sky_w * H.sky_h;
        for (size_t i = 0; hm.sky_host && i < sky_px; ++i) {
            float c[4];
            for (int k = 0; k < 4; ++k) c[k] = __half2float(__ushort_as_half(hm.sky_host[4 * i + k]));
            if (!std::isfinite(c[0] + c[1] + c[2] + c[3]) || c[0] < 0 || c[1] < 0 || c[2] < 0) ++bad_sky;
            const double l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
            lum += l; peak = std::max(peak, l);
        }
        ck.expect(bad_sky == 0, "%u sky texels non-finite or negative", bad_sky);
        ck.expect(sky_px && lum / sky_px > 0.01, "sky mean luma %.4f too dark", sky_px ? lum / sky_px : 0.0);
        printf("  V3: %u PBR layers @ %u (%u/%u materials use one), mean normal (%.3f %.3f %.3f); sky %ux%u yaw %.2f deg, mean luma %.3f peak %.3f\n",
               H.num_pbr_textures, H.pbr_tex_size, with_pbr, H.num_materials, snx / ns, sny / ns, snz / ns, H.sky_w, H.sky_h, H.sky_yaw_deg,
               sky_px ? lum / sky_px : 0.0, peak);
    }

    // --- structural validation
    auto tv = std::chrono::steady_clock::now();
    uint32_t pd, pl, vd, vl;
    validate_bvh("phys", hm.phys_nodes, H.num_phys_nodes, hm.phys_tris, H.num_phys_tris, ck, &pd, &pl);
    validate_bvh("vis", hm.vis_nodes, H.num_vis_nodes, hm.vis_tris, H.num_vis_tris, ck, &vd, &vl);
    uint32_t bad_attr = 0, bad_pt = 0, surf_hist[5] = {0, 0, 0, 0, 0};
    for (uint32_t i = 0; i < H.num_vis_tris; ++i) {
        const CS2VisTriAttr& a = hm.vis_attrs[i];
        float nl = sqrtf(a.normal[0] * a.normal[0] + a.normal[1] * a.normal[1] + a.normal[2] * a.normal[2]);
        if (a.mat_id >= H.num_materials || fabsf(nl - 1) > 1e-3f || !std::isfinite(a.uv0[0] + a.uv1[1] + a.uv2[0])) ++bad_attr;
    }
    for (uint32_t i = 0; i < H.num_phys_tris; ++i) {
        const CS2PhysTri& t = hm.phys_tris[i];
        float nl = sqrtf(t.normal[0] * t.normal[0] + t.normal[1] * t.normal[1] + t.normal[2] * t.normal[2]);
        if (t.surf_type > CS2_SURF_CLIP || fabsf(nl - 1) > 1e-3f || !(t.area > 0)) ++bad_pt;
        else surf_hist[t.surf_type]++;
    }
    ck.expect(bad_attr == 0, "%u bad vis attrs", bad_attr);
    ck.expect(bad_pt == 0, "%u bad phys tris", bad_pt);
    printf("  BVH valid: phys depth %u leaves %u | vis depth %u leaves %u (%.0f ms); phys surf concrete %u wood %u metal %u glass %u clip %u\n",
           pd, pl, vd, vl, ms_since(tv), surf_hist[0], surf_hist[1], surf_hist[2], surf_hist[3], surf_hist[4]);

    // --- GPU upload
    CS2Map dm;
    t0 = std::chrono::steady_clock::now();
    if (cs2_map_upload_gpu(&hm, &dm) != CS2_MAP_OK) {
        printf("    FAIL: upload: %s\n", cs2_map_last_error());
        cs2_map_free_host(&hm);
        return 1;
    }
    printf("  GPU upload: %.1f ms (tex_obj %llu)\n", ms_since(t0), (unsigned long long)dm.tex_obj);
    ck.expect(dm.tex_obj != 0, "no texture object");
    ck.expect(dm.pbr_tex_obj != 0 && dm.sky_obj != 0, "V3 PBR/sky texture objects missing (pbr %llu sky %llu)",
              (unsigned long long)dm.pbr_tex_obj, (unsigned long long)dm.sky_obj);
    if (dm.sky_obj) {  // hardware fetch at texel centers must reproduce the host half floats
        const int nq = 4096;
        std::vector<float> q(2 * nq), o(4 * nq);
        uint64_t seed = 0x5EEDu;
        for (int i = 0; i < nq; ++i) { q[2 * i] = (float)(rng_u32(&seed) % H.sky_w); q[2 * i + 1] = (float)(rng_u32(&seed) % H.sky_h); }
        float *d_q = nullptr, *d_o = nullptr;
        CK(cudaMalloc(&d_q, q.size() * sizeof(float)));
        CK(cudaMalloc(&d_o, o.size() * sizeof(float)));
        CK(cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice));
        k_sky<<<(nq + 255) / 256, 256>>>((cudaTextureObject_t)dm.sky_obj, d_q, nq, (float)H.sky_w, (float)H.sky_h, d_o);
        CK(cudaGetLastError());
        CK(cudaMemcpy(o.data(), d_o, o.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaFree(d_q));
        CK(cudaFree(d_o));
        float err = 0;
        for (int i = 0; i < nq; ++i) {
            const size_t px = (size_t)q[2 * i + 1] * H.sky_w + (size_t)q[2 * i];
            for (int k = 0; k < 4; ++k)
                err = std::max(err, fabsf(o[4 * i + k] - __half2float(__ushort_as_half(hm.sky_host[4 * px + k]))));
        }
        printf("  sky texture: %d texel-center fetches, max |gpu - host| %.6f\n", nq, err);
        ck.expect(err < 1e-6f, "sky fetch mismatch %.6f", err);
    }

    // --- spawn rays (down from origin+36, and headroom up from floor)
    const float kStart = 0.0f, kMax = 200.0f;  // ray starts exactly at the spawn origin
    std::vector<float> ro, rd;
    std::vector<int> team;
    for (int tm = 0; tm < 2; ++tm) {
        uint32_t n = tm ? H.num_t_spawns : H.num_ct_spawns;
        const CS2Spawn* sp = tm ? H.t_spawns : H.ct_spawns;
        for (uint32_t i = 0; i < n; ++i) {
            ro.insert(ro.end(), {sp[i].pos[0], sp[i].pos[1], sp[i].pos[2] + kStart});
            rd.insert(rd.end(), {0.0f, 0.0f, -1.0f});
            team.push_back(tm);
        }
    }
    const int ns = (int)team.size();
    std::vector<Hit> cpu_p(ns), cpu_v(ns);
    int spawn_ok = 0, headroom_ok = 0;
    float min_gap = 1e9f, max_gap = -1e9f, max_dv = 0.0f;
    std::vector<float> dv_spawn;
    for (int i = 0; i < ns; ++i) {
        cpu_p[i] = bvh_closest(hm.phys_nodes, hm.phys_tris, H.num_phys_nodes, &ro[3 * i], &rd[3 * i], kMax);
        cpu_v[i] = bvh_closest(hm.vis_nodes, hm.vis_tris, H.num_vis_nodes, &ro[3 * i], &rd[3 * i], kMax);
        bool ok = cpu_p[i].tri >= 0 && cpu_p[i].t >= 2.0f && cpu_p[i].t <= 80.0f &&
                  hm.phys_tris[cpu_p[i].tri].normal[2] >= CS2_SLOPE_MIN_NZ;
        float gap = cpu_p[i].t - kStart;  // >0: floor below spawn origin
        if (cpu_p[i].tri >= 0) { min_gap = std::min(min_gap, gap); max_gap = std::max(max_gap, gap); }
        spawn_ok += ok;
        if (!ok) ck.expect(false, "%s spawn %d at (%.1f %.1f %.1f): phys hit t=%.2f tri %d", team[i] ? "T" : "CT", i, ro[3 * i], ro[3 * i + 1],
                           ro[3 * i + 2] - kStart, cpu_p[i].t, cpu_p[i].tri);
        if (cpu_p[i].tri >= 0) {
            float fo[3] = {ro[3 * i], ro[3 * i + 1], ro[3 * i + 2] - cpu_p[i].t + 1.0f}, up[3] = {0, 0, 1};
            Hit c = bvh_closest(hm.phys_nodes, hm.phys_tris, H.num_phys_nodes, fo, up, CS2_PLAYER_STAND_H);
            headroom_ok += c.tri < 0;
        }
        if (cpu_p[i].tri >= 0 && cpu_v[i].tri >= 0) {
            float dv = fabsf(cpu_v[i].t - cpu_p[i].t);
            dv_spawn.push_back(dv);
            max_dv = std::max(max_dv, dv);
        }
    }
    printf("  spawn->floor: %d/%d spawns hit walkable physics floor at 2..80 in (origin-to-floor gap %.2f..%.2f in); headroom >= 72 in: %d/%d\n",
           spawn_ok, ns, min_gap, max_gap, headroom_ok, ns);
    ck.expect(headroom_ok == ns, "headroom check failed for %d spawns", ns - headroom_ok);
    printf("  spawn vis-vs-phys floor |dz|: median %.2f max %.2f in (%zu/%d visual hits)\n", percentile(dv_spawn, 0.5), max_dv,
           dv_spawn.size(), ns);
    ck.expect(dv_spawn.size() == (size_t)ns && max_dv < 16.0f, "visual floor misaligned at spawns (max %.2f)", max_dv);

    // --- GPU spawn rays match CPU
    float *d_ro, *d_rd;
    Hit* d_hit;
    CK(cudaMalloc(&d_ro, ro.size() * 4));
    CK(cudaMalloc(&d_rd, rd.size() * 4));
    CK(cudaMalloc(&d_hit, ns * sizeof(Hit)));
    CK(cudaMemcpy(d_ro, ro.data(), ro.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rd, rd.data(), rd.size() * 4, cudaMemcpyHostToDevice));
    int gpu_match = 0;
    for (int phys = 1; phys >= 0; --phys) {
        k_rays<<<(ns + 63) / 64, 64>>>(dm, d_ro, d_rd, kMax, ns, phys, d_hit);
        CK(cudaGetLastError());
        std::vector<Hit> g(ns);
        CK(cudaMemcpy(g.data(), d_hit, ns * sizeof(Hit), cudaMemcpyDeviceToHost));
        const std::vector<Hit>& c = phys ? cpu_p : cpu_v;
        for (int i = 0; i < ns; ++i) gpu_match += g[i].tri == c[i].tri && fabsf(g[i].t - c[i].t) < 1e-3f;
    }
    printf("  GPU vs CPU spawn rays (phys+vis): %d/%d identical hits\n", gpu_match, 2 * ns);
    ck.expect(gpu_match == 2 * ns, "GPU traversal mismatch");
    CK(cudaFree(d_ro));
    CK(cudaFree(d_rd));
    CK(cudaFree(d_hit));

    // --- GPU texture fetch vs host texels
    {
        const int S = (int)H.tex_size, nq = 1 << 16;
        uint64_t seed = 12345;
        std::vector<int> q(3 * nq);
        for (int i = 0; i < nq; ++i) {
            q[3 * i] = (int)(rng_u32(&seed) % S);
            q[3 * i + 1] = (int)(rng_u32(&seed) % S);
            q[3 * i + 2] = i < (int)H.num_textures ? i : (int)(rng_u32(&seed) % H.num_textures);  // every layer at least once
        }
        int* d_q;
        float4* d_o;
        CK(cudaMalloc(&d_q, q.size() * 4));
        CK(cudaMalloc(&d_o, nq * sizeof(float4)));
        CK(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
        k_tex<<<(nq + 255) / 256, 256>>>((cudaTextureObject_t)dm.tex_obj, d_q, nq, S, d_o);
        CK(cudaGetLastError());
        std::vector<float4> o(nq);
        CK(cudaMemcpy(o.data(), d_o, nq * sizeof(float4), cudaMemcpyDeviceToHost));
        float lin_err, max_err = max_srgb_err(hm.textures_host, q, o, S, &lin_err);
        cudaTextureDesc td;
        CK(cudaGetTextureObjectTextureDesc(&td, (cudaTextureObject_t)dm.tex_obj));
        printf("  GPU layered %ux%u texture: sRGB=%d; %d texel-center fetches over %u layers: max %.3f 8-bit codes after re-encode "
               "(hardware decode vs exact EOTF: %.5f linear)\n", H.tex_size, H.tex_size, td.sRGB, nq, H.num_textures, max_err, lin_err);
        ck.expect(td.sRGB == 1 && H.tex_size == 512, "world texture not 512 sRGB=1");
        ck.expect(max_err <= 0.6f, "texture fetch mismatch %.3f codes", max_err);
        CK(cudaFree(d_q));
        CK(cudaFree(d_o));
    }

    // --- lightmaps: texture object descriptors, texel-center exactness, coverage, sun-ray agreement
    {
        ck.expect(H.lm_size == CS2_LM_SIZE && dm.lm_irr_obj && dm.lm_shd_obj, "lightmaps missing (lm_size %u)", H.lm_size);
        cudaTextureDesc ti, ts;
        CK(cudaGetTextureObjectTextureDesc(&ti, (cudaTextureObject_t)dm.lm_irr_obj));
        CK(cudaGetTextureObjectTextureDesc(&ts, (cudaTextureObject_t)dm.lm_shd_obj));
        cudaResourceDesc ri;
        CK(cudaGetTextureObjectResourceDesc(&ri, (cudaTextureObject_t)dm.lm_irr_obj));
        cudaChannelFormatDesc chi;
        cudaExtent exi;
        unsigned fl;
        CK(cudaArrayGetInfo(&chi, &exi, &fl, ri.res.array.array));
        bool desc_ok = ti.addressMode[0] == cudaAddressModeClamp && ti.filterMode == cudaFilterModeLinear && ti.normalizedCoords == 1 &&
                       ti.readMode == cudaReadModeElementType && ti.sRGB == 0 && chi.f == cudaChannelFormatKindFloat && chi.x == 16 &&
                       ts.addressMode[0] == cudaAddressModeClamp && ts.filterMode == cudaFilterModeLinear && ts.normalizedCoords == 1 &&
                       ts.readMode == cudaReadModeNormalizedFloat && ts.sRGB == 0 && exi.width == H.lm_size && exi.height == H.lm_size;
        printf("  lightmap tex objects: irr %zux%zu RGBA%dF clamp/linear/normalized/element sRGB=%d; shd clamp/linear/normalized-float sRGB=%d -> %s\n",
               exi.width, exi.height, chi.x, ti.sRGB, ts.sRGB, desc_ok ? "ok" : "WRONG");
        ck.expect(desc_ok, "lightmap texture descriptors wrong");

        const int S = (int)H.lm_size, nq = 1 << 16;
        uint64_t seed = 777;
        std::vector<float2> uv(nq);
        std::vector<int> xy(2 * nq);
        for (int i = 0; i < nq; ++i) {
            xy[2 * i] = (int)(rng_u32(&seed) % S);
            xy[2 * i + 1] = (int)(rng_u32(&seed) % S);
            uv[i] = make_float2((xy[2 * i] + 0.5f) / S, (xy[2 * i + 1] + 0.5f) / S);
        }
        float2* d_uv;
        float4 *d_oi, *d_os;
        CK(cudaMalloc(&d_uv, nq * sizeof(float2)));
        CK(cudaMalloc(&d_oi, nq * sizeof(float4)));
        CK(cudaMalloc(&d_os, nq * sizeof(float4)));
        CK(cudaMemcpy(d_uv, uv.data(), nq * sizeof(float2), cudaMemcpyHostToDevice));
        k_lm<<<(nq + 255) / 256, 256>>>((cudaTextureObject_t)dm.lm_irr_obj, (cudaTextureObject_t)dm.lm_shd_obj, d_uv, nq, d_oi, d_os);
        CK(cudaGetLastError());
        std::vector<float4> oi(nq), os(nq);
        CK(cudaMemcpy(oi.data(), d_oi, nq * sizeof(float4), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(os.data(), d_os, nq * sizeof(float4), cudaMemcpyDeviceToHost));
        float ei = 0, es = 0;
        for (int i = 0; i < nq; ++i) {
            size_t px = (size_t)xy[2 * i + 1] * S + xy[2 * i];
            float gi[4] = {oi[i].x, oi[i].y, oi[i].z, oi[i].w}, gs[4] = {os[i].x, os[i].y, os[i].z, os[i].w};
            for (int k = 0; k < 4; ++k) {
                float ref = half_bits_to_float(hm.lm_irr_host[px * 4 + k]);
                ei = std::max(ei, fabsf(gi[k] - ref) / std::max(1.0f, fabsf(ref)));
                es = std::max(es, fabsf(gs[k] - hm.lm_shd_host[px * 4 + k] / 255.0f));
            }
        }
        printf("  lightmap texel-center fetches (%d): irradiance max rel err %.2e, shadow max |err| %.2e\n", nq, ei, es);
        ck.expect(ei < 1e-3f && es < 1e-3f, "lightmap fetch mismatch");
        CK(cudaFree(d_uv));
        CK(cudaFree(d_oi));
        CK(cudaFree(d_os));

        // Coverage over all vis tris + GPU sun-ray agreement on sun-facing lightmapped tris.
        size_t n_lm = 0;
        std::vector<uint32_t> ids;
        uint32_t stride = std::max<uint32_t>(1, H.num_vis_tris / 300000);
        for (uint32_t i = 0; i < H.num_vis_tris; ++i) {
            const CS2VisTriAttr& a = hm.vis_attrs[i];
            if (!(a.flags & CS2_TRI_HAS_LM)) continue;
            ++n_lm;
            if (i % stride || (a.flags & CS2_TRI_ALPHA_BLEND)) continue;
            float nl = a.normal[0] * H.sun_dir[0] + a.normal[1] * H.sun_dir[1] + a.normal[2] * H.sun_dir[2];
            if (nl >= 0.3f) ids.push_back(i);
        }
        uint32_t* d_ids;
        int* d_out;
        const int n = (int)ids.size();
        CK(cudaMalloc(&d_ids, std::max(n, 1) * 4));
        CK(cudaMalloc(&d_out, std::max(n, 1) * 4));
        CK(cudaMemcpy(d_ids, ids.data(), n * 4, cudaMemcpyHostToDevice));
        k_sun<<<(n + 127) / 128, 128>>>(dm, d_ids, n, d_out);
        CK(cudaGetLastError());
        std::vector<int> r(n);
        CK(cudaMemcpy(r.data(), d_out, n * 4, cudaMemcpyDeviceToHost));
        int agree = 0, ray_lit = 0, irr_nz = 0;
        for (int v : r) { agree += ((v & 1) != 0) == ((v & 2) != 0); ray_lit += v & 1; irr_nz += (v & 4) != 0; }
        double agree_pct = 100.0 * agree / std::max(n, 1);
        printf("  lightmap UV coverage: %zu / %u vis tris have CS2_TRI_HAS_LM (%.2f%%); GPU sun-ray vs baked mask (1-R) on %d sun-facing tris "
               "(%.1f%% ray-lit): %.2f%% agree; non-zero HDR irradiance at %.2f%% of their centroids\n",
               n_lm, H.num_vis_tris, 100.0 * n_lm / H.num_vis_tris, n, 100.0 * ray_lit / std::max(n, 1), agree_pct,
               100.0 * irr_nz / std::max(n, 1));
        ck.expect(n_lm * 2 > H.num_vis_tris && agree_pct > 75.0 && irr_nz * 100 > n * 95, "lightmap coverage/agreement too low");
        CK(cudaFree(d_ids));
        CK(cudaFree(d_out));
    }

    // --- BLEND overlays + real skyline geometry (material names from the baker's sidecar)
    {
        std::vector<uint8_t> sky_mat(H.num_materials, 0);
        std::string side = std::string(path) + ".materials.txt";
        FILE* f = fopen(side.c_str(), "r");
        char line[2048];
        int sky_mats = 0;
        while (f && fgets(line, sizeof line, f)) {
            if (line[0] == '#') continue;
            int id = atoi(line);
            std::string s(line);
            for (auto& c : s) c = (char)tolower((unsigned char)c);
            size_t p = 0;
            for (int col = 0; col < 4 && p != std::string::npos; ++col) p = s.find('\t', p + 1);
            std::string name = p == std::string::npos ? "" : s.substr(p + 1, s.find('\t', p + 1) - p - 1);
            if (id >= 0 && id < (int)H.num_materials && name.find("skybox") != std::string::npos) { sky_mat[id] = 1; ++sky_mats; }
        }
        if (f) fclose(f);
        size_t sky = 0, blend = 0, blend_mat_mismatch = 0, mask = 0;
        for (uint32_t i = 0; i < H.num_vis_tris; ++i) {
            const CS2VisTriAttr& a = hm.vis_attrs[i];
            sky += sky_mat[a.mat_id];
            blend += (a.flags & CS2_TRI_ALPHA_BLEND) != 0;
            mask += (a.flags & CS2_TRI_ALPHA_TEST) != 0;
            blend_mat_mismatch += ((a.flags & CS2_TRI_ALPHA_BLEND) != 0) != ((hm.materials[a.mat_id].flags & CS2_TRI_ALPHA_BLEND) != 0);
        }
        size_t blend_mats = 0;
        for (uint32_t m = 0; m < H.num_materials; ++m) blend_mats += (hm.materials[m].flags & CS2_TRI_ALPHA_BLEND) != 0;
        printf("  overlays: %zu CS2_TRI_ALPHA_BLEND tris over %zu BLEND materials (tri/material flag mismatches %zu), %zu MASK tris; "
               "skyline: %zu tris on %d skybox materials\n", blend, blend_mats, blend_mat_mismatch, mask, sky, sky_mats);
        ck.expect(blend > 0 && blend_mat_mismatch == 0, "BLEND overlay tris missing or flags inconsistent");
        if (strcmp(H.map_name, "de_nuke") == 0) ck.expect(sky > 0, "de_nuke skyline triangles missing");
    }

    // --- nav: O(1) grid lookup + next_hop walks on GPU for spawn<->spawn and spawn->site
    {
        const uint32_t N = H.num_nav_areas;
        ck.expect(N > 1000 && dm.nav_areas && dm.nav_next_hop && dm.nav_grid, "nav data missing (%u areas)", N);
        int grid_filled = 0;
        for (uint32_t i = 0; i < H.nav_grid_res * H.nav_grid_res; ++i) grid_filled += hm.nav_grid[i] >= 0;
        uint64_t reach = 0;
        for (uint64_t i = 0; i < (uint64_t)N * N; ++i) reach += hm.nav_next_hop[i] != 0xFFFF;
        auto center = [](const float* mn, const float* mx, float* o) { o[0] = 0.5f * (mn[0] + mx[0]); o[1] = 0.5f * (mn[1] + mx[1]); o[2] = mn[2]; };
        float sa[3], sb[3];
        center(H.site_a_min, H.site_a_max, sa);
        center(H.site_b_min, H.site_b_max, sb);
        std::vector<float> pairs;
        auto add = [&](const float* a, const float* b) { pairs.insert(pairs.end(), {a[0], a[1], a[2], b[0], b[1], b[2]}); };
        int n_ss = 0;
        for (uint32_t c = 0; c < H.num_ct_spawns; ++c)
            for (uint32_t t = 0; t < H.num_t_spawns; ++t) { add(H.ct_spawns[c].pos, H.t_spawns[t].pos); add(H.t_spawns[t].pos, H.ct_spawns[c].pos); n_ss += 2; }
        for (uint32_t c = 0; c < H.num_ct_spawns; ++c) { add(H.ct_spawns[c].pos, sa); add(H.ct_spawns[c].pos, sb); }
        for (uint32_t t = 0; t < H.num_t_spawns; ++t) { add(H.t_spawns[t].pos, sa); add(H.t_spawns[t].pos, sb); }
        const int np = (int)pairs.size() / 6;
        float* d_p;
        int* d_o;
        CK(cudaMalloc(&d_p, pairs.size() * 4));
        CK(cudaMalloc(&d_o, np * 4));
        CK(cudaMemcpy(d_p, pairs.data(), pairs.size() * 4, cudaMemcpyHostToDevice));
        k_nav<<<(np + 63) / 64, 64>>>(dm, d_p, np, d_o);
        CK(cudaGetLastError());
        std::vector<int> o(np);
        CK(cudaMemcpy(o.data(), d_o, np * 4, cudaMemcpyDeviceToHost));
        int ok_ss = 0, ok_site = 0, unresolved = 0, unreachable = 0, max_h = 0;
        for (int i = 0; i < np; ++i) {
            if (o[i] >= 0) { (i < n_ss ? ok_ss : ok_site)++; max_h = std::max(max_h, o[i]); }
            else if (o[i] == -1) ++unresolved;
            else ++unreachable;
        }
        const int n_site = np - n_ss;
        printf("  nav: %u areas (site A area %u, site B area %u); grid %ux%u: %d cells filled; %.2f%% of ordered area pairs reachable\n", N,
               H.site_a_nav, H.site_b_nav, H.nav_grid_res, H.nav_grid_res, grid_filled, 100.0 * reach / ((double)N * N));
        printf("  nav GPU (grid lookup + next_hop walk): CT<->T spawn %d/%d, spawn->bombsite %d/%d reachable (%.2f%% total; %d unresolved, "
               "%d unreachable; longest %d hops)\n", ok_ss, n_ss, ok_site, n_site, 100.0 * (ok_ss + ok_site) / np, unresolved, unreachable, max_h);
        ck.expect((ok_ss + ok_site) * 100 >= np * 95, "nav reachability < 95%%");
        CK(cudaFree(d_p));
        CK(cudaFree(d_o));
    }

    // --- shared model pack (loaded automatically with the map): checked in full once
    static bool models_done = false;
    if (!models_done) {
        models_done = true;
        const CS2ModelPack& mp = hm.models;
        const CS2ModelPackMeta& MH = mp.hdr;
        static const char* kWpn[CS2_WORLD_WEAPONS] = {
            "Glock", "USP-S", "Deagle", "AK-47", "M4A4", "AWP", "M4A1-S", "KnifeCT", "KnifeT", "HEGren", "C4",
            "Galil", "FAMAS", "MP9", "MAC10", "5-7", "P250", "Tec9", "SSG08", "P2000", "Elite", "CZ75", "R8",
            "MP7", "MP5SD", "UMP45", "P90", "Bizon", "Nova", "XM1014", "MAG7", "Sawed", "M249", "Negev",
            "SG553", "AUG", "G3SG1", "SCAR20", "Zeus", "Flash", "Smoke", "Molotov", "Incen", "Decoy",
            "Bayonet", "Karambit", "M9", "Tactical", "Butterfly", "Canis", "Stiletto", "Talon"
        };
        static const char* kVmWpn[CS2_VM_WEAPONS] = {
            "Glock", "USP-S", "Deagle", "AK-47", "M4A4", "AWP", "M4A1-S", "Knife", "HEGren", "C4"
        };
        static const char* kVmArms[CS2_VM_ARMS_CLASSES] = {
            "ArmGlk", "ArmHkp", "ArmDgl", "ArmAK", "ArmM4", "ArmAWP", "ArmGrn", "ArmKnf"
        };
        static char kNameBuf[CS2_NUM_MODELS][32];
        const char* kNames[CS2_NUM_MODELS];
        for (int s = 0; s < CS2_NUM_MODELS; ++s) {   // v6 slot layout (cs2_types.h)
            if (s < CS2_MDL_WPN_GLOCK) {
                const int p = s % CS2_CHAR_POSES;
                const char* team = s < CS2_MDL_T_PHOENIX ? "CT" : "T";
                if (p == CS2_POSE_IDLE_RIFLE) snprintf(kNameBuf[s], 32, "%s idle_rifle", team);
                else if (p < CS2_POSE_RUN_E0) snprintf(kNameBuf[s], 32, "%s run_n %d", team, p - CS2_POSE_RUN_N0);
                else if (p < CS2_POSE_RUN_W0) snprintf(kNameBuf[s], 32, "%s run_e %d", team, p - CS2_POSE_RUN_E0);
                else if (p < CS2_POSE_RUN_S0) snprintf(kNameBuf[s], 32, "%s run_w %d", team, p - CS2_POSE_RUN_W0);
                else if (p < CS2_POSE_CROUCH) snprintf(kNameBuf[s], 32, "%s run_s %d", team, p - CS2_POSE_RUN_S0);
                else if (p <= CS2_POSE_DEATH) {
                    static const char* kTail[5] = {"crouch", "jump", "idle_pistol", "run_pistol", "death"};
                    snprintf(kNameBuf[s], 32, "%s %s", team, kTail[p - CS2_POSE_CROUCH]);
                } else if (p == CS2_POSE_IDLE_KNIFE) snprintf(kNameBuf[s], 32, "%s idle_knife", team);
                else if (p < CS2_POSE_IDLE_RIFLE_UP) snprintf(kNameBuf[s], 32, "%s run_knife %d", team, p - CS2_POSE_RUN_KNIFE0);
                else {
                    static const char* kPitch[6] = {"rif_up", "rif_dn", "cr_up", "cr_dn", "pis_up", "pis_dn"};
                    snprintf(kNameBuf[s], 32, "%s %s", team, kPitch[p - CS2_POSE_IDLE_RIFLE_UP]);
                }
            } else if (s < CS2_MDL_VM_BASE) snprintf(kNameBuf[s], 32, "%s", kWpn[s - CS2_MDL_WPN_GLOCK]);
            else {
                const int v = s - CS2_MDL_VM_BASE, team_v = v / CS2_VM_PER_TEAM, lv = v % CS2_VM_PER_TEAM;
                if (lv < CS2_VM_COMBINED_PER_TEAM) {
                    int wi, f;
                    if (lv < CS2_VM_FULL_WEAPONS * CS2_VM_FRAMES) { wi = lv / CS2_VM_FRAMES; f = lv % CS2_VM_FRAMES; }
                    else {
                        const int sv = lv - CS2_VM_FULL_WEAPONS * CS2_VM_FRAMES;
                        wi = CS2_VM_FULL_WEAPONS + sv / CS2_VM_SIMPLE_FRAMES;
                        const int sf = sv % CS2_VM_SIMPLE_FRAMES;
                        f = sf == 0 ? CS2_VM_IDLE : (CS2_VM_DRAW0 + sf - 1);
                    }
                    const char* fr = f == CS2_VM_IDLE ? "idle" : f < CS2_VM_DRAW0 ? "reload" : f < CS2_VM_SHOOT ? "draw" : "shoot1";
                    snprintf(kNameBuf[s], 32, "vm %s %s %s%d", team_v ? "CT" : "T", kVmWpn[wi], fr, f);
                } else {
                    const int av = lv - CS2_VM_COMBINED_PER_TEAM;
                    int ai, f;
                    if (av < CS2_VM_ARMS_FULL * CS2_VM_FRAMES) { ai = av / CS2_VM_FRAMES; f = av % CS2_VM_FRAMES; }
                    else {
                        const int sv = av - CS2_VM_ARMS_FULL * CS2_VM_FRAMES;
                        ai = CS2_VM_ARMS_FULL + sv / CS2_VM_SIMPLE_FRAMES;
                        const int sf = sv % CS2_VM_SIMPLE_FRAMES;
                        f = sf == 0 ? CS2_VM_IDLE : (CS2_VM_DRAW0 + sf - 1);
                    }
                    snprintf(kNameBuf[s], 32, "va %s %s f%d", team_v ? "CT" : "T", kVmArms[ai], f);
                }
            }
            kNames[s] = kNameBuf[s];
        }
        printf("  models: %u models, %u nodes, %u tris, %u materials, %u albedo + %u pbr textures; GPU tex_obj %llu pbr_obj %llu\n",
               MH.num_models, MH.total_nodes, MH.total_tris, MH.num_materials, MH.num_textures, MH.num_pbr_textures,
               (unsigned long long)dm.models.tex_obj, (unsigned long long)dm.models.pbr_tex_obj);
        ck.expect(MH.num_models == CS2_NUM_MODELS && dm.models.tex_obj && dm.models.nodes, "model pack not uploaded");
        for (int s = 0; s < CS2_NUM_MODELS; ++s) {
            const CS2ModelDesc& d = mp.descs[s];
            uint32_t depth, leaves;
            Check mc;
            validate_bvh(kNames[s], mp.nodes + d.node_offset, d.num_nodes, mp.tris + d.tri_offset, d.num_tris, mc, &depth, &leaves);
            ck.fails += mc.fails;
            // 32 horizontal rays from +X toward -X across the model's YZ box, GPU vs CPU.
            std::vector<float> ro, rd;
            for (int k = 0; k < 32; ++k) {
                if (s >= CS2_MDL_WPN_GLOCK && s < CS2_MDL_VM_BASE) {
                    float fx = d.bmin[0] + (k % 8 + 0.5f) / 8 * (d.bmax[0] - d.bmin[0]);
                    float fz = d.bmin[2] + (k / 8 + 0.5f) / 4 * (d.bmax[2] - d.bmin[2]);
                    ro.insert(ro.end(), {fx, d.bmax[1] + 10.0f, fz});
                    rd.insert(rd.end(), {0.0f, -1.0f, 0.0f});
                } else {
                    float fy = d.bmin[1] + (k % 4 + 0.5f) / 4 * (d.bmax[1] - d.bmin[1]);
                    float fz = d.bmin[2] + (k / 4 + 0.5f) / 8 * (d.bmax[2] - d.bmin[2]);
                    ro.insert(ro.end(), {d.bmax[0] + 10.0f, fy, fz});
                    rd.insert(rd.end(), {-1.0f, 0.0f, 0.0f});
                }
            }
            float *d_ro, *d_rd;
            Hit* d_h;
            CK(cudaMalloc(&d_ro, ro.size() * 4));
            CK(cudaMalloc(&d_rd, rd.size() * 4));
            CK(cudaMalloc(&d_h, 32 * sizeof(Hit)));
            CK(cudaMemcpy(d_ro, ro.data(), ro.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_rd, rd.data(), rd.size() * 4, cudaMemcpyHostToDevice));
            k_model_rays<<<1, 32>>>(dm.models.nodes, dm.models.tris, dm.models.descs[s], d_ro, d_rd, 32, d_h);
            CK(cudaGetLastError());
            std::vector<Hit> g(32);
            CK(cudaMemcpy(g.data(), d_h, 32 * sizeof(Hit), cudaMemcpyDeviceToHost));
            int hits = 0, match = 0;
            for (int k = 0; k < 32; ++k) {
                Hit c = bvh_closest(mp.nodes + d.node_offset, mp.tris + d.tri_offset, d.num_nodes, &ro[3 * k], &rd[3 * k], 1e4f);
                hits += c.tri >= 0;
                match += (c.tri < 0) == (g[k].tri < 0) && (c.tri < 0 || fabsf(c.t - g[k].t) < 1e-3f);
            }
            printf("    [%d] %-9s %6u tris %6u nodes BVH depth %2u leaves %5u %s | bounds [%6.2f %6.2f %6.2f]..[%6.2f %6.2f %6.2f] | "
                   "GPU==CPU rays %d/32 (%d hit)\n", s, kNames[s], d.num_tris, d.num_nodes, depth, leaves, mc.fails ? "INVALID" : "valid",
                   d.bmin[0], d.bmin[1], d.bmin[2], d.bmax[0], d.bmax[1], d.bmax[2], match, hits);
            ck.expect(match == 32 && hits > 0, "model %d GPU/CPU ray mismatch or no hits", s);
            if (s < CS2_MDL_WPN_GLOCK && s % CS2_CHAR_POSES == CS2_POSE_DEATH)   // fallen body lies on the floor
                ck.expect(fabsf(d.bmin[2] - 1.0f) < 0.05f && d.bmax[2] - d.bmin[2] < 30.0f && d.bmax[0] - d.bmin[0] > 55.0f,
                          "death pose %d not lying flat 1 in above z=0", s);
            else if (s < CS2_MDL_WPN_GLOCK) {   // animated poses: jump lifts/tucks the feet, crouch is ~55 in tall
                const int pose = s % CS2_CHAR_POSES;
                const float lift = ((pose >= CS2_POSE_RUN_N0 && pose < CS2_POSE_CROUCH) || (pose >= CS2_POSE_RUN_KNIFE0 && pose < CS2_POSE_IDLE_RIFLE_UP)) ? 5.0f : 2.0f;
                ck.expect(d.bmin[2] > -3.0f && d.bmin[2] < lift && d.bmax[2] > 42.0f, "character %d not standing on z=0", s);
            }
            else if (s >= CS2_MDL_VM_BASE) {   // reload/draw frames lift the weapon (AWP reload reaches ~15 in)
                const int lv = (s - CS2_MDL_VM_BASE) % CS2_VM_PER_TEAM;
                int f = CS2_VM_IDLE;
                if (lv < CS2_VM_FULL_WEAPONS * CS2_VM_FRAMES) f = lv % CS2_VM_FRAMES;
                else if (lv < CS2_VM_COMBINED_PER_TEAM) {
                    const int sf = (lv - CS2_VM_FULL_WEAPONS * CS2_VM_FRAMES) % CS2_VM_SIMPLE_FRAMES;
                    f = sf == 0 ? CS2_VM_IDLE : (CS2_VM_DRAW0 + sf - 1);
                } else {
                    const int av = lv - CS2_VM_COMBINED_PER_TEAM;
                    if (av < CS2_VM_ARMS_FULL * CS2_VM_FRAMES) f = av % CS2_VM_FRAMES;
                    else {
                        const int sf = (av - CS2_VM_ARMS_FULL * CS2_VM_FRAMES) % CS2_VM_SIMPLE_FRAMES;
                        f = sf == 0 ? CS2_VM_IDLE : (CS2_VM_DRAW0 + sf - 1);
                    }
                }
                const float zcap = (f == CS2_VM_IDLE || f == CS2_VM_SHOOT) ? 12.0f : 18.0f;
                ck.expect(d.attach_pos[0] > 0.0f && d.bmax[2] < zcap, "viewmodel %d muzzle/wpn not in front of / arms not below the eye", s);
            }
            else if (s <= CS2_MDL_WPN_M4A1S)
                ck.expect(d.bmax[0] - d.bmin[0] > d.bmax[2] - d.bmin[2] && d.bmin[0] < 0.5f && d.bmax[0] > 0.0f,
                          "weapon %d barrel not along +X through the grip", s);
            else
                ck.expect(d.bmax[0] > d.bmin[0] && d.bmax[2] > d.bmin[2], "equipment %d degenerate AABB", s);
            CK(cudaFree(d_ro));
            CK(cudaFree(d_rd));
            CK(cudaFree(d_h));
        }
        // Model texture fetches vs host (sRGB decode), every layer.
        const int S = (int)MH.tex_size, nq = 1 << 14;
        uint64_t seed = 4242;
        std::vector<int> q(3 * nq);
        for (int i = 0; i < nq; ++i) {
            q[3 * i] = (int)(rng_u32(&seed) % S);
            q[3 * i + 1] = (int)(rng_u32(&seed) % S);
            q[3 * i + 2] = i < (int)MH.num_textures ? i : (int)(rng_u32(&seed) % MH.num_textures);
        }
        int* d_q;
        float4* d_o;
        CK(cudaMalloc(&d_q, q.size() * 4));
        CK(cudaMalloc(&d_o, nq * sizeof(float4)));
        CK(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
        k_tex<<<(nq + 255) / 256, 256>>>((cudaTextureObject_t)dm.models.tex_obj, d_q, nq, S, d_o);
        CK(cudaGetLastError());
        std::vector<float4> o(nq);
        CK(cudaMemcpy(o.data(), d_o, nq * sizeof(float4), cudaMemcpyDeviceToHost));
        cudaTextureDesc td;
        CK(cudaGetTextureObjectTextureDesc(&td, (cudaTextureObject_t)dm.models.tex_obj));
        float lin_err, err = max_srgb_err(mp.textures_host, q, o, S, &lin_err);
        printf("    model textures: sRGB=%d, %d texel-center fetches over %u layers: max %.3f 8-bit codes (%.5f linear)\n", td.sRGB, nq,
               MH.num_textures, err, lin_err);
        ck.expect(td.sRGB == 1 && err <= 0.6f, "model texture fetch mismatch");
        CK(cudaFree(d_q));
        CK(cudaFree(d_o));
    }

    // --- visual vs physics alignment over a grid of vertical rays
    {
        const int G = 64;
        std::vector<float> dz;
        int both = 0, only_p = 0, only_v = 0;
        float z0 = H.world_max[2] + 16.0f, tmax = H.world_max[2] - H.world_min[2] + 64.0f;
        for (int gy = 0; gy < G; ++gy)
            for (int gx = 0; gx < G; ++gx) {
                float o[3] = {H.world_min[0] + (gx + 0.5f) * (H.world_max[0] - H.world_min[0]) / G,
                              H.world_min[1] + (gy + 0.5f) * (H.world_max[1] - H.world_min[1]) / G, z0};
                float d[3] = {0, 0, -1};
                // ignore CLIP (sky clip / playerclip): invisible, has no visual counterpart
                Hit p = bvh_closest(hm.phys_nodes, hm.phys_tris, H.num_phys_nodes, o, d, tmax, 1u << CS2_SURF_CLIP);
                Hit v = bvh_closest(hm.vis_nodes, hm.vis_tris, H.num_vis_nodes, o, d, tmax);
                if (p.tri >= 0 && v.tri >= 0) { ++both; dz.push_back(fabsf(p.t - v.t)); }
                else if (p.tri >= 0) ++only_p;
                else if (v.tri >= 0) ++only_v;
            }
        size_t within4 = std::count_if(dz.begin(), dz.end(), [](float x) { return x <= 4.0f; });
        double frac4 = dz.empty() ? 0.0 : (double)within4 / dz.size();
        printf("  grid %dx%d top-down: both hit %d (phys-only %d, vis-only %d); |z_vis - z_phys| median %.2f p75 %.2f in; %.1f%% within 4 in\n", G,
               G, both, only_p, only_v, percentile(dz, 0.5), percentile(dz, 0.75), 100.0 * frac4);
        ck.expect(percentile(dz, 0.5) < 4.0 && frac4 > 0.6, "visual/physics misaligned");
    }

    // --- GPU visual-BVH ray throughput (closest hit, incoherent directions)
    {
        const int nr = 1 << 21;
        std::vector<float> o(3 * (size_t)nr), d(3 * (size_t)nr);
        uint64_t seed = 99;
        for (int i = 0; i < nr; ++i) {
            const CS2Spawn& s = (i & 1) ? H.t_spawns[i % H.num_t_spawns] : H.ct_spawns[i % H.num_ct_spawns];
            float u = rng_f(&seed) * 2 - 1, phi = rng_f(&seed) * 6.2831853f, r = sqrtf(1 - u * u);
            o[3 * i] = s.pos[0]; o[3 * i + 1] = s.pos[1]; o[3 * i + 2] = s.pos[2] + CS2_EYE_STAND_Z;
            d[3 * i] = r * cosf(phi); d[3 * i + 1] = r * sinf(phi); d[3 * i + 2] = u;
        }
        float *d_o2, *d_d2;
        Hit* d_h2;
        CK(cudaMalloc(&d_o2, o.size() * 4));
        CK(cudaMalloc(&d_d2, d.size() * 4));
        CK(cudaMalloc(&d_h2, (size_t)nr * sizeof(Hit)));
        CK(cudaMemcpy(d_o2, o.data(), o.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_d2, d.data(), d.size() * 4, cudaMemcpyHostToDevice));
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        k_rays<<<nr / 128, 128>>>(dm, d_o2, d_d2, 1e5f, nr, 0, d_h2);  // warm-up
        CK(cudaEventRecord(e0));
        const int reps = 5;
        for (int r = 0; r < reps; ++r) k_rays<<<nr / 128, 128>>>(dm, d_o2, d_d2, 1e5f, nr, 0, d_h2);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        std::vector<Hit> h(nr);
        CK(cudaMemcpy(h.data(), d_h2, (size_t)nr * sizeof(Hit), cudaMemcpyDeviceToHost));
        size_t hits = std::count_if(h.begin(), h.end(), [](const Hit& x) { return x.tri >= 0; });
        // CPU cross-check on a subset of the incoherent rays.
        int agree = 0, ties = 0, up = 0, up_hit = 0;
        const int ncheck = 4096;
        for (int i = 0; i < ncheck; ++i) {
            Hit c = bvh_closest(hm.vis_nodes, hm.vis_tris, H.num_vis_nodes, &o[3 * (size_t)i], &d[3 * (size_t)i], 1e5f);
            // Same hit/miss and same distance; the tri id may differ only on coplanar
            // overlapping surfaces where FMA rounding breaks the tie differently.
            bool same = (c.tri < 0) == (h[i].tri < 0) && (c.tri < 0 || fabsf(c.t - h[i].t) < 1e-3f * std::max(1.0f, c.t));
            agree += same;
            ties += same && c.tri != h[i].tri;
            if (!same && getenv("CS2_TEST_VERBOSE"))
                printf("    mismatch ray %d: cpu tri %d t %.5f | gpu tri %d t %.5f\n", i, c.tri, c.t, h[i].tri, h[i].t);
            if (d[3 * (size_t)i + 2] > 0.5f) { ++up; up_hit += c.tri >= 0; }
        }
        printf("  incoherent rays: GPU==CPU hit distance %d/%d (%d coplanar tie-breaks picked a different tri); dir.z > 0.5 rays hitting geometry: %d/%d\n",
               agree, ncheck, ties, up_hit, up);
        ck.expect(agree == ncheck, "GPU/CPU incoherent ray mismatch (%d/%d)", agree, ncheck);
        printf("  GPU vis BVH closest-hit: %.1f Mrays/s (%d incoherent rays from spawn eyes, %.1f%% hit; reference kernel, not the renderer)\n",
               reps * (double)nr / (ms * 1e3), nr, 100.0 * hits / nr);
        CK(cudaFree(d_o2));
        CK(cudaFree(d_d2));
        CK(cudaFree(d_h2));
        CK(cudaEventDestroy(e0));
        CK(cudaEventDestroy(e1));
    }

    cs2_map_free_gpu(&dm);
    cs2_map_free_host(&hm);
    printf("  RESULT %s: %s (%d failures)\n", path, ck.fails ? "FAIL" : "PASS", ck.fails);
    return ck.fails ? 1 : 0;
}

int main(int argc, char** argv) {
    int dev = 0;
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    printf("cs2_bake_test on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    std::vector<const char*> maps;
    for (int i = 1; i < argc; ++i) maps.push_back(argv[i]);
    if (maps.empty()) maps.push_back("/scratch/cs2sim/cache/de_dust2.cs2map");
    int fails = 0;
    for (const char* m : maps) fails += test_map(m);
    printf("%s: %zu map(s), %d failed\n", fails ? "FAIL" : "PASS", maps.size(), fails);
    return fails ? 1 : 0;
}
