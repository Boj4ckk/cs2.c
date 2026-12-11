/* Self-contained unit + perf test for the Lane C renderer (Zero-Crutch V2).
 * Builds a synthetic textured courtyard (lightmapped sand floor with a baked shadow band, brick walls,
 * wood crates, pillars, alpha-tested chainlink fence, a BLEND decal, untextured metal doors) with a
 * binned-SAH BVH2, plus a synthetic CS2ModelPack (CT/T characters + rifles, 96x96 textures), then:
 *   0. checks hardware sRGB decode and linear-light mips on the texture path,
 *   1. checks GPU depth against a CPU brute-force tracer (players/viewmodel off),
 *   2. renders full-feature frames (models, viewmodel, shadows, depth): no CUDA errors / NaN depth,
 *      sane luma, writes /tmp/test_render_unit.png (+ _hero.png, _64.png),
 *   3. feature checks: baked lightmap shadow, BLEND decal, model players, viewmodel early-out,
 *      volumetric smoke, molotov fire, flying grenade, flashbang whiteout, capsule fallback,
 *   4. benchmarks 64x64 .. 640x360 (skipped with --no-bench, e.g. under compute-sanitizer).
 *
 * Build: nvcc -O3 -arch=sm_120 -I csrc/common csrc/render/test_render_unit.cu csrc/render/cs2_render.cu \
 *            -o out/bin/test_render_unit
 * Run:   CUDA_VISIBLE_DEVICES=3 out/bin/test_render_unit [--no-bench]
 */
#include "renderer/raytracer.h"

#include <cuda_fp16.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <vector>

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (cudaError_t)(x);                                                       \
        if (e_ != cudaSuccess) {                                                                 \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorName(e_), __FILE__, __LINE__, \
                    cudaGetErrorString(e_));                                                     \
            exit(1);                                                                             \
        }                                                                                        \
    } while (0)

static int g_fail = 0;
#define EXPECT(cond, ...)                                       \
    do {                                                        \
        if (!(cond)) { printf("  FAIL: " __VA_ARGS__); printf("\n"); ++g_fail; } \
        else { printf("  ok:   " __VA_ARGS__); printf("\n"); } \
    } while (0)

/* ------------------------------------------------------------------------------------------ */
/* Tiny math                                                                                    */
/* ------------------------------------------------------------------------------------------ */
struct V3 { float x, y, z; };
static V3 v3(float x, float y, float z) { return {x, y, z}; }
static V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static V3 operator*(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static V3 norm(V3 a) { float l = sqrtf(dot(a, a)); return l > 0 ? a * (1.f / l) : v3(0, 0, 1); }
static float vmin(float a, float b) { return a < b ? a : b; }
static float vmax(float a, float b) { return a > b ? a : b; }

static uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b; x ^= x >> 16;
    return x;
}
static float hash01(uint32_t x) { return (hash_u32(x) & 0xffffff) / 16777216.f; }

/* ------------------------------------------------------------------------------------------ */
/* Synthetic scene                                                                              */
/* ------------------------------------------------------------------------------------------ */
enum { MAT_SAND, MAT_BRICK, MAT_WOOD, MAT_FENCE, MAT_METAL, MAT_DECAL, MAT_COUNT };
enum { TEX_SAND, TEX_BRICK, TEX_WOOD, TEX_FENCE, TEX_COUNT };
static const float kWorldH = 1000.f;

struct Scene {
    std::vector<CS2TriGeom> geom;
    std::vector<CS2VisTriAttr> attr;
    std::vector<CS2Material> mats;
    std::vector<uint8_t> tex;  /* TEX_COUNT x 512 x 512 x 4 */
    std::vector<CS2BVHNode> nodes;
};

static void add_tri(Scene& s, V3 a, V3 b, V3 c, const float uv[6], int mat, uint32_t flags) {
    CS2TriGeom g = {};
    V3 e1 = b - a, e2 = c - a;
    g.v0[0] = a.x; g.v0[1] = a.y; g.v0[2] = a.z;
    g.e1[0] = e1.x; g.e1[1] = e1.y; g.e1[2] = e1.z;
    g.e2[0] = e2.x; g.e2[1] = e2.y; g.e2[2] = e2.z;
    CS2VisTriAttr t = {};
    V3 n = norm(cross(e1, e2));
    t.normal[0] = n.x; t.normal[1] = n.y; t.normal[2] = n.z;
    t.mat_id = mat;
    memcpy(t.uv0, uv, 6 * sizeof(float));
    t.color_rgba8 = 0xffffffffu;
    t.flags = flags;
    if (flags & CS2_TRI_HAS_LM) {   /* lightmap UV = world xy over the courtyard */
        V3 p[3] = {a, b, c};
        float* lm[3] = {t.lmuv0, t.lmuv1, t.lmuv2};
        for (int k = 0; k < 3; ++k) {
            lm[k][0] = (p[k].x + kWorldH) / (2 * kWorldH);
            lm[k][1] = (p[k].y + kWorldH) / (2 * kWorldH);
        }
    }
    s.geom.push_back(g);
    s.attr.push_back(t);
}

static void add_quad(Scene& s, V3 p0, V3 p1, V3 p2, V3 p3, float rep_u, float rep_v, int mat, uint32_t flags = 0) {
    float uvA[6] = {0, 0, rep_u, 0, rep_u, rep_v};
    float uvB[6] = {0, 0, rep_u, rep_v, 0, rep_v};
    add_tri(s, p0, p1, p2, uvA, mat, flags);
    add_tri(s, p0, p2, p3, uvB, mat, flags);
}

static void add_box(Scene& s, V3 lo, V3 hi, int mat, float tile) {
    float sx = (hi.x - lo.x) / tile, sy = (hi.y - lo.y) / tile, sz = (hi.z - lo.z) / tile;
    V3 c[8] = {{lo.x, lo.y, lo.z}, {hi.x, lo.y, lo.z}, {hi.x, hi.y, lo.z}, {lo.x, hi.y, lo.z},
               {lo.x, lo.y, hi.z}, {hi.x, lo.y, hi.z}, {hi.x, hi.y, hi.z}, {lo.x, hi.y, hi.z}};
    add_quad(s, c[4], c[5], c[6], c[7], sx, sy, mat);  /* top */
    add_quad(s, c[0], c[1], c[5], c[4], sx, sz, mat);  /* -y */
    add_quad(s, c[1], c[2], c[6], c[5], sy, sz, mat);  /* +x */
    add_quad(s, c[2], c[3], c[7], c[6], sx, sz, mat);  /* +y */
    add_quad(s, c[3], c[0], c[4], c[7], sy, sz, mat);  /* -x */
    add_quad(s, c[0], c[3], c[2], c[1], sx, sy, mat);  /* bottom */
}

static void make_textures(Scene& s) {
    const int N = CS2_TEX_SIZE;
    s.tex.assign((size_t)TEX_COUNT * N * N * 4, 255);
    for (int y = 0; y < N; ++y)
        for (int x = 0; x < N; ++x) {
            uint8_t* p;
            p = &s.tex[(((size_t)TEX_SAND * N + y) * N + x) * 4];
            float nz = hash01(x * 7919 + y * 104729) * 0.5f + hash01((x / 8) * 31 + (y / 8) * 977) * 0.5f;
            p[0] = (uint8_t)(196 + 30 * nz); p[1] = (uint8_t)(166 + 26 * nz); p[2] = (uint8_t)(118 + 20 * nz);
            p = &s.tex[(((size_t)TEX_BRICK * N + y) * N + x) * 4];
            int row = y / 32, bx = (x + (row & 1) * 32) % 64, by = y % 32;
            bool mortar = bx < 3 || by < 3;
            float bn = hash01((x + (row & 1) * 32) / 64 * 131 + row * 7) * 0.25f + hash01(x * 13 + y * 17) * 0.1f;
            if (mortar) { p[0] = 200; p[1] = 190; p[2] = 170; }
            else { p[0] = (uint8_t)(170 + 60 * bn); p[1] = (uint8_t)(95 + 30 * bn); p[2] = (uint8_t)(70 + 20 * bn); }
            p = &s.tex[(((size_t)TEX_WOOD * N + y) * N + x) * 4];
            int plank = x / 42;
            float grain = 0.5f + 0.5f * sinf(y * 0.35f + plank * 2.1f + sinf(x * 0.2f) * 2.f);
            bool gapw = (x % 42) < 2;
            float pv = hash01(plank * 911) * 0.3f;
            if (gapw) { p[0] = 50; p[1] = 35; p[2] = 20; }
            else { p[0] = (uint8_t)(150 + 50 * pv + 20 * grain); p[1] = (uint8_t)(110 + 30 * pv + 14 * grain); p[2] = (uint8_t)(60 + 18 * pv + 8 * grain); }
            p = &s.tex[(((size_t)TEX_FENCE * N + y) * N + x) * 4];
            int d1 = (x + y) % 32, d2 = (x - y + 1024) % 32;
            bool wire = d1 < 3 || d2 < 3;
            p[0] = 150; p[1] = 155; p[2] = 160; p[3] = wire ? 255 : 0;
        }
}

/* decal on the +x wall: red, 50% alpha, BLEND */
static const float kDecalY0 = 150.f, kDecalY1 = 330.f, kDecalZ0 = 20.f, kDecalZ1 = 140.f;

static void make_scene(Scene& s) {
    make_textures(s);
    s.mats.resize(MAT_COUNT);
    for (int m = 0; m < MAT_COUNT; ++m) {
        CS2Material& M = s.mats[m];
        memset(&M, 0, sizeof(M));
        M.base_color[0] = M.base_color[1] = M.base_color[2] = M.base_color[3] = 1.f;
        M.uv_scale[0] = M.uv_scale[1] = 1.f;
        M.tex_layer = m < TEX_COUNT ? m : -1;
        M.tex_layer2 = -1;
        M.pbr_layer = -1; M.roughness = 0.85f; M.metallic = 0.f; M.normal_scale = 1.f;
    }
    s.mats[MAT_FENCE].flags = 1;
    s.mats[MAT_FENCE].alpha_cutoff = 0.5f;
    s.mats[MAT_METAL].base_color[0] = 0.10f; s.mats[MAT_METAL].base_color[1] = 0.22f; s.mats[MAT_METAL].base_color[2] = 0.30f;
    s.mats[MAT_DECAL].flags = 8;
    s.mats[MAT_DECAL].base_color[0] = 0.80f; s.mats[MAT_DECAL].base_color[1] = 0.02f; s.mats[MAT_DECAL].base_color[2] = 0.02f;
    s.mats[MAT_DECAL].base_color[3] = 0.6f;

    const float H = kWorldH, WALL = 320.f;
    const int G = 24;
    for (int j = 0; j < G; ++j)
        for (int i = 0; i < G; ++i) {
            float x0 = -H + 2 * H * i / G, x1 = -H + 2 * H * (i + 1) / G;
            float y0 = -H + 2 * H * j / G, y1 = -H + 2 * H * (j + 1) / G;
            add_quad(s, v3(x0, y0, 0), v3(x1, y0, 0), v3(x1, y1, 0), v3(x0, y1, 0), (x1 - x0) / 128.f, (y1 - y0) / 128.f,
                     MAT_SAND, CS2_TRI_HAS_LM);
        }
    add_box(s, v3(-H - 32, -H - 32, 0), v3(H + 32, -H, WALL), MAT_BRICK, 128.f);
    add_box(s, v3(-H - 32, H, 0), v3(H + 32, H + 32, WALL), MAT_BRICK, 128.f);
    add_box(s, v3(-H - 32, -H, 0), v3(-H, H, WALL), MAT_BRICK, 128.f);
    add_box(s, v3(H, -H, 0), v3(H + 32, H, WALL), MAT_BRICK, 128.f);
    add_quad(s, v3(H - 0.5f, -120, 0), v3(H - 0.5f, 120, 0), v3(H - 0.5f, 120, 140), v3(H - 0.5f, -120, 140), 1, 1, MAT_METAL);
    add_quad(s, v3(H - 1.0f, kDecalY0, kDecalZ0), v3(H - 1.0f, kDecalY1, kDecalZ0), v3(H - 1.0f, kDecalY1, kDecalZ1),
             v3(H - 1.0f, kDecalY0, kDecalZ1), 1, 1, MAT_DECAL, CS2_TRI_ALPHA_BLEND | CS2_TRI_DOUBLE_SIDED);
    for (int k = 0; k < 40; ++k) {
        float cx = (hash01(k * 3 + 1) * 2 - 1) * (H - 150), cy = (hash01(k * 3 + 2) * 2 - 1) * (H - 150);
        if (fabsf(cy) < 330 && cx > -900) continue;          /* keep the duel lane open */
        float sz = 48 + 32 * hash01(k * 3 + 3);
        add_box(s, v3(cx - sz, cy - sz, 0), v3(cx + sz, cy + sz, 2 * sz), MAT_WOOD, 2 * sz);
        if (k % 3 == 0) add_box(s, v3(cx - sz * 0.5f, cy - sz * 0.5f, 2 * sz), v3(cx + sz * 0.5f, cy + sz * 0.5f, 3 * sz), MAT_WOOD, sz);
    }
    for (int k = 0; k < 12; ++k) {
        float a = k * 6.2831853f / 12.f;
        float cx = cosf(a) * 650, cy = sinf(a) * 650;
        add_box(s, v3(cx - 20, cy - 20, 0), v3(cx + 20, cy + 20, 260), MAT_BRICK, 64.f);
    }
    add_quad(s, v3(0, -300, 0), v3(0, -20, 0), v3(0, -20, 160), v3(0, -300, 160), 280.f / 96.f, 160.f / 96.f, MAT_FENCE,
             CS2_TRI_ALPHA_TEST | CS2_TRI_DOUBLE_SIDED);
}

/* ------------------------------------------------------------------------------------------ */
/* Binned SAH BVH2 (children adjacent, leaf <= 4 tris); indices relative to this soup           */
/* ------------------------------------------------------------------------------------------ */
struct AABB { V3 lo, hi; };
static AABB empty_box() { return {v3(1e30f, 1e30f, 1e30f), v3(-1e30f, -1e30f, -1e30f)}; }
static void grow(AABB& b, V3 p) {
    b.lo = v3(vmin(b.lo.x, p.x), vmin(b.lo.y, p.y), vmin(b.lo.z, p.z));
    b.hi = v3(vmax(b.hi.x, p.x), vmax(b.hi.y, p.y), vmax(b.hi.z, p.z));
}
static void grow(AABB& b, const AABB& o) {
    if (o.lo.x > o.hi.x) return;
    grow(b, o.lo); grow(b, o.hi);
}
static float area(const AABB& b) {
    V3 e = b.hi - b.lo;
    if (e.x < 0) return 0;
    return e.x * e.y + e.y * e.z + e.z * e.x;
}

struct Builder {
    std::vector<AABB> tb;
    std::vector<V3> cen;
    std::vector<int> idx;
    std::vector<CS2BVHNode>* nodes;

    void set_node(int ni, int first, int count) {
        AABB b = empty_box();
        for (int i = first; i < first + count; ++i) grow(b, tb[idx[i]]);
        CS2BVHNode& n = (*nodes)[ni];
        n.bmin[0] = b.lo.x; n.bmin[1] = b.lo.y; n.bmin[2] = b.lo.z;
        n.bmax[0] = b.hi.x; n.bmax[1] = b.hi.y; n.bmax[2] = b.hi.z;
        n.left_first = -(first + 1);
        n.count = count;
    }

    void split(int ni) {
        CS2BVHNode& n = (*nodes)[ni];
        int first = -(n.left_first + 1), count = n.count;
        if (count <= 2) return;
        AABB cb = empty_box();
        for (int i = first; i < first + count; ++i) grow(cb, cen[idx[i]]);
        const int B = 16;
        float best = 1e30f; int best_axis = -1, best_bin = -1;
        for (int ax = 0; ax < 3; ++ax) {
            float lo = (&cb.lo.x)[ax], hi = (&cb.hi.x)[ax];
            if (hi - lo < 1e-4f) continue;
            AABB bins[B]; int cnt[B] = {};
            for (int b = 0; b < B; ++b) bins[b] = empty_box();
            float sc = B / (hi - lo);
            for (int i = first; i < first + count; ++i) {
                int b = std::min(B - 1, (int)(((&cen[idx[i]].x)[ax] - lo) * sc));
                cnt[b]++; grow(bins[b], tb[idx[i]]);
            }
            float la[B - 1]; int lc[B - 1];
            AABB acc = empty_box(); int c = 0;
            for (int b = 0; b < B - 1; ++b) { grow(acc, bins[b]); c += cnt[b]; la[b] = area(acc); lc[b] = c; }
            acc = empty_box(); c = 0;
            for (int b = B - 1; b > 0; --b) {
                grow(acc, bins[b]); c += cnt[b];
                float cost = la[b - 1] * lc[b - 1] + area(acc) * c;
                if (lc[b - 1] > 0 && c > 0 && cost < best) { best = cost; best_axis = ax; best_bin = b; }
            }
        }
        AABB nb = empty_box();
        for (int i = first; i < first + count; ++i) grow(nb, tb[idx[i]]);
        float leaf_cost = area(nb) * count;
        if (best_axis < 0 || (count <= 4 && best >= leaf_cost)) return;
        float lo = (&cb.lo.x)[best_axis], hi = (&cb.hi.x)[best_axis];
        float sc = B / (hi - lo);
        int* mid = std::partition(&idx[first], &idx[first] + count, [&](int t) {
            return std::min(B - 1, (int)(((&cen[t].x)[best_axis] - lo) * sc)) < best_bin;
        });
        int lcount = (int)(mid - &idx[first]);
        if (lcount == 0 || lcount == count) return;
        int li = (int)nodes->size();
        nodes->resize(nodes->size() + 2);
        set_node(li, first, lcount);
        set_node(li + 1, first + lcount, count - lcount);
        (*nodes)[ni].left_first = li;
        (*nodes)[ni].count = 0;
        split(li);
        split(li + 1);
    }
};

static int bvh_depth(const std::vector<CS2BVHNode>& n, int i) {
    if (n[i].count > 0) return 1;
    return 1 + std::max(bvh_depth(n, n[i].left_first), bvh_depth(n, n[i].left_first + 1));
}

static void build_bvh(Scene& s) {
    Builder b;
    int n = (int)s.geom.size();
    b.tb.resize(n); b.cen.resize(n); b.idx.resize(n);
    for (int i = 0; i < n; ++i) {
        const CS2TriGeom& g = s.geom[i];
        V3 v0 = v3(g.v0[0], g.v0[1], g.v0[2]);
        V3 v1 = v0 + v3(g.e1[0], g.e1[1], g.e1[2]), v2 = v0 + v3(g.e2[0], g.e2[1], g.e2[2]);
        AABB bb = empty_box(); grow(bb, v0); grow(bb, v1); grow(bb, v2);
        b.tb[i] = bb; b.cen[i] = (bb.lo + bb.hi) * 0.5f; b.idx[i] = i;
    }
    s.nodes.clear();
    s.nodes.resize(1);
    b.nodes = &s.nodes;
    b.set_node(0, 0, n);
    b.split(0);
    std::vector<CS2TriGeom> g2(n);
    std::vector<CS2VisTriAttr> a2(n);
    for (int i = 0; i < n; ++i) { g2[i] = s.geom[b.idx[i]]; a2[i] = s.attr[b.idx[i]]; }
    s.geom.swap(g2);
    s.attr.swap(a2);
}

/* ------------------------------------------------------------------------------------------ */
/* Synthetic CS2ModelPack: blocky CT / T characters (feet at origin, x forward) + rifles         */
/* ------------------------------------------------------------------------------------------ */
static const int kMdlTex = 96;   /* deliberately not a power of two */
enum { MM_CT_CLOTH, MM_T_CLOTH, MM_SKIN, MM_GUN, MM_COUNT };

static void make_character(Scene& m, int cloth) {
    add_box(m, v3(-3.5f, 1.0f, 0.f), v3(3.5f, 6.5f, 34.f), cloth, 16.f);     /* left leg */
    add_box(m, v3(-3.5f, -6.5f, 0.f), v3(3.5f, -1.0f, 34.f), cloth, 16.f);   /* right leg */
    add_box(m, v3(-5.5f, -8.5f, 34.f), v3(5.5f, 8.5f, 57.f), cloth, 16.f);   /* torso */
    add_box(m, v3(-2.5f, 8.5f, 36.f), v3(2.5f, 12.f, 56.f), cloth, 16.f);    /* arms */
    add_box(m, v3(-2.5f, -12.f, 36.f), v3(2.5f, -8.5f, 56.f), cloth, 16.f);
    add_box(m, v3(-4.f, -4.f, 57.f), v3(4.5f, 4.f, 71.f), MM_SKIN, 16.f);    /* head */
}
static void make_rifle(Scene& m) {
    add_box(m, v3(-11.f, -0.8f, -2.5f), v3(14.f, 0.8f, 2.0f), MM_GUN, 8.f);  /* receiver + stock */
    add_box(m, v3(14.f, -0.4f, -0.4f), v3(26.f, 0.4f, 0.6f), MM_GUN, 8.f);   /* barrel */
    add_box(m, v3(2.f, -0.7f, -8.f), v3(5.f, 0.7f, -2.5f), MM_GUN, 8.f);     /* magazine */
}

struct ModelPackHost {
    CS2ModelPackHeader hdr;
    std::vector<CS2BVHNode> nodes;
    std::vector<CS2TriGeom> tris;
    std::vector<CS2VisTriAttr> attrs;
    std::vector<CS2Material> mats;
    std::vector<uint8_t> tex;
};

static void make_model_pack(ModelPackHost& P) {
    memset(&P.hdr, 0, sizeof(P.hdr));
    P.hdr.magic = CS2_MDL_MAGIC; P.hdr.version = CS2_MDL_VERSION;
    P.hdr.num_models = CS2_NUM_MODELS; P.hdr.tex_size = kMdlTex;
    for (int slot = 0; slot < CS2_NUM_MODELS; ++slot) {
        /* v3 layout: 0..9 CT poses, 10..19 T poses, 20..25 weapons (weapon-local), 26..61 viewmodels (eye space) */
        Scene m;
        const bool vm = slot >= CS2_MDL_VM_BASE;
        if (slot < CS2_MDL_T_PHOENIX) make_character(m, MM_CT_CLOTH);
        else if (slot < CS2_MDL_WPN_GLOCK) make_character(m, MM_T_CLOTH);
        else make_rifle(m);
        if (vm)   /* rifle held 14 in forward, 6 in right, 7 in below the eye */
            for (auto& g : m.geom) { g.v0[0] += 14.f; g.v0[1] -= 6.f; g.v0[2] -= 7.f; }
        build_bvh(m);
        CS2ModelDesc& d = P.hdr.models[slot];
        d.attach_fwd[0] = 1.f; d.attach_left[1] = 1.f; d.attach_up[2] = 1.f;
        if (slot < CS2_MDL_WPN_GLOCK) { d.attach_pos[0] = 10.f; d.attach_pos[1] = -5.f; d.attach_pos[2] = 46.f; }   /* hold point */
        else if (vm) { d.attach_pos[0] = 40.f; d.attach_pos[1] = -6.f; d.attach_pos[2] = -7.f; }                  /* muzzle */
        else { d.attach_pos[0] = 26.f; }
        AABB bb = empty_box();
        for (auto& g : m.geom) {
            V3 v0 = v3(g.v0[0], g.v0[1], g.v0[2]);
            grow(bb, v0); grow(bb, v0 + v3(g.e1[0], g.e1[1], g.e1[2])); grow(bb, v0 + v3(g.e2[0], g.e2[1], g.e2[2]));
        }
        d.bmin[0] = bb.lo.x; d.bmin[1] = bb.lo.y; d.bmin[2] = bb.lo.z;
        d.bmax[0] = bb.hi.x; d.bmax[1] = bb.hi.y; d.bmax[2] = bb.hi.z;
        d.node_offset = (uint32_t)P.nodes.size(); d.num_nodes = (uint32_t)m.nodes.size();
        d.tri_offset = (uint32_t)P.tris.size(); d.num_tris = (uint32_t)m.geom.size();
        P.nodes.insert(P.nodes.end(), m.nodes.begin(), m.nodes.end());
        P.tris.insert(P.tris.end(), m.geom.begin(), m.geom.end());
        P.attrs.insert(P.attrs.end(), m.attr.begin(), m.attr.end());
    }
    P.hdr.total_nodes = (uint32_t)P.nodes.size();
    P.hdr.total_tris = (uint32_t)P.tris.size();
    P.mats.resize(MM_COUNT);
    for (int i = 0; i < MM_COUNT; ++i) {
        CS2Material& M = P.mats[i];
        memset(&M, 0, sizeof(M));
        M.base_color[0] = M.base_color[1] = M.base_color[2] = M.base_color[3] = 1.f;
        M.uv_scale[0] = M.uv_scale[1] = 1.f;
        M.tex_layer = i;
        M.tex_layer2 = -1;
        M.pbr_layer = -1; M.roughness = 0.85f; M.metallic = 0.f; M.normal_scale = 1.f;
    }
    P.hdr.num_materials = MM_COUNT; P.hdr.num_textures = MM_COUNT;
    const int N = kMdlTex;
    P.tex.assign((size_t)MM_COUNT * N * N * 4, 255);
    for (int l = 0; l < MM_COUNT; ++l)
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x) {
                uint8_t* p = &P.tex[(((size_t)l * N + y) * N + x) * 4];
                float n = hash01((x / 6) * 131 + (y / 6) * 977 + l * 7);
                if (l == MM_CT_CLOTH) { p[0] = (uint8_t)(40 + 25 * n); p[1] = (uint8_t)(55 + 25 * n); p[2] = (uint8_t)(85 + 30 * n); }
                if (l == MM_T_CLOTH)  { p[0] = (uint8_t)(150 + 40 * n); p[1] = (uint8_t)(125 + 30 * n); p[2] = (uint8_t)(80 + 20 * n); }
                if (l == MM_SKIN)     { p[0] = 190; p[1] = 140; p[2] = 110; }
                if (l == MM_GUN)      { p[0] = (uint8_t)(35 + 15 * n); p[1] = (uint8_t)(35 + 15 * n); p[2] = (uint8_t)(38 + 15 * n); }
            }
}

/* ------------------------------------------------------------------------------------------ */
/* Synthetic lightmap: indirect irradiance 0.30..0.45, sun shadow band for x < -400            */
/* ------------------------------------------------------------------------------------------ */
static const int kLm = 256;
static void make_lightmap(std::vector<uint16_t>& irr, std::vector<uint8_t>& shd) {
    irr.resize((size_t)kLm * kLm * 4);
    shd.resize((size_t)kLm * kLm * 4);
    for (int y = 0; y < kLm; ++y)
        for (int x = 0; x < kLm; ++x) {
            float wx = (x + 0.5f) / kLm * 2 * kWorldH - kWorldH;
            bool shadow = wx < -400.f;
            float e = shadow ? 0.30f : 0.45f;   /* sky-open texels get more skylight, like the Valve bakes */
            size_t i = ((size_t)y * kLm + x) * 4;
            irr[i + 0] = __half_as_ushort(__float2half(e * 1.02f));
            irr[i + 1] = __half_as_ushort(__float2half(e));
            irr[i + 2] = __half_as_ushort(__float2half(e * 1.08f));
            irr[i + 3] = __half_as_ushort(__float2half(1.f));
            shd[i + 0] = shadow ? 255 : 0;   /* Valve R = sun shadow amount */
            shd[i + 1] = 255; shd[i + 2] = 255; shd[i + 3] = 255;
        }
}

/* ------------------------------------------------------------------------------------------ */
/* Envs                                                                                         */
/* ------------------------------------------------------------------------------------------ */
static void set_player(CS2PlayerState& p, float x, float y, float yaw, float pitch, int team) {
    memset(&p, 0, sizeof(p));
    p.pos[0] = x; p.pos[1] = y; p.pos[2] = 0.f;
    p.yaw = yaw; p.pitch = pitch;
    p.hp = 100; p.team = (uint8_t)team; p.alive = 1; p.weapon_id = team ? CS2_WPN_M4A4 : CS2_WPN_AK47;
    p.flags = CS2_FL_ONGROUND;
}

static void make_envs(std::vector<CS2EnvState>& envs, int n) {
    envs.resize(n);
    for (int i = 0; i < n; ++i) {
        CS2EnvState& e = envs[i];
        memset(&e, 0, sizeof(e));
        e.num_players = 4;
        e.controlled_idx = 0;
        e.tick = i * 7;
        float jx = (hash01(i * 11 + 1) - 0.5f) * 300.f, jy = (hash01(i * 11 + 2) - 0.5f) * 200.f;
        float yaw = (hash01(i * 11 + 3) - 0.5f) * 50.f;
        if (i % 8 == 7) yaw += 180.f;
        float pitch = (hash01(i * 11 + 4) - 0.6f) * 16.f;
        const int me = (i & 1) ? 0 : 1, foe = 1 - me;
        set_player(e.players[0], -600.f + jx, -40.f + jy, yaw, pitch, me);
        set_player(e.players[1], 380.f + jx * 0.3f, 60.f, 180.f + yaw * 0.3f, 4.f, foe);
        set_player(e.players[2], -250.f, -200.f + jy * 0.3f, 20.f, 0.f, me);
        set_player(e.players[3], 220.f, 200.f, 200.f, 0.f, foe);
        e.players[3].duck_amount = 1.f;
        if (i % 5 == 4) e.players[3].alive = 0;
        if (i % 3 == 0) {
            e.players[0].muzzle_ttl = 2;
            e.players[0].aim_punch_pitch = -1.2f;
            e.tracer_ttl = 3;
            const CS2PlayerState& a = e.players[0];
            e.tracer_start[0] = a.pos[0] + 30.f; e.tracer_start[1] = a.pos[1] - 8.f; e.tracer_start[2] = 56.f;
            e.tracer_end[0] = e.players[1].pos[0]; e.tracer_end[1] = e.players[1].pos[1]; e.tracer_end[2] = 50.f;
        }
        if (i % 4 == 0) e.players[0].hit_marker_ttl = 4;
        if (i % 4 == 1) {   /* combat utility: smoke between the duelists, molotov, a flying HE */
            CS2SmokeCloud& s = e.smokes[0];
            s.pos[0] = 0.f; s.pos[1] = 120.f; s.pos[2] = 0.f; s.radius = 144.f; s.max_ttl = 18.f; s.ttl = 12.f; s.active = 1;
            CS2FireZone& f = e.fires[0];
            f.pos[0] = 150.f; f.pos[1] = -150.f; f.pos[2] = 0.f; f.radius = 90.f; f.ttl = 5.f; f.active = 1;
            CS2Grenade& g = e.grenades[0];
            g.pos[0] = -350.f + jx; g.pos[1] = -40.f + jy; g.pos[2] = 80.f;
            g.vel[0] = 500.f; g.vel[2] = 120.f; g.type = CS2_GREN_HE; g.active = 1;
        }
    }
}

/* ------------------------------------------------------------------------------------------ */
/* CPU reference: brute-force closest opaque hit (BLEND ignored, MASK via nearest-texel alpha)  */
/* ------------------------------------------------------------------------------------------ */
static bool cpu_trace(const Scene& s, V3 o, V3 d, float& best_t, bool& cutout, float* fence_t = nullptr, bool* on_fence = nullptr) {
    best_t = 1e30f;
    cutout = false;
    if (on_fence) *on_fence = false;
    float tmin = 0.02f;
    for (int pass = 0; pass < 8; ++pass) {
        int best = -1; float bb1 = 0, bb2 = 0, bt = 1e30f;
        for (size_t i = 0; i < s.geom.size(); ++i) {
            if (s.attr[i].flags & CS2_TRI_ALPHA_BLEND) continue;
            const CS2TriGeom& g = s.geom[i];
            V3 v0 = v3(g.v0[0], g.v0[1], g.v0[2]), e1 = v3(g.e1[0], g.e1[1], g.e1[2]), e2 = v3(g.e2[0], g.e2[1], g.e2[2]);
            V3 p = cross(d, e2);
            float det = dot(e1, p);
            if (fabsf(det) < 1e-12f) continue;
            float inv = 1.f / det;
            V3 sv = o - v0;
            float b1 = dot(sv, p) * inv;
            V3 q = cross(sv, e1);
            float b2 = dot(d, q) * inv, t = dot(e2, q) * inv;
            if (b1 >= 0 && b2 >= 0 && b1 + b2 <= 1 && t > tmin && t < bt) { bt = t; best = (int)i; bb1 = b1; bb2 = b2; }
        }
        if (best < 0) return false;
        const CS2VisTriAttr& a = s.attr[best];
        if (a.flags & CS2_TRI_ALPHA_TEST) {
            if (!cutout && fence_t) *fence_t = bt;
            cutout = true;
            float b0 = 1 - bb1 - bb2;
            float u = b0 * a.uv0[0] + bb1 * a.uv1[0] + bb2 * a.uv2[0];
            float v = b0 * a.uv0[1] + bb1 * a.uv1[1] + bb2 * a.uv2[1];
            int tx = ((int)floorf((u - floorf(u)) * CS2_TEX_SIZE)) & (CS2_TEX_SIZE - 1);
            int ty = ((int)floorf((v - floorf(v)) * CS2_TEX_SIZE)) & (CS2_TEX_SIZE - 1);
            int layer = s.mats[a.mat_id].tex_layer;
            uint8_t alpha = s.tex[(((size_t)layer * CS2_TEX_SIZE + ty) * CS2_TEX_SIZE + tx) * 4 + 3];
            if (alpha < 128) { tmin = bt + vmax(0.02f, bt * 1e-5f); continue; }
            if (on_fence) *on_fence = true;
        }
        best_t = bt;
        return true;
    }
    return false;
}

static float half_bits_to_float(uint16_t b) {
    __half_raw r; r.x = b;
    return __half2float(__half(r));
}

static void env_camera(const CS2EnvState& e, int W, int H, float fov, V3& eye, V3& fwd, V3& right, V3& up, float& tx, float& ty) {
    const CS2PlayerState& p = e.players[e.controlled_idx];
    eye = v3(p.pos[0], p.pos[1], p.pos[2] + CS2_EYE_STAND_Z + (CS2_EYE_DUCK_Z - CS2_EYE_STAND_Z) * p.duck_amount);
    float yaw = (p.yaw + p.aim_punch_yaw * 0.9f) * 0.017453292f, pitch = (p.pitch + p.aim_punch_pitch * 0.9f) * 0.017453292f;
    fwd = v3(cosf(pitch) * cosf(yaw), cosf(pitch) * sinf(yaw), -sinf(pitch));
    right = v3(sinf(yaw), -cosf(yaw), 0);
    up = cross(right, fwd);
    tx = tanf(fov * 0.5f * 0.017453292f);
    ty = tx * H / W;
}

/* ------------------------------------------------------------------------------------------ */
/* Device scene                                                                                 */
/* ------------------------------------------------------------------------------------------ */
struct DeviceScene {
    CS2Map map;
    std::vector<void*> bufs;
};

template <class T>
static const T* dev_copy(DeviceScene& d, const std::vector<T>& v) {
    void* p = nullptr;
    CK(cudaMalloc(&p, v.size() * sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    d.bufs.push_back(p);
    return (const T*)p;
}

static DeviceScene upload(const Scene& s, const ModelPackHost& mp, const std::vector<uint16_t>& irr, const std::vector<uint8_t>& shd) {
    DeviceScene d;
    memset(&d.map, 0, sizeof(d.map));
    CS2Map& m = d.map;
    m.hdr.magic = CS2_MAP_MAGIC;
    m.hdr.version = CS2_MAP_VERSION;
    snprintf(m.hdr.map_name, sizeof(m.hdr.map_name), "synthetic_courtyard");
    m.hdr.world_min[0] = -1032; m.hdr.world_min[1] = -1032; m.hdr.world_min[2] = 0;
    m.hdr.world_max[0] = 1032; m.hdr.world_max[1] = 1032; m.hdr.world_max[2] = 320;
    /* sun toward which shadow rays travel; entity colors in sRGB 0..1 (like the baker) */
    float sd[3] = {-0.45f, 0.35f, 0.82f}, sc[3] = {1.0f, 0.95f, 0.86f};
    float st[3] = {0.45f, 0.62f, 0.88f}, sh[3] = {0.80f, 0.84f, 0.88f};
    memcpy(m.hdr.sun_dir, sd, 12); memcpy(m.hdr.sun_color, sc, 12);
    memcpy(m.hdr.sky_top, st, 12); memcpy(m.hdr.sky_horizon, sh, 12);
    m.hdr.num_vis_nodes = (uint32_t)s.nodes.size();
    m.hdr.num_vis_tris = (uint32_t)s.geom.size();
    m.hdr.num_materials = (uint32_t)s.mats.size();
    m.hdr.num_textures = TEX_COUNT;
    m.hdr.tex_size = CS2_TEX_SIZE;
    m.hdr.lm_size = kLm;
    m.vis_nodes = dev_copy(d, s.nodes);
    m.vis_tris = dev_copy(d, s.geom);
    m.vis_attrs = dev_copy(d, s.attr);
    m.materials = dev_copy(d, s.mats);
    CK(cs2_render_create_texture_array(s.tex.data(), TEX_COUNT, CS2_TEX_SIZE, &m.tex_obj, &m.tex_array));
    CK(cs2_render_create_lightmaps(irr.data(), shd.data(), kLm, &m.lm_irr_obj, &m.lm_irr_array, &m.lm_shd_obj, &m.lm_shd_array));
    CS2ModelPack& P = m.models;
    P.hdr.magic = mp.hdr.magic; P.hdr.version = mp.hdr.version; P.hdr.num_models = mp.hdr.num_models; P.hdr.total_nodes = mp.hdr.total_nodes; P.hdr.total_tris = mp.hdr.total_tris; P.hdr.num_materials = mp.hdr.num_materials; P.hdr.num_textures = mp.hdr.num_textures; P.hdr.tex_size = mp.hdr.tex_size; P.descs = mp.hdr.models;
    P.nodes = dev_copy(d, mp.nodes);
    P.tris = dev_copy(d, mp.tris);
    P.attrs = dev_copy(d, mp.attrs);
    P.materials = dev_copy(d, mp.mats);
    CK(cs2_render_create_texture_array(mp.tex.data(), (int)mp.hdr.num_textures, kMdlTex, &P.tex_obj, &P.tex_array));
    return d;
}

static void free_scene(DeviceScene& d) {
    cs2_render_destroy_texture_array(d.map.tex_obj, d.map.tex_array);
    cs2_render_destroy_texture_array(d.map.models.tex_obj, d.map.models.tex_array);
    cs2_render_destroy_lightmaps(d.map.lm_irr_obj, d.map.lm_irr_array, d.map.lm_shd_obj, d.map.lm_shd_array);
    for (void* p : d.bufs) CK(cudaFree(p));
}

static CS2RenderConfig make_cfg(int w, int h, int shadows, int extras) {
    CS2RenderConfig c;
    memset(&c, 0, sizeof c);   /* aa_samples = 0 -> 1 SPP */
    c.width = w; c.height = h; c.fov_deg = 90.f; c.shadows = shadows;
    c.draw_viewmodel = extras; c.draw_players = extras; c.output_depth = 1;
    return c;
}

__global__ void sample_tex_kernel(cudaTextureObject_t t, float u, float v, int layer, float lod, float4* out) {
    *out = tex2DLayeredLod<float4>(t, u, v, layer, lod);
}

static float srgb_to_lin(float c) { return c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f); }

/* render helpers for the feature checks */
struct Frame { std::vector<uint8_t> rgb; std::vector<uint16_t> dep; int W, H; };
static Frame render_envs(const std::vector<CS2EnvState>& envs, const CS2Map& map, CS2RenderConfig cfg,
                         uint8_t* d_rgb, uint16_t* d_depth) {
    CS2EnvState* d_e;
    CK(cudaMalloc(&d_e, sizeof(CS2EnvState) * envs.size()));
    CK(cudaMemcpy(d_e, envs.data(), sizeof(CS2EnvState) * envs.size(), cudaMemcpyHostToDevice));
    cfg.output_depth = 1;
    CK(cs2_render_batch_gpu(d_e, (int)envs.size(), &map, &cfg, d_rgb, d_depth, 0));
    CK(cudaDeviceSynchronize());
    Frame f; f.W = cfg.width; f.H = cfg.height;
    f.rgb.resize(envs.size() * f.W * f.H * 3);
    f.dep.resize(envs.size() * f.W * f.H);
    CK(cudaMemcpy(f.rgb.data(), d_rgb, f.rgb.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(f.dep.data(), d_depth, f.dep.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaFree(d_e));
    return f;
}
static Frame render_cams(const std::vector<CS2Camera>& cams, const CS2EnvState* env, const CS2Map& map, CS2RenderConfig cfg,
                         uint8_t* d_rgb, uint16_t* d_depth) {
    CS2Camera* d_c;
    CS2EnvState* d_e = nullptr;
    CK(cudaMalloc(&d_c, sizeof(CS2Camera) * cams.size()));
    CK(cudaMemcpy(d_c, cams.data(), sizeof(CS2Camera) * cams.size(), cudaMemcpyHostToDevice));
    if (env) {
        CK(cudaMalloc(&d_e, sizeof(CS2EnvState)));
        CK(cudaMemcpy(d_e, env, sizeof(CS2EnvState), cudaMemcpyHostToDevice));
    }
    cfg.output_depth = 1;
    CK(cs2_render_cameras_gpu(d_c, (int)cams.size(), d_e, &map, &cfg, d_rgb, d_depth, 0));
    CK(cudaDeviceSynchronize());
    Frame f; f.W = cfg.width; f.H = cfg.height;
    f.rgb.resize(cams.size() * f.W * f.H * 3);
    f.dep.resize(cams.size() * f.W * f.H);
    CK(cudaMemcpy(f.rgb.data(), d_rgb, f.rgb.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(f.dep.data(), d_depth, f.dep.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaFree(d_c));
    if (d_e) CK(cudaFree(d_e));
    return f;
}
static const uint8_t* px_at(const Frame& f, int i, int x, int y) { return &f.rgb[(((size_t)i * f.H + y) * f.W + x) * 3]; }
static float dep_at(const Frame& f, int i, int x, int y) { return half_bits_to_float(f.dep[((size_t)i * f.H + y) * f.W + x]); }
static float luma(const uint8_t* p) { return (p[0] + p[1] + p[2]) / 3.f; }
static float region_luma(const Frame& f, int i, int x0, int y0, int x1, int y1) {
    double s = 0; int n = 0;
    for (int y = y0; y < y1; ++y) for (int x = x0; x < x1; ++x) { s += luma(px_at(f, i, x, y)); ++n; }
    return (float)(s / std::max(n, 1));
}

/* ------------------------------------------------------------------------------------------ */
/* main                                                                                         */
/* ------------------------------------------------------------------------------------------ */
int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const bool bench = !(argc > 1 && strcmp(argv[1], "--no-bench") == 0);
    static_assert(sizeof(CS2BVHNode) == 32, "node layout");
    static_assert(sizeof(CS2TriGeom) == 48, "tri layout");
    static_assert(sizeof(CS2VisTriAttr) == 80, "attr layout (V2)");
    static_assert(sizeof(CS2Material) == 64, "material layout (V3)");

    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    Scene scene;
    make_scene(scene);
    build_bvh(scene);
    ModelPackHost mp;
    make_model_pack(mp);
    std::vector<uint16_t> lm_irr; std::vector<uint8_t> lm_shd;
    make_lightmap(lm_irr, lm_shd);
    printf("scene: %zu tris, %zu BVH nodes, depth %d, %d textures; model pack %u tris / %u nodes, %dx%d textures\n",
           scene.geom.size(), scene.nodes.size(), bvh_depth(scene.nodes, 0), TEX_COUNT, mp.hdr.total_tris,
           mp.hdr.total_nodes, kMdlTex, kMdlTex);
    DeviceScene ds = upload(scene, mp, lm_irr, lm_shd);

    const int NMAX = 16384;
    std::vector<CS2EnvState> envs;
    make_envs(envs, NMAX);
    CS2EnvState* d_envs;
    CK(cudaMalloc(&d_envs, sizeof(CS2EnvState) * NMAX));
    CK(cudaMemcpy(d_envs, envs.data(), sizeof(CS2EnvState) * NMAX, cudaMemcpyHostToDevice));

    const size_t max_px = (size_t)NMAX * 64 * 64;
    uint8_t* d_rgb; uint16_t* d_depth;
    CK(cudaMalloc(&d_rgb, max_px * 3));
    CK(cudaMalloc(&d_depth, max_px * 2));

    /* ---- 0. texture pipeline: hardware sRGB decode + linear-light mips at a non-pow2 size ------ */
    printf("[0] texture pipeline (48x48 layers: uniform sRGB 128, 1-px checkerboard)\n");
    {
        const int N = 48;
        std::vector<uint8_t> t((size_t)2 * N * N * 4, 255);
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x) {
                uint8_t* a = &t[((size_t)y * N + x) * 4];
                a[0] = a[1] = a[2] = 128;
                uint8_t* b = &t[(((size_t)N + y) * N + x) * 4];
                b[0] = b[1] = b[2] = ((x + y) & 1) ? 255 : 0;
            }
        uint64_t to; void* ta;
        CK(cs2_render_create_texture_array(t.data(), 2, N, &to, &ta));
        float4* d_o; float4 o0, o1;
        CK(cudaMalloc(&d_o, sizeof(float4)));
        sample_tex_kernel<<<1, 1>>>((cudaTextureObject_t)to, 0.5f / N + 10.f / N, 0.5f / N + 10.f / N, 0, 0.f, d_o);
        CK(cudaMemcpy(&o0, d_o, sizeof(o0), cudaMemcpyDeviceToHost));
        sample_tex_kernel<<<1, 1>>>((cudaTextureObject_t)to, 0.5f, 0.5f, 1, 1.f, d_o);
        CK(cudaMemcpy(&o1, d_o, sizeof(o1), cudaMemcpyDeviceToHost));
        float want0 = srgb_to_lin(128.f / 255.f), want1 = srgb_to_lin(188.f / 255.f);
        EXPECT(fabsf(o0.x - want0) < 0.004f, "sRGB=1 decode: texel 128 -> %.4f (exact sRGB EOTF %.4f; raw would be 0.502)", o0.x, want0);
        EXPECT(fabsf(o1.x - want1) < 0.01f, "mip 1 of 0/255 checkerboard -> %.4f linear (linear-light box = %.4f; gamma-space box would be %.4f)",
               o1.x, want1, srgb_to_lin(128.f / 255.f));
        CK(cudaFree(d_o));
        cs2_render_destroy_texture_array(to, ta);
    }

    /* ---- 1. BVH correctness vs CPU brute force ------------------------------------------- */
    printf("[1] GPU BVH depth vs CPU brute force (128x128, 6 envs, players/viewmodel off)\n");
    {
        const int W = 128, H = 128, N = 6;
        std::vector<CS2EnvState> e1(envs.begin(), envs.begin() + N);
        for (auto& e : e1) { memset(e.smokes, 0, sizeof(e.smokes)); memset(e.fires, 0, sizeof(e.fires)); memset(e.grenades, 0, sizeof(e.grenades)); }
        Frame f = render_envs(e1, ds.map, make_cfg(W, H, 1, 0), d_rgb, d_depth);
        int checked = 0, bad = 0, sky = 0, fence = 0, cpu_on = 0, gpu_on = 0, agree = 0;
        double max_rel = 0;
        for (int e = 0; e < N; ++e) {
            V3 eye, fwd, right, up; float tx, ty;
            env_camera(e1[e], W, H, 90.f, eye, fwd, right, up, tx, ty);
            for (int py = 1; py < H; py += 3)
                for (int px = 2; px < W; px += 3) {
                    float sx = ((px + 0.5f) / W * 2 - 1) * tx, sy = (1 - (py + 0.5f) / H * 2) * ty;
                    V3 d = norm(fwd + right * sx + up * sy);
                    float t, ft = 0.f;
                    bool through_cutout, on_fence;
                    bool hit = cpu_trace(scene, eye, d, t, through_cutout, &ft, &on_fence);
                    float ref = hit ? vmin(t * dot(d, fwd), 65504.f) : 65504.f;
                    float got = dep_at(f, e, px, py);
                    double rel = fabs(got - ref) / vmax(ref, 1.f);
                    if (through_cutout) {   /* GPU: stopped on the fence plane, or smoothly anti-aliased over background */
                        float fref = ft * dot(d, fwd);
                        bool g_on = fabsf(got - fref) <= 0.01f * fref;
                        bool g_bg = on_fence ? (got > fref * 1.01f && got <= 65504.f) : (fabsf(got - ref) <= 0.01f * vmax(ref, 1.f));
                        ++fence; cpu_on += on_fence; gpu_on += g_on; agree += (g_on || g_bg);
                        continue;
                    }
                    if ((px - 2) % 9 || (py - 1) % 9) continue;   /* opaque path: sparse grid is plenty */
                    ++checked;
                    if (!hit) ++sky;
                    if (rel > 0.01) ++bad; else if (rel > max_rel) max_rel = rel;
                }
        }
        EXPECT(bad == 0, "%d/%d opaque-path pixels match CPU (bad=%d, %d sky, max rel err %.2e; BLEND decal ignored for depth)",
               checked - bad, checked, bad, sky, max_rel);
        /* distant alpha-tested fence uses smooth mip-coverage alpha compositing (zero stochastic depth snow):
         * every fence ray must resolve cleanly to either the fence plane (close/opaque) or background wall */
        float cc = fence ? (float)cpu_on / fence : 0.f, gc = fence ? (float)gpu_on / fence : 0.f;
        float ok_rate = fence ? (float)agree / fence : 0.f;
        EXPECT(fence >= 200 && ok_rate >= 0.99f,
               "alpha-tested fence rays over %d rays: valid depth %.1f%% (opaque hits %.3f vs CPU level-0 %.3f)",
               fence, 100.f * ok_rate, gc, cc);
    }

    /* ---- 2. full-feature render, sanity + PNGs ------------------------------------------- */
    printf("[2] full-feature render (model players, viewmodel, shadows, smoke/fire/grenade, depth)\n");
    {
        const int W = 256, H = 256, N = 16;
        CS2RenderConfig cfg = make_cfg(W, H, 1, 1);
        int rc = cs2_render_batch_gpu(d_envs, N, &ds.map, &cfg, d_rgb, d_depth, 0);
        CK(cudaDeviceSynchronize());
        cudaError_t le = cudaGetLastError();
        EXPECT(rc == 0 && le == cudaSuccess, "render rc=%d, cudaGetLastError=%s", rc, cudaGetErrorName(le));
        std::vector<uint8_t> rgb((size_t)N * W * H * 3);
        std::vector<uint16_t> dep((size_t)N * W * H);
        CK(cudaMemcpy(rgb.data(), d_rgb, rgb.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(dep.data(), d_depth, dep.size() * 2, cudaMemcpyDeviceToHost));
        size_t nan = 0, black = 0;
        double sum = 0, sum2 = 0;
        for (size_t i = 0; i < dep.size(); ++i) if (isnan(half_bits_to_float(dep[i]))) ++nan;
        for (size_t i = 0; i < rgb.size(); i += 3) {
            float l = (rgb[i] + rgb[i + 1] + rgb[i + 2]) / 3.f;
            sum += l; sum2 += l * l;
            if (rgb[i] < 4 && rgb[i + 1] < 4 && rgb[i + 2] < 4) ++black;
        }
        double npx = (double)rgb.size() / 3, mean = sum / npx, sd = sqrt(sum2 / npx - mean * mean);
        EXPECT(nan == 0, "NaN depth texels: %zu", nan);
        EXPECT(mean > 60 && mean < 220 && sd > 15, "luma mean %.1f, stddev %.1f (non-black, non-flat)", mean, sd);
        EXPECT(black < npx * 0.02, "near-black pixels: %.2f%%", 100.0 * black / npx);
        const uint8_t* c = &rgb[(((size_t)1 * H + H / 2) * W + W / 2 + 3) * 3];
        EXPECT(c[1] > 200 && c[0] < 100, "crosshair arm pixel = (%d,%d,%d)", c[0], c[1], c[2]);
        EXPECT(cs2_save_contact_sheet_png("/tmp/test_render_unit.png", rgb.data(), N, W, H, 4) == 0,
               "wrote /tmp/test_render_unit.png (4x4 sheet of 256x256)");

        const int HW = 640, HH = 360;
        CS2RenderConfig hc = make_cfg(HW, HH, 1, 1);
        CK(cs2_render_batch_gpu(d_envs + 1, 1, &ds.map, &hc, d_rgb, nullptr, 0));
        CS2Camera cams[2] = {{{-900.f, -900.f, 420.f}, 45.f, 22.f, 90.f}, {{-260.f, -150.f, 64.f}, 8.f, 2.f, 80.f}};
        CS2Camera* d_cams;
        CK(cudaMalloc(&d_cams, sizeof(cams)));
        CK(cudaMemcpy(d_cams, cams, sizeof(cams), cudaMemcpyHostToDevice));
        hc.draw_viewmodel = 0;
        CK(cs2_render_cameras_gpu(d_cams, 2, d_envs + 1, &ds.map, &hc, d_rgb + (size_t)HW * HH * 3, nullptr, 0));
        CK(cudaDeviceSynchronize());
        std::vector<uint8_t> hero((size_t)3 * HW * HH * 3);
        CK(cudaMemcpy(hero.data(), d_rgb, hero.size(), cudaMemcpyDeviceToHost));
        EXPECT(cs2_save_contact_sheet_png("/tmp/test_render_unit_hero.png", hero.data(), 3, HW, HH, 1) == 0,
               "wrote /tmp/test_render_unit_hero.png (640x360: combat env view, overview cam, fence cam)");
        CK(cudaFree(d_cams));

        CS2RenderConfig s64 = make_cfg(64, 64, 1, 1);
        CK(cs2_render_batch_gpu(d_envs, 16, &ds.map, &s64, d_rgb, nullptr, 0));
        CK(cudaDeviceSynchronize());
        std::vector<uint8_t> small((size_t)16 * 64 * 64 * 3);
        CK(cudaMemcpy(small.data(), d_rgb, small.size(), cudaMemcpyDeviceToHost));
        cs2_save_contact_sheet_png("/tmp/test_render_unit_64.png", small.data(), 16, 64, 64, 8);
    }

    /* ---- 3. feature checks ---------------------------------------------------------------- */
    printf("[3] feature checks\n");
    {
        const int W = 128, H = 128;
        /* (a) baked lightmap sun shadow: floor at x=-700 (mask 0) vs x=+300 (mask 1), no shadow rays */
        {
            std::vector<CS2Camera> cams = {{{-700.f, -600.f, 200.f}, 0.f, 89.f, 60.f}, {{300.f, -600.f, 200.f}, 0.f, 89.f, 60.f}};
            Frame f = render_cams(cams, nullptr, ds.map, make_cfg(W, H, 0, 0), d_rgb, d_depth);
            float ls = region_luma(f, 0, 32, 32, 96, 96), ll = region_luma(f, 1, 32, 32, 96, 96);
            EXPECT(ll > 1.4f * ls && ls > 25.f, "baked shadow mask: sunlit floor luma %.1f vs baked-shadow floor %.1f (GI-lit, not black)", ll, ls);
        }
        /* (b) BLEND decal: red over the brick wall, depth = wall (decal not an occluder) */
        {
            std::vector<CS2Camera> cams = {{{700.f, 240.f, 80.f}, 0.f, 0.f, 40.f}};
            Frame f = render_cams(cams, nullptr, ds.map, make_cfg(W, H, 0, 0), d_rgb, d_depth);
            const uint8_t* p = px_at(f, 0, W / 2, H / 2);
            float dz = dep_at(f, 0, W / 2, H / 2);
            EXPECT(p[0] > p[1] + 40 && p[0] > p[2] + 40, "decal pixel (%d,%d,%d) is red-tinted", p[0], p[1], p[2]);
            EXPECT(fabsf(dz - 300.f) < 1.f, "depth behind decal %.2f == wall 300 (BLEND is not an occluder)", dz);
            const uint8_t* q = px_at(f, 0, W / 2, 4);   /* above the decal: plain brick, not saturated red */
            EXPECT(!(q[0] > q[1] + 120), "brick above decal (%d,%d,%d) unaffected", q[0], q[1], q[2]);
        }
        /* (c) model players: enemy 300 in ahead; center pixel hits the model torso */
        CS2EnvState base;
        memset(&base, 0, sizeof(base));
        base.num_players = 2;
        set_player(base.players[0], -400.f, 0.f, 0.f, 0.f, 1);
        set_player(base.players[1], -100.f, 0.f, 180.f, 0.f, 0);
        {
            CS2EnvState e = base;
            e.players[0].pitch = 3.f;   /* center ray reaches the enemy torso at z ~ 49 */
            std::vector<CS2EnvState> v = {e};
            CS2RenderConfig zc = make_cfg(W, H, 1, 1);
            zc.fov_deg = 20.f;          /* torso spans ~20 px */
            Frame f = render_envs(v, ds.map, zc, d_rgb, d_depth);
            float dz = dep_at(f, 0, W / 2 + 4, H / 2);
            EXPECT(dz > 285.f && dz < 300.f, "enemy T model hit at depth %.1f (torso front ~294.9)", dz);
            const uint8_t* p = px_at(f, 0, W / 2 + 4, H / 2);
            EXPECT(p[0] > p[2], "T-side cloth texel is tan (%d,%d,%d)", p[0], p[1], p[2]);
            CS2Map nomodel = ds.map;
            nomodel.models.hdr.num_models = 0;
            Frame g = render_envs(v, nomodel, zc, d_rgb, d_depth);
            float dz2 = dep_at(g, 0, W / 2 + 4, H / 2);
            EXPECT(dz2 > 280.f && dz2 < 300.f, "num_models==0 capsule fallback still draws the enemy (depth %.1f)", dz2);
        }
        /* (d) viewmodel: draws in the lower right, leaves the upper-left region untouched */
        {
            CS2EnvState e = base;
            e.players[1].alive = 0;
            std::vector<CS2EnvState> v = {e};
            Frame on = render_envs(v, ds.map, make_cfg(W, H, 0, 1), d_rgb, d_depth);
            CS2RenderConfig offc = make_cfg(W, H, 0, 1);
            offc.draw_viewmodel = 0;
            Frame off = render_envs(v, ds.map, offc, d_rgb, d_depth);
            int diff_tl = 0, diff_br = 0;
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x) {
                    bool d = memcmp(px_at(on, 0, x, y), px_at(off, 0, x, y), 3) != 0;
                    if (x < W / 2 - 8 && y < H / 2 - 8) diff_tl += d;
                    if (x >= W / 2 + 8 && y >= H / 2 + 8) diff_br += d;
                }
            EXPECT(diff_tl == 0, "upper-left quadrant identical with/without viewmodel (%d px differ)", diff_tl);
            EXPECT(diff_br > W * H / 64, "viewmodel weapon covers %d px of the lower-right quadrant", diff_br);
            float vz = dep_at(on, 0, W * 3 / 4, H * 7 / 8);
            printf("        (viewmodel depth sample %.1f in)\n", vz);
        }
        /* (e) volumetric smoke between the players; (f) molotov; (g) grenade; (h) flashbang */
        {
            CS2EnvState e = base;
            e.players[1].alive = 0;
            std::vector<CS2EnvState> v;
            v.push_back(e);
            CS2EnvState s = e;
            s.smokes[0].pos[0] = -150.f; s.smokes[0].radius = 144.f; s.smokes[0].max_ttl = 18.f; s.smokes[0].ttl = 10.f; s.smokes[0].active = 1;
            v.push_back(s);
            CS2EnvState fz = e;   /* in the baked-shadow band so the tone curve has headroom */
            fz.players[0].pitch = 12.f; fz.players[0].pos[0] = -950.f;
            fz.fires[0].pos[0] = -750.f; fz.fires[0].radius = 80.f; fz.fires[0].ttl = 5.f; fz.fires[0].active = 1;
            v.push_back(fz);
            CS2EnvState fz0 = fz;
            fz0.fires[0].active = 0;
            v.push_back(fz0);
            CS2EnvState gr = e;
            gr.grenades[0].pos[0] = -300.f; gr.grenades[0].pos[2] = CS2_EYE_STAND_Z; gr.grenades[0].vel[0] = 400.f;
            gr.grenades[0].type = CS2_GREN_FLASH; gr.grenades[0].active = 1;
            v.push_back(gr);
            CS2EnvState fl = e;
            fl.players[0].flash_alpha = 1.f;
            v.push_back(fl);
            CS2EnvState sm0 = s;   /* smoke just popped: 0.1 s after detonation, thinner and smaller */
            sm0.smokes[0].ttl = 17.9f;
            v.push_back(sm0);
            Frame f = render_envs(v, ds.map, make_cfg(W, H, 1, 0), d_rgb, d_depth);
            const uint8_t* a = px_at(f, 0, W / 2, H / 2);
            const uint8_t* b = px_at(f, 1, W / 2, H / 2);
            int sat_b = std::max({b[0], b[1], b[2]}) - std::min({b[0], b[1], b[2]});
            EXPECT(memcmp(a, b, 3) != 0 && sat_b < 30 && luma(b) > 90, "smoke pixel (%d,%d,%d) grey/opaque vs clear (%d,%d,%d)", b[0], b[1], b[2], a[0], a[1], a[2]);
            EXPECT(dep_at(f, 0, W / 2, H / 2) == dep_at(f, 1, W / 2, H / 2), "smoke does not change depth (%.1f)", dep_at(f, 1, W / 2, H / 2));
            float smoke_cov = 0, smoke0_cov = 0;
            for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
                smoke_cov += memcmp(px_at(f, 0, x, y), px_at(f, 1, x, y), 3) != 0;
                smoke0_cov += memcmp(px_at(f, 0, x, y), px_at(f, 6, x, y), 3) != 0;
            }
            EXPECT(smoke0_cov < smoke_cov, "smoke bloom: %.0f px affected at 0.1 s vs %.0f px at 8 s", smoke0_cov, smoke_cov);
            double dR = 0, dG = 0, dB = 0;
            for (int y = H / 2; y < H; ++y) for (int x = W / 4; x < 3 * W / 4; ++x) {
                const uint8_t *p1 = px_at(f, 2, x, y), *p0 = px_at(f, 3, x, y);
                dR += p1[0] - p0[0]; dG += p1[1] - p0[1]; dB += p1[2] - p0[2];
            }
            EXPECT(dR > 20000 && dR > dG && dG > dB, "molotov adds warm light: sum dR %.0f > dG %.0f > dB %.0f", dR, dG, dB);
            cs2_save_contact_sheet_png("/tmp/test_render_unit_features.png", f.rgb.data(), (int)v.size(), W, H, 4);
            float gz = dep_at(f, 4, W / 2, H / 2);
            /* center pixel is half a pixel (0.76 in) off-axis in x and y: sagitta of the r=1.35 cap = +0.53 */
            EXPECT(fabsf(gz - 97.58f) < 0.1f, "flying flashbang hit at depth %.2f (capsule cap 97.05 + 0.53 off-axis = 97.58)", gz);
            float fl_l = region_luma(f, 5, 0, 0, W, H);
            EXPECT(fl_l > 252.f, "flashbang whiteout luma %.1f", fl_l);
        }
    }

    /* ---- 4. benchmark --------------------------------------------------------------------- */
    if (bench) {
        printf("[4] benchmark (synthetic scene, %zu tris)\n", scene.geom.size());
        printf("  %-9s %6s %-22s %12s %10s\n", "res", "envs", "features", "frames/s", "Mrays/s");
        struct Case { int w, h, n; };
        const Case cases[] = {{64, 64, 16384}, {128, 128, 4096}, {256, 256, 1024}, {320, 180, 1024}, {640, 360, 256}};
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        for (const Case& cs : cases) {
            for (int mode = 0; mode < 3; ++mode) {
                CS2RenderConfig cfg = make_cfg(cs.w, cs.h, mode == 2, mode >= 1);
                cfg.output_depth = 0;
                const char* name = mode == 0 ? "world+GI only" : mode == 1 ? "+models+viewmodel" : "+shadow rays (full)";
                for (int w = 0; w < 3; ++w) cs2_render_batch_gpu(d_envs, cs.n, &ds.map, &cfg, d_rgb, nullptr, 0);
                CK(cudaDeviceSynchronize());
                const int iters = 20;
                CK(cudaEventRecord(e0));
                for (int it = 0; it < iters; ++it) cs2_render_batch_gpu(d_envs, cs.n, &ds.map, &cfg, d_rgb, nullptr, 0);
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                CK(cudaGetLastError());
                float ms;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                double fps = (double)cs.n * iters / (ms * 1e-3);
                char res[16];
                snprintf(res, sizeof(res), "%dx%d", cs.w, cs.h);
                printf("  %-9s %6d %-22s %12.0f %10.0f\n", res, cs.n, name, fps, fps * cs.w * cs.h * 1e-6);
            }
        }
    }

    free_scene(ds);
    CK(cudaFree(d_envs)); CK(cudaFree(d_rgb)); CK(cudaFree(d_depth));
    CK(cudaGetLastError());
    printf("%s (%d failures)\n", g_fail ? "FAILED" : "PASSED", g_fail);
    return g_fail ? 1 : 0;
}
