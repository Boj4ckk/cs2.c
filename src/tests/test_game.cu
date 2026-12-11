/* test_sim_unit.cu -- self-contained Lane B sim test (synthetic BVH map + synthetic .nav, no Lane A deps).
 * Build: /usr/local/cuda/bin/nvcc -O3 -arch=sm_120 --fmad=false -std=c++17 -Xcompiler "-Wall -Wextra" --Werror all-warnings \
 *          -I csrc/common -I csrc/sim -o out/bin/test_sim_unit csrc/sim/test_sim_unit.cu
 * Run:   CUDA_VISIBLE_DEVICES=1 out/bin/test_sim_unit */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <vector>
#include <queue>
#include <algorithm>
#include <chrono>
#include "game/sim.cu"

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...) do { if (cond) { g_pass++; } else { g_fail++; printf("  FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)
#define CUDA_OK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { printf("CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); exit(2); } } while (0)

/* ======================================================= synthetic map ==== */
static std::vector<CS2PhysTri> g_tris;
static std::vector<CS2BVHNode> g_nodes;

static void add_tri(const float* a, const float* b, const float* c, uint32_t surf) {
    CS2PhysTri t;
    memset(&t, 0, sizeof(t));
    for (int k = 0; k < 3; ++k) { t.v0[k] = a[k]; t.e1[k] = b[k] - a[k]; t.e2[k] = c[k] - a[k]; }
    double nx = (double)t.e1[1] * t.e2[2] - (double)t.e1[2] * t.e2[1];
    double ny = (double)t.e1[2] * t.e2[0] - (double)t.e1[0] * t.e2[2];
    double nz = (double)t.e1[0] * t.e2[1] - (double)t.e1[1] * t.e2[0];
    double l = sqrt(nx * nx + ny * ny + nz * nz);
    t.normal[0] = (float)(nx / l); t.normal[1] = (float)(ny / l); t.normal[2] = (float)(nz / l);
    t.area = (float)(0.5 * l);
    t.surf_type = surf;
    g_tris.push_back(t);
}
static void add_quad(const float* a, const float* b, const float* c, const float* d, uint32_t surf) {
    add_tri(a, b, c, surf);
    add_tri(a, c, d, surf);
}
static void add_box(float x0, float y0, float z0, float x1, float y1, float z1, uint32_t surf) {
    float p[8][3] = { {x0,y0,z0},{x1,y0,z0},{x1,y1,z0},{x0,y1,z0},{x0,y0,z1},{x1,y0,z1},{x1,y1,z1},{x0,y1,z1} };
    add_quad(p[0], p[3], p[2], p[1], surf); /* bottom */
    add_quad(p[4], p[5], p[6], p[7], surf); /* top */
    add_quad(p[0], p[1], p[5], p[4], surf);
    add_quad(p[1], p[2], p[6], p[5], surf);
    add_quad(p[2], p[3], p[7], p[6], surf);
    add_quad(p[3], p[0], p[4], p[7], surf);
}
/* Wedge rising along +x from (x0, z=0) to (x1, z=h), y in [y0, y1]. */
static void add_ramp(float x0, float x1, float y0, float y1, float h) {
    float a[3] = {x0,y0,0}, b[3] = {x1,y0,h}, c[3] = {x1,y1,h}, d[3] = {x0,y1,0};
    float e[3] = {x1,y0,0}, f[3] = {x1,y1,0};
    add_quad(a, b, c, d, CS2_SURF_CONCRETE);
    add_quad(e, f, c, b, CS2_SURF_CONCRETE);
    add_tri(a, e, b, CS2_SURF_CONCRETE);
    add_tri(d, c, f, CS2_SURF_CONCRETE);
}

static void tri_bounds(const CS2PhysTri& t, float* mn, float* mx) {
    for (int k = 0; k < 3; ++k) {
        float a = t.v0[k], b = t.v0[k] + t.e1[k], c = t.v0[k] + t.e2[k];
        mn[k] = std::min(a, std::min(b, c)); mx[k] = std::max(a, std::max(b, c));
    }
}
static float tri_centroid(const CS2PhysTri& t, int ax) { return t.v0[ax] + (t.e1[ax] + t.e2[ax]) / 3.0f; }

static void build_node(int ni, int first, int count) {
    float mn[3] = {1e30f,1e30f,1e30f}, mx[3] = {-1e30f,-1e30f,-1e30f};
    float cmn[3] = {1e30f,1e30f,1e30f}, cmx[3] = {-1e30f,-1e30f,-1e30f};
    for (int i = first; i < first + count; ++i) {
        float a[3], b[3];
        tri_bounds(g_tris[i], a, b);
        for (int k = 0; k < 3; ++k) {
            mn[k] = std::min(mn[k], a[k]); mx[k] = std::max(mx[k], b[k]);
            float c = tri_centroid(g_tris[i], k);
            cmn[k] = std::min(cmn[k], c); cmx[k] = std::max(cmx[k], c);
        }
    }
    CS2BVHNode& n = g_nodes[ni];
    for (int k = 0; k < 3; ++k) { n.bmin[k] = mn[k]; n.bmax[k] = mx[k]; }
    if (count <= 4) { g_nodes[ni].left_first = -(first + 1); g_nodes[ni].count = count; return; }
    int ax = 0;
    for (int k = 1; k < 3; ++k) if (cmx[k] - cmn[k] > cmx[ax] - cmn[ax]) ax = k;
    int half = count / 2;
    std::nth_element(g_tris.begin() + first, g_tris.begin() + first + half, g_tris.begin() + first + count,
                     [ax](const CS2PhysTri& a, const CS2PhysTri& b) { return tri_centroid(a, ax) < tri_centroid(b, ax); });
    int l = (int)g_nodes.size();
    g_nodes.push_back(CS2BVHNode());
    g_nodes.push_back(CS2BVHNode());
    g_nodes[ni].left_first = l;
    g_nodes[ni].count = 0;
    build_node(l, first, half);
    build_node(l + 1, first + half, count - half);
}

static const float RAMP_H = 173.20508f; /* 300 * tan(30 deg) == 100 * tan(60 deg) */

static CS2Map build_test_map() {
    g_tris.clear(); g_nodes.clear();
    const int G = 16; const float W = 2048.0f, cell = 2.0f * W / G;
    for (int i = 0; i < G; ++i) for (int j = 0; j < G; ++j) {
        float x0 = -W + i * cell, y0 = -W + j * cell, x1 = x0 + cell, y1 = y0 + cell;
        float a[3] = {x0,y0,0}, b[3] = {x1,y0,0}, c[3] = {x1,y1,0}, d[3] = {x0,y1,0};
        add_quad(a, b, c, d, CS2_SURF_CONCRETE);
    }
    add_box(-2048, -2048, 0, -2016, 2048, 512, CS2_SURF_CONCRETE);  /* perimeter */
    add_box(2016, -2048, 0, 2048, 2048, 512, CS2_SURF_CONCRETE);
    add_box(-2048, -2048, 0, 2048, -2016, 512, CS2_SURF_CONCRETE);
    add_box(-2048, 2016, 0, 2048, 2048, 512, CS2_SURF_CONCRETE);
    add_box(-1100, -600, 0, -1068, 600, 256, CS2_SURF_CONCRETE);    /* wall W */
    add_ramp(512, 812, 400, 700, RAMP_H);                            /* 30 deg ramp */
    add_box(812, 400, 0, 1012, 700, RAMP_H, CS2_SURF_CONCRETE);      /* plateau */
    add_ramp(512, 612, -700, -400, RAMP_H);                          /* 60 deg ramp */
    add_box(612, -700, 0, 712, -400, RAMP_H, CS2_SURF_CONCRETE);
    add_box(200, -1200, 0, 400, -1000, 16, CS2_SURF_WOOD);           /* 16 u step */
    add_box(200, -1600, 0, 400, -1400, 24, CS2_SURF_WOOD);           /* 24 u step */
    add_box(-500, 800, 80, -300, 1000, 100, CS2_SURF_METAL);         /* low ceiling */
    add_box(-500, 1200, 62, -300, 1400, 90, CS2_SURF_METAL);         /* crouch tunnel roof */
    add_box(1400, 1400, 0, 1464, 1464, 64, CS2_SURF_WOOD);           /* site A crate */
    add_box(-1500, -1500, 0, -1436, -1436, 64, CS2_SURF_WOOD);       /* site B crate */
    add_box(1500, -300, 0, 1508, 300, 16, CS2_SURF_CONCRETE);         /* 16 u low cover (HE partial occlusion) */
    g_nodes.reserve(2 * g_tris.size());
    g_nodes.push_back(CS2BVHNode());
    build_node(0, 0, (int)g_tris.size());

    CS2Map m;
    memset(&m, 0, sizeof(m));
    m.hdr.magic = CS2_MAP_MAGIC;
    m.hdr.version = 1;
    snprintf(m.hdr.map_name, sizeof(m.hdr.map_name), "test_synthetic");
    float wmn[3] = {-2048, -2048, 0}, wmx[3] = {2048, 2048, 512};
    float sa0[3] = {1200, 1200, 0}, sa1[3] = {1700, 1700, 128};
    float sb0[3] = {-1700, -1700, 0}, sb1[3] = {-1200, -1200, 128};
    memcpy(m.hdr.world_min, wmn, 12); memcpy(m.hdr.world_max, wmx, 12);
    memcpy(m.hdr.site_a_min, sa0, 12); memcpy(m.hdr.site_a_max, sa1, 12);
    memcpy(m.hdr.site_b_min, sb0, 12); memcpy(m.hdr.site_b_max, sb1, 12);
    m.hdr.num_t_spawns = 5; m.hdr.num_ct_spawns = 5;
    for (int k = 0; k < 5; ++k) {
        m.hdr.t_spawns[k].pos[0] = -1800; m.hdr.t_spawns[k].pos[1] = -200.0f + 100.0f * k; m.hdr.t_spawns[k].pos[2] = 4.0f;
        m.hdr.t_spawns[k].yaw = 0.0f;
        m.hdr.ct_spawns[k].pos[0] = 1800; m.hdr.ct_spawns[k].pos[1] = -200.0f + 100.0f * k; m.hdr.ct_spawns[k].pos[2] = 4.0f;
        m.hdr.ct_spawns[k].yaw = 180.0f;
    }
    m.hdr.num_phys_nodes = (uint32_t)g_nodes.size();
    m.hdr.num_phys_tris = (uint32_t)g_tris.size();
    m.phys_nodes = g_nodes.data();
    m.phys_tris = g_tris.data();
    return m;
}

/* ======================================================= synthetic .nav === *
 * 32 x 32 areas of 128 u over the map; an area exists where 9 grounded probes find flat floor (z < 1)
 * with standing clearance. 8-neighbour links need a clear knee-height corridor (centre +-16 u) and, for
 * diagonals, both orthogonal neighbours. All-pairs next hop via one Dijkstra per goal. Grid 128 x 128. */
static std::vector<CS2NavArea> g_nav_areas;
static std::vector<uint16_t> g_nav_hop;
static std::vector<int16_t> g_nav_grid;
static std::vector<int> g_nav_cell;   /* 32x32 cell -> area or -1 */

static int nav_corridor(const CS2Map* m, CS2V3 a, CS2V3 b) {
    CS2V3 p0 = v3(a.x, a.y, a.z + 24.0f), p1 = v3(b.x, b.y, b.z + 24.0f);
    float dx = p1.x - p0.x, dy = p1.y - p0.y, l = sqrtf(dx * dx + dy * dy);
    CS2V3 o = v3(-dy / l * 16.0f, dx / l * 16.0f, 0.0f);
    return cs2_los(m, p0, p1) && cs2_los(m, v3_add(p0, o), v3_add(p1, o)) && cs2_los(m, v3_sub(p0, o), v3_sub(p1, o));
}

static void build_test_nav(CS2Map* m) {
    const int A = 32; const float W = 2048.0f, cs = 2.0f * W / A;
    g_nav_cell.assign(A * A, -1);
    g_nav_areas.clear();
    for (int gy = 0; gy < A; ++gy) for (int gx = 0; gx < A; ++gx) {
        float x0 = -W + gx * cs, y0 = -W + gy * cs;
        bool ok = true;
        for (int sy = 0; sy < 3 && ok; ++sy) for (int sx = 0; sx < 3 && ok; ++sx) {
            float out[3];
            if (!cs2_probe_ground(m, x0 + 24.0f + 40.0f * sx, y0 + 24.0f + 40.0f * sy, 48.0f, out) || out[2] > 1.0f) ok = false;
        }
        if (!ok) continue;
        CS2NavArea a; memset(&a, 0, sizeof(a));
        a.center[0] = x0 + cs * 0.5f; a.center[1] = y0 + cs * 0.5f; a.center[2] = 0.0f; a.min_z = 0.0f;
        a.bmin[0] = x0; a.bmin[1] = y0; a.bmax[0] = x0 + cs; a.bmax[1] = y0 + cs;
        g_nav_cell[gy * A + gx] = (int)g_nav_areas.size();
        g_nav_areas.push_back(a);
    }
    const int N = (int)g_nav_areas.size();
    std::vector<std::vector<std::pair<int, float>>> adj(N);
    for (int gy = 0; gy < A; ++gy) for (int gx = 0; gx < A; ++gx) {
        int a = g_nav_cell[gy * A + gx];
        if (a < 0) continue;
        for (int oy = -1; oy <= 1; ++oy) for (int ox = -1; ox <= 1; ++ox) {
            if (!ox && !oy) continue;
            int nx = gx + ox, ny = gy + oy;
            if (nx < 0 || ny < 0 || nx >= A || ny >= A) continue;
            int b = g_nav_cell[ny * A + nx];
            if (b < 0) continue;
            if (ox && oy && (g_nav_cell[gy * A + nx] < 0 || g_nav_cell[ny * A + gx] < 0)) continue;
            CS2V3 ca = v3_ld(g_nav_areas[a].center), cb = v3_ld(g_nav_areas[b].center);
            if (!nav_corridor(m, ca, cb)) continue;
            adj[a].push_back({b, v3_len(v3_sub(cb, ca))});
        }
    }
    g_nav_hop.assign((size_t)N * N, 0xFFFF);
    std::vector<float> dist(N);
    for (int g = 0; g < N; ++g) {
        std::fill(dist.begin(), dist.end(), 1e30f);
        std::priority_queue<std::pair<float, int>, std::vector<std::pair<float, int>>, std::greater<std::pair<float, int>>> pq;
        dist[g] = 0.0f; pq.push({0.0f, g});
        while (!pq.empty()) {
            auto [d, u] = pq.top(); pq.pop();
            if (d > dist[u]) continue;
            for (auto& e : adj[u]) if (d + e.second < dist[e.first]) { dist[e.first] = d + e.second; pq.push({dist[e.first], e.first}); }
        }
        for (int c = 0; c < N; ++c) {
            if (c == g) { g_nav_hop[(size_t)c * N + g] = (uint16_t)g; continue; }
            if (dist[c] >= 1e29f) continue;
            int best = -1; float bd = 1e30f;
            for (auto& e : adj[c]) if (e.second + dist[e.first] < bd) { bd = e.second + dist[e.first]; best = e.first; }
            if (best >= 0) g_nav_hop[(size_t)c * N + g] = (uint16_t)best;
        }
    }
    const int R = CS2_NAV_GRID_RES;
    g_nav_grid.assign(R * R, -1);
    for (int gy = 0; gy < R; ++gy) for (int gx = 0; gx < R; ++gx) {
        int cx = gx * A / R, cy = gy * A / R;
        g_nav_grid[gy * R + gx] = (int16_t)g_nav_cell[cy * A + cx];
    }
    auto nearest = [&](float x, float y) {
        int b = -1; float bd = 1e30f;
        for (int k = 0; k < N; ++k) {
            float dx = g_nav_areas[k].center[0] - x, dy = g_nav_areas[k].center[1] - y;
            if (dx * dx + dy * dy < bd) { bd = dx * dx + dy * dy; b = k; }
        }
        return b;
    };
    m->hdr.num_nav_areas = (uint32_t)N;
    m->hdr.nav_grid_res = (uint32_t)R;
    m->hdr.nav_grid_min[0] = -W; m->hdr.nav_grid_min[1] = -W;
    m->hdr.nav_grid_max[0] = W; m->hdr.nav_grid_max[1] = W;
    m->hdr.site_a_nav = (uint16_t)nearest(1450.0f, 1450.0f);
    m->hdr.site_b_nav = (uint16_t)nearest(-1450.0f, -1450.0f);
    m->nav_areas = g_nav_areas.data();
    m->nav_next_hop = g_nav_hop.data();
    m->nav_grid = g_nav_grid.data();
    long links = 0; for (auto& v : adj) links += (long)v.size();
    printf("[synthetic .nav] %d areas, %ld directed links, grid %dx%d, site A area %u, site B area %u\n",
           N, links, R, R, m->hdr.site_a_nav, m->hdr.site_b_nav);
}

/* ======================================================= helpers ========== */
static CS2PlayerState make_player(const CS2Map* map, float x, float y, float z, float yaw, int wid) {
    CS2PlayerState p;
    float pos[3] = {x, y, z};
    cs2_spawn_player(&p, 0, pos, yaw, wid, 0);
    if (cs2_categorize(map, v3_ld(p.pos), v3_ld(p.vel), CS2_PLAYER_STAND_H)) p.flags |= CS2_FL_ONGROUND;
    return p;
}
static CS2Action act0() { return cs2_decode_discrete_action(0); }
static int overlaps(const CS2Map* m, const CS2PlayerState& p) { return cs2_player_overlaps(m, v3_ld(p.pos), cs2_player_height(&p)); }

/* ======================================================= tests ============ */
__global__ void k_math(const float* in, uint32_t* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = in[i], s, c;
    cs2_sincosf(x, &s, &c);
    out[6 * i + 0] = cs2_f2u(s);
    out[6 * i + 1] = cs2_f2u(c);
    out[6 * i + 2] = cs2_f2u(cs2_atan2f(x, in[(i + 7) % n]));
    out[6 * i + 3] = cs2_f2u(cs2_expf(x * 0.01f));
    out[6 * i + 4] = cs2_f2u(cs2_logf(fabsf(x) + 0.001f));
    out[6 * i + 5] = cs2_f2u(cs2_powf(fabsf(x) * 0.001f + 0.5f, x * 0.003f));
}

static void test_math_rng() {
    printf("[math+rng]\n");
    double es = 0, ea = 0, ee = 0, el = 0, ep = 0;
    for (int i = -200000; i <= 200000; ++i) {
        float x = i * 0.0005f * 31.0f;
        float s, c; cs2_sincosf(x, &s, &c);
        es = std::max(es, std::max(fabs(s - sin((double)x)), fabs(c - cos((double)x))));
        float y = cosf(i * 0.37f) * 3.0f;
        ea = std::max(ea, fabs(cs2_atan2f(y, x) - atan2((double)y, (double)x)));
        float xe = i * 0.0004f;
        ee = std::max(ee, fabs(cs2_expf(xe) - exp((double)xe)) / exp((double)xe));
        float xl = fabsf(x) + 1e-3f;
        el = std::max(el, fabs(cs2_logf(xl) - log((double)xl)));
        float b = 0.5f + fabsf(cosf(i * 0.1f)), e = i * 1e-5f;
        ep = std::max(ep, fabs(cs2_powf(b, e) - pow((double)b, (double)e)) / pow((double)b, (double)e));
    }
    printf("  max err: sincos %.2e  atan2 %.2e  exp(rel) %.2e  log %.2e  pow(rel) %.2e\n", es, ea, ee, el, ep);
    CHECK(es < 1e-6, "sincos err %g", es);
    CHECK(ea < 1e-6, "atan2 err %g", ea);
    CHECK(ee < 1e-6, "exp err %g", ee);
    CHECK(el < 1e-6, "log err %g", el);
    CHECK(ep < 2e-6, "pow err %g", ep);

    /* CPU vs GPU bit-exact transcendental parity */
    const int N = 1 << 16;
    std::vector<float> in(N);
    uint32_t st = 12345u;
    for (int i = 0; i < N; ++i) in[i] = (cs2_rng_f32(&st) - 0.5f) * 2000.0f;
    std::vector<uint32_t> ref(6 * N), got(6 * N);
    for (int i = 0; i < N; ++i) {
        float x = in[i], s, c;
        cs2_sincosf(x, &s, &c);
        ref[6 * i + 0] = cs2_f2u(s); ref[6 * i + 1] = cs2_f2u(c);
        ref[6 * i + 2] = cs2_f2u(cs2_atan2f(x, in[(i + 7) % N]));
        ref[6 * i + 3] = cs2_f2u(cs2_expf(x * 0.01f));
        ref[6 * i + 4] = cs2_f2u(cs2_logf(fabsf(x) + 0.001f));
        ref[6 * i + 5] = cs2_f2u(cs2_powf(fabsf(x) * 0.001f + 0.5f, x * 0.003f));
    }
    float* d_in; uint32_t* d_out;
    CUDA_OK(cudaMalloc(&d_in, N * 4)); CUDA_OK(cudaMalloc(&d_out, 6 * N * 4));
    CUDA_OK(cudaMemcpy(d_in, in.data(), N * 4, cudaMemcpyHostToDevice));
    k_math<<<(N + 255) / 256, 256>>>(d_in, d_out, N);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaMemcpy(got.data(), d_out, 6 * N * 4, cudaMemcpyDeviceToHost));
    int mism = 0;
    for (int i = 0; i < 6 * N; ++i) mism += ref[i] != got[i];
    printf("  CPU vs GPU transcendental bit mismatches: %d / %d\n", mism, 6 * N);
    CHECK(mism == 0, "math parity mismatches %d", mism);
    cudaFree(d_in); cudaFree(d_out);

    uint32_t a = 777u, b = 777u;
    int same = 1, inrange = 1;
    for (int i = 0; i < 10000; ++i) {
        if (cs2_rng_u32(&a) != cs2_rng_u32(&b)) same = 0;
        float f = cs2_rng_f32(&a); cs2_rng_f32(&b);
        if (!(f >= 0.0f && f < 1.0f)) inrange = 0;
    }
    CHECK(same && inrange, "rng determinism/range");
}

static void test_bvh(const CS2Map* m) {
    printf("[bvh raycast + hull trace vs brute force]  tris=%u nodes=%u\n", m->hdr.num_phys_tris, m->hdr.num_phys_nodes);
    uint32_t st = 99u;
    int ray_mism = 0, hits = 0;
    const int NR = 20000;
    for (int i = 0; i < NR; ++i) {
        float o[3] = { cs2_rng_range(&st, -2000, 2000), cs2_rng_range(&st, -2000, 2000), cs2_rng_range(&st, 1, 300) };
        float d[3] = { cs2_rng_range(&st, -1, 1), cs2_rng_range(&st, -1, 1), cs2_rng_range(&st, -1, 0.3f) };
        float l = sqrtf(d[0]*d[0] + d[1]*d[1] + d[2]*d[2]); d[0] /= l; d[1] /= l; d[2] /= l;
        float t, n[3]; uint32_t s;
        int h = cs2_phys_raycast(m, o, d, 8192.0f, &t, n, &s) >= 0;
        float bt = 8192.0f; int bh = 0;
        for (uint32_t k = 0; k < m->hdr.num_phys_tris; ++k) {
            float tt;
            if (cs2_ray_tri(&m->phys_tris[k], v3_ld(o), v3_ld(d), bt, &tt)) { bt = tt; bh = 1; }
        }
        hits += h;
        if (h != bh || (h && cs2_f2u(t) != cs2_f2u(bt))) ray_mism++;
    }
    printf("  rays: %d, hits %d, BVH-vs-brute mismatches %d\n", NR, hits, ray_mism);
    CHECK(ray_mism == 0, "raycast mismatches %d", ray_mism);

    int tr_mism = 0, thits = 0;
    const int NT = 4000;
    for (int i = 0; i < NT; ++i) {
        float s0[3] = { cs2_rng_range(&st, -1900, 1900), cs2_rng_range(&st, -1900, 1900), cs2_rng_range(&st, 0.5f, 200) };
        float H = cs2_rng_f32(&st) < 0.5f ? 72.0f : 54.0f;
        CS2V3 sp = v3_ld(s0);
        if (cs2_player_overlaps(m, sp, H)) continue;
        float L = cs2_rng_range(&st, 1, 600);
        float dd[3] = { cs2_rng_range(&st, -1, 1), cs2_rng_range(&st, -1, 1), cs2_rng_range(&st, -1, 1) };
        float e[3] = { s0[0] + dd[0] * L, s0[1] + dd[1] * L, s0[2] + dd[2] * L };
        float mn[3] = {-16, -16, 0}, mx[3] = {16, 16, H};
        CS2Trace tr;
        cs2_phys_trace_bbox(m, s0, e, mn, mx, &tr);
        /* brute force */
        CS2V3 h = v3(16, 16, H * 0.5f), c0 = v3(s0[0], s0[1], s0[2] + H * 0.5f), d = v3(e[0]-s0[0], e[1]-s0[1], e[2]-s0[2]);
        float bte = 2.0f; int bss = 0; float bsn = 1; CS2V3 bn = v3(0,0,0); int any = 0;
        for (uint32_t k = 0; k < m->hdr.num_phys_tris; ++k) {
            float te, sn; CS2V3 n; int ss;
            if (cs2_sweep_box_tri(&m->phys_tris[k], c0, h, d, &te, &n, &sn, &ss) && te < bte) { bte = te; bn = n; bsn = sn; bss = ss; any = 1; }
        }
        float bf = 1.0f;
        if (any) { bf = bss ? 0.0f : bte - CS2_DIST_EPS / fabsf(bsn); if (bf < 0) bf = 0; }
        thits += tr.hit;
        int ok = (tr.hit == any) && cs2_f2u(tr.fraction) == cs2_f2u(bf);
        if (ok && any && (tr.normal[0] != bn.x || tr.normal[1] != bn.y || tr.normal[2] != bn.z)) {
            /* tie: accept only if some tri with identical te produces the BVH normal */
            int tie = 0;
            for (uint32_t k = 0; k < m->hdr.num_phys_tris && !tie; ++k) {
                float te, sn; CS2V3 n; int ss;
                if (cs2_sweep_box_tri(&m->phys_tris[k], c0, h, d, &te, &n, &sn, &ss) && te == bte &&
                    n.x == tr.normal[0] && n.y == tr.normal[1] && n.z == tr.normal[2]) tie = 1;
            }
            ok = tie;
        }
        if (!ok) tr_mism++;
        /* no-penetration invariant at the trace end */
        if (tr.hit && cs2_player_overlaps(m, v3_ld(tr.endpos), H)) tr_mism++;
    }
    printf("  hull sweeps: %d, hits %d, BVH-vs-brute/penetration mismatches %d\n", NT, thits, tr_mism);
    CHECK(tr_mism == 0, "trace mismatches %d", tr_mism);
}

static void test_movement(const CS2Map* m) {
    printf("[movement invariants]\n");
    /* --- jump apex & 64 Hz gravity curve --- */
    {
        CS2PlayerState p = make_player(m, 0, -300, 0.1f, 0, CS2_WPN_KNIFE);
        CHECK(p.flags & CS2_FL_ONGROUND, "spawn on ground");
        float z0 = p.pos[2], zmax = z0, prev_vz = 0;
        CS2Action a = act0(); a.buttons = CS2_BTN_JUMP;
        int land_tick = -1, curve_bad = 0, grav_bad = 0, pen = 0;
        for (int n = 1; n <= 80; ++n) {
            cs2_player_move(&p, &a, m);
            a.buttons = 0;
            pen += overlaps(m, p);
            if (land_tick < 0 && (p.flags & CS2_FL_ONGROUND)) { land_tick = n; break; }
            double t = n * (double)CS2_DT;
            double expect = (double)CS2_JUMP_IMPULSE * t - 0.5 * 800.0 * t * t;
            if (fabs((p.pos[2] - z0) - expect) > 2e-3) curve_bad++;
            if (n > 1 && fabsf((p.vel[2] - prev_vz) + 12.5f) > 1e-3f) grav_bad++;
            prev_vz = p.vel[2];
            zmax = std::max(zmax, p.pos[2]);
        }
        float apex = zmax - z0;
        printf("  jump: apex %.4f u (analytic 55.8264 cont., 55.8256 @ tick 24), land tick %d, curve errs %d, grav errs %d\n",
               apex, land_tick, curve_bad, grav_bad);
        CHECK(fabsf(apex - 55.8256f) < 2e-3f, "apex %f", apex);
        CHECK(curve_bad == 0 && grav_bad == 0, "curve %d grav %d", curve_bad, grav_bad);
        /* parabola returns to z0 at t = 2*v0/g = 48.32 ticks; ground probe (2 u) catches it at tick 48 */
        CHECK(land_tick == 48, "land tick %d", land_tick);
        CHECK(fabsf(p.pos[2] - CS2_DIST_EPS) < 1e-5f && pen == 0, "landing z %f pen %d", p.pos[2], pen);
    }
    /* --- friction --- */
    {
        CS2PlayerState p = make_player(m, 0, -300, 0.1f, 0, CS2_WPN_KNIFE);
        p.vel[0] = 250.0f;
        CS2Action a = act0();
        cs2_player_move(&p, &a, m);
        float v1 = p.vel[0];
        while (p.vel[0] >= 80.0f) cs2_player_move(&p, &a, m);
        float va = p.vel[0];
        cs2_player_move(&p, &a, m);
        float vb = p.vel[0];
        int ticks = 0;
        while (p.vel[0] > 0.0f && ticks < 100) { cs2_player_move(&p, &a, m); ticks++; }
        printf("  friction: 250 -> %.4f (expect 229.6875), low-speed drop %.4f/tick (expect 6.5), stops after %d more ticks\n", v1, va - vb, ticks);
        CHECK(fabsf(v1 - 229.6875f) < 1e-3f, "friction %f", v1);
        CHECK(fabsf((va - vb) - 6.5f) < 1e-3f, "stopspeed drop %f", va - vb);
        CHECK(p.vel[0] == 0.0f, "stopped");
    }
    /* --- ground acceleration --- */
    {
        CS2PlayerState p = make_player(m, 0, -300, 0.1f, 0, CS2_WPN_KNIFE);
        CS2Action a = act0(); a.move_fwd = 1.0f;
        cs2_player_move(&p, &a, m);
        float v1 = p.vel[0];
        for (int n = 0; n < 63; ++n) cs2_player_move(&p, &a, m);
        printf("  ground accel: v1 %.6f (expect 21.484375), v@1s %.4f (cap 250)\n", v1, p.vel[0]);
        CHECK(fabsf(v1 - 21.484375f) < 1e-4f, "accel %f", v1);
        CHECK(fabsf(p.vel[0] - 250.0f) < 1e-2f, "top speed %f", p.vel[0]);
        CHECK(fabsf(p.pos[1] + 300.0f) < 1e-3f, "straight line");
    }
    /* --- air acceleration (wishspeed capped at 30) + air strafing gain --- */
    {
        CS2PlayerState p = make_player(m, 0, -300, 300.0f, 0, CS2_WPN_KNIFE);
        p.flags &= ~CS2_FL_ONGROUND;
        p.vel[0] = 250.0f;
        CS2Action a = act0(); a.move_right = 1.0f;
        cs2_player_move(&p, &a, m);
        float vy1 = p.vel[1], vx1 = p.vel[0];
        cs2_player_move(&p, &a, m);
        printf("  air accel: vx %.4f vy %.4f -> %.4f (expect 250, -30, -30)\n", vx1, vy1, p.vel[1]);
        CHECK(vx1 == 250.0f && vy1 == -30.0f && p.vel[1] == -30.0f, "air accel");
        /* strafe-turn: turn right 3 deg/tick while holding D */
        CS2PlayerState q = make_player(m, 0, 0, 400.0f, 0, CS2_WPN_KNIFE);
        q.flags &= ~CS2_FL_ONGROUND;
        q.vel[0] = 250.0f;
        CS2Action s = act0(); s.move_right = 1.0f; s.delta_yaw = 3.0f;
        for (int n = 0; n < 20; ++n) cs2_step_movement_only(&q, &s, m);
        float sp = sqrtf(q.vel[0]*q.vel[0] + q.vel[1]*q.vel[1]);
        printf("  air strafe: horizontal speed 250 -> %.3f after 20 ticks\n", sp);
        CHECK(sp > 270.0f, "air strafe gain %f", sp);
    }
    /* --- wall slide + no tunneling --- */
    {
        CS2PlayerState p = make_player(m, -1000, 0, 0.1f, 150.0f, CS2_WPN_KNIFE);
        CS2Action a = act0(); a.move_fwd = 1.0f;
        float minx = 1e9f; int pen = 0;
        for (int n = 0; n < 128; ++n) { cs2_player_move(&p, &a, m); minx = std::min(minx, p.pos[0]); pen += overlaps(m, p); }
        printf("  wall slide: min x %.4f (wall face -1068, hull limit -1052), y %.2f, pen %d\n", minx, p.pos[1], pen);
        CHECK(minx >= -1052.0f && minx < -1051.9f, "wall x %f", minx);
        CHECK(p.pos[1] > 150.0f && pen == 0, "slide y %f", p.pos[1]);
        CS2PlayerState q = make_player(m, -1000, 0, 100.0f, 0, CS2_WPN_KNIFE);
        q.flags &= ~CS2_FL_ONGROUND;
        q.vel[0] = -3500.0f; q.vel[2] = 0.0f;
        CS2Action b = act0();
        cs2_player_move(&q, &b, m);
        printf("  3500 u/s into wall: x %.4f, vx %.2f\n", q.pos[0], q.vel[0]);
        CHECK(q.pos[0] >= -1052.0f && !overlaps(m, q), "tunnel x %f", q.pos[0]);
    }
    /* --- fall: no fall-through at terminal speed, fall damage --- */
    {
        CS2PlayerState p = make_player(m, 100, 100, 450.0f, 0, CS2_WPN_KNIFE);
        p.flags &= ~CS2_FL_ONGROUND;
        CS2Action a = act0();
        float last_vz = 0; int n = 0;
        while (!(p.flags & CS2_FL_ONGROUND) && n < 400) { last_vz = p.vel[2]; cs2_player_move(&p, &a, m); n++; }
        int expect = 100 - (int)((-last_vz - 580.0f) * (100.0f / 444.0f));
        printf("  fall 450u: impact %.2f u/s, hp %d (expect %d), z %.4f\n", -last_vz, p.hp, expect, p.pos[2]);
        CHECK(p.hp == expect && p.hp < 100, "fall dmg hp %d expect %d", p.hp, expect);
        CHECK(p.pos[2] >= 0.0f && p.pos[2] < 0.1f, "fall z %f", p.pos[2]);
        CS2PlayerState q = make_player(m, 100, 100, 2000.0f, 0, CS2_WPN_KNIFE);
        q.flags &= ~CS2_FL_ONGROUND;
        q.vel[2] = -3500.0f;
        float minz = 1e9f;
        for (int k = 0; k < 64; ++k) { cs2_player_move(&q, &a, m); minz = std::min(minz, q.pos[2]); }
        printf("  terminal fall: min z %.4f, alive %d\n", minz, q.alive);
        CHECK(minz >= 0.0f, "fell through floor %f", minz);
    }
    /* --- 30 deg ramp walk-up, 60 deg ramp refusal --- */
    {
        CS2PlayerState p = make_player(m, 400, 550, 0.1f, 0, CS2_WPN_KNIFE);
        CS2Action a = act0(); a.move_fwd = 1.0f;
        int ground = 0, pen = 0, n = 0;
        for (; n < 400 && p.pos[0] < 900.0f; ++n) { cs2_player_move(&p, &a, m); ground += (p.flags & CS2_FL_ONGROUND) ? 1 : 0; pen += overlaps(m, p); }
        printf("  30deg ramp: reached plateau x %.1f z %.4f (plateau %.3f) in %d ticks, on-ground %d/%d, pen %d\n", p.pos[0], p.pos[2], RAMP_H, n, ground, n, pen);
        CHECK(fabsf(p.pos[2] - (RAMP_H + CS2_DIST_EPS)) < 1e-3f && ground == n && pen == 0, "ramp z %f ground %d/%d", p.pos[2], ground, n);
        /* 60 deg (nz = 0.5): never walkable. Holding W in air into it is Source surf physics:
         * air-accel (30 u/s cap) projected up-slope balances g*sin(60), so ascent is a slow creep. */
        CS2PlayerState q = make_player(m, 400, -550, 0.1f, 0, CS2_WPN_KNIFE);
        float maxz = 0; int slope_ground = 0;
        for (int k = 0; k < 200; ++k) {
            cs2_player_move(&q, &a, m); maxz = std::max(maxz, q.pos[2]); pen += overlaps(m, q);
            if ((q.flags & CS2_FL_ONGROUND) && q.pos[2] > 1.0f) slope_ground++;
        }
        printf("  60deg ramp: grounded-on-slope ticks %d, max z %.3f after 200 ticks (30deg ramp: %.1f), pen %d\n", slope_ground, maxz, RAMP_H, pen);
        CHECK(slope_ground == 0 && maxz < 50.0f && pen == 0, "steep ramp ground %d z %f", slope_ground, maxz);
    }
    /* --- step-up 16 vs blocked 24 --- */
    {
        CS2PlayerState p = make_player(m, 300, -900, 0.1f, -90.0f, CS2_WPN_KNIFE);
        CS2Action a = act0(); a.move_fwd = 1.0f;
        for (int n = 0; n < 64; ++n) cs2_player_move(&p, &a, m);
        printf("  16u step: y %.2f z %.4f\n", p.pos[1], p.pos[2]);
        CHECK(p.pos[1] < -1050.0f && fabsf(p.pos[2] - 16.0f) < 0.1f, "step16 y %f z %f", p.pos[1], p.pos[2]);
        CS2PlayerState q = make_player(m, 300, -1300, 0.1f, -90.0f, CS2_WPN_KNIFE);
        for (int n = 0; n < 64; ++n) cs2_player_move(&q, &a, m);
        printf("  24u step: y %.4f z %.4f (blocked at -1384)\n", q.pos[1], q.pos[2]);
        CHECK(q.pos[1] >= -1384.0f && q.pos[2] < 1.0f, "step24 y %f z %f", q.pos[1], q.pos[2]);
    }
    /* --- low ceiling clips the jump --- */
    {
        CS2PlayerState p = make_player(m, -400, 900, 0.1f, 0, CS2_WPN_KNIFE);
        CS2Action a = act0(); a.buttons = CS2_BTN_JUMP;
        float maxz = 0; int pen = 0;
        for (int n = 0; n < 64; ++n) { cs2_player_move(&p, &a, m); a.buttons = 0; maxz = std::max(maxz, p.pos[2]); pen += overlaps(m, p); }
        printf("  ceiling@80: max feet z %.4f (limit 8), pen %d, landed %d\n", maxz, pen, (p.flags & CS2_FL_ONGROUND) ? 1 : 0);
        CHECK(maxz <= 8.0f && maxz > 7.9f && pen == 0 && (p.flags & CS2_FL_ONGROUND), "ceiling %f", maxz);
    }
    /* --- crouch tunnel: duck in, cannot stand up inside --- */
    {
        CS2PlayerState p = make_player(m, -400, 1100, 0.1f, 90.0f, CS2_WPN_KNIFE);
        CS2Action a = act0(); a.buttons = CS2_BTN_DUCK;
        for (int n = 0; n < 16; ++n) cs2_player_move(&p, &a, m);
        CHECK(p.duck_amount == 1.0f && (p.flags & CS2_FL_DUCKING), "full duck %f", p.duck_amount);
        a.move_fwd = 1.0f;
        int pen = 0;
        for (int n = 0; n < 160; ++n) { cs2_player_move(&p, &a, m); pen += overlaps(m, p); }
        float spd = sqrtf(p.vel[0]*p.vel[0] + p.vel[1]*p.vel[1]);
        a.buttons = 0; a.move_fwd = 0;
        for (int n = 0; n < 32; ++n) { cs2_player_move(&p, &a, m); pen += overlaps(m, p); }
        printf("  crouch tunnel: y %.1f, duck speed %.2f (expect %.2f), duck after release %.3f, pen %d\n",
               p.pos[1], spd, 250.0f * 0.34f, p.duck_amount, pen);
        CHECK(p.pos[1] > 1250.0f && fabsf(spd - 85.0f) < 0.1f, "tunnel y %f spd %f", p.pos[1], spd);
        CHECK(cs2_player_height(&p) <= 62.0f && pen == 0, "stood up inside tunnel h %f", cs2_player_height(&p));
    }
    /* --- reset floor snap --- */
    {
        float pos[3] = {-1800, 0, 40.0f};
        int ok = cs2_snap_to_floor(m, pos, 512.0f);
        CHECK(ok && fabsf(pos[2] - 0.1f) < 1e-5f, "snap z %f", pos[2]);
    }
}

static void test_combat(const CS2Map* m) {
    printf("[combat: damage + hitreg]\n");
    const CS2WeaponSpec* ak = cs2_weapon_spec(CS2_WPN_AK47);
    int al;
    int hs_h = cs2_compute_damage(ak, 100.0f, CS2_HG_HEAD, 100, 1, &al);
    int hs_n = cs2_compute_damage(ak, 100.0f, CS2_HG_HEAD, 0, 0, &al);
    int hs_nh = cs2_compute_damage(ak, 100.0f, CS2_HG_HEAD, 100, 0, &al);
    int ch_a = cs2_compute_damage(ak, 100.0f, CS2_HG_CHEST, 100, 1, &al);
    int ch_al = al;
    int ch_n = cs2_compute_damage(ak, 100.0f, CS2_HG_CHEST, 0, 0, &al);
    int st_a = cs2_compute_damage(ak, 100.0f, CS2_HG_STOMACH, 100, 1, &al);
    int lg_a = cs2_compute_damage(ak, 100.0f, CS2_HG_LEGS, 100, 1, &al);
    int awp = cs2_compute_damage(cs2_weapon_spec(CS2_WPN_AWP), 500.0f, CS2_HG_CHEST, 100, 1, &al);
    int dhs = cs2_compute_damage(cs2_weapon_spec(CS2_WPN_DEAGLE), 0.0f, CS2_HG_HEAD, 0, 0, &al);
    printf("  AK@100u: head helm %d, head bare %d, head armor-no-helm %d, chest armored %d (armor -%d), chest bare %d, stomach armored %d, legs %d\n",
           hs_h, hs_n, hs_nh, ch_a, ch_al, ch_n, st_a, lg_a);
    printf("  AWP chest armored @500u %d, Deagle head bare @0 %d\n", awp, dhs);
    CHECK(hs_h == 111, "AK HS helmet %d", hs_h);
    CHECK(hs_n == 143 && hs_nh == 143, "AK HS bare %d %d", hs_n, hs_nh);
    CHECK(ch_a == 27 && ch_al == 4, "AK chest armored %d al %d", ch_a, ch_al);
    CHECK(ch_n == 35 && st_a == 34 && lg_a == 26, "chest %d stomach %d legs %d", ch_n, st_a, lg_a);
    CHECK(awp == 111 && dhs == 206, "awp %d deagle %d", awp, dhs);

    /* live hitreg through the full fire path */
    CS2EnvState env;
    memset(&env, 0, sizeof(env));
    env.num_players = 2; env.rng_state = 42u; env.max_ticks = 1000; env.round_ticks_left = 1000;
    float sp[3] = {0, 600, 0.1f}, vp[3] = {100, 600, 0.1f};
    cs2_spawn_player(&env.players[0], 0, sp, 0.0f, CS2_WPN_AK47, 0);
    cs2_spawn_player(&env.players[1], 1, vp, 180.0f, CS2_WPN_M4A4, 0);
    for (int k = 0; k < 2; ++k) env.players[k].flags |= CS2_FL_ONGROUND;
    CS2PlayerState* s = &env.players[0];
    CS2PlayerState* v = &env.players[1];
    /* chest shot: aim at z+46 */
    float dy, dp;
    CS2V3 eye = cs2_eye_pos(s);
    cs2_vector_angles(v3_sub(v3(100, 600, 0.1f + 46.0f), eye), &dy, &dp);
    s->yaw = dy; s->pitch = dp;
    int vi = cs2_player_fire(&env, 0, m);
    printf("  chest shot: victim %d hp %d armor %d tracer_ttl %d muzzle %d hitmark %d\n", vi, v->hp, v->armor, env.tracer_ttl, s->muzzle_ttl, s->hit_marker_ttl);
    CHECK(vi == 1 && v->hp == 73 && v->armor == 96, "chest hitreg hp %d armor %d", v->hp, v->armor);
    CHECK(env.tracer_ttl == CS2_TRACER_TTL && s->muzzle_ttl == CS2_MUZZLE_TTL && s->hit_marker_ttl == CS2_HITMARK_TTL, "fx ttl");
    CHECK(fabsf(env.tracer_end[0] - (100.0f - 8.2f)) < 2.0f, "tracer end x %f", env.tracer_end[0]);
    /* headshot (reset recoil/penalty) */
    s->aim_punch_pitch = s->aim_punch_yaw = s->aim_punch_vel_pitch = s->aim_punch_vel_yaw = 0; s->inaccuracy = 0;
    cs2_vector_angles(v3_sub(v3(100, 600, 0.1f + CS2_EYE_STAND_Z + 2.0f), eye), &dy, &dp);
    s->yaw = dy; s->pitch = dp;
    vi = cs2_player_fire(&env, 0, m);
    printf("  head shot: victim %d hp %d alive %d kills %d money %d\n", vi, v->hp, v->alive, s->kills, s->money);
    CHECK(vi == 1 && v->hp == 0 && !v->alive && s->kills == 1 && v->deaths == 1 && s->money == 1100, "headshot kill");
    /* wall occlusion: shooter at x=-900, victim behind wall at x=-1200 */
    CS2EnvState e2;
    memset(&e2, 0, sizeof(e2));
    e2.num_players = 2; e2.rng_state = 7u;
    float a0[3] = {-900, 0, 0.1f}, a1[3] = {-1200, 0, 0.1f};
    cs2_spawn_player(&e2.players[0], 0, a0, 180.0f, CS2_WPN_AWP, 0);
    cs2_spawn_player(&e2.players[1], 1, a1, 0.0f, CS2_WPN_M4A4, 0);
    e2.players[0].pitch = 0.0f;
    e2.players[0].flags |= CS2_FL_ONGROUND;
    e2.players[0].pos[2] = 0.1f;
    {
        CS2V3 ey = cs2_eye_pos(&e2.players[0]);
        cs2_vector_angles(v3_sub(v3(-1200, 0, 0.1f + 46.0f), ey), &dy, &dp);
        e2.players[0].yaw = dy; e2.players[0].pitch = dp;
    }
    vi = cs2_player_fire(&e2, 0, m);
    printf("  through-wall shot: victim %d, tracer end x %.3f (wall face -1068)\n", vi, e2.tracer_end[0]);
    CHECK(vi == -1 && e2.players[1].hp == 100 && fabsf(e2.tracer_end[0] + 1068.0f) < 0.01f, "occlusion");
    /* knife range: 64 u */
    CS2EnvState e3;
    memset(&e3, 0, sizeof(e3));
    e3.num_players = 2; e3.rng_state = 9u;
    float k0[3] = {0, -600, 0.1f}, k1[3] = {90, -600, 0.1f};
    cs2_spawn_player(&e3.players[0], 0, k0, 0.0f, CS2_WPN_KNIFE, 0);
    cs2_spawn_player(&e3.players[1], 1, k1, 180.0f, CS2_WPN_M4A4, 0);
    e3.players[0].pitch = 10.0f;
    vi = cs2_player_fire(&e3, 0, m);
    e3.players[1].pos[0] = 60.0f;
    int vi2 = cs2_player_fire(&e3, 0, m);
    printf("  knife: at 90u victim %d, at 60u victim %d hp %d\n", vi, vi2, e3.players[1].hp);
    CHECK(vi == -1 && vi2 == 1 && e3.players[1].hp < 100, "knife range");
    /* fire-rate gating through weapon logic: AK holds 64 ticks -> 10 shots (0.1 s cycle @ 64 Hz) */
    CS2EnvState e4;
    memset(&e4, 0, sizeof(e4));
    e4.num_players = 1; e4.rng_state = 3u;
    float f0[3] = {0, 0, 0.1f};
    cs2_spawn_player(&e4.players[0], 0, f0, 0.0f, CS2_WPN_AK47, 0);
    CS2Action fa = act0(); fa.buttons = CS2_BTN_ATTACK;
    for (int t = 0; t < 64; ++t) cs2_player_weapon_logic(&e4, 0, &fa, m);
    int shots = 30 - e4.players[0].clip;
    CS2EnvState e5 = e4;
    cs2_give_weapon(&e5.players[0], CS2_WPN_DEAGLE);
    e5.players[0].fire_cooldown = 0; e5.players[0].flags = 0;
    for (int t = 0; t < 64; ++t) cs2_player_weapon_logic(&e5, 0, &fa, m);
    int dshots = 7 - e5.players[0].clip;
    printf("  fire rate: AK 64 ticks held -> %d shots (expect 10), semi-auto Deagle held -> %d shot\n", shots, dshots);
    CHECK(shots == 10 && dshots == 1, "fire rate ak %d deagle %d", shots, dshots);
    CHECK(fabsf(e4.players[0].aim_punch_pitch) > 0.1f, "recoil kicked %f", e4.players[0].aim_punch_pitch);
}


static void test_objectives(const CS2Map* m) {
    printf("[bomb plant / defuse / explode]\n");
    for (int scen = 0; scen < 2; ++scen) {
        CS2EnvState e;
        memset(&e, 0, sizeof(e));
        e.mode = 2; e.num_players = 2; e.rng_state = 11u; e.max_ticks = 20000; e.round_ticks_left = 20000;
        float tp[3] = {1300, 1300, 0.1f}, cp[3] = {1300, 1600, 0.1f};
        cs2_spawn_player(&e.players[0], 0, tp, 0.0f, CS2_WPN_AK47, 0);
        cs2_spawn_player(&e.players[1], 1, cp, 0.0f, CS2_WPN_M4A4, 0);
        for (int k = 0; k < 2; ++k) e.players[k].flags |= CS2_FL_ONGROUND;
        CS2Action use = act0(); use.buttons = CS2_BTN_USE;
        int t = 0;
        float rplant = 0.0f;
        while (!e.bomb_planted && t < 400) { rplant = cs2_env_step(&e, &use, m, 1); t++; }
        CHECK(e.bomb_planted && e.bomb_site == 0 && t == 205, "plant after %d ticks (expect 205 = ceil(3.2*64)+0)", t);
        CHECK(rplant == CS2_PLANT_REWARD, "plant step reward %f (expect +%.1f)", rplant, CS2_PLANT_REWARD);
        if (scen == 0) {
            e.controlled_idx = 1;
            e.players[1].pos[0] = e.bomb_pos[0] + 20.0f; e.players[1].pos[1] = e.bomb_pos[1];
            int d = 0; float r = 0;
            while (!e.done && d < 1000) { r = cs2_env_step(&e, &use, m, 1); d++; }
            printf("  planted at tick %d; CT defuse done after %d ticks, winner %d, final reward %.3f\n", t, d, e.winner, r);
            /* final step: round win +2 and defuse +1 */
            CHECK(e.done && e.winner == 2 && d == 640 && r == 2.0f + CS2_DEFUSE_REWARD, "defuse d %d winner %d r %f", d, e.winner, r);
        } else {
            CS2Action idle = act0();
            int d = 0; float r = 0;
            while (!e.done && d < 4000) { r = cs2_env_step(&e, &idle, m, 1); d++; }
            printf("  planted at tick %d; bomb exploded after %d ticks, winner %d, T reward %.3f\n", t, d, e.winner, r);
            /* 40 s = 2560 timer ticks; the first decrement lands on the plant tick itself */
            CHECK(e.done && e.winner == 1 && d == 2559 && r == 2.0f, "explode d %d winner %d r %f", d, e.winner, r);
        }
    }
}

static void test_decoder() {
    printf("[discrete decoder]\n");
    CS2Action a2 = cs2_decode_discrete_action(2), a9 = cs2_decode_discrete_action(9), a19 = cs2_decode_discrete_action(19);
    CS2Action a22 = cs2_decode_discrete_action(22), a20 = cs2_decode_discrete_action(20), a14 = cs2_decode_discrete_action(14);
    CHECK(a2.move_fwd == 1 && a2.move_right == 1 && a2.buttons == 0, "act 2");
    CHECK(a9.delta_yaw == -6.0f, "act 9");
    CHECK(a19.buttons == (CS2_BTN_DUCK | CS2_BTN_ATTACK), "act 19");
    CHECK(a22.delta_yaw == -2.0f && a22.buttons == CS2_BTN_ATTACK, "act 22");
    CHECK(a20.move_fwd == 1 && a20.buttons == CS2_BTN_JUMP, "act 20");
    CHECK(a14.delta_pitch == 4.0f, "act 14");
    CHECK(CS2_NUM_DISCRETE_ACTIONS == 28, "28 discrete actions");
    CHECK(cs2_decode_discrete_action(24).buttons == CS2_BTN_THROW_HE && cs2_decode_discrete_action(25).buttons == CS2_BTN_THROW_FLASH &&
          cs2_decode_discrete_action(26).buttons == CS2_BTN_THROW_SMOKE && cs2_decode_discrete_action(27).buttons == CS2_BTN_THROW_MOLOTOV,
          "acts 24..27 throw HE/flash/smoke/molotov");
    CS2PlayerState p; memset(&p, 0, sizeof(p));
    cs2_apply_look(&p, a9.delta_yaw, 0);
    CHECK(p.yaw == 6.0f, "turn left increases Source yaw: %f", p.yaw);
}

/* ============================================ Zero-Crutch V2 tests ======== */
/* Second, independent transcription of Valve's code (vstdlib/random.cpp + cs_weapon_parse.cpp
 * CCSWeaponInfo::GenerateRecoilTable), kept in Valve's own class layout, as a cross-check. */
struct ValveUniformRandomStream {
    int m_idum, m_iy, m_iv[32];
    void SetSeed(int iSeed) { m_idum = ((iSeed < 0) ? iSeed : -iSeed); m_iy = 0; }
    int GenerateRandomNumber() {
        const int IA = 16807, IM = 2147483647, IQ = 127773, IR = 2836, NTAB = 32, NDIV = (1 + (IM - 1) / NTAB);
        int j, k;
        if (m_idum <= 0 || !m_iy) {
            if (-(m_idum) < 1) m_idum = 1; else m_idum = -(m_idum);
            for (j = NTAB + 7; j >= 0; j--) {
                k = (m_idum) / IQ;
                m_idum = IA * (m_idum - k * IQ) - IR * k;
                if (m_idum < 0) m_idum += IM;
                if (j < NTAB) m_iv[j] = m_idum;
            }
            m_iy = m_iv[0];
        }
        k = (m_idum) / IQ;
        m_idum = IA * (m_idum - k * IQ) - IR * k;
        if (m_idum < 0) m_idum += IM;
        j = m_iy / NDIV;
        if (j >= NTAB || j < 0) j &= NTAB - 1;
        m_iy = m_iv[j];
        m_iv[j] = m_idum;
        return m_iy;
    }
    float RandomFloat(float flLow, float flHigh) {
        float fl = (1.0 / 2147483647) * GenerateRandomNumber();
        if (fl > (1.0 - 1.2e-7)) fl = (1.0 - 1.2e-7);
        return (fl * (flHigh - flLow)) + flLow;
    }
};
template <class T> static T ValveLerp(float flPercent, T const& A, T const& B) { return A + (B - A) * flPercent; }
static void valve_generate_recoil_table(int seed, bool m_bFullAuto, const float ang[2], const float angv[2], const float mag[2],
                                        const float magv[2], float out_ang[2][64], float out_mag[2][64]) {
    const int iSuppressionShots = 4;
    const float fBaseSuppressionFactor = 0.75f, fRecoilVariance = 0.55f;
    ValveUniformRandomStream recoilRandom;
    for (int iMode = 0; iMode < 2; ++iMode) {
        recoilRandom.SetSeed(seed);
        float fAngle = 0.0f, fMagnitude = 0.0f;
        for (int j = 0; j < 64; ++j) {
            float fAngleNew = ang[iMode] + recoilRandom.RandomFloat(-angv[iMode], +angv[iMode]);
            float fMagnitudeNew = mag[iMode] + recoilRandom.RandomFloat(-magv[iMode], +magv[iMode]);
            if (m_bFullAuto && j > 0) {
                fAngle = ValveLerp(fRecoilVariance, fAngle, fAngleNew);
                fMagnitude = ValveLerp(fRecoilVariance, fMagnitude, fMagnitudeNew);
            } else {
                fAngle = fAngleNew;
                fMagnitude = fMagnitudeNew;
            }
            if (m_bFullAuto && j < iSuppressionShots) {
                float fSuppressionFactor = ValveLerp((float)j / (float)iSuppressionShots, fBaseSuppressionFactor, 1.0f);
                fMagnitude *= fSuppressionFactor;
            }
            out_ang[iMode][j] = fAngle;
            out_mag[iMode][j] = fMagnitude;
        }
    }
}

/* out[((w*2+mode)*64+j)*4 + {0,1,2,3}] = table angle, table magnitude, offsets angle, offsets magnitude */
__global__ void k_recoil(float* out) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= CS2_MAX_WEAPONS * 2 * 64) return;
    int wm = t / 64, j = t % 64, w = wm / 2, mode = wm % 2;
    float ang[64], mag[64];
    cs2_generate_recoil_table(w, mode, 64, ang, mag);
    float a2, m2;
    cs2_recoil_offsets(w, mode, j, &a2, &m2);
    out[t * 4 + 0] = ang[j]; out[t * 4 + 1] = mag[j]; out[t * 4 + 2] = a2; out[t * 4 + 3] = m2;
}

static void test_recoil(const CS2Map* m) {
    printf("[Valve recoil tables: CUniformRandomStream + GenerateRecoilTable]\n");
    const int NW = CS2_MAX_WEAPONS, T = NW * 2 * 64;
    std::vector<float> cpu(T * 4), gpu(T * 4);
    long ref_mism = 0, off_mism = 0;
    for (int w = 0; w < NW; ++w) {
        const CS2WeaponSpec* s = cs2_weapon_spec(w);
        float ang[2] = { s->recoil_angle, CS2_RECOIL_ALT[w][2] }, angv[2] = { s->recoil_angle_var, CS2_RECOIL_ALT[w][3] };
        float mag[2] = { s->recoil_mag, CS2_RECOIL_ALT[w][0] }, magv[2] = { s->recoil_mag_var, CS2_RECOIL_ALT[w][1] };
        float ra[2][64], rm[2][64];
        valve_generate_recoil_table(s->recoil_seed, s->full_auto != 0, ang, angv, mag, magv, ra, rm);
        for (int mode = 0; mode < 2; ++mode) {
            float ta[64], tm[64];
            cs2_generate_recoil_table(w, mode, 64, ta, tm);
            for (int j = 0; j < 64; ++j) {
                float a2, m2;
                cs2_recoil_offsets(w, mode, j, &a2, &m2);
                int t = (w * 2 + mode) * 64 + j;
                cpu[t * 4 + 0] = ta[j]; cpu[t * 4 + 1] = tm[j]; cpu[t * 4 + 2] = a2; cpu[t * 4 + 3] = m2;
                ref_mism += cs2_f2u(ta[j]) != cs2_f2u(ra[mode][j]) || cs2_f2u(tm[j]) != cs2_f2u(rm[mode][j]);
                off_mism += cs2_f2u(ta[j]) != cs2_f2u(a2) || cs2_f2u(tm[j]) != cs2_f2u(m2);
            }
        }
    }
    float* d;
    CUDA_OK(cudaMalloc(&d, T * 4 * sizeof(float)));
    k_recoil<<<(T + 127) / 128, 128>>>(d);
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(gpu.data(), d, T * 4 * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(d);
    long gpu_mism = 0;
    for (int k = 0; k < T * 4; ++k) gpu_mism += cs2_f2u(cpu[k]) != cs2_f2u(gpu[k]);
    const int show[3] = { CS2_WPN_AK47, CS2_WPN_M4A4, CS2_WPN_DEAGLE };
    const char* nm[3] = { "AK-47 seed 223", "M4A4 seed 38965", "Deagle seed 1454" };
    for (int s = 0; s < 3; ++s) {
        printf("  %-17s (angle deg, magnitude) shots 0..5:", nm[s]);
        for (int j = 0; j < 6; ++j) { int t = (show[s] * 2) * 64 + j; printf(" (%.4f, %.4f)", cpu[t * 4], cpu[t * 4 + 1]); }
        printf("\n");
    }
    printf("  %d weapons x 2 modes x 64 shots: core vs Valve-layout reference mismatches %ld, table vs GetRecoilOffsets %ld, CPU vs GPU %ld\n",
           NW, ref_mism, off_mism, gpu_mism);
    CHECK(ref_mism == 0 && off_mism == 0 && gpu_mism == 0, "recoil tables bit-identical (ref %ld off %ld gpu %ld)", ref_mism, off_mism, gpu_mism);
    /* structural checks straight from the vdata numbers */
    int t_ak0 = (CS2_WPN_AK47 * 2) * 64, t_dg = (CS2_WPN_DEAGLE * 2) * 64;
    CHECK(cpu[t_ak0 * 4 + 1] == 22.5f, "AK shot 0 magnitude = 30 * 0.75 suppression: %f", cpu[t_ak0 * 4 + 1]);
    bool rng_ok = true;
    for (int j = 0; j < 64; ++j) {
        float a = cpu[(t_ak0 + j) * 4], dm = cpu[(t_dg + j) * 4 + 1], da = cpu[(t_dg + j) * 4];
        if (fabsf(a) > 70.0f || dm < 30.2f || dm > 66.2f || fabsf(da) > 60.0f) rng_ok = false;
    }
    CHECK(rng_ok, "AK angle within +-70, Deagle magnitude 48.2+-18 and angle +-60");

    /* live fire: KickBack adds (-sin a * m, -cos a * m) from table[(int)m_flRecoilIndex] to aim punch velocity */
    CS2EnvState e;
    memset(&e, 0, sizeof(e));
    e.num_players = 1; e.rng_state = 5u;
    float f0[3] = {0, 0, 0.1f};
    cs2_spawn_player(&e.players[0], 0, f0, 0.0f, CS2_WPN_AK47, 0);
    CS2PlayerState* p = &e.players[0];
    double kick_err = 0;
    for (int j = 0; j < 30; ++j) {
        float vy0 = p->aim_punch_vel_yaw, vp0 = p->aim_punch_vel_pitch;
        int idx = (int)cs2_recoil_index(p);
        cs2_player_fire(&e, 0, m);
        float a = cpu[(t_ak0 + idx) * 4], mg = cpu[(t_ak0 + idx) * 4 + 1], sa, ca;
        cs2_sincosf(a * CS2_DEG2RAD, &sa, &ca);
        kick_err = std::max(kick_err, (double)fabsf((p->aim_punch_vel_yaw - vy0) - (-sa * mg)));
        kick_err = std::max(kick_err, (double)fabsf((p->aim_punch_vel_pitch - vp0) - (-ca * mg)));
    }
    printf("  AK 30-shot spray: recoil index %.4f, max |kick - table kick| %.2e\n", cs2_recoil_index(p), kick_err);
    CHECK(cs2_recoil_index(p) == 30.0f && kick_err < 1e-3, "spray index %f kick err %g", cs2_recoil_index(p), kick_err);
    /* m_flRecoilIndex decays once idle > 1.1 x cycle: 30 -> (int) 0 in ln(30)/(2 ln10 / 64) = 47.3 ticks */
    CS2EnvState e2;
    memset(&e2, 0, sizeof(e2));
    e2.num_players = 1; e2.rng_state = 5u;
    cs2_spawn_player(&e2.players[0], 0, f0, 0.0f, CS2_WPN_AK47, 0);
    e2.players[0].reserve = 0;   /* no auto reload */
    CS2Action fa = act0(); fa.buttons = CS2_BTN_ATTACK;
    int fired_ticks = 0;
    while (e2.players[0].clip > 0 && fired_ticks < 400) { cs2_player_weapon_logic(&e2, 0, &fa, m); fired_ticks++; }
    float idx_full = cs2_recoil_index(&e2.players[0]);
    /* first idle tick with time-since-shot > 1.1 cycle: pre-clamp cooldown c - k dt < -0.01, or the tick after
     * the cooldown first goes negative (it is clamped to 0, then -dt = -0.0156 < -0.01) */
    float c = e2.players[0].fire_cooldown, thr = -(CS2_RECOIL_DECAY_THRESH - 1.0f) * 0.10f;
    int k0 = 1;
    while (c - (float)k0 * CS2_DT >= 0.0f) k0++;
    int first_decay = (c - (float)k0 * CS2_DT < thr) ? k0 : k0 + 1;
    CS2Action idle = act0();
    int dec = 0;
    while ((int)cs2_recoil_index(&e2.players[0]) > 0 && dec < 400) { cs2_player_weapon_logic(&e2, 0, &idle, m); dec++; }
    int ndecay = dec - (first_decay - 1);
    printf("  AK mag dump: %d ticks, index %.3f; idle ticks until (int)index == 0: %d = %d wait + %d decays (Valve float math: 48)\n",
           fired_ticks, idx_full, dec, first_decay - 1, ndecay);
    CHECK(idx_full == 30.0f && (ndecay == 47 || ndecay == 48), "recoil index decay %d ticks", ndecay);
    float rt = 7.3f;
    cs2_set_recoil_index(&e2.players[0], rt);
    CHECK(fabsf(cs2_recoil_index(&e2.players[0]) - rt) < 1.0f / 512.0f, "fixed-point recoil index roundtrip");
    float vy, vp;
    p->aim_punch_yaw = 1.0f; p->aim_punch_pitch = -2.0f; p->yaw = 10.0f; p->pitch = 5.0f;
    cs2_view_angles(p, &vy, &vp);
    CHECK(fabsf(vy - 10.9f) < 1e-5f && fabsf(vp - 3.2f) < 1e-5f, "camera = eye + punch * 2 * 0.45 (%f %f)", vy, vp);
}

static CS2EnvState gren_env(int np) {
    CS2EnvState e;
    memset(&e, 0, sizeof(e));
    e.num_players = np; e.rng_state = 77u; e.mode = 3; e.max_ticks = 1 << 20; e.round_ticks_left = 1 << 20;
    return e;
}
static void put(CS2EnvState* e, int k, int team, float x, float y, float yaw) {
    float pos[3] = {x, y, CS2_DIST_EPS};
    cs2_spawn_player(&e->players[k], team, pos, yaw, team == 0 ? CS2_WPN_AK47 : CS2_WPN_M4A4, 0);
    e->players[k].flags |= CS2_FL_ONGROUND;
}
static CS2Grenade mk_gren(int type, float x, float y, float z, float vx, float vy, float vz, int owner, int team) {
    CS2Grenade g;
    memset(&g, 0, sizeof(g));
    g.pos[0] = x; g.pos[1] = y; g.pos[2] = z; g.vel[0] = vx; g.vel[1] = vy; g.vel[2] = vz;
    g.type = (uint8_t)type; g.owner = (uint8_t)owner; g.team = (uint8_t)team; g.active = 1;
    return g;
}
/* Double-precision Valve HE reference (RadiusDamage gaussian, armor ratio 0.5 * 1.2). */
static int he_ref_hp_loss(double d2, double pct, int armor) {
    double sigma = 350.0 / 3.0, dmg = 99.0 * exp(-d2 / (2.0 * sigma * sigma)) * pct;
    if (armor <= 0) return (int)dmg;
    double h = dmg * 0.6, ta = (dmg - h) * 0.5;
    if (ta > armor) h = dmg - armor / 0.5;
    return (int)h;
}

static void test_he(const CS2Map* m) {
    printf("[HE grenade: throw, bounce, gaussian blast, occlusion, credit]\n");
    /* thrown into wall W at close range: must bounce back, never tunnel, pop at 104 ticks (1.625 s) */
    CS2EnvState e = gren_env(1);
    put(&e, 0, 0, -950.0f, 0.0f, 180.0f);
    e.players[0].he_count = 1;
    CS2Action th = act0(); th.buttons = CS2_BTN_THROW_HE;
    cs2_player_weapon_logic(&e, 0, &th, m);
    CHECK(e.grenades[0].active && e.players[0].he_count == 0, "HE thrown");
    float v0 = sqrtf(e.grenades[0].vel[0] * e.grenades[0].vel[0] + e.grenades[0].vel[1] * e.grenades[0].vel[1] + e.grenades[0].vel[2] * e.grenades[0].vel[2]);
    float x0 = e.grenades[0].pos[0];
    float minx = 1e9f; int ticks = 0, bounces = 0;
    while (e.grenades[0].active && ticks < 400) {
        cs2_step_grenades(&e, m); ticks++;
        minx = std::min(minx, e.grenades[0].pos[0]);
        bounces = std::max(bounces, (int)e.grenades[0].bounces);
    }
    printf("  throw: start x %.2f (eye - 16 along fwd), |v0| %.2f (675 at 10 deg up), min x %.3f (wall -1068), bounces %d, detonated after %d ticks, thrower hp %d\n",
           x0, v0, minx, bounces, ticks, e.players[0].hp);
    CHECK(fabsf(x0 - (float)(-950.0 - 16.0 * cos(10.0 * M_PI / 180.0))) < 0.01f && fabsf(v0 - 675.0f) < 0.01f, "throw origin/velocity x0 %f v0 %f", x0, v0);
    CHECK(bounces >= 1 && minx > -1068.0f + 1.9f && ticks == 104, "bounce b %d minx %f ticks %d", bounces, minx, ticks);

    /* direct blast: victim 100 u away on open floor, armored */
    CS2EnvState b = gren_env(4);
    put(&b, 0, 0, 0.0f, 1800.0f, 0.0f);        /* thrower, far */
    put(&b, 1, 1, 100.0f, 0.0f, 0.0f);         /* enemy, armored */
    put(&b, 2, 0, 0.0f, 120.0f, 0.0f);         /* teammate: FF off */
    put(&b, 3, 1, -60.0f, -60.0f, 0.0f);       /* enemy, low hp -> kill credit */
    b.players[3].hp = 5;
    CS2Grenade g = mk_gren(CS2_GREN_HE, 0.0f, 0.0f, 2.0f, 0, 0, 0, 0, 0);
    uint32_t st = b.rng_state;
    cs2_he_detonate(&b, &g, m);
    float r1 = cs2_rng_range(&st, 0.7f, 1.0f);
    double zz = CS2_DIST_EPS + CS2_EYE_STAND_Z * r1 - 0.6;
    int exp1 = he_ref_hp_loss(100.0 * 100.0 + zz * zz, 1.0, 100);
    printf("  blast @100u: hp loss %d (double ref %d), armor %d; teammate hp %d; low-hp enemy alive %d -> thrower kills %d money %d dmg %.0f\n",
           100 - b.players[1].hp, exp1, b.players[1].armor, b.players[2].hp, b.players[3].alive, b.players[0].kills, b.players[0].money, b.players[0].damage_dealt);
    CHECK(abs((100 - b.players[1].hp) - exp1) <= 1 && b.players[1].armor < 100, "HE dmg %d ref %d", 100 - b.players[1].hp, exp1);
    CHECK(b.players[2].hp == 100 && !b.players[3].alive && b.players[0].kills == 1 && b.players[0].money == 800 + 300, "HE FF/credit");

    /* full occlusion behind wall W, partial (feet only blocked) behind the 16 u cover */
    CS2EnvState o = gren_env(3);
    put(&o, 0, 0, 0.0f, 1800.0f, 0.0f);
    put(&o, 1, 1, -1200.0f, 0.0f, 0.0f);
    put(&o, 2, 1, 1600.0f, 0.0f, 90.0f);
    CS2Grenade gw = mk_gren(CS2_GREN_HE, -1000.0f, 0.0f, 2.0f, 0, 0, 0, 0, 0);
    cs2_he_detonate(&o, &gw, m);
    CS2Grenade gc = mk_gren(CS2_GREN_HE, 1450.0f, 0.0f, 2.0f, 0, 0, 0, 0, 0);
    st = o.rng_state;
    cs2_he_detonate(&o, &gc, m);
    float r2 = cs2_rng_range(&st, 0.7f, 1.0f);
    double z2 = CS2_DIST_EPS + CS2_EYE_STAND_Z * r2 - 0.6;
    int exp2 = he_ref_hp_loss(150.0 * 150.0 + z2 * z2, 0.8, 100);
    printf("  behind 256 u wall: hp %d (expect 100); behind 16 u cover (feet hidden, pct 0.8): hp loss %d (ref %d)\n",
           o.players[1].hp, 100 - o.players[2].hp, exp2);
    CHECK(o.players[1].hp == 100, "wall blocks HE");
    CHECK(abs((100 - o.players[2].hp) - exp2) <= 1 && o.players[2].hp < 100, "partial occlusion %d ref %d", 100 - o.players[2].hp, exp2);
}

static void test_flash(const CS2Map* m) {
    printf("[flashbang: LOS, view angle, blindness, bot blinding]\n");
    CS2EnvState e = gren_env(3);
    put(&e, 0, 0, 0.0f, 0.0f, 0.0f);                 /* facing the flash */
    put(&e, 1, 1, 0.0f, 200.0f, 0.0f);               /* facing away */
    e.players[1].yaw = cs2_atan2f(200.0f, -300.0f) * CS2_RAD2DEG;
    put(&e, 2, 1, -1300.0f, 0.0f, 0.0f);             /* behind wall W */
    CS2Grenade g = mk_gren(CS2_GREN_FLASH, 300.0f, 0.0f, 64.0f, 0, 0, 0, 0, 0);
    cs2_flash_detonate(&e, &g, m);
    /* close-range flash on the other side of wall W (256 u tall): direct trace and all 3 probes blocked */
    CS2EnvState ew = gren_env(1);
    put(&ew, 0, 1, -1300.0f, 0.0f, 0.0f);
    CS2Grenade gw = mk_gren(CS2_GREN_FLASH, -1000.0f, 0.0f, 64.0f, 0, 0, 0, 0, 0);
    cs2_flash_detonate(&ew, &gw, m);
    e.players[2].flash_alpha = ew.players[0].flash_alpha;
    auto ref = [](double ex, double ey, double ez, double yaw, double fx, double fy, double fz) {
        double dx = fx - ex, dy = fy - ey, dz = fz + 1.0 - ez, d = sqrt(dx * dx + dy * dy + dz * dz);
        double adj = 3.0 - d * 0.001, dot = (dx * cos(yaw * M_PI / 180) + dy * sin(yaw * M_PI / 180)) / d;
        double fade, hold;
        if (dot >= 0.6) { fade = adj * 2.5; hold = adj * 1.25; } else if (dot >= 0.3) { fade = adj * 1.75; hold = adj * 0.8; }
        else if (dot >= -0.2) { fade = adj; hold = adj * 0.5; } else { fade = adj * 0.5; hold = adj * 0.25; }
        return std::min(1.0, (hold + 0.5 * fade) / 7.5);
    };
    double r0 = ref(0, 0, CS2_DIST_EPS + CS2_EYE_STAND_Z, 0.0, 300, 0, 64);
    double r1 = ref(0, 200, CS2_DIST_EPS + CS2_EYE_STAND_Z, e.players[1].yaw, 300, 0, 64);
    printf("  facing: alpha %.5f (ref %.5f, blind %.3f s); facing away: %.5f (ref %.5f); behind wall: %.5f\n",
           e.players[0].flash_alpha, r0, e.players[0].flash_alpha * 7.5f, e.players[1].flash_alpha, r1, e.players[2].flash_alpha);
    CHECK(fabs(e.players[0].flash_alpha - r0) < 1e-5 && fabs(e.players[1].flash_alpha - r1) < 1e-5, "flash alpha vs Valve formula");
    CHECK(e.players[0].flash_alpha > 0.8f && e.players[1].flash_alpha < 0.25f && e.players[2].flash_alpha == 0.0f, "flash LOS/angle");
    /* linear run-out: alpha * 7.5 s */
    CS2EnvState d = e;
    int ticks = 0;
    CS2Action idle = act0();
    while (d.players[0].flash_alpha > 0.0f && ticks < 1000) { cs2_env_tick(&d, &idle, m); ticks++; }
    printf("  blind run-out: %d ticks (expect %.1f)\n", ticks, e.players[0].flash_alpha * 7.5f * 64.0f);
    CHECK(abs(ticks - (int)ceilf(e.players[0].flash_alpha * 480.0f)) <= 1, "flash decay %d", ticks);
    /* bot blinding: an aimed, reacted bot fires; flashed it cannot see, backs off */
    CS2EnvState bb = gren_env(2);
    bb.mode = 0;
    put(&bb, 0, 0, 0.0f, 0.0f, 0.0f);
    put(&bb, 1, 1, 300.0f, 0.0f, 180.0f);
    bb.players[1].is_bot = 1;
    float dy, dp;
    cs2_vector_angles(v3_sub(v3(0, 0, CS2_DIST_EPS + 46.0f), cs2_eye_pos(&bb.players[1])), &dy, &dp);
    bb.players[1].yaw = dy; bb.players[1].pitch = dp;
    CS2Action a_clear, a_blind;
    CS2EnvState b2 = bb;
    cs2_bot_set_react(&bb.players[1], 100);
    cs2_bot_decide(&bb, 1, m, &a_clear);
    b2.players[1].flash_alpha = 0.5f;
    cs2_bot_set_react(&b2.players[1], 100);
    cs2_bot_decide(&b2, 1, m, &a_blind);
    printf("  bot: clear buttons 0x%x, flashed buttons 0x%x move_fwd %.1f\n", a_clear.buttons, a_blind.buttons, a_blind.move_fwd);
    CHECK((a_clear.buttons & CS2_BTN_ATTACK) && !(a_blind.buttons & CS2_BTN_ATTACK) && a_blind.move_fwd < 0.0f, "flashed bot cannot lock on");
}

static void test_smoke(const CS2Map* m) {
    printf("[smoke: detonation, LOS block, fire extinguish]\n");
    CS2EnvState e = gren_env(1);
    put(&e, 0, 0, 0.0f, -300.0f, 0.0f);
    e.players[0].pitch = 30.0f;
    e.players[0].smoke_count = 1;
    CHECK(cs2_throw_grenade(&e, 0, CS2_GREN_SMOKE, m), "smoke thrown");
    int n = 0;
    while (e.grenades[0].active && n < 1000) { cs2_step_grenades(&e, m); n++; }
    printf("  smoke popped after %d ticks at (%.1f, %.1f, %.2f), bounces %d; cloud r %.0f ttl %.1f\n",
           n, e.smokes[0].pos[0], e.smokes[0].pos[1], e.smokes[0].pos[2], e.grenades[0].bounces, e.smokes[0].radius, e.smokes[0].ttl);
    CHECK(e.smokes[0].active && n >= 96 && (n - 96) % 13 == 0 && e.smokes[0].radius == 144.0f && e.smokes[0].max_ttl == 18.0f, "smoke det n %d", n);
    int life = 0;
    while (e.smokes[0].active && life < 2000) { cs2_step_grenades(&e, m); life++; }
    /* the detonation tick is the cloud's first tick: 1 + 1151 = 1152 ticks = 18 s */
    CHECK(life + 1 == 18 * 64, "smoke lasts 18 s: 1 + %d ticks", life);
    /* LOS: chord 258 u through the cloud blocks; 67 u grazing chord does not */
    CS2EnvState s = gren_env(2);
    put(&s, 0, 0, -300.0f, 0.0f, 0.0f);
    put(&s, 1, 1, 300.0f, 0.0f, 180.0f);
    float pobs[CS2_PRIV_OBS_DIM];
    cs2_extract_priv_obs(&s, m, pobs);
    float los_clear = pobs[22];
    cs2_spawn_smoke(&s, v3(0.0f, 0.0f, 0.0f));
    cs2_extract_priv_obs(&s, m, pobs);
    int graze = cs2_los_blocked_by_smoke(&s, v3(-300, 140, 0), v3(300, 140, 0));
    printf("  priv has_los: no smoke %.0f, smoke between %.0f; grazing ray blocked %d\n", los_clear, pobs[22], graze);
    CHECK(los_clear == 1.0f && pobs[22] == 0.0f && !graze, "smoke LOS");
    s.mode = 0;
    s.players[1].is_bot = 1;
    float dy, dp;
    cs2_vector_angles(v3_sub(v3(-300, 0, CS2_DIST_EPS + 46.0f), cs2_eye_pos(&s.players[1])), &dy, &dp);
    s.players[1].yaw = dy; s.players[1].pitch = dp;
    cs2_bot_set_react(&s.players[1], 100);
    CS2Action a;
    cs2_bot_decide(&s, 1, m, &a);
    CHECK(!(a.buttons & CS2_BTN_ATTACK) && cs2_bot_react(&s.players[1]) == 0, "bot cannot see through smoke");
    /* smoke puts out an overlapping fire; a distant smoke does not */
    CS2EnvState f = gren_env(1);
    put(&f, 0, 0, 0.0f, 1800.0f, 0.0f);
    CS2Grenade mg = mk_gren(CS2_GREN_MOLOTOV, 0.0f, -800.0f, 2.0f, 0, 0, 0, 0, 0);
    float tp[3] = {0.0f, -800.0f, 2.0f};
    cs2_molotov_detonate(&f, &mg, m, 1, tp);
    CS2Grenade mg2 = mk_gren(CS2_GREN_MOLOTOV, 1000.0f, -800.0f, 2.0f, 0, 0, 0, 0, 0);
    float tp2[3] = {1000.0f, -800.0f, 2.0f};
    cs2_molotov_detonate(&f, &mg2, m, 1, tp2);
    cs2_spawn_smoke(&f, v3(200.0f, -800.0f, 2.0f));
    cs2_step_grenades(&f, m);
    printf("  fire under smoke (200 u off centre) active %d, fire 800 u from smoke active %d\n", f.fires[0].active, f.fires[1].active);
    CHECK(!f.fires[0].active && f.fires[1].active, "smoke extinguishes overlapping molotov");
    /* a smoke grenade bouncing into a burning area pops immediately (OnBounced) */
    CS2EnvState fb = gren_env(1);
    put(&fb, 0, 0, 0.0f, 1800.0f, 0.0f);
    cs2_molotov_detonate(&fb, &mg, m, 1, tp);
    fb.grenades[0] = mk_gren(CS2_GREN_SMOKE, 60.0f, -800.0f, 40.0f, 0, 0, -300.0f, 0, 0);
    int k = 0;
    while (fb.grenades[0].active && k < 200) { cs2_step_grenades(&fb, m); k++; }
    printf("  smoke landing in fire popped after %d ticks; fire active %d\n", k, fb.fires[0].active);
    CHECK(k < 20 && fb.smokes[0].active && !fb.fires[0].active, "smoke-on-fire instant pop");
}

static void test_molotov(const CS2Map* m) {
    printf("[molotov: floor detonation, wall bounce, air burst, 40 HP/s burn]\n");
    CS2EnvState e = gren_env(1);
    put(&e, 0, 0, 0.0f, 1800.0f, 0.0f);
    e.grenades[0] = mk_gren(CS2_GREN_MOLOTOV, 0.0f, -400.0f, 40.0f, 100.0f, 0.0f, -200.0f, 0, 0);
    int n = 0;
    while (e.grenades[0].active && n < 300) { cs2_step_grenades(&e, m); n++; }
    printf("  floor: detonated tick %d, fire at (%.2f, %.2f, %.3f) r %.0f ttl %.4f\n", n, e.fires[0].pos[0], e.fires[0].pos[1], e.fires[0].pos[2], e.fires[0].radius, e.fires[0].ttl);
    CHECK(e.fires[0].active && n < 20 && fabsf(e.fires[0].pos[2] - 2.0f) < 0.1f && e.fires[0].radius == 150.0f, "molotov floor det");
    CS2EnvState w = gren_env(1);
    put(&w, 0, 0, 0.0f, 1800.0f, 0.0f);
    w.grenades[0] = mk_gren(CS2_GREN_MOLOTOV, -1000.0f, 300.0f, 100.0f, -600.0f, 0.0f, 0.0f, 0, 0);
    int wb = 0; n = 0;
    while (w.grenades[0].active && n < 300) { cs2_step_grenades(&w, m); n++; wb = std::max(wb, (int)w.grenades[0].bounces); }
    printf("  wall: bounced %d, detonated tick %d on the floor at x %.2f z %.3f\n", wb, n, w.fires[0].pos[0], w.fires[0].pos[2]);
    CHECK(wb >= 1 && w.fires[0].active && w.fires[0].pos[0] > -1060.0f && fabsf(w.fires[0].pos[2] - 2.0f) < 0.1f, "molotov wall bounce");
    CS2EnvState a = gren_env(1);
    put(&a, 0, 0, 0.0f, 1800.0f, 0.0f);
    a.grenades[0] = mk_gren(CS2_GREN_MOLOTOV, 0.0f, 0.0f, 100.0f, 0.0f, 0.0f, 900.0f, 0, 0);
    n = 0;
    while (a.grenades[0].active && n < 300) { cs2_step_grenades(&a, m); n++; }
    printf("  air: burst at tick %d, z %.1f, fire spawned %d\n", n, a.grenades[0].pos[2], a.fires[0].active);
    CHECK(n == 128 && !a.fires[0].active, "molotov 2.0 s air burst, no fire");
    /* burn: 8 dmg per 0.2 s ramped over 2 s, DMG_BURN ignores armor; outside radius / height no damage */
    CS2EnvState b = gren_env(4);
    put(&b, 0, 0, 50.0f, -400.0f, 0.0f);
    put(&b, 1, 1, 0.0f, 1800.0f, 0.0f);
    put(&b, 2, 0, 300.0f, -400.0f, 0.0f);
    put(&b, 3, 0, 50.0f, -400.0f, 0.0f);
    b.players[3].pos[2] = 100.0f;
    CS2Grenade mg = mk_gren(CS2_GREN_MOLOTOV, 0.0f, -400.0f, 2.0f, 0, 0, 0, 1, 1);
    float tp[3] = {0.0f, -400.0f, 2.0f};
    cs2_molotov_detonate(&b, &mg, m, 1, tp);
    int expect = 0, expect_2s = 0, hp2s = 0;
    for (int t = 1; t <= 192; ++t) {
        cs2_step_grenades(&b, m);
        if ((t * 5) / 64 != ((t - 1) * 5) / 64) {
            int dmg = (int)(8.0 * std::min(1.0, (t / 64.0) / 2.0));
            expect += dmg;
            if (t > 128) expect_2s += dmg;
        }
        if (t == 128) hp2s = b.players[0].hp;
    }
    printf("  3 s in fire: hp %d (expect %d), armor %d, last-second damage %d (expect 40), outside r %d, 100 u up %d, thrower dmg %.0f\n",
           b.players[0].hp, 100 - expect, b.players[0].armor, hp2s - b.players[0].hp, b.players[2].hp, b.players[3].hp, b.players[1].damage_dealt);
    CHECK(b.players[0].hp == 100 - expect && b.players[0].armor == 100 && hp2s - b.players[0].hp == 40 && expect_2s == 40, "burn dmg");
    CHECK(b.players[2].hp == 100 && b.players[3].hp == 100 && b.players[1].damage_dealt == (float)expect, "burn area/credit");
}

static void test_nav(const CS2Map* m) {
    printf("[.nav routing around wall W]\n");
    CHECK(cs2_nav_valid(m), "nav present");
    CS2V3 s = v3(-1300.0f, 0.0f, CS2_DIST_EPS), t = v3(-800.0f, 0.0f, CS2_DIST_EPS);
    int ga = cs2_nav_find_area(m, t.x, t.y, t.z), sa = cs2_nav_find_area(m, s.x, s.y, s.z);
    float pd = cs2_nav_path_dist(m, s, ga, t);
    /* follow waypoints kinematically: 24 u per step, every step must have a clear knee-height segment */
    CS2V3 p = s;
    int steps = 0, crossed_wall = 0;
    float max_abs_y = 0.0f;
    while (steps < 600) {
        float wp[3];
        int hop = cs2_nav_next_waypoint(m, p.x, p.y, p.z, (uint16_t)ga, wp);
        if (hop < 0) break;
        CS2V3 tg = hop == ga ? t : v3_ld(wp);
        CS2V3 d = v3_sub(tg, p);
        float l = sqrtf(d.x * d.x + d.y * d.y);
        if (hop == ga && l < 24.0f) break;
        CS2V3 np = l > 24.0f ? v3(p.x + d.x / l * 24.0f, p.y + d.y / l * 24.0f, p.z) : tg;
        if (!cs2_los(m, v3(p.x, p.y, 24.0f), v3(np.x, np.y, 24.0f))) crossed_wall++;
        p = np;
        max_abs_y = std::max(max_abs_y, fabsf(p.y));
        steps++;
    }
    float fin = v3_len(v3_sub(p, t));
    printf("  areas %d -> %d: path %.1f u (straight 500), waypoint walk %d steps, max |y| %.1f, blocked segments %d, end err %.1f\n",
           sa, ga, pd, steps, max_abs_y, crossed_wall, fin);
    CHECK(sa >= 0 && ga >= 0 && pd > 1200.0f && max_abs_y > 600.0f && crossed_wall == 0 && fin < 24.0f, "nav path around wall");
    /* off-grid / O(1) lookup: every walkable sample maps to an area containing it */
    int miss = 0, tested = 0;
    for (float x = -1900; x <= 1900; x += 97) for (float y = -1900; y <= 1900; y += 89) {
        int c = (int)floorf((x + 2048.0f) / 128.0f), r = (int)floorf((y + 2048.0f) / 128.0f);
        int want = g_nav_cell[r * 32 + c];
        if (want < 0) continue;
        tested++;
        if (cs2_nav_find_area(m, x, y, 0.0f) != want) miss++;
    }
    CHECK(miss == 0 && tested > 500, "find_area O(1) %d misses / %d", miss, tested);
    /* live bot: chases a hidden agent around the wall via .nav */
    CS2EnvState e = gren_env(2);
    e.mode = 0;
    put(&e, 0, 0, -800.0f, 0.0f, 180.0f);
    put(&e, 1, 1, -1300.0f, 0.0f, 0.0f);
    e.players[1].is_bot = 1;
    CS2Action idle = act0();
    int tick = 0, seen = -1;
    float bmax_y = 0.0f;
    while (!e.done && tick < 1500) {
        cs2_env_step(&e, &idle, m, 1); tick++;
        bmax_y = std::max(bmax_y, fabsf(e.players[1].pos[1]));
        if (seen < 0 && (cs2_bot_react(&e.players[1]) > 0 || e.players[0].hp < 100)) seen = tick;
    }
    printf("  bot from (-1300,0): spotted agent at tick %d (%.2f s), max |y| %.1f, agent hp %d\n", seen, seen / 64.0f, bmax_y, e.players[0].hp);
    CHECK(seen > 0 && seen < 1200 && bmax_y > 500.0f, "bot routes around wall seen %d", seen);
}

static void test_modes(const CS2Map* m) {
    printf("[modes: fullmap_1v1 / comp_5v5 real spawns, utility, progress reward]\n");
    const int N = 64;
    std::vector<CS2EnvState> envs(N);
    auto on_spawn = [&](const CS2PlayerState& p) {
        const CS2Spawn* sp = p.team == 0 ? m->hdr.t_spawns : m->hdr.ct_spawns;
        int ns = (int)(p.team == 0 ? m->hdr.num_t_spawns : m->hdr.num_ct_spawns);
        for (int k = 0; k < ns; ++k) if (sp[k].pos[0] == p.pos[0] && sp[k].pos[1] == p.pos[1]) return k;
        return -1;
    };
    cs2_sim_reset_cpu(envs.data(), N, m, 99u, 4);
    int ok4 = 0, tside = 0;
    for (int i = 0; i < N; ++i) {
        const CS2EnvState& e = envs[i];
        bool ok = e.mode == 4 && e.num_players == 2 && e.players[0].team != e.players[1].team && e.max_ticks == 115 * 64;
        for (int k = 0; k < 2; ++k) {
            const CS2PlayerState& p = e.players[k];
            ok = ok && on_spawn(p) >= 0 && p.he_count == 1 && p.flash_count == 1 && p.smoke_count == 1 && p.molotov_count == 1;
        }
        ok4 += ok; tside += e.players[0].team == 0;
    }
    cs2_sim_reset_cpu(envs.data(), N, m, 7u, 2);
    int ok2 = 0;
    for (int i = 0; i < N; ++i) {
        int used[2][16] = {{0}};
        bool ok = envs[i].num_players == 10;
        for (int k = 0; k < 10; ++k) {
            int s = on_spawn(envs[i].players[k]);
            ok = ok && s >= 0 && !used[envs[i].players[k].team][s];
            if (s >= 0) used[envs[i].players[k].team][s] = 1;
        }
        ok2 += ok;
    }
    cs2_sim_reset_cpu(envs.data(), 4, m, 7u, 3);
    printf("  mode 4: %d/%d envs on exact Valve spawns with full utility (agent T in %d); mode 2: %d/%d envs on 10 distinct spawns; mode 3 utility %d\n",
           ok4, N, tside, ok2, N, envs[0].players[0].he_count);
    CHECK(ok4 == N && tside > 0 && tside < N && ok2 == N && envs[0].players[0].he_count == 0, "mode spawns/utility");
    /* potential-based progress shaping: T agent walking toward its site along the .nav path */
    CS2EnvState e;
    memset(&e, 0, sizeof(e));
    cs2_env_reset(&e, m, 1234u, 4);
    e.players[1].is_bot = 0;   /* keep the opponent passive */
    e.players[0].team = 0;
    e.players[1].team = 1;
    float d0, d1;
    cs2_objective_progress(&e, m, &d0);
    CS2Action go = act0(); go.move_fwd = 1.0f;
    float wp[3];
    int goal = e.bomb_site == 0 ? m->hdr.site_a_nav : m->hdr.site_b_nav;
    cs2_nav_next_waypoint(m, e.players[0].pos[0], e.players[0].pos[1], e.players[0].pos[2], (uint16_t)goal, wp);
    e.players[0].yaw = cs2_atan2f(wp[1] - e.players[0].pos[1], wp[0] - e.players[0].pos[0]) * CS2_RAD2DEG;
    float pre;
    cs2_objective_progress(&e, m, &pre);
    float r = cs2_env_step(&e, &go, m, 8);
    cs2_objective_progress(&e, m, &d1);
    printf("  progress: nav path to site %.1f -> %.1f u over 8 ticks, step reward %.6f (= 0.0005 * %.3f)\n", pre, d1, r, pre - d1);
    CHECK(d1 < pre && r == CS2_PROGRESS_REWARD * (pre - d1), "progress shaping r %f", r);
}

/* ============================================ CPU vs CUDA parity ========== */
static CS2Action tape_action(int i, int t, uint32_t* st) {
    CS2Action a = act0();
    float r = cs2_rng_f32(st);
    switch (i % 8) {
        case 0: a.move_fwd = 1; if (t % 40 == 0) a.buttons |= CS2_BTN_JUMP; a.delta_yaw = (r - 0.5f) * 4; break;
        case 1: a.move_right = ((t / 12) & 1) ? 1.0f : -1.0f; a.delta_yaw = a.move_right * 3.0f;
                if (t % 50 == 0) a.buttons |= CS2_BTN_JUMP; a.move_fwd = (t % 50) < 5 ? 1.0f : 0.0f; break;
        case 2: a.buttons = CS2_BTN_DUCK | ((t % 7) < 3 ? CS2_BTN_ATTACK : 0); a.move_fwd = 0.5f; a.delta_yaw = (r - 0.5f) * 8; break;
        case 3: a.move_right = ((t / 20) & 1) ? 1.0f : -1.0f; if ((t % 30) < 8) a.buttons |= CS2_BTN_ATTACK;
                a.delta_pitch = (r - 0.5f) * 2; break;
        case 4: a.move_fwd = cs2_rng_range(st, -1, 1); a.move_right = cs2_rng_range(st, -1, 1);
                a.delta_yaw = cs2_rng_range(st, -10, 10); a.delta_pitch = cs2_rng_range(st, -3, 3);
                a.buttons = cs2_rng_u32(st) & (CS2_BTN_ATTACK | CS2_BTN_JUMP | CS2_BTN_DUCK | CS2_BTN_WALK | CS2_BTN_RELOAD);
                if (t % 100 == 50) a.weapon_req = 1 + (int)(cs2_rng_u32(st) % 7u); break;
        case 5: a.move_fwd = 1; if (t % 90 == 45) a.buttons |= CS2_BTN_JUMP; break;
        case 6: a.move_fwd = 1; a.move_right = 0.3f; if ((t % 16) < 4) a.buttons |= CS2_BTN_ATTACK; break;
        default: a.move_fwd = 1; if (t % 25 == 0) a.buttons |= CS2_BTN_JUMP; if ((t / 60) & 1) a.buttons |= CS2_BTN_DUCK; break;
    }
    /* grenade throws sprinkled over every tape lane (HE / flash / smoke / molotov) */
    if ((t + 7 * i) % 41 == 0) a.buttons |= CS2_BTN_THROW_HE << ((uint32_t)(t / 41 + i) & 3u);
    if ((t + 3 * i) % 53 == 0) a.delta_pitch += -6.0f;
    return a;
}

static void inject_scenarios(CS2EnvState* envs, int n, const CS2Map* m) {
    for (int i = 0; i < n; ++i) {
        CS2PlayerState* p = &envs[i].players[0];
        float x = p->pos[0], y = p->pos[1], yaw = p->yaw;
        switch (i % 8) {
            case 5: x = 400; y = 520 + (float)(i % 3) * 40; yaw = 0; break;       /* 30 deg ramp */
            case 6: x = -1000; y = -300 + (float)(i % 5) * 60; yaw = 160; break;  /* wall slide */
            case 7: x = 300; y = (i & 8) ? -900 : -1300; yaw = -90; break;         /* steps */
            case 3: if (i & 8) { x = -400; y = 1100; yaw = 90; } break;            /* tunnel */
            default: continue;
        }
        float pos[3] = {x, y, 30.0f};
        if (!cs2_snap_to_floor(m, pos, 256.0f)) continue;
        p->pos[0] = pos[0]; p->pos[1] = pos[1]; p->pos[2] = pos[2];
        p->yaw = yaw;
        p->vel[0] = p->vel[1] = p->vel[2] = 0;
    }
}

struct Coverage { long air, duck, shots, hits, kills, deaths, ramp, wall, step, episodes, bot_shots, plants,
                  gren[5], smokes, fires, flashed, burned_hp; };

static void coverage_tick(Coverage& c, const CS2EnvState* e, const uint8_t* dones, int n) {
    for (int i = 0; i < n; ++i) {
        const CS2PlayerState* a = &e[i].players[0];
        if (a->alive && !(a->flags & CS2_FL_ONGROUND)) c.air++;
        if (a->duck_amount > 0.0f) c.duck++;
        if (a->alive && (a->flags & CS2_FL_ONGROUND) && a->pos[0] > 512 && a->pos[0] < 812 && a->pos[1] > 400 && a->pos[1] < 700 && a->pos[2] > 1.0f) c.ramp++;
        if (a->pos[0] < -1040 && a->pos[0] > -1060 && fabsf(a->pos[1]) < 600) c.wall++;
        if (a->pos[0] > 200 && a->pos[0] < 400 && a->pos[1] < -1000 && a->pos[1] > -1200 && a->pos[2] > 15.0f) c.step++;
        for (int j = 0; j < e[i].num_players; ++j) {
            const CS2PlayerState* q = &e[i].players[j];
            if (q->muzzle_ttl == CS2_MUZZLE_TTL) { c.shots++; if (j > 0) c.bot_shots++; }
            if (q->hit_marker_ttl == CS2_HITMARK_TTL) c.hits++;
        }
        if (e[i].bomb_planted) c.plants++;
        if (dones && dones[i]) c.episodes++;
        for (int k = 0; k < CS2_MAX_GRENADES; ++k) if (e[i].grenades[k].active && e[i].grenades[k].type < 5) c.gren[e[i].grenades[k].type]++;
        for (int k = 0; k < CS2_MAX_SMOKES; ++k) c.smokes += e[i].smokes[k].active;
        for (int k = 0; k < CS2_MAX_FIRES; ++k) c.fires += e[i].fires[k].active;
        for (int j = 0; j < e[i].num_players; ++j) c.flashed += e[i].players[j].flash_alpha > 0.0f;
    }
}

static long diff_envs(const CS2EnvState* a, const CS2EnvState* b, int n, double* maxdiff) {
    long bad = 0;
    for (int i = 0; i < n; ++i) {
        if (memcmp(&a[i], &b[i], sizeof(CS2EnvState)) != 0) {
            bad++;
            const float* fa = (const float*)&a[i];
            const float* fb = (const float*)&b[i];
            for (size_t k = 0; k < sizeof(CS2EnvState) / 4; ++k)
                if (std::isfinite(fa[k]) && std::isfinite(fb[k])) *maxdiff = std::max(*maxdiff, (double)fabsf(fa[k] - fb[k]));
        }
    }
    return bad;
}

/* ============================================ Stage 2: tagging, wallbang, anim timers ======== */
__global__ void k_stage2_fire(CS2EnvState* envs, int n, CS2Map map) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) cs2_player_fire(&envs[i], 0, &map);
}
__global__ void k_stage2_ticks(CS2EnvState* envs, int n, CS2Map map, CS2Action act, int ticks) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int t = 0; t < ticks; ++t) cs2_env_tick(&envs[i], &act, &map);
}
/* out[i*6]: end xyz, dmg_mult, dist, victim (as float) for ray i of the same env */
__global__ void k_stage2_trace(const CS2EnvState* env, const float* eyes, const float* dirs, const float* pens, int n,
                               CS2Map map, float range, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float mult, dist; int vic, hg;
    CS2V3 e = cs2_bullet_trace(env, 0, &map, v3_ld(eyes + 3 * i), v3_ld(dirs + 3 * i), range, pens[i], &mult, &dist, &vic, &hg);
    out[i * 6 + 0] = e.x; out[i * 6 + 1] = e.y; out[i * 6 + 2] = e.z;
    out[i * 6 + 3] = mult; out[i * 6 + 4] = dist; out[i * 6 + 5] = (float)vic;
}

/* Runs envs[] on the GPU (optional fire by player 0, then `ticks` env ticks) and returns the mismatch count
 * vs the CPU result already in cpu[] (same inputs in start[]). */
static long stage2_gpu_diff(const CS2EnvState* start, const CS2EnvState* cpu, int n, const CS2Map* dm, int fire,
                            CS2Action act, int ticks, double* maxdiff) {
    CS2EnvState* d;
    CUDA_OK(cudaMalloc(&d, n * sizeof(CS2EnvState)));
    CUDA_OK(cudaMemcpy(d, start, n * sizeof(CS2EnvState), cudaMemcpyHostToDevice));
    if (fire) k_stage2_fire<<<1, 64>>>(d, n, *dm);
    if (ticks > 0) k_stage2_ticks<<<1, 64>>>(d, n, *dm, act, ticks);
    CUDA_OK(cudaGetLastError());
    std::vector<CS2EnvState> g(n);
    CUDA_OK(cudaMemcpy(g.data(), d, n * sizeof(CS2EnvState), cudaMemcpyDeviceToHost));
    cudaFree(d);
    return diff_envs(cpu, g.data(), n, maxdiff);
}

static void test_tagging(const CS2Map* m, const CS2Map* dm) {
    printf("[hit-tagging: m_flVelocityModifier]\n");
    /* rifle tag: AK chest shot on a victim running at 250 u/s */
    const int N = 4;   /* AK, M4, Glock, USP-S shooters */
    const int wids[N] = { CS2_WPN_AK47, CS2_WPN_M4A4, CS2_WPN_GLOCK, CS2_WPN_USPS };
    std::vector<CS2EnvState> start(N), cpu(N);
    for (int k = 0; k < N; ++k) {
        CS2EnvState& e = start[k];
        memset(&e, 0, sizeof(e));
        e.num_players = 2; e.rng_state = 100u + (uint32_t)k; e.max_ticks = 100000; e.round_ticks_left = 100000; e.mode = 3;
        float sp[3] = {0, 600, 0.1f}, vp[3] = {300, 600, 0.1f};
        cs2_spawn_player(&e.players[0], 0, sp, 0.0f, wids[k], 0);
        cs2_spawn_player(&e.players[1], 1, vp, 90.0f, CS2_WPN_M4A4, 0);
        for (int j = 0; j < 2; ++j) e.players[j].flags |= CS2_FL_ONGROUND;
        e.players[1].vel[1] = 200.0f;
        float dy, dp;
        cs2_vector_angles(v3_sub(v3(300, 600, 0.1f + 46.0f), cs2_eye_pos(&e.players[0])), &dy, &dp);
        e.players[0].yaw = dy; e.players[0].pitch = dp;
    }
    for (int k = 0; k < N; ++k) { cpu[k] = start[k]; cs2_player_fire(&cpu[k], 0, m); }
    const CS2PlayerState* v = &cpu[0].players[1];
    printf("  AK hit: hp %d, vel_modifier %.3f, vy %.1f | M4 %.3f | Glock %.3f | USP-S %.3f\n", v->hp, v->vel_modifier, v->vel[1],
           cpu[1].players[1].vel_modifier, cpu[2].players[1].vel_modifier, cpu[3].players[1].vel_modifier);
    float ak_vm0 = v->vel_modifier;
    CHECK(v->hp < 100 && ak_vm0 > 0.25f && ak_vm0 < 0.55f && fabsf(v->vel[1] - 200.0f * ak_vm0) < 1e-3f &&
          cpu[1].players[1].vel_modifier < 0.55f, "exact Valve 0x15a3f00 rifle tag: hp %d vm %f vy %f", v->hp, ak_vm0, v->vel[1]);
    CHECK(cpu[2].players[1].hp < 100 && cpu[2].players[1].vel_modifier < 0.60f && cpu[3].players[1].vel_modifier < 0.60f,
          "exact Valve 0x15a3f00 pistol tag: %f %f", cpu[2].players[1].vel_modifier, cpu[3].players[1].vel_modifier);
    /* recovery: +0.40 / s -> +0.20 in 0.5 s (32 ticks), back to 1.0 after 130 ticks */
    CS2Action idle = act0();
    std::vector<CS2EnvState> fired = cpu;
    for (int k = 0; k < N; ++k) for (int t = 0; t < 32; ++t) cs2_env_tick(&cpu[k], &idle, m);
    float vm32 = cpu[0].players[1].vel_modifier;
    std::vector<CS2EnvState> mid = cpu;
    for (int k = 0; k < N; ++k) for (int t = 0; t < 110; ++t) cs2_env_tick(&cpu[k], &idle, m);
    float vm84 = cpu[0].players[1].vel_modifier;
    float exp32 = fminf(1.0f, ak_vm0 + 0.20f);
    printf("  recovery: 0.5 s -> %.6f (expect %.6f), 2.22 s -> %.6f (expect 1)\n", vm32, exp32, vm84);
    CHECK(fabsf(vm32 - exp32) < 1e-5f && vm84 == 1.0f, "recovery vm32 %f vm84 %f", vm32, vm84);
    /* tagged ground speed: maxspeed * vel_modifier */
    CS2PlayerState pt = make_player(m, 0, 600, 0.1f, 0.0f, CS2_WPN_KNIFE);
    CS2PlayerState pu = pt;
    pt.vel_modifier = CS2_TAG_HEAVY;
    CS2Action run = act0(); run.move_fwd = 1.0f;
    float vmax_ratio = 0.0f;
    for (int t = 0; t < 40; ++t) {
        cs2_player_move(&pt, &run, m); cs2_player_move(&pu, &run, m);
        float s = sqrtf(pt.vel[0] * pt.vel[0] + pt.vel[1] * pt.vel[1]);
        vmax_ratio = fmaxf(vmax_ratio, s / (250.0f * pt.vel_modifier));
    }
    float st = sqrtf(pt.vel[0] * pt.vel[0] + pt.vel[1] * pt.vel[1]), su = sqrtf(pu.vel[0] * pu.vel[0] + pu.vel[1] * pu.vel[1]);
    printf("  knife run 40 ticks: tagged %.2f u/s (vm %.4f) vs untagged %.2f u/s; max speed / (250 * vm) = %.5f\n",
           st, pt.vel_modifier, su, vmax_ratio);
    CHECK(st < su - 20.0f && vmax_ratio <= 1.0001f, "tagged ground speed %f vs %f ratio %f", st, su, vmax_ratio);
    /* CPU == CUDA: fire, then fire + 32 ticks */
    double md = 0.0;
    long bad = stage2_gpu_diff(start.data(), fired.data(), N, dm, 1, idle, 0, &md);
    bad += stage2_gpu_diff(start.data(), mid.data(), N, dm, 1, idle, 32, &md);
    printf("  CPU vs CUDA: %ld mismatching envs, max |diff| %.6f\n", bad, md);
    CHECK(bad == 0 && md == 0.0, "tagging parity %ld %f", bad, md);
}

/* Separate tiny map for wallbangs: floor + one wall [x0, x0 + thick] of `surf`. */
struct PenMap { std::vector<CS2PhysTri> tris; std::vector<CS2BVHNode> nodes; CS2Map host, dev; CS2PhysTri* dt; CS2BVHNode* dn; };
static void build_pen_map(PenMap* pm, float x0, float thick, uint32_t surf) {
    std::vector<CS2PhysTri> st; std::vector<CS2BVHNode> sn;
    st.swap(g_tris); sn.swap(g_nodes);   /* keep the main synthetic map intact */
    float a[3] = {-1024,-1024,0}, b[3] = {1024,-1024,0}, c[3] = {1024,1024,0}, d[3] = {-1024,1024,0};
    add_quad(a, b, c, d, CS2_SURF_CONCRETE);
    add_box(x0, -512, 0, x0 + thick, 512, 256, surf);
    g_nodes.reserve(2 * g_tris.size());
    g_nodes.push_back(CS2BVHNode());
    build_node(0, 0, (int)g_tris.size());
    pm->tris.swap(g_tris); pm->nodes.swap(g_nodes);
    g_tris.swap(st); g_nodes.swap(sn);
    memset(&pm->host, 0, sizeof(CS2Map));
    pm->host.hdr.magic = CS2_MAP_MAGIC; pm->host.hdr.version = 1;
    pm->host.hdr.num_phys_nodes = (uint32_t)pm->nodes.size();
    pm->host.hdr.num_phys_tris = (uint32_t)pm->tris.size();
    pm->host.phys_nodes = pm->nodes.data(); pm->host.phys_tris = pm->tris.data();
    CUDA_OK(cudaMalloc(&pm->dn, pm->nodes.size() * sizeof(CS2BVHNode)));
    CUDA_OK(cudaMalloc(&pm->dt, pm->tris.size() * sizeof(CS2PhysTri)));
    CUDA_OK(cudaMemcpy(pm->dn, pm->nodes.data(), pm->nodes.size() * sizeof(CS2BVHNode), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(pm->dt, pm->tris.data(), pm->tris.size() * sizeof(CS2PhysTri), cudaMemcpyHostToDevice));
    pm->dev = pm->host; pm->dev.phys_nodes = pm->dn; pm->dev.phys_tris = pm->dt;
}
static void free_pen_map(PenMap* pm) { cudaFree(pm->dn); cudaFree(pm->dt); }

static void test_wallbang() {
    printf("[wallbang: HandleBulletPenetration]\n");
    /* wall face at x = 100; victim at x = 300 (chest cylinder front at x = 287); shooter at x = 0 */
    PenMap wood, conc;
    build_pen_map(&wood, 100.0f, 8.0f, CS2_SURF_WOOD);
    build_pen_map(&conc, 100.0f, 64.0f, CS2_SURF_CONCRETE);
    CS2EnvState e;
    memset(&e, 0, sizeof(e));
    e.num_players = 2; e.rng_state = 5u; e.max_ticks = 100000; e.round_ticks_left = 100000; e.mode = 3;
    float sp[3] = {0, 0, 0.1f}, vp[3] = {300, 0, 0.1f};
    cs2_spawn_player(&e.players[0], 0, sp, 0.0f, CS2_WPN_AK47, 0);
    cs2_spawn_player(&e.players[1], 1, vp, 180.0f, CS2_WPN_M4A4, 0);
    for (int j = 0; j < 2; ++j) e.players[j].flags |= CS2_FL_ONGROUND;
    CS2V3 eye = cs2_eye_pos(&e.players[0]);
    CS2V3 dir = v3_norm(v3_sub(v3(300, 0, 0.1f + 46.0f), eye));
    /* exact rays (no spread): {AK, AWP, Glock} x {8 in wood, 64 in concrete} */
    const float pens[3] = { 2.0f, 2.5f, 1.0f };
    const char* names[3] = { "AK-47", "AWP", "Glock" };
    float res[2][3][6];
    for (int w = 0; w < 2; ++w) {
        const CS2Map* mp = w == 0 ? &wood.host : &conc.host;
        for (int k = 0; k < 3; ++k) {
            float mult, dist; int vic, hg;
            CS2V3 end = cs2_bullet_trace(&e, 0, mp, eye, dir, 8192.0f, pens[k], &mult, &dist, &vic, &hg);
            float* r = res[w][k];
            r[0] = end.x; r[1] = end.y; r[2] = end.z; r[3] = mult; r[4] = dist; r[5] = (float)vic;
        }
    }
    /* expected multiplier through 8 in wood: 0.82 * max(0.15, 1 - thick / (pen * 0.85 * 24 + 1e-3)), where the
     * slanted chest ray crosses the wall over thick = 8 / dir.x (8.015 in) */
    const float th = 8.0f / dir.x;
    float exp_ak = 0.82f * fmaxf(0.15f, 1.0f - th / (2.0f * 0.85f * 24.0f + 1.0e-3f));
    float exp_awp = 0.82f * fmaxf(0.15f, 1.0f - th / (2.5f * 0.85f * 24.0f + 1.0e-3f));
    float exp_gl = 0.82f * fmaxf(0.15f, 1.0f - th / (1.0f * 0.85f * 24.0f + 1.0e-3f));
    for (int k = 0; k < 3; ++k)
        printf("  %-6s 8 in wood: victim %d mult %.4f end x %.2f | 64 in concrete: victim %d end x %.2f\n", names[k],
               (int)res[0][k][5], res[0][k][3], res[0][k][0], (int)res[1][k][5], res[1][k][0]);
    CHECK((int)res[0][0][5] == 1 && fabsf(res[0][0][3] - exp_ak) < 1e-4f && fabsf(res[0][0][0] - 291.8f) < 1.5f,
          "AK through 8 in wood: vic %d mult %f (exp %f) end %f", (int)res[0][0][5], res[0][0][3], exp_ak, res[0][0][0]);
    CHECK((int)res[0][1][5] == 1 && fabsf(res[0][1][3] - exp_awp) < 1e-4f, "AWP through 8 in wood: vic %d mult %f (exp %f)",
          (int)res[0][1][5], res[0][1][3], exp_awp);
    CHECK((int)res[0][2][5] == 1 && fabsf(res[0][2][3] - exp_gl) < 1e-4f && res[0][2][3] < res[0][0][3],
          "Glock through 8 in wood: mult %f (exp %f)", res[0][2][3], exp_gl);
    CHECK((int)res[1][0][5] == -1 && (int)res[1][1][5] == -1 && (int)res[1][2][5] == -1 &&
          fabsf(res[1][0][0] - 100.0f) < 0.01f && fabsf(res[1][1][0] - 100.0f) < 0.01f,
          "64 in concrete stops: vic %d %d end %f %f", (int)res[1][0][5], (int)res[1][1][5], res[1][0][0], res[1][1][0]);
    /* full fire path: attenuated damage + tracer passes through the wood */
    CS2EnvState ew = e, eo = e;
    PenMap open_map;
    build_pen_map(&open_map, 900.0f, 8.0f, CS2_SURF_WOOD);   /* wall behind the victim: open line of fire */
    {
        float dy, dp;
        cs2_vector_angles(dir, &dy, &dp);
        ew.players[0].yaw = eo.players[0].yaw = dy; ew.players[0].pitch = eo.players[0].pitch = dp;
    }
    CS2EnvState ew0 = ew, eo0 = eo;
    int vw = cs2_player_fire(&ew, 0, &wood.host);
    int vo = cs2_player_fire(&eo, 0, &open_map.host);
    int lost_w = 100 - ew.players[1].hp, lost_o = 100 - eo.players[1].hp;
    printf("  AK fire: through wood victim %d hp lost %d (open %d), tracer end x %.2f, victim vel_modifier %.2f\n",
           vw, lost_w, lost_o, ew.tracer_end[0], ew.players[1].vel_modifier);
    CHECK(vw == 1 && vo == 1 && lost_w > 0 && lost_w < lost_o && ew.tracer_end[0] > 280.0f,
          "AK wallbang damage %d vs open %d tracer %f", lost_w, lost_o, ew.tracer_end[0]);
    /* CPU == CUDA: the 6 exact rays + the full fire path */
    {
        float eyes[18], dirs[18], pv[6];
        for (int i = 0; i < 6; ++i) { v3_st(eyes + 3 * i, eye); v3_st(dirs + 3 * i, dir); pv[i] = pens[i % 3]; }
        float *d_eyes, *d_dirs, *d_p, *d_out; CS2EnvState* d_env;
        CUDA_OK(cudaMalloc(&d_eyes, sizeof(eyes))); CUDA_OK(cudaMalloc(&d_dirs, sizeof(dirs)));
        CUDA_OK(cudaMalloc(&d_p, sizeof(pv))); CUDA_OK(cudaMalloc(&d_out, 36 * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_env, sizeof(CS2EnvState)));
        CUDA_OK(cudaMemcpy(d_eyes, eyes, sizeof(eyes), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_dirs, dirs, sizeof(dirs), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_p, pv, sizeof(pv), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_env, &e, sizeof(CS2EnvState), cudaMemcpyHostToDevice));
        float g[36];
        k_stage2_trace<<<1, 32>>>(d_env, d_eyes, d_dirs, d_p, 3, wood.dev, 8192.0f, d_out);
        k_stage2_trace<<<1, 32>>>(d_env, d_eyes + 9, d_dirs + 9, d_p + 3, 3, conc.dev, 8192.0f, d_out + 18);
        CUDA_OK(cudaGetLastError());
        CUDA_OK(cudaMemcpy(g, d_out, sizeof(g), cudaMemcpyDeviceToHost));
        long mism = 0;
        for (int w = 0; w < 2; ++w) for (int k = 0; k < 3; ++k) for (int c = 0; c < 6; ++c)
            mism += cs2_f2u(g[(w * 3 + k) * 6 + c]) != cs2_f2u(res[w][k][c]);
        cudaFree(d_eyes); cudaFree(d_dirs); cudaFree(d_p); cudaFree(d_out); cudaFree(d_env);
        double md = 0.0;
        long bad = stage2_gpu_diff(&ew0, &ew, 1, &wood.dev, 1, act0(), 0, &md);
        bad += stage2_gpu_diff(&eo0, &eo, 1, &open_map.dev, 1, act0(), 0, &md);
        printf("  CPU vs CUDA: ray fields differing %ld / 36, fire envs differing %ld, max |diff| %.6f\n", mism, bad, md);
        CHECK(mism == 0 && bad == 0 && md == 0.0, "wallbang parity rays %ld envs %ld", mism, bad);
    }
    free_pen_map(&wood); free_pen_map(&conc); free_pen_map(&open_map);
}

static void test_anim_timers(const CS2Map* m, const CS2Map* dm) {
    printf("[animation timers: anim_phase, draw_timer, death_timer]\n");
    CS2EnvState e;
    memset(&e, 0, sizeof(e));
    e.num_players = 2; e.rng_state = 11u; e.max_ticks = 100000; e.round_ticks_left = 100000; e.mode = 3;
    float sp[3] = {0, 600, 0.1f}, vp[3] = {-400, 1100, 0.1f};
    cs2_spawn_player(&e.players[0], 0, sp, 0.0f, CS2_WPN_AK47, 0);
    cs2_spawn_player(&e.players[1], 1, vp, 0.0f, CS2_WPN_M4A4, 0);
    for (int j = 0; j < 2; ++j) e.players[j].flags |= CS2_FL_ONGROUND;
    cs2_apply_damage(&e, 0, 1, 200, 0);   /* kill player 1 -> death_timer */
    CS2Action a = act0(); a.move_fwd = 1.0f; a.weapon_req = CS2_WPN_DEAGLE + 1;   /* switch AK -> Deagle */
    CS2EnvState start = e;
    const float dt0 = e.players[1].death_timer;
    double travel = 0.0;
    float dt16 = 0.0f;
    for (int t = 0; t < 64; ++t) {
        float x0 = e.players[0].pos[0], y0 = e.players[0].pos[1];
        cs2_env_tick(&e, &a, m);
        travel += sqrt((double)(e.players[0].pos[0] - x0) * (e.players[0].pos[0] - x0) + (double)(e.players[0].pos[1] - y0) * (e.players[0].pos[1] - y0));
        if (t == 15) dt16 = e.players[0].draw_timer;
    }
    double exp_phase = travel / CS2_ANIM_STRIDE - floor(travel / CS2_ANIM_STRIDE);
    const CS2PlayerState* p = &e.players[0];
    printf("  1 s run: travel %.1f in, anim_phase %.4f (travel/stride frac %.4f); draw_timer %.4f @16 ticks -> %.4f @64; "
           "death_timer %.3f -> %.4f\n", travel, p->anim_phase, exp_phase, dt16, p->draw_timer, dt0, e.players[1].death_timer);
    CHECK(p->weapon_id == CS2_WPN_DEAGLE && fabsf(dt16 - (CS2_DRAW_TIME - 16.0f * CS2_DT)) < 1e-5f && p->draw_timer == 0.0f,
          "draw timer %f %f", dt16, p->draw_timer);
    CHECK(dt0 == CS2_DEATH_TIME && fabsf(e.players[1].death_timer - (CS2_DEATH_TIME - 1.0f)) < 1e-4f, "death timer %f", e.players[1].death_timer);
    CHECK(p->anim_phase >= 0.0f && p->anim_phase < 1.0f && fabs(p->anim_phase - exp_phase) < 0.02, "anim phase %f vs %f", p->anim_phase, exp_phase);
    double md = 0.0;
    long bad = stage2_gpu_diff(&start, &e, 1, dm, 0, a, 64, &md);
    printf("  CPU vs CUDA (64 ticks): %ld mismatching envs, max |diff| %.6f\n", bad, md);
    CHECK(bad == 0 && md == 0.0, "anim parity %ld %f", bad, md);
}

static void test_parity(const CS2Map* hm, const CS2Map* dm_host_struct, const CS2Map* dm_dev_struct, int discrete) {
    const int N = 128, TICKS = 500;
    const int TPS = discrete ? 4 : 1;
    const int STEPS = TICKS / TPS;
    printf("[CPU vs CUDA parity: %s, %d envs x %d ticks (%d steps x %d ticks), auto-reset on, modes 0-4, %s]\n",
           discrete ? "discrete actions (all 28)" : "continuous actions + grenade buttons", N, TICKS, STEPS, TPS,
           cs2_nav_valid(hm) ? ".nav bots" : "no .nav (raycast bots)");
    std::vector<CS2EnvState> cpu(N), gpu(N);
    CS2EnvState* d_envs; CS2Action* d_acts; int32_t* d_ids; float* d_rew; uint8_t* d_done;
    float *d_lo, *d_po;
    CUDA_OK(cudaMalloc(&d_envs, N * sizeof(CS2EnvState)));
    CUDA_OK(cudaMalloc(&d_acts, N * sizeof(CS2Action)));
    CUDA_OK(cudaMalloc(&d_ids, N * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_rew, N * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_done, N));
    CUDA_OK(cudaMalloc(&d_lo, N * CS2_LEGAL_OBS_DIM * 4));
    CUDA_OK(cudaMalloc(&d_po, N * CS2_PRIV_OBS_DIM * 4));

    long mism = 0, rew_mism = 0, done_mism = 0, obs_mism = 0;
    double maxdiff = 0.0;
    /* resets: per-env mode = i % 5 (call reset per mode on sub-ranges) */
    for (int md = 0; md < 5; ++md) {
        std::vector<CS2EnvState> tmp(N);
        cs2_sim_reset_cpu(tmp.data(), N, hm, 2026u + (uint32_t)discrete, (uint8_t)md);
        for (int i = md; i < N; i += 5) cpu[i] = tmp[i];
        CUDA_OK((cudaError_t)cs2_sim_reset_gpu(d_envs, N, dm_host_struct, 2026u + (uint32_t)discrete, (uint8_t)md, 0));
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(tmp.data(), d_envs, N * sizeof(CS2EnvState), cudaMemcpyDeviceToHost));
        for (int i = md; i < N; i += 5) gpu[i] = tmp[i];
    }
    long reset_mism = diff_envs(cpu.data(), gpu.data(), N, &maxdiff);
    printf("  reset parity: %ld / %d envs differ\n", reset_mism, N);
    mism += reset_mism;
    inject_scenarios(cpu.data(), N, hm);
    CUDA_OK(cudaMemcpy(d_envs, cpu.data(), N * sizeof(CS2EnvState), cudaMemcpyHostToDevice));

    Coverage cov; memset(&cov, 0, sizeof(cov));
    std::vector<CS2Action> acts(N);
    std::vector<int32_t> ids(N);
    std::vector<float> rc(N), rg(N);
    std::vector<uint8_t> dc(N), dg(N);
    std::vector<float> loc(N * CS2_LEGAL_OBS_DIM), lgo(N * CS2_LEGAL_OBS_DIM), poc(N * CS2_PRIV_OBS_DIM), pgo(N * CS2_PRIV_OBS_DIM);
    uint32_t tape = 31337u + (uint32_t)discrete;
    double t_cpu = 0, t_gpu = 0;
    for (int s = 0; s < STEPS; ++s) {
        for (int i = 0; i < N; ++i) {
            if (discrete) ids[i] = (int32_t)(cs2_rng_u32(&tape) % CS2_NUM_DISCRETE_ACTIONS);
            else acts[i] = tape_action(i, s, &tape);
        }
        auto c0 = std::chrono::high_resolution_clock::now();
        if (discrete) cs2_sim_step_discrete_cpu(cpu.data(), ids.data(), rc.data(), dc.data(), N, hm, TPS, 1);
        else cs2_sim_step_cpu_ex(cpu.data(), acts.data(), rc.data(), dc.data(), N, hm, TPS, 1);
        auto c1 = std::chrono::high_resolution_clock::now();
        if (discrete) {
            CUDA_OK(cudaMemcpy(d_ids, ids.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_OK((cudaError_t)cs2_sim_step_discrete_gpu(d_envs, d_ids, d_rew, d_done, N, dm_host_struct, TPS, 1, 0));
        } else {
            CUDA_OK(cudaMemcpy(d_acts, acts.data(), N * sizeof(CS2Action), cudaMemcpyHostToDevice));
            CUDA_OK((cudaError_t)cs2_sim_step_gpu(d_envs, d_acts, d_rew, d_done, N, dm_host_struct, TPS, 1, 0));
        }
        CUDA_OK(cudaDeviceSynchronize());
        auto c2 = std::chrono::high_resolution_clock::now();
        t_cpu += std::chrono::duration<double>(c1 - c0).count();
        t_gpu += std::chrono::duration<double>(c2 - c1).count();
        CUDA_OK(cudaMemcpy(gpu.data(), d_envs, N * sizeof(CS2EnvState), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(rg.data(), d_rew, N * 4, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(dg.data(), d_done, N, cudaMemcpyDeviceToHost));
        mism += diff_envs(cpu.data(), gpu.data(), N, &maxdiff);
        for (int i = 0; i < N; ++i) {
            rew_mism += cs2_f2u(rc[i]) != cs2_f2u(rg[i]);
            done_mism += dc[i] != dg[i];
        }
        /* obs parity every step; alternate host-struct / device-struct map handle */
        cs2_sim_extract_obs_cpu(cpu.data(), loc.data(), poc.data(), N, hm);
        CUDA_OK((cudaError_t)cs2_sim_extract_obs_gpu(d_envs, d_lo, d_po, N, (s & 1) ? dm_dev_struct : dm_host_struct, 0));
        CUDA_OK(cudaMemcpy(lgo.data(), d_lo, lgo.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(pgo.data(), d_po, pgo.size() * 4, cudaMemcpyDeviceToHost));
        for (size_t k = 0; k < loc.size(); ++k) obs_mism += cs2_f2u(loc[k]) != cs2_f2u(lgo[k]);
        for (size_t k = 0; k < poc.size(); ++k) obs_mism += cs2_f2u(poc[k]) != cs2_f2u(pgo[k]);
        coverage_tick(cov, cpu.data(), dc.data(), N);
    }
    long kills = 0, deaths = 0;
    for (int i = 0; i < N; ++i) for (int j = 0; j < cpu[i].num_players; ++j) { kills += cpu[i].players[j].kills; deaths += cpu[i].players[j].deaths; }
    long eps = 0; for (int i = 0; i < N; ++i) eps += cpu[i].ep_count;
    printf("  state mismatches %ld, reward mismatches %ld, done mismatches %ld, obs mismatches %ld, max |diff| %.6f\n",
           mism, rew_mism, done_mism, obs_mism, maxdiff);
    printf("  coverage (env-steps): airborne %ld, ducked %ld, shots %ld (bots %ld), hit markers %ld, ramp %ld, wall-contact %ld, on-step %ld, planted %ld\n",
           cov.air, cov.duck, cov.shots, cov.bot_shots, cov.hits, cov.ramp, cov.wall, cov.step, cov.plants);
    printf("  episodes finished %ld (ep_count sum %ld), kills alive-in-final-eps %ld, deaths %ld | step time cpu %.1f ms, gpu %.1f ms\n",
           cov.episodes, eps, kills, deaths, t_cpu * 1e3, t_gpu * 1e3);
    printf("  grenade coverage (env-ticks in flight): HE %ld, flash %ld, smoke %ld, molotov %ld | smoke clouds %ld, fires %ld, flashed players %ld\n",
           cov.gren[1], cov.gren[2], cov.gren[3], cov.gren[4], cov.smokes, cov.fires, cov.flashed);
    CHECK(mism == 0 && rew_mism == 0 && done_mism == 0 && obs_mism == 0 && maxdiff == 0.0, "parity");
    CHECK(cov.gren[1] > 0 && cov.gren[2] > 0 && cov.gren[3] > 0 && cov.gren[4] > 0 && cov.smokes > 0 && cov.fires > 0 && cov.flashed > 0,
          "grenade coverage HE %ld flash %ld smoke %ld molotov %ld clouds %ld fires %ld flashed %ld",
          cov.gren[1], cov.gren[2], cov.gren[3], cov.gren[4], cov.smokes, cov.fires, cov.flashed);
    CHECK(cov.air > 0 && cov.duck > 0 && cov.shots > 0 && cov.hits > 0 && cov.bot_shots > 0 && cov.episodes > 0, "coverage core");
    if (!discrete) CHECK(cov.ramp > 0 && cov.wall > 0 && cov.step > 0, "coverage geometry ramp %ld wall %ld step %ld", cov.ramp, cov.wall, cov.step);
    cudaFree(d_envs); cudaFree(d_acts); cudaFree(d_ids); cudaFree(d_rew); cudaFree(d_done); cudaFree(d_lo); cudaFree(d_po);
}

static void bench_gpu(const CS2Map* dm, int n, int steps, int mode) {
    CS2EnvState* d_envs; int32_t* d_ids; float* d_rew; uint8_t* d_done;
    CUDA_OK(cudaMalloc(&d_envs, (size_t)n * sizeof(CS2EnvState)));
    CUDA_OK(cudaMalloc(&d_ids, (size_t)n * 4));
    CUDA_OK(cudaMalloc(&d_rew, (size_t)n * 4));
    CUDA_OK(cudaMalloc(&d_done, (size_t)n));
    std::vector<int32_t> ids(n);
    uint32_t st = 5u;
    for (int i = 0; i < n; ++i) ids[i] = (int32_t)(cs2_rng_u32(&st) % (uint32_t)CS2_NUM_DISCRETE_ACTIONS);
    CUDA_OK(cudaMemcpy(d_ids, ids.data(), (size_t)n * 4, cudaMemcpyHostToDevice));
    CUDA_OK((cudaError_t)cs2_sim_reset_gpu(d_envs, n, dm, 1u, (uint8_t)mode, 0));
    CUDA_OK((cudaError_t)cs2_sim_step_discrete_gpu(d_envs, d_ids, d_rew, d_done, n, dm, 1, 1, 0));
    CUDA_OK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int s = 0; s < steps; ++s) cs2_sim_step_discrete_gpu(d_envs, d_ids, d_rew, d_done, n, dm, 1, 1, 0);
    cudaEventRecord(e1);
    CUDA_OK(cudaEventSynchronize(e1));
    float ms; cudaEventElapsedTime(&ms, e0, e1);
    printf("  [info] GPU mode %d: %d envs x %d steps (1 tick/step): %.1f ms -> %.0f env-steps/s\n", mode, n, steps, ms, (double)n * steps / (ms * 1e-3));
    cudaFree(d_envs); cudaFree(d_ids); cudaFree(d_rew); cudaFree(d_done);
}

int main() {
    int dev = 0;
    CUDA_OK(cudaSetDevice(dev));
    cudaDeviceProp prop;
    CUDA_OK(cudaGetDeviceProperties(&prop, dev));
    printf("device: %s (sm_%d%d), CUDA_VISIBLE_DEVICES=%s\n", prop.name, prop.major, prop.minor,
           getenv("CUDA_VISIBLE_DEVICES") ? getenv("CUDA_VISIBLE_DEVICES") : "(unset)");
    CS2Map hm = build_test_map();
    build_test_nav(&hm);
    CS2Map hm_nonav = hm;
    hm_nonav.hdr.num_nav_areas = 0;
    hm_nonav.nav_areas = NULL; hm_nonav.nav_next_hop = NULL; hm_nonav.nav_grid = NULL;

    /* device copy of the map: host struct with device pointers + device-resident struct */
    CS2Map dm = hm;
    CS2BVHNode* d_nodes; CS2PhysTri* d_tris; CS2Map* d_map_struct; CS2Map* d_map_struct_nonav;
    CS2NavArea* d_nav_areas; uint16_t* d_nav_hop; int16_t* d_nav_grid;
    CUDA_OK(cudaMalloc(&d_nodes, g_nodes.size() * sizeof(CS2BVHNode)));
    CUDA_OK(cudaMalloc(&d_tris, g_tris.size() * sizeof(CS2PhysTri)));
    CUDA_OK(cudaMemcpy(d_nodes, g_nodes.data(), g_nodes.size() * sizeof(CS2BVHNode), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_tris, g_tris.data(), g_tris.size() * sizeof(CS2PhysTri), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMalloc(&d_nav_areas, g_nav_areas.size() * sizeof(CS2NavArea)));
    CUDA_OK(cudaMalloc(&d_nav_hop, g_nav_hop.size() * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&d_nav_grid, g_nav_grid.size() * sizeof(int16_t)));
    CUDA_OK(cudaMemcpy(d_nav_areas, g_nav_areas.data(), g_nav_areas.size() * sizeof(CS2NavArea), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_nav_hop, g_nav_hop.data(), g_nav_hop.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_nav_grid, g_nav_grid.data(), g_nav_grid.size() * sizeof(int16_t), cudaMemcpyHostToDevice));
    dm.phys_nodes = d_nodes; dm.phys_tris = d_tris;
    dm.nav_areas = d_nav_areas; dm.nav_next_hop = d_nav_hop; dm.nav_grid = d_nav_grid;
    CS2Map dm_nonav = dm;
    dm_nonav.hdr.num_nav_areas = 0;
    dm_nonav.nav_areas = NULL; dm_nonav.nav_next_hop = NULL; dm_nonav.nav_grid = NULL;
    CUDA_OK(cudaMalloc(&d_map_struct, sizeof(CS2Map)));
    CUDA_OK(cudaMemcpy(d_map_struct, &dm, sizeof(CS2Map), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMalloc(&d_map_struct_nonav, sizeof(CS2Map)));
    CUDA_OK(cudaMemcpy(d_map_struct_nonav, &dm_nonav, sizeof(CS2Map), cudaMemcpyHostToDevice));

    test_math_rng();
    test_bvh(&hm);
    test_movement(&hm);
    test_combat(&hm);
    test_objectives(&hm);
    test_decoder();
    test_recoil(&hm);
    test_he(&hm);
    test_flash(&hm);
    test_smoke(&hm);
    test_molotov(&hm);
    test_nav(&hm);
    test_modes(&hm);
    test_tagging(&hm, &dm);
    test_wallbang();
    test_anim_timers(&hm, &dm);
    test_parity(&hm, &dm, d_map_struct, 0);
    test_parity(&hm, &dm, d_map_struct, 1);
    test_parity(&hm_nonav, &dm_nonav, d_map_struct_nonav, 1);
    printf("[throughput, informational, synthetic map]\n");
    bench_gpu(&dm, 65536, 64, 0);
    bench_gpu(&dm, 65536, 16, 2);
    bench_gpu(&dm, 65536, 32, 4);

    cudaFree(d_nodes); cudaFree(d_tris); cudaFree(d_map_struct); cudaFree(d_map_struct_nonav);
    cudaFree(d_nav_areas); cudaFree(d_nav_hop); cudaFree(d_nav_grid);
    printf("\nRESULT: %d passed, %d failed -> %s\n", g_pass, g_fail, g_fail == 0 ? "100% PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
