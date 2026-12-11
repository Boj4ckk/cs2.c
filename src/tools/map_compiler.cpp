// cs2_bake: bake ValveResourceFormat-exported CS2 map assets into a .cs2map v3 bundle.
//
//   cs2_bake <map_name> <exported_dir> <out_cs2map_path> [<exported_v2_dir>] [<skybox_exr>]
//
// v3 additions:
//   - PBR layers: 256^2 linear RGBA8 (R,G = tangent-space normal x,y from the material's glTF normalTexture,
//     B,A = metallicRoughnessTexture G (roughness) / B (metallic), 255 when absent), one per unique
//     (normal URI, metallicRoughness URI). Material factors stay in CS2Material (renderer multiplies).
//     The VRF export references metallicRoughness PNGs that were never written (0 of 173/182/172/8 on
//     dust2/mirage/inferno/nuke), so roughness/metallic come from scalars: metallic = vmat g_flMetalness when
//     present, else a material-name keyword heuristic (painted metal: 0.25 / roughness 0.55; glass/water:
//     roughness 0.08), else 0 / 0.85.
//   - Sky: <skybox_exr> (default /scratch/cs2sim/assets/exported_v3/skyboxes/sky_<map>.exr), area-resampled in
//     linear HDR to CS2_SKY_W x CS2_SKY_H RGBA16F, row 0 = zenith. sky_yaw_deg aligns the brightest azimuth
//     of the band at the sun's elevation with hdr.sun_dir (0 when the sky has no azimuthal structure).
//
// Inputs (in <exported_dir>):
//   world.glb                        textured render geometry (glTF Y-up meters), TEXCOORD_1 = Valve lightmap UV
//   world_physics_physics.glb        Rubikon collision geometry
//   maps/<map>/entities/default_ents.vents   spawns, sun, bomb-target model refs
//   maps/<map>/entities/<model>_physics.glb  (optional) func_bomb_target hulls
//   <uri>.png                        baseColor textures
// Inputs (in <exported_v2_dir>, default /scratch/cs2sim/assets/exported_v2):
//   lightmaps/<map>/irradiance_2048.f16        2048^2 RGBA16F HDR irradiance (row 0 = glTF v 0)
//   lightmaps/<map>/direct_shadows_2048.rgba8  2048^2 RGBA8 direct-light shadow mask (R = sun)
//   navs/maps/<map>.nav                        Valve Source 2 nav mesh, version 36
//
// v2 sections: physics + visual BVHs, materials, 512^2 sRGB albedo layers, lightmaps,
// nav areas, all-pairs next-hop table, 128^2 nav lookup grid.
//
// Coordinate pipeline (both glTF files): full node hierarchy transform in
// double precision, then glTF Y-up meters -> Source 2 Z-up inches via
//   sx = gz/0.0254, sy = gx/0.0254, sz = gy/0.0254   (det = +1 cyclic rotation)
// The physics glTF stores raw Source-inch vertices under a node matrix that is
// exactly the inverse of this conversion, so the composite is the identity; the
// baker measures and reports that residual instead of special-casing the file.
#include <queue>

#include "tools/vpk_common.h"
#include "tools/nav.h"

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif
#define TINYEXR_IMPLEMENTATION
#include "tinyexr.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

using namespace bk;

// Physics collision flags stored (as uint32 bits) in CS2PhysTri::pad1.
// Mirrors CS2_PHYS_FLAG_* in cs2_map_io.h.
enum : uint32_t {
    PF_PLAYERCLIP = 1u << 0,
    PF_PASSBULLETS = 1u << 1,
    PF_SKY = 1u << 2,
    PF_LADDER = 1u << 3,
    PF_WINDOW = 1u << 4,
    PF_NO_PLAYER = 1u << 5,
};

namespace {

// ---------------------------------------------------------------- .vents
using Ent = std::map<std::string, std::string>;

std::vector<Ent> parse_vents(const std::string& path) {
    std::vector<uint8_t> buf = read_file(path);
    std::string text(buf.begin(), buf.end());
    std::vector<Ent> ents;
    Ent cur;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t e = text.find('\n', pos);
        if (e == std::string::npos) e = text.size();
        std::string line = text.substr(pos, e - pos);
        pos = e + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("====", 0) == 0) {
            if (!cur.empty()) ents.push_back(std::move(cur));
            cur.clear();
            continue;
        }
        size_t k = line.find_first_of(" \t");
        if (k == std::string::npos || k == 0) continue;
        size_t v = line.find_first_not_of(" \t", k);
        cur[line.substr(0, k)] = v == std::string::npos ? "" : line.substr(v);
    }
    if (!cur.empty()) ents.push_back(std::move(cur));
    return ents;
}
std::string ent_str(const Ent& e, const char* key) {
    auto it = e.find(key);
    if (it == e.end()) return "";
    std::string s = it->second;
    size_t q0 = s.find('"'), q1 = s.rfind('"');
    if (q0 != std::string::npos && q1 > q0) return s.substr(q0 + 1, q1 - q0 - 1);
    return s;
}
std::vector<double> ent_vec(const Ent& e, const char* key) {
    std::vector<double> out;
    auto it = e.find(key);
    if (it == e.end()) return out;
    const std::string& s = it->second;
    const char* p = s.c_str();
    while (*p) {
        if (*p == '-' || *p == '+' || *p == '.' || isdigit((unsigned char)*p)) {
            char* end;
            double v = strtod(p, &end);
            if (end == p) { ++p; continue; }
            out.push_back(v);
            p = end;
        } else {
            ++p;
        }
    }
    return out;
}

// Source QAngle (pitch, yaw, roll) -> rotation matrix with columns forward/left/up.
void angle_matrix(double pitch, double yaw, double roll, double R[3][3]) {
    const double d = M_PI / 180.0;
    double sp = std::sin(pitch * d), cp = std::cos(pitch * d), sy = std::sin(yaw * d), cy = std::cos(yaw * d),
           sr = std::sin(roll * d), cr = std::cos(roll * d);
    double fwd[3] = {cp * cy, cp * sy, -sp};
    double left[3] = {sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, sr * cp};
    double up[3] = {cr * sp * cy + sr * sy, cr * sp * sy - sr * cy, cr * cp};
    for (int r = 0; r < 3; ++r) { R[r][0] = fwd[r]; R[r][1] = left[r]; R[r][2] = up[r]; }
}

// Measured func_bomb_target hull AABBs (Source inches), from the VPK entity models
// exported with Source2Viewer-CLI; used only when those models are missing on disk.
struct SiteBox { const char* map; float a_min[3], a_max[3], b_min[3], b_max[3]; };
const SiteBox kKnownSites[] = {
    {"de_dust2", {976, 2336, 96}, {1248, 2624, 192}, {-1728, 2496, 0}, {-1344, 2864, 96}},
    {"de_mirage", {-616, -2328, -180}, {-264, -1972, -156}, {-2216, 72, -159}, {-1880, 440, -143}},
    {"de_inferno", {1792, 182, 160}, {2160, 742, 200}, {136, 2552, 160}, {568, 2984, 186}},
    {"de_nuke", {502, -940, -416}, {874, -500, -320}, {320, -1312, -768}, {864, -704, -728}},
};

// ---------------------------------------------------------------- lightmaps
// Raw 2048^2 lightmaps. Row 0 of both files is lightmap v = 0 (glTF TEXCOORD_1 has
// its origin at the top-left, same as EXR/PNG row 0), so texel = (u * S, v * S).
struct Lightmaps {
    std::vector<uint16_t> irr;  // S*S*4 half
    std::vector<uint8_t> shd;   // S*S*4
    uint32_t S = 0;
};

float half_to_float(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 0x1F, m = h & 0x3FF, bits;
    if (e == 0) {
        if (m == 0) bits = s;
        else {  // subnormal
            int sh = 0;
            while (!(m & 0x400)) { m <<= 1; ++sh; }
            m &= 0x3FF;
            bits = s | ((uint32_t)(127 - 15 - sh + 1) << 23) | (m << 13);
        }
    } else if (e == 31) bits = s | 0x7F800000u | (m << 13);
    else bits = s | ((e + 127 - 15) << 23) | (m << 13);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

Lightmaps load_lightmaps(const std::string& dir) {
    Lightmaps L;
    L.S = CS2_LM_SIZE;
    const size_t n = (size_t)L.S * L.S * 4;
    std::vector<uint8_t> a = read_file(dir + "/irradiance_2048.f16");
    if (a.size() != n * 2) die("%s/irradiance_2048.f16: %zu bytes, expected %zu", dir.c_str(), a.size(), n * 2);
    L.irr.resize(n);
    memcpy(L.irr.data(), a.data(), a.size());
    L.shd = read_file(dir + "/direct_shadows_2048.rgba8");
    if (L.shd.size() != n) die("%s/direct_shadows_2048.rgba8: %zu bytes, expected %zu", dir.c_str(), L.shd.size(), n);
    return L;
}

inline size_t lm_texel(const Lightmaps& L, float u, float v) {
    int x = std::clamp((int)std::floor(u * (float)L.S), 0, (int)L.S - 1);
    int y = std::clamp((int)std::floor(v * (float)L.S), 0, (int)L.S - 1);
    return (size_t)y * L.S + (size_t)x;
}

// ---------------------------------------------------------------- nav mesh
struct NavBuild {
    std::vector<CS2NavArea> areas;
    std::vector<std::vector<float>> poly;  // xy corners per area
    std::vector<float> zmin, zmax, area2d;
    std::vector<std::vector<std::pair<uint32_t, float>>> out;  // forward edges (dst, weight)
    std::vector<uint16_t> next_hop;
    std::vector<int16_t> grid;
    float gmin[2] = {0, 0}, gmax[2] = {0, 0};
    size_t n_edges = 0, n_ladder_edges = 0, n_oneway = 0;
};

bool point_in_poly(const std::vector<float>& p, float x, float y) {
    bool in = false;
    const size_t n = p.size() / 2;
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        float xi = p[2 * i], yi = p[2 * i + 1], xj = p[2 * j], yj = p[2 * j + 1];
        if ((yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) in = !in;
    }
    return in;
}
float dist_to_poly(const std::vector<float>& p, float x, float y) {
    if (point_in_poly(p, x, y)) return 0.0f;
    float best = 1e30f;
    const size_t n = p.size() / 2;
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        float ax = p[2 * j], ay = p[2 * j + 1], bx = p[2 * i], by = p[2 * i + 1];
        float dx = bx - ax, dy = by - ay, l2 = dx * dx + dy * dy;
        float t = l2 > 0 ? std::clamp(((x - ax) * dx + (y - ay) * dy) / l2, 0.0f, 1.0f) : 0.0f;
        float ex = ax + t * dx - x, ey = ay + t * dy - y;
        best = std::min(best, ex * ex + ey * ey);
    }
    return std::sqrt(best);
}

// Nearest walkable area to a player-origin point: horizontal distance to the polygon
// plus vertical distance outside [zmin - 8, zmax + 72] (feet a little below the floor
// up to standing height above it), so stacked floors resolve to the right level.
int nav_find(const NavBuild& nb, const float p[3]) {
    int best = -1;
    float bs = 1e30f;
    for (size_t i = 0; i < nb.areas.size(); ++i) {
        float d = dist_to_poly(nb.poly[i], p[0], p[1]);
        float dz = p[2] < nb.zmin[i] - 8.0f ? nb.zmin[i] - 8.0f - p[2] : (p[2] > nb.zmax[i] + 72.0f ? p[2] - nb.zmax[i] - 72.0f : 0.0f);
        float s = d * d + dz * dz;
        if (s < bs) { bs = s; best = (int)i; }
    }
    return best;
}

NavBuild build_nav(const std::string& path) {
    NavBuild nb;
    double t0 = now_ms();
    std::vector<uint8_t> buf = read_file(path);
    nav::File f;
    try {
        f = nav::parse(buf);
    } catch (const std::exception& e) {
        die("%s: %s", path.c_str(), e.what());
    }
    std::unordered_map<uint32_t, uint32_t> id2idx;
    std::vector<const nav::Area*> src;
    size_t other_hull = 0, movable = 0;
    for (const auto& a : f.areas) {
        if (a.hull != 0) { ++other_hull; continue; }
        if (a.movable != 0xFFFFFFFFu) { ++movable; continue; }
        if (a.corners.size() < 9) continue;
        id2idx[a.id] = (uint32_t)src.size();
        src.push_back(&a);
    }
    const size_t N = src.size();
    if (N == 0 || N >= 0xFFFF) die("%s: %zu hull-0 areas (need 1..65534)", path.c_str(), N);
    nb.areas.resize(N);
    nb.poly.resize(N);
    nb.zmin.resize(N);
    nb.zmax.resize(N);
    nb.area2d.resize(N);
    nb.gmin[0] = nb.gmin[1] = 1e30f;
    nb.gmax[0] = nb.gmax[1] = -1e30f;
    for (size_t i = 0; i < N; ++i) {
        const auto& a = *src[i];
        const size_t nc = a.corners.size() / 3;
        CS2NavArea& o = nb.areas[i];
        memset(&o, 0, sizeof o);
        double c[3] = {0, 0, 0};
        float zmn = 1e30f, zmx = -1e30f;
        o.bmin[0] = o.bmin[1] = 1e30f;
        o.bmax[0] = o.bmax[1] = -1e30f;
        for (size_t k = 0; k < nc; ++k) {
            const float* v = &a.corners[k * 3];
            for (int d = 0; d < 3; ++d) c[d] += v[d];
            zmn = std::min(zmn, v[2]);
            zmx = std::max(zmx, v[2]);
            for (int d = 0; d < 2; ++d) { o.bmin[d] = std::min(o.bmin[d], v[d]); o.bmax[d] = std::max(o.bmax[d], v[d]); }
            nb.poly[i].push_back(v[0]);
            nb.poly[i].push_back(v[1]);
        }
        for (int d = 0; d < 3; ++d) o.center[d] = (float)(c[d] / (double)nc);
        o.min_z = zmn;
        nb.zmin[i] = zmn;
        nb.zmax[i] = zmx;
        double ar = 0;
        for (size_t k = 0, j = nc - 1; k < nc; j = k++) ar += (double)nb.poly[i][2 * j] * nb.poly[i][2 * k + 1] - (double)nb.poly[i][2 * k] * nb.poly[i][2 * j + 1];
        nb.area2d[i] = (float)std::fabs(0.5 * ar);
        for (int d = 0; d < 2; ++d) { nb.gmin[d] = std::min(nb.gmin[d], o.bmin[d]); nb.gmax[d] = std::max(nb.gmax[d], o.bmax[d]); }
    }
    // Directed edges from the per-edge Connections[], plus ladder links (both ways).
    auto wdist = [&](uint32_t a, uint32_t b) {
        float s = 0;
        for (int d = 0; d < 3; ++d) { float x = nb.areas[a].center[d] - nb.areas[b].center[d]; s += x * x; }
        return std::sqrt(s);
    };
    std::vector<std::vector<uint32_t>> adj(N);
    size_t dangling = 0;
    for (size_t i = 0; i < N; ++i)
        for (const auto& e : src[i]->conn)
            for (const auto& c : e) {
                auto it = id2idx.find(c.area_id);
                if (it == id2idx.end()) { ++dangling; continue; }
                if (it->second != i) adj[i].push_back(it->second);
            }
    std::map<uint32_t, std::pair<std::vector<uint32_t>, std::vector<uint32_t>>> ladders;
    for (size_t i = 0; i < N; ++i) {
        for (uint32_t l : src[i]->ladders_above) ladders[l].first.push_back((uint32_t)i);
        for (uint32_t l : src[i]->ladders_below) ladders[l].second.push_back((uint32_t)i);
    }
    for (auto& [lid, ab] : ladders)
        for (uint32_t a : ab.first)
            for (uint32_t b : ab.second) {
                if (a == b) continue;
                adj[a].push_back(b);
                adj[b].push_back(a);
                nb.n_ladder_edges += 2;
            }
    nb.out.resize(N);
    for (size_t i = 0; i < N; ++i) {
        std::sort(adj[i].begin(), adj[i].end());
        adj[i].erase(std::unique(adj[i].begin(), adj[i].end()), adj[i].end());
        for (uint32_t j : adj[i]) nb.out[i].push_back({j, wdist((uint32_t)i, j)});
        nb.n_edges += adj[i].size();
    }
    for (size_t i = 0; i < N; ++i)
        for (uint32_t j : adj[i])
            if (!std::binary_search(adj[j].begin(), adj[j].end(), (uint32_t)i)) ++nb.n_oneway;
    printf("  nav: %s v%u.%u: %zu areas in file, %zu hull-0 static areas (skipped %zu other-hull, %zu movable), %u corners, "
           "%zu directed edges (%zu one-way drops, %zu ladder links over %zu ladders, %zu dangling refs) (%.0f ms parse)\n",
           path.c_str(), f.version, f.sub_version, f.areas.size(), N, other_hull, movable, f.num_corners, nb.n_edges, nb.n_oneway,
           nb.n_ladder_edges, ladders.size(), dangling, now_ms() - t0);

    // All-pairs shortest paths: one reverse Dijkstra per destination (edge weight =
    // Euclidean distance between area centers). Relaxing reversed edge v<-u means the
    // first step from u toward dst is v.
    t0 = now_ms();
    std::vector<std::vector<std::pair<uint32_t, float>>> rev(N);
    for (size_t u = 0; u < N; ++u)
        for (auto& [v, w] : nb.out[u]) rev[v].push_back({(uint32_t)u, w});
    nb.next_hop.assign(N * N, 0xFFFF);
    size_t reachable = 0;
#pragma omp parallel for schedule(dynamic, 8) reduction(+ : reachable)
    for (size_t dst = 0; dst < N; ++dst) {
        std::vector<float> dist(N, 1e30f);
        using QE = std::pair<float, uint32_t>;
        std::priority_queue<QE, std::vector<QE>, std::greater<QE>> pq;
        dist[dst] = 0;
        nb.next_hop[dst * N + dst] = (uint16_t)dst;
        pq.push({0.0f, (uint32_t)dst});
        while (!pq.empty()) {
            auto [d, v] = pq.top();
            pq.pop();
            if (d > dist[v]) continue;
            for (auto& [u, w] : rev[v]) {
                float nd = d + w;
                if (nd < dist[u]) {
                    dist[u] = nd;
                    nb.next_hop[(size_t)u * N + dst] = (uint16_t)v;
                    pq.push({nd, u});
                }
            }
        }
        for (size_t u = 0; u < N; ++u) reachable += dist[u] < 1e29f;
    }
    printf("  nav: all-pairs next-hop %zux%zu (%.1f MB) in %.0f ms on %d threads; %.2f%% of ordered pairs reachable\n", N, N,
           N * N * 2 / 1048576.0, now_ms() - t0, omp_get_max_threads(), 100.0 * (double)reachable / ((double)N * N));

    // 128^2 lookup grid over the nav XY bounds (half-cell pad): containing area with the
    // largest footprint, else nearest area within one cell diagonal, else -1.
    t0 = now_ms();
    const int R = CS2_NAV_GRID_RES;
    for (int d = 0; d < 2; ++d) { nb.gmin[d] -= 16.0f; nb.gmax[d] += 16.0f; }
    const float cw = (nb.gmax[0] - nb.gmin[0]) / R, ch = (nb.gmax[1] - nb.gmin[1]) / R;
    const float diag = std::sqrt(cw * cw + ch * ch);
    nb.grid.assign((size_t)R * R, -1);
    size_t filled = 0, inside = 0, multilevel = 0;
#pragma omp parallel for schedule(dynamic, 4) reduction(+ : filled, inside, multilevel)
    for (int cell = 0; cell < R * R; ++cell) {
        const int cy = cell / R, cx = cell % R;
        const float x = nb.gmin[0] + (cx + 0.5f) * cw, y = nb.gmin[1] + (cy + 0.5f) * ch;
        int best = -1, nearest = -1;
        float best_area = -1, best_d = 1e30f, lo = 1e30f, hi = -1e30f;
        for (size_t i = 0; i < N; ++i) {
            const CS2NavArea& a = nb.areas[i];
            if (x < a.bmin[0] - diag || x > a.bmax[0] + diag || y < a.bmin[1] - diag || y > a.bmax[1] + diag) continue;
            float dd = dist_to_poly(nb.poly[i], x, y);
            if (dd == 0.0f) {
                lo = std::min(lo, nb.zmin[i]);
                hi = std::max(hi, nb.zmin[i]);
                if (nb.area2d[i] > best_area) { best_area = nb.area2d[i]; best = (int)i; }
            } else if (dd < best_d) {
                best_d = dd;
                nearest = (int)i;
            }
        }
        if (best >= 0) { ++inside; if (hi - lo > 64.0f) ++multilevel; }
        else if (best_d <= diag) best = nearest;
        if (best >= 0) { nb.grid[(size_t)cell] = (int16_t)best; ++filled; }
    }
    printf("  nav grid %dx%d over [%.0f %.0f]..[%.0f %.0f] (cell %.1f x %.1f in): %zu cells filled (%zu inside a polygon, "
           "%zu with stacked floors > 64 in apart -> largest footprint), %zu empty (%.0f ms)\n",
           R, R, nb.gmin[0], nb.gmin[1], nb.gmax[0], nb.gmax[1], cw, ch, filled, inside, multilevel, (size_t)R * R - filled,
           now_ms() - t0);
    return nb;
}

// Any-hit occlusion over the packed physics BVH, ignoring player/sky clip (CS2_SURF_CLIP).
bool phys_occluded(const std::vector<CS2BVHNode>& nodes, const std::vector<CS2PhysTri>& tris, const float o[3], const float d[3], float tmax) {
    if (nodes.empty()) return false;
    float inv[3];
    for (int k = 0; k < 3; ++k) inv[k] = 1.0f / (std::fabs(d[k]) > 1e-20f ? d[k] : std::copysign(1e-20f, d[k]));
    int stack[96], sp = 0;
    stack[sp++] = 0;
    while (sp) {
        const CS2BVHNode& n = nodes[(size_t)stack[--sp]];
        float t0 = 0.0f, t1 = tmax;
        for (int k = 0; k < 3; ++k) {
            float a = (n.bmin[k] - o[k]) * inv[k], b = (n.bmax[k] - o[k]) * inv[k];
            t0 = std::max(t0, std::min(a, b));
            t1 = std::min(t1, std::max(a, b));
        }
        if (t0 > t1) continue;
        if (n.count > 0) {
            int first = -(n.left_first + 1);
            for (int i = 0; i < n.count; ++i) {
                const CS2PhysTri& tr = tris[(size_t)(first + i)];
                if (tr.surf_type == CS2_SURF_CLIP) continue;
                const float *e1 = tr.e1, *e2 = tr.e2;
                float p[3] = {d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]};
                float det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
                if (std::fabs(det) < 1e-12f) continue;
                float iv = 1.0f / det, s[3] = {o[0] - tr.v0[0], o[1] - tr.v0[1], o[2] - tr.v0[2]};
                float u = (s[0] * p[0] + s[1] * p[1] + s[2] * p[2]) * iv;
                if (u < 0.0f || u > 1.0f) continue;
                float q[3] = {s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]};
                float v = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) * iv;
                if (v < 0.0f || u + v > 1.0f) continue;
                float t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * iv;
                if (t > 1e-3f && t < tmax) return true;
            }
        } else {
            if (sp + 2 > 96) return true;
            stack[sp++] = n.left_first;
            stack[sp++] = n.left_first + 1;
        }
    }
    return false;
}

// Path reachability using only next_hop (what the GPU sees): walk at most N steps.
bool nav_path(const NavBuild& nb, int s, int t, int* hops) {
    const size_t N = nb.areas.size();
    int cur = s, n = 0;
    while (cur != t) {
        uint16_t nx = nb.next_hop[(size_t)cur * N + (size_t)t];
        if (nx == 0xFFFF || ++n > (int)N) return false;
        cur = nx;
    }
    if (hops) *hops = n;
    return true;
}

// ---------------------------------------------------------------- v3 PBR + sky helpers
uint16_t float_to_half(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    x &= 0x7FFFFFFFu;
    if (x >= 0x7F800000u) return (uint16_t)(sign | 0x7C00u | (x > 0x7F800000u ? 0x200u : 0u));
    if (x >= 0x477FF000u) return (uint16_t)(sign | 0x7C00u);   // overflow -> inf
    if (x < 0x38800000u) {                                      // subnormal / zero
        if (x < 0x33000000u) return (uint16_t)sign;
        const uint32_t e = x >> 23, m = (x & 0x7FFFFFu) | 0x800000u;
        const uint32_t sh = 126 - e;   // 14..24
        uint32_t r = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1), half_ulp = 1u << (sh - 1);
        if (rem > half_ulp || (rem == half_ulp && (r & 1u))) ++r;
        return (uint16_t)(sign | r);
    }
    uint32_t r = ((x - 0x38000000u) >> 13);
    const uint32_t rem = x & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    return (uint16_t)(sign | r);
}

struct SkyBake { std::vector<uint16_t> rgba16f; float yaw_deg = 0.f; bool ok = false; };

// Load the Valve skybox EXR (equirectangular, row 0 = zenith), area-resample in linear HDR to
// CS2_SKY_W x CS2_SKY_H, and find the azimuth of the brightest point of the band at the sun's elevation.
SkyBake bake_sky(const std::string& path, const float sun_dir[3]) {
    SkyBake S;
    float* src = nullptr;
    int w = 0, h = 0;
    const char* err = nullptr;
    if (LoadEXR(&src, &w, &h, path.c_str(), &err) != TINYEXR_SUCCESS) {
        printf("  sky: %s not loaded (%s) -> procedural sky\n", path.c_str(), err ? err : "?");
        if (err) FreeEXRErrorMessage(err);
        return S;
    }
    const int W = CS2_SKY_W, H = CS2_SKY_H;
    Taps tx = make_taps(w, W), ty = make_taps(h, H);
    std::vector<float> tmp((size_t)W * h * 4), out((size_t)W * H * 4);
    for (int y = 0; y < h; ++y)
        for (int ox = 0; ox < W; ++ox)
            for (int k = tx.start[ox]; k < tx.start[ox + 1]; ++k)
                for (int c = 0; c < 4; ++c) tmp[((size_t)y * W + ox) * 4 + c] += tx.w[k] * src[((size_t)y * w + tx.idx[k]) * 4 + c];
    for (int oy = 0; oy < H; ++oy)
        for (int ox = 0; ox < W; ++ox)
            for (int k = ty.start[oy]; k < ty.start[oy + 1]; ++k)
                for (int c = 0; c < 4; ++c) out[((size_t)oy * W + ox) * 4 + c] += ty.w[k] * tmp[((size_t)ty.idx[k] * W + ox) * 4 + c];
    free(src);
    S.rgba16f.resize((size_t)W * H * 4);
    double mean = 0.0, mx = 0.0;
    for (size_t i = 0; i < (size_t)W * H; ++i) {
        for (int c = 0; c < 3; ++c) S.rgba16f[i * 4 + c] = float_to_half(std::max(out[i * 4 + c], 0.0f));
        S.rgba16f[i * 4 + 3] = float_to_half(1.0f);
        double L = 0.2126 * out[i * 4] + 0.7152 * out[i * 4 + 1] + 0.0722 * out[i * 4 + 2];
        mean += L;
        mx = std::max(mx, L);
    }
    mean /= (double)W * H;
    // Sun band: rows within +-8 deg of the sun's polar angle, luma averaged per column, circular blur +-6 deg.
    const double polar = std::acos(std::clamp((double)sun_dir[2], -1.0, 1.0));
    const int r0 = std::max(0, (int)((polar - 8.0 * M_PI / 180.0) / M_PI * H)), r1 = std::min(H - 1, (int)((polar + 8.0 * M_PI / 180.0) / M_PI * H));
    std::vector<double> col(W, 0.0), blur(W, 0.0);
    for (int x = 0; x < W; ++x)
        for (int y = r0; y <= r1; ++y) {
            const float* p = &out[((size_t)y * W + x) * 4];
            col[x] += 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
        }
    const int R = W * 6 / 360;
    for (int x = 0; x < W; ++x)
        for (int k = -R; k <= R; ++k) blur[x] += col[(size_t)((x + k + W) % W)];
    int best = 0;
    for (int x = 1; x < W; ++x) if (blur[x] > blur[best]) best = x;
    std::vector<double> sorted = blur;
    std::nth_element(sorted.begin(), sorted.begin() + W / 2, sorted.end());
    const double contrast = blur[best] / std::max(sorted[W / 2], 1e-9);
    const double u_sun = (best + 0.5) / W;
    const double az_sun = std::atan2((double)sun_dir[1], (double)sun_dir[0]);
    // renderer: u = (CS2_SKY_U_SIGN * az + yaw) / 2pi + 0.5  ->  yaw = 2pi (u_sun - 0.5) - sign * az_sun
    double yaw = 2.0 * M_PI * (u_sun - 0.5) - (double)CS2_SKY_U_SIGN * az_sun;
    yaw = std::remainder(yaw, 2.0 * M_PI);
    S.yaw_deg = contrast > 1.03 ? (float)(yaw * 180.0 / M_PI) : 0.0f;
    printf("  sky: %s %dx%d -> %dx%d RGBA16F (mean luma %.3f, max %.3f); sun band rows %d..%d peak u %.4f contrast %.3f -> "
           "sky_yaw %.2f deg%s\n", path.c_str(), w, h, W, H, mean, mx, r0, r1, u_sun, contrast, S.yaw_deg,
           contrast > 1.03 ? "" : " (no azimuthal structure: 0)");
    S.ok = true;
    return S;
}

// Painted-metal / glass keyword heuristic, used only because the metallicRoughness PNGs were not exported.
void scalar_pbr_guess(const std::string& key, float& rough, float& metal) {
    static const std::vector<const char*> kMetal = {"metal", "dumpster", "barrel", "car_wreck", "vehicle", "vehicule", "van_",
                                                    "truck", "pipe", "ladder", "grate", "chainlink", "corrugated", "steel",
                                                    "radiator", "container", "sheet_tin", "railing"};
    static const std::vector<const char*> kGlass = {"glass", "window_glass", "water"};
    rough = 0.85f;
    metal = 0.0f;
    if (contains_any(key, kGlass)) { rough = 0.08f; return; }
    if (contains_any(key, kMetal)) { rough = 0.55f; metal = 0.25f; }
}

}  // namespace

// ================================================================== main
int main(int argc, char** argv) {
    if (argc < 4 || argc > 6) {
        fprintf(stderr, "usage: %s <map_name> <exported_dir> <out_cs2map_path> [<exported_v2_dir>] [<skybox_exr>]\n", argv[0]);
        return 2;
    }
    const std::string map = argv[1], dir = argv[2], out_path = argv[3];
    const std::string v2dir = argc >= 5 ? argv[4] : "/scratch/cs2sim/assets/exported_v2";
    const std::string sky_path = argc >= 6 ? argv[5] : "/scratch/cs2sim/assets/exported_v3/skyboxes/sky_" + map + ".exr";
    const double t_start = now_ms();
    printf("cs2_bake %s  (%d threads, .cs2map v%u)\n", map.c_str(), omp_get_max_threads(), CS2_MAP_VERSION);

    CS2MapHeader hdr;
    memset(&hdr, 0, sizeof hdr);
    hdr.magic = CS2_MAP_MAGIC;
    hdr.version = CS2_MAP_VERSION;
    hdr.tex_size = CS2_TEX_SIZE;
    snprintf(hdr.map_name, sizeof hdr.map_name, "%s", map.c_str());

    // ------------------------------------------------------------ visual glTF
    double t0 = now_ms();
    Glb vis = load_glb(dir + "/world.glb");
    const auto& J = vis.json;
    printf("  world.glb: %zu nodes, %zu meshes, %zu materials, %zu images (%.0f ms load+parse)\n", J["nodes"].size(),
           J["meshes"].size(), J["materials"].size(), J["images"].size(), now_ms() - t0);

    // Tool / clip / trigger / invisible-sky brushes only. Real skyline geometry
    // (e.g. nuke_skybox_buildings_color) and real overlays are kept.
    static const std::vector<const char*> kSkip = {"toolsskybox", "sky_dome", "tool_", "trigger_", "func_bomb_target",
                                                   "func_buyzone", "func_clip", "toolsnav", "postprocess", "steam_",
                                                   "lightshaft", "smoke_shaft", "nodraw", "playerclip"};
    // BLEND materials that are volumetric / effect cards rather than surfaces.
    static const std::vector<const char*> kBlendSkip = {"steam", "lightshaft", "smoke_shaft", "fog"};

    auto tex_uri = [&](const mj::Value& mat) -> std::string {
        const auto& bct = mat["pbrMetallicRoughness"]["baseColorTexture"];
        if (bct.is_null()) return "";
        const auto& tex = J["textures"][(size_t)bct["index"].as_int()];
        const auto& img = J["images"][(size_t)tex["source"].as_int()];
        return uri_decode(img["uri"].as_str());
    };

    // Pass 1: node/mesh-name filter, collect referenced materials.
    const size_t n_gmat = J["materials"].size();
    std::vector<uint8_t> mat_used(n_gmat + 1, 0);  // last slot: primitives without material
    struct Cand { int64_t node, mesh, prim, gmat; };
    std::vector<Cand> cands;
    size_t skipped_node_prims = 0, skipped_mode_prims = 0;
    for (size_t ni = 0; ni < J["nodes"].size(); ++ni) {
        const auto& node = J["nodes"][ni];
        if (!vis.reachable[ni] || !node.has("mesh")) continue;
        int64_t mi = node["mesh"].as_int();
        const auto& mesh = J["meshes"][(size_t)mi];
        std::string nm = lower(node["name"].as_str()) + "|" + lower(mesh["name"].as_str());
        for (size_t pi = 0; pi < mesh["primitives"].size(); ++pi) {
            const auto& pr = mesh["primitives"][pi];
            if (pr["mode"].as_int(4) != 4) { ++skipped_mode_prims; continue; }
            if (contains_any(nm, kSkip)) { ++skipped_node_prims; continue; }
            int64_t gm = pr["material"].as_int(-1);
            cands.push_back({(int64_t)ni, mi, (int64_t)pi, gm});
            mat_used[gm < 0 ? n_gmat : (size_t)gm] = 1;
        }
    }

    // Pass 2: material keyword filter + BLEND policy, then load textures in parallel.
    enum MatDecision { M_UNUSED, M_SKIP_NAME, M_SKIP_BLEND, M_KEEP };
    std::vector<MatDecision> mdec(n_gmat + 1, M_UNUSED);
    std::vector<std::string> muri(n_gmat + 1), muri2(n_gmat + 1);
    std::unordered_map<std::string, int> uri_to_img;
    std::vector<TexImage> imgs;
    size_t blend_kept = 0, blend_skipped = 0;
    std::string blend_skip_names;
    auto resolve_vtex_png = [&](const std::string& vtex) -> std::string {
        if (vtex.empty()) return "";
        size_t sl = vtex.find_last_of("/\\");
        std::string base = sl == std::string::npos ? vtex : vtex.substr(sl + 1);
        size_t dot = base.rfind('.');
        std::string stem = dot == std::string::npos ? base : base.substr(0, dot);
        std::string cand = stem + ".png";
        return file_exists(dir + "/" + cand) ? cand : "";
    };
    for (size_t m = 0; m < n_gmat; ++m) {
        if (!mat_used[m]) continue;
        const auto& mat = J["materials"][m];
        muri[m] = tex_uri(mat);
        const auto& vm = mat["extras"]["vmat"];
        std::string key = lower(mat["name"].as_str()) + "|" + lower(vm["Name"].as_str()) + "|" + lower(muri[m]);
        if (contains_any(key, kSkip)) { mdec[m] = M_SKIP_NAME; continue; }
        if (mat["alphaMode"].as_str() == "BLEND") {
            // Effect-shader cards (csgo_effects: dust motes, additive tints, retake blockers)
            // and volumetric steam / light shafts / fog are not surfaces.
            std::string shader = lower(vm["ShaderName"].as_str());
            if (contains_any(key, kBlendSkip) || shader.find("effects") != std::string::npos) {
                mdec[m] = M_SKIP_BLEND;
                ++blend_skipped;
                blend_skip_names += " " + mat["name"].as_str();
                continue;
            }
            ++blend_kept;
        }
        mdec[m] = M_KEEP;
        if (!muri[m].empty() && !uri_to_img.count(muri[m])) {
            uri_to_img[muri[m]] = (int)imgs.size();
            imgs.push_back(TexImage{muri[m], false, 0, 0, 1.0f, {}});
        }
        // Layer 2 terrain blend texture (g_tLayer2Color / g_tColor2 / g_tColorB)
        const auto& tp = vm["TextureParams"];
        std::string l2v = tp["g_tLayer2Color"].as_str();
        if (l2v.empty()) l2v = tp["g_tColor2"].as_str();
        if (l2v.empty()) l2v = tp["g_tColorB"].as_str();
        muri2[m] = resolve_vtex_png(l2v);
        if (!muri2[m].empty() && !uri_to_img.count(muri2[m])) {
            uri_to_img[muri2[m]] = (int)imgs.size();
            imgs.push_back(TexImage{muri2[m], false, 0, 0, 1.0f, {}});
        }
    }
    if (mat_used[n_gmat]) mdec[n_gmat] = M_KEEP;

    t0 = now_ms();
    const int S = CS2_TEX_SIZE;
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < imgs.size(); ++i) {
        TexImage& ti = imgs[i];
        std::string path = dir + "/" + ti.uri;
        int w, h, c;
        uint8_t* px = stbi_load(path.c_str(), &w, &h, &c, 4);
        if (!px) continue;
        ti.src_w = w;
        ti.src_h = h;
        ti.rgba.resize((size_t)S * S * 4);
        resize_rgba(px, w, h, ti.rgba.data(), S);
        stbi_image_free(px);
        size_t opaque = 0;
        for (size_t k = 0; k < (size_t)S * S; ++k) opaque += ti.rgba[k * 4 + 3] >= 128;
        ti.coverage = (float)opaque / (float)(S * S);
        ti.ok = true;
    }
    size_t img_ok = 0, img_missing = 0;
    std::string missing_names;
    for (auto& ti : imgs) {
        (ti.ok ? img_ok : img_missing)++;
        if (!ti.ok) missing_names += " " + ti.uri;
    }
    printf("  textures: %zu unique baseColor URIs, %zu decoded+resized (linear light) to %dx%d sRGB, %zu missing%s (%.0f ms)\n",
           imgs.size(), img_ok, S, S, img_missing, missing_names.c_str(), now_ms() - t0);

    // Compact materials and texture layers (deterministic: glTF material order).
    std::vector<int32_t> mat_out(n_gmat + 1, -1);
    std::vector<CS2Material> materials;
    std::vector<int> img_layer(imgs.size(), -1);
    std::vector<int> layer_img;
    size_t n_mask = 0, n_blend = 0, n_notex = 0, n_layer2 = 0;
    std::vector<uint32_t> mat_triflags;
    for (size_t m = 0; m <= n_gmat; ++m) {
        if (mdec[m] != M_KEEP) continue;
        CS2Material cm;
        memset(&cm, 0, sizeof cm);
        cm.base_color[0] = cm.base_color[1] = cm.base_color[2] = cm.base_color[3] = 1.0f;
        cm.uv_scale[0] = cm.uv_scale[1] = 1.0f;
        cm.tex_layer = -1;
        cm.tex_layer2 = -1;
        cm.pbr_layer = -1;
        cm.roughness = 0.85f;
        cm.metallic = 0.0f;
        cm.normal_scale = 1.0f;
        uint32_t triflags = 0;
        if (m < n_gmat) {
            const auto& mat = J["materials"][m];
            const auto& bcf = mat["pbrMetallicRoughness"]["baseColorFactor"];
            if (bcf.size() == 4) for (int k = 0; k < 4; ++k) cm.base_color[k] = (float)bcf[(size_t)k].as_num();
            const auto& vp = mat["extras"]["vmat"]["VectorParams"];
            if (vp["g_vTexCoordScale"].size() >= 2)
                for (int k = 0; k < 2; ++k) cm.uv_scale[k] = (float)vp["g_vTexCoordScale"][(size_t)k].as_num(1.0);
            if (vp["g_vTexCoordOffset"].size() >= 2)
                for (int k = 0; k < 2; ++k) cm.uv_offset[k] = (float)vp["g_vTexCoordOffset"][(size_t)k].as_num(0.0);
            const std::string& am = mat["alphaMode"].as_str();
            if (am == "MASK") {
                cm.flags |= CS2_TRI_ALPHA_TEST;
                triflags |= CS2_TRI_ALPHA_TEST;
                cm.alpha_cutoff = (float)mat["alphaCutoff"].as_num(0.5);
                ++n_mask;
            } else if (am == "BLEND") {
                cm.flags |= CS2_TRI_ALPHA_BLEND;
                triflags |= CS2_TRI_ALPHA_BLEND;
                cm.alpha_cutoff = (float)mat["alphaCutoff"].as_num(0.0);
                ++n_blend;
            }
            if (lower(mat["extras"]["vmat"]["ShaderName"].as_str()).find("unlit") != std::string::npos) cm.flags |= 2u;
            if (mat["doubleSided"].type == mj::Value::Bool && mat["doubleSided"].b) triflags |= CS2_TRI_DOUBLE_SIDED;
            if (!muri[m].empty()) {
                int ii = uri_to_img[muri[m]];
                if (imgs[(size_t)ii].ok) {
                    if (img_layer[(size_t)ii] < 0) { img_layer[(size_t)ii] = (int)layer_img.size(); layer_img.push_back(ii); }
                    cm.tex_layer = img_layer[(size_t)ii];
                }
            }
            if (!muri2[m].empty()) {
                int ii2 = uri_to_img[muri2[m]];
                if (imgs[(size_t)ii2].ok) {
                    if (img_layer[(size_t)ii2] < 0) { img_layer[(size_t)ii2] = (int)layer_img.size(); layer_img.push_back(ii2); }
                    cm.tex_layer2 = img_layer[(size_t)ii2];
                    ++n_layer2;
                }
            }
        }
        if (cm.tex_layer < 0) ++n_notex;
        mat_out[m] = (int32_t)materials.size();
        materials.push_back(cm);
        mat_triflags.push_back(triflags);
    }
    size_t n_skip_name = 0;
    for (size_t m = 0; m <= n_gmat; ++m) n_skip_name += mdec[m] == M_SKIP_NAME;
    printf("  materials: %zu used -> %zu kept (%zu MASK, %zu BLEND, %zu Layer2-blend, %zu untextured); skipped %zu tool/clip, "
           "%zu BLEND effect cards:%s\n",
           (size_t)std::count(mat_used.begin(), mat_used.end(), 1), materials.size(), n_mask, n_blend, n_layer2, n_notex, n_skip_name,
           blend_skipped, blend_skip_names.c_str());
    (void)blend_kept;

    // V3 PBR: per material scalars + packed (nx, ny, roughness, metallic) layers keyed by (normal URI, MR URI).
    t0 = now_ms();
    const int PS = CS2_PBR_TEX_SIZE;
    std::vector<uint8_t> pbrdata;
    size_t n_pbr_mat = 0, n_metal_param = 0, n_metal_guess = 0, n_glass_guess = 0, n_mr_ok = 0, n_mr_missing = 0;
    {
        auto img_uri = [&](const mj::Value& texinfo) -> std::string {
            if (texinfo.is_null()) return "";
            const auto& tex = J["textures"][(size_t)texinfo["index"].as_int()];
            return uri_decode(J["images"][(size_t)tex["source"].as_int()]["uri"].as_str());
        };
        std::map<std::pair<std::string, std::string>, int> key_layer;
        std::vector<std::pair<std::string, std::string>> layer_keys;
        std::vector<int> mat_layer_key(materials.size(), -1);
        for (size_t m = 0; m < n_gmat; ++m) {
            if (mat_out[m] < 0) continue;
            CS2Material& cm = materials[(size_t)mat_out[m]];
            const auto& mat = J["materials"][m];
            const auto& pbr = mat["pbrMetallicRoughness"];
            const auto& vm = mat["extras"]["vmat"];
            std::string nuri = img_uri(mat["normalTexture"]);
            std::string mruri = img_uri(pbr["metallicRoughnessTexture"]);
            bool mr_ok = !mruri.empty() && file_exists(dir + "/" + mruri);
            if (!mruri.empty()) (mr_ok ? n_mr_ok : n_mr_missing)++;
            if (!mr_ok) mruri.clear();
            if (!nuri.empty() && !file_exists(dir + "/" + nuri)) nuri.clear();
            cm.normal_scale = mat["normalTexture"].is_null() ? 1.0f : (float)mat["normalTexture"]["scale"].as_num(1.0);
            float rough, metal;
            std::string key = lower(mat["name"].as_str()) + "|" + lower(vm["Name"].as_str()) + "|" + lower(muri[m]);
            scalar_pbr_guess(key, rough, metal);
            if (mr_ok) {
                rough = (float)pbr["roughnessFactor"].as_num(1.0);
                metal = (float)pbr["metallicFactor"].as_num(1.0);
            } else if (vm["FloatParams"].has("g_flMetalness")) {
                metal = (float)vm["FloatParams"]["g_flMetalness"].as_num(0.0);
                ++n_metal_param;
            } else if (metal > 0.f) {
                ++n_metal_guess;
            }
            if (rough < 0.1f) ++n_glass_guess;
            cm.roughness = rough;
            cm.metallic = metal;
            cm.pbr_layer = -1;
            if (nuri.empty() && mruri.empty()) continue;
            auto k = std::make_pair(nuri, mruri);
            auto it = key_layer.find(k);
            if (it == key_layer.end()) {
                it = key_layer.emplace(k, (int)layer_keys.size()).first;
                layer_keys.push_back(k);
            }
            mat_layer_key[(size_t)mat_out[m]] = it->second;
        }
        std::vector<uint8_t> layer_ok(layer_keys.size(), 0);
        pbrdata.assign(layer_keys.size() * (size_t)PS * PS * 4, 0);
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t l = 0; l < layer_keys.size(); ++l) {
            uint8_t* dst = &pbrdata[l * (size_t)PS * PS * 4];
            std::vector<uint8_t> nrm((size_t)PS * PS * 4, 0), mr((size_t)PS * PS * 4, 255);
            for (size_t k = 0; k < (size_t)PS * PS; ++k) { nrm[k * 4] = 128; nrm[k * 4 + 1] = 128; nrm[k * 4 + 2] = 255; }
            bool ok = true;
            if (!layer_keys[l].first.empty()) {
                int w, h, c;
                uint8_t* px = stbi_load((dir + "/" + layer_keys[l].first).c_str(), &w, &h, &c, 4);
                if (px) { resize_raw4(px, w, h, nrm.data(), PS); stbi_image_free(px); } else ok = false;
            }
            if (!layer_keys[l].second.empty()) {
                int w, h, c;
                uint8_t* px = stbi_load((dir + "/" + layer_keys[l].second).c_str(), &w, &h, &c, 4);
                if (px) { resize_raw4(px, w, h, mr.data(), PS); stbi_image_free(px); } else ok = false;
            }
            for (size_t k = 0; k < (size_t)PS * PS; ++k) {
                dst[k * 4 + 0] = nrm[k * 4 + 0];
                dst[k * 4 + 1] = nrm[k * 4 + 1];
                dst[k * 4 + 2] = layer_keys[l].second.empty() ? 255 : mr[k * 4 + 1];   // glTF MR: G = roughness
                dst[k * 4 + 3] = layer_keys[l].second.empty() ? 255 : mr[k * 4 + 2];   //          B = metallic
            }
            layer_ok[l] = ok;
        }
        size_t bad = (size_t)std::count(layer_ok.begin(), layer_ok.end(), 0);
        if (bad) die("%zu PBR layers failed to decode", bad);
        for (size_t i = 0; i < materials.size(); ++i)
            if (mat_layer_key[i] >= 0) { materials[i].pbr_layer = mat_layer_key[i]; ++n_pbr_mat; }
        // Receipt: mean decoded normal of all layers must be ~(0, 0, +1) (tangent-space, +Z out of the surface).
        double sx = 0, sy = 0, sz = 0;
        for (size_t k = 0; k < pbrdata.size() / 4; ++k) {
            double x = pbrdata[k * 4] / 127.5 - 1.0, y = pbrdata[k * 4 + 1] / 127.5 - 1.0;
            sx += x; sy += y; sz += std::sqrt(std::max(1.0 - x * x - y * y, 0.0));
        }
        const double nk = std::max<double>(1.0, (double)(pbrdata.size() / 4));
        printf("  pbr: %zu layers %dx%d (%.1f MB) for %zu/%zu materials; metallicRoughness PNG ok %zu missing %zu; metallic from "
               "g_flMetalness %zu, keyword guess %zu metal + %zu glass/water; mean normal (%.3f %.3f %.3f) (%.0f ms)\n",
               layer_keys.size(), PS, PS, pbrdata.size() / 1048576.0, n_pbr_mat, materials.size(), n_mr_ok, n_mr_missing,
               n_metal_param, n_metal_guess, n_glass_guess, sx / nk, sy / nk, sz / nk, now_ms() - t0);
        if (std::fabs(sx / nk) > 0.05 || std::fabs(sy / nk) > 0.05 || sz / nk < 0.9) die("PBR normal layers are not tangent-space (+Z) maps");
        hdr.num_pbr_textures = (uint32_t)layer_keys.size();
        hdr.pbr_tex_size = PS;
    }

    // Geometry.
    std::vector<PrimRef> vprims;
    size_t skipped_mat_prims = 0;
    for (auto& c : cands) {
        size_t gm = c.gmat < 0 ? n_gmat : (size_t)c.gmat;
        if (mat_out[gm] < 0) { ++skipped_mat_prims; continue; }
        vprims.push_back({c.node, c.mesh, c.prim, (uint32_t)mat_out[gm], mat_triflags[(size_t)mat_out[gm]]});
    }
    t0 = now_ms();
    std::vector<Tri> vt = extract_tris(vis, vprims, true, nullptr);
    printf("  visual: %zu prims kept (skipped %zu by node/mesh name, %zu by material, %zu non-triangle) -> %zu tris (%.0f ms)\n",
           vprims.size(), skipped_node_prims, skipped_mat_prims, skipped_mode_prims, vt.size(), now_ms() - t0);
    {
        // Skyline / BLEND / Layer2 receipts by compact material name.
        size_t sky = 0, blend = 0, l2_tris = 0;
        std::vector<uint8_t> is_sky(materials.size(), 0);
        for (size_t m = 0; m < n_gmat; ++m)
            if (mat_out[m] >= 0 && lower(J["materials"][m]["name"].as_str()).find("skybox") != std::string::npos) is_sky[(size_t)mat_out[m]] = 1;
        for (const Tri& t : vt) {
            sky += is_sky[t.mat];
            blend += (t.flags & CS2_TRI_ALPHA_BLEND) != 0;
            if (materials[t.mat].tex_layer2 >= 0 && (t.blend_w[0] | t.blend_w[1] | t.blend_w[2])) ++l2_tris;
        }
        printf("  visual: %zu skyline tris kept, %zu BLEND overlay tris, %zu Layer2-blended terrain tris\n", sky, blend, l2_tris);
    }
    bvh::AABB vbox;
    for (auto& t : vt) for (auto& v : t.v) vbox.grow(v);

    // ------------------------------------------------------------ 3D skybox world (skybox.glb + sky_camera)
    {
        const std::string skydir = "/scratch/cs2sim/assets/exported_v4/skyboxes/" + map;
        const std::string skyglb = skydir + "/skybox.glb";
        const std::string skyvents = skydir + "/skybox_ents.vents";
        if (file_exists(skyglb) && file_exists(skyvents)) {
            double ts = now_ms();
            float sky_org[3] = {0, 0, 0};
            float sky_scale = 16.0f;
            for (const Ent& e : parse_vents(skyvents)) {
                if (ent_str(e, "classname") != "sky_camera") continue;
                auto o = ent_vec(e, "origin");
                if (o.size() >= 3) for (int k = 0; k < 3; ++k) sky_org[k] = (float)o[(size_t)k];
                auto sc = ent_vec(e, "scale");
                if (!sc.empty() && sc[0] > 0.0) sky_scale = (float)sc[0];
                break;
            }
            Glb sg = load_glb(skyglb);
            const auto& SJ = sg.json;
            static const std::vector<const char*> kSkySkip = {"toolsskybox", "sky_dome", "tool_", "trigger_", "nodraw",
                                                              "playerclip", "cloud", "sun_disc", "sun_glow", "steam",
                                                              "fog", "lightshaft", "smoke_shaft"};
            const size_t n_smat = SJ["materials"].size();
            std::vector<int32_t> smat_out(n_smat + 1, -1);
            std::vector<uint32_t> smat_fl(n_smat + 1, 0);
            std::vector<TexImage> simgs;
            std::unordered_map<std::string, int> suri_to_img;
            std::vector<std::string> smuri(n_smat + 1);
            for (size_t m = 0; m < n_smat; ++m) {
                const auto& mat = SJ["materials"][m];
                const auto& bct = mat["pbrMetallicRoughness"]["baseColorTexture"];
                if (!bct.is_null()) {
                    const auto& tex = SJ["textures"][(size_t)bct["index"].as_int()];
                    smuri[m] = uri_decode(SJ["images"][(size_t)tex["source"].as_int()]["uri"].as_str());
                }
                const auto& vm = mat["extras"]["vmat"];
                std::string key = lower(mat["name"].as_str()) + "|" + lower(vm["Name"].as_str()) + "|" + lower(smuri[m]);
                std::string shader = lower(vm["ShaderName"].as_str());
                if (contains_any(key, kSkySkip) || shader.find("effects") != std::string::npos) continue;
                if (mat["alphaMode"].as_str() == "BLEND" && (key.find("skybox") != std::string::npos || key.find("haze") != std::string::npos)) continue;
                if (!smuri[m].empty() && !suri_to_img.count(smuri[m])) {
                    suri_to_img[smuri[m]] = (int)simgs.size();
                    simgs.push_back(TexImage{smuri[m], false, 0, 0, 1.0f, {}});
                }
                smat_out[m] = 1;  // mark keep
            }
#pragma omp parallel for schedule(dynamic, 1)
            for (size_t i = 0; i < simgs.size(); ++i) {
                TexImage& ti = simgs[i];
                int w, h, c;
                uint8_t* px = stbi_load((skydir + "/" + ti.uri).c_str(), &w, &h, &c, 4);
                if (!px) continue;
                ti.src_w = w; ti.src_h = h;
                ti.rgba.resize((size_t)S * S * 4);
                resize_rgba(px, w, h, ti.rgba.data(), S);
                stbi_image_free(px);
                ti.ok = true;
            }
            std::vector<int> simg_layer(simgs.size(), -1);
            for (size_t i = 0; i < simgs.size(); ++i) {
                if (!simgs[i].ok) continue;
                int gi = (int)imgs.size();
                imgs.push_back(std::move(simgs[i]));
                simg_layer[i] = (int)layer_img.size();
                layer_img.push_back(gi);
            }
            for (size_t m = 0; m < n_smat; ++m) {
                if (smat_out[m] < 0) continue;
                const auto& mat = SJ["materials"][m];
                CS2Material cm;
                memset(&cm, 0, sizeof cm);
                cm.base_color[0] = cm.base_color[1] = cm.base_color[2] = cm.base_color[3] = 1.0f;
                cm.uv_scale[0] = cm.uv_scale[1] = 1.0f;
                cm.tex_layer = -1; cm.tex_layer2 = -1; cm.pbr_layer = -1;
                cm.roughness = 0.90f; cm.metallic = 0.0f; cm.normal_scale = 1.0f;
                const auto& bcf = mat["pbrMetallicRoughness"]["baseColorFactor"];
                if (bcf.size() == 4) for (int k = 0; k < 4; ++k) cm.base_color[k] = (float)bcf[(size_t)k].as_num();
                uint32_t fl = CS2_TRI_SKY3D;
                const std::string& am = mat["alphaMode"].as_str();
                if (am == "MASK") { cm.flags |= CS2_TRI_ALPHA_TEST; fl |= CS2_TRI_ALPHA_TEST; cm.alpha_cutoff = (float)mat["alphaCutoff"].as_num(0.5); }
                else if (am == "BLEND") { cm.flags |= CS2_TRI_ALPHA_BLEND; fl |= CS2_TRI_ALPHA_BLEND; cm.alpha_cutoff = (float)mat["alphaCutoff"].as_num(0.0); }
                if (mat["doubleSided"].type == mj::Value::Bool && mat["doubleSided"].b) fl |= CS2_TRI_DOUBLE_SIDED;
                if (!smuri[m].empty()) {
                    int ii = suri_to_img[smuri[m]];
                    if (simg_layer[(size_t)ii] >= 0) cm.tex_layer = simg_layer[(size_t)ii];
                }
                smat_out[m] = (int32_t)materials.size();
                smat_fl[m] = fl;
                materials.push_back(cm);
            }
            std::vector<PrimRef> sprims;
            for (size_t ni = 0; ni < SJ["nodes"].size(); ++ni) {
                const auto& node = SJ["nodes"][ni];
                if (!sg.reachable[ni] || !node.has("mesh")) continue;
                int64_t mi = node["mesh"].as_int();
                const auto& mesh = SJ["meshes"][(size_t)mi];
                std::string nm = lower(node["name"].as_str()) + "|" + lower(mesh["name"].as_str());
                if (contains_any(nm, kSkySkip)) continue;
                for (size_t pi = 0; pi < mesh["primitives"].size(); ++pi) {
                    const auto& pr = mesh["primitives"][pi];
                    if (pr["mode"].as_int(4) != 4) continue;
                    int64_t gm = pr["material"].as_int(-1);
                    if (gm < 0 || smat_out[(size_t)gm] < 0) continue;
                    sprims.push_back({(int64_t)ni, mi, (int64_t)pi, (uint32_t)smat_out[(size_t)gm], smat_fl[(size_t)gm]});
                }
            }
            std::vector<Tri> st = extract_tris(sg, sprims, true, nullptr);
            for (Tri& t : st) {
                for (int c = 0; c < 3; ++c)
                    for (int k = 0; k < 3; ++k) t.v[c][k] = (t.v[c][k] - sky_org[k]) * sky_scale;
                t.has_lm = false;
                t.flags |= CS2_TRI_SKY3D;
            }
            vt.insert(vt.end(), st.begin(), st.end());
            printf("  skybox3d: merged %zu tris (%zu textures) from %s (origin [%.1f %.1f %.1f] scale %.1f, %.0f ms)\n",
                   st.size(), simgs.size(), skyglb.c_str(), sky_org[0], sky_org[1], sky_org[2], sky_scale, now_ms() - ts);
        }
    }

    // Sun direction from the glTF KHR light node (cross-check for the .vents angles).
    float gltf_sun[3] = {0, 0, 0};
    bool have_gltf_sun = false;
    for (size_t ni = 0; ni < J["nodes"].size(); ++ni) {
        const auto& node = J["nodes"][ni];
        if (!node["extensions"]["KHR_lights_punctual"].has("light")) continue;
        const auto& L = J["extensions"]["KHR_lights_punctual"]["lights"][(size_t)node["extensions"]["KHR_lights_punctual"]["light"].as_int()];
        if (L["type"].as_str() != "directional") continue;
        const M4& W = vis.world[ni];
        double z[3] = {W(0, 2), W(1, 2), W(2, 2)};  // light travels along local -Z -> +Z points to the sun
        gltf_to_src_dir(z, gltf_sun);
        have_gltf_sun = true;
        break;
    }
    // func_bomb_target nodes in world.glb (if the exporter emitted them).
    std::vector<std::pair<std::string, bvh::AABB>> glb_sites;
    for (size_t ni = 0; ni < J["nodes"].size(); ++ni) {
        const auto& node = J["nodes"][ni];
        if (!vis.reachable[ni] || !node.has("mesh")) continue;
        if (lower(node["name"].as_str()).find("func_bomb_target") == std::string::npos) continue;
        std::vector<PrimRef> pr;
        for (size_t pi = 0; pi < J["meshes"][(size_t)node["mesh"].as_int()]["primitives"].size(); ++pi)
            pr.push_back({(int64_t)ni, node["mesh"].as_int(), (int64_t)pi, 0, 0});
        bvh::AABB b;
        for (auto& t : extract_tris(vis, pr, false, nullptr))
            for (auto& v : t.v) b.grow(v);
        if (b.valid()) glb_sites.push_back({node["name"].as_str(), b});
    }
    vis.file.clear();
    vis.file.shrink_to_fit();
    vis.bin = nullptr;

    // ------------------------------------------------------------ lightmaps
    t0 = now_ms();
    Lightmaps LM = load_lightmaps(v2dir + "/lightmaps/" + map);
    hdr.lm_size = LM.S;
    {
        // Coverage receipts at triangle centroids (orientation is ray-verified after the BVH build).
        size_t n_lm = 0, irr_nz = 0;
        double fl_irr[2] = {0, 0}, ce_irr = 0, wf = 0, wc = 0;
        for (const Tri& t : vt) {
            if (!t.has_lm) continue;
            ++n_lm;
            float u = (t.lmuv[0][0] + t.lmuv[1][0] + t.lmuv[2][0]) / 3.0f;
            float v = (t.lmuv[0][1] + t.lmuv[1][1] + t.lmuv[2][1]) / 3.0f;
            size_t tx = lm_texel(LM, u, v), tf = lm_texel(LM, u, 1.0f - v);
            auto irr_at = [&](size_t x) { return half_to_float(LM.irr[x * 4]) + half_to_float(LM.irr[x * 4 + 1]) + half_to_float(LM.irr[x * 4 + 2]); };
            float irr = irr_at(tx);
            irr_nz += irr > 0.0f;
            double area;
            float gn[3];
            geom_normal(t.v, gn, &area);
            if (t.n[2] > 0.9f) { fl_irr[0] += area * irr; fl_irr[1] += area * irr_at(tf); wf += area; }
            if (t.n[2] < -0.9f) { ce_irr += area * irr; wc += area; }
        }
        printf("  lightmaps: %ux%u irradiance RGBA16F + direct shadows RGBA8 (%.0f ms); lightmap UV on %zu / %zu vis tris (%.2f%%), "
               "%.2f%% of those sample non-zero HDR irradiance; area-weighted irradiance floors %.3f (flipped-v %.3f) vs ceilings %.3f\n",
               LM.S, LM.S, now_ms() - t0, n_lm, vt.size(), 100.0 * n_lm / std::max<size_t>(vt.size(), 1),
               100.0 * irr_nz / std::max<size_t>(n_lm, 1), fl_irr[0] / std::max(wf, 1e-9), fl_irr[1] / std::max(wf, 1e-9),
               ce_irr / std::max(wc, 1e-9));
    }

    // ------------------------------------------------------------ physics glTF
    t0 = now_ms();
    Glb phys = load_glb(dir + "/world_physics_physics.glb");
    const auto& P = phys.json;
    std::vector<PrimRef> pprims;
    std::vector<uint8_t> node_excl_player;
    {
        const std::string ca_path = "/scratch/cs2sim/oracle/all_maps_coll_attrs.json";
        if (file_exists(ca_path)) {
            auto buf = read_file(ca_path);
            std::string s(buf.begin(), buf.end());
            mj::Value CA = mj::parse(s.data(), s.size());
            if (CA.has(map.c_str()) && CA[map.c_str()].has("node_order")) {
                const auto& no = CA[map.c_str()]["node_order"].arr;
                node_excl_player.resize(no.size(), 0);
                for (size_t i = 0; i < no.size(); ++i)
                    if (no[i]["exclude_player"].type == mj::Value::Bool && no[i]["exclude_player"].b)
                        node_excl_player[i] = 1;
            }
        }
    }
    std::map<uint32_t, size_t> surf_groups;
    size_t dropped_groups = 0, no_player_groups = 0, mesh_node_idx = 0;
    printf("  physics groups:");
    for (size_t ni = 0; ni < P["nodes"].size(); ++ni) {
        const auto& node = P["nodes"][ni];
        if (!phys.reachable[ni] || !node.has("mesh")) continue;
        size_t cur_mesh_idx = mesh_node_idx++;
        const auto& ex = node["extras"];
        std::string surf = lower(ex["SurfaceProperty"].as_str());
        std::string name = lower(node["name"].as_str());
        if (surf.empty()) surf = name;
        std::string inter;
        for (const auto& s : ex["InteractAs"].arr) inter += lower(s.as_str()) + ",";
        std::string cgroup = lower(ex["CollisionGroup"].as_str());
        if (inter.empty() && cgroup == "conditionallysolid") inter = name;  // fall back to group name

        uint32_t flags = 0;
        if (inter.find("playerclip") != std::string::npos) flags |= PF_PLAYERCLIP;
        if (inter.find("passbullets") != std::string::npos) flags |= PF_PASSBULLETS;
        if (inter.find("sky") != std::string::npos) flags |= PF_SKY;
        if (inter.find("ladder") != std::string::npos) flags |= PF_LADDER;
        if (inter.find("window") != std::string::npos) flags |= PF_WINDOW;
        if (cur_mesh_idx < node_excl_player.size() && node_excl_player[cur_mesh_idx]) {
            flags |= PF_NO_PLAYER;
            ++no_player_groups;
            (void)no_player_groups;
            printf(" [no_player #%zu:%s]", cur_mesh_idx, name.c_str());
        }
        // Groups that never block players nor bullets (grenade-only clip, audio blockers).
        bool solid_kw = inter.find("solid") != std::string::npos;
        bool drop = (!inter.empty() && flags == 0 && !solid_kw) || surf == "water" || surf == "foliage" || name.find("_water") != std::string::npos || (cgroup == "conditionallysolid" && inter.empty()) || (flags == PF_WINDOW && surf.find("glass") == std::string::npos);
        uint32_t st;
        if (flags & (PF_PLAYERCLIP | PF_PASSBULLETS | PF_SKY | PF_LADDER)) st = CS2_SURF_CLIP;
        else if ((flags & PF_WINDOW) || surf.find("glass") != std::string::npos) st = CS2_SURF_GLASS;
        else if (contains_any(surf, {"metal", "chainlink", "grate", "vent", "brass", "canister", "computer"})) st = CS2_SURF_METAL;
        else if (contains_any(surf, {"wood", "paper", "cardboard", "basket", "crate"})) st = CS2_SURF_WOOD;
        else if (surf.find("clip") != std::string::npos) st = CS2_SURF_CLIP;
        else st = CS2_SURF_CONCRETE;
        const auto& mesh = P["meshes"][(size_t)node["mesh"].as_int()];
        if (drop) {
            ++dropped_groups;
            printf(" [drop %s]", name.c_str());
            continue;
        }
        for (size_t pi = 0; pi < mesh["primitives"].size(); ++pi)
            if (mesh["primitives"][pi]["mode"].as_int(4) == 4) pprims.push_back({(int64_t)ni, node["mesh"].as_int(), (int64_t)pi, st, flags});
        ++surf_groups[st];
    }
    printf("\n");
    double phys_resid = 0.0;
    std::vector<Tri> pt = extract_tris(phys, pprims, false, &phys_resid);
    bvh::AABB pbox;
    size_t surf_tris[5] = {0, 0, 0, 0, 0};
    for (auto& t : pt) {
        for (auto& v : t.v) pbox.grow(v);
        surf_tris[std::min<uint32_t>(t.mat, 4)]++;
    }
    printf("  physics: %zu groups (%zu dropped as non-solid) -> %zu tris (%.0f ms); bounds [%.0f %.0f %.0f]..[%.0f %.0f %.0f] in\n",
           pprims.size(), dropped_groups, pt.size(), now_ms() - t0, pbox.mn[0], pbox.mn[1], pbox.mn[2], pbox.mx[0], pbox.mx[1], pbox.mx[2]);
    printf("  physics: node-matrix+axis-conversion vs raw vertex residual = %.3g in (0 => file is raw Source inches)\n", phys_resid);
    printf("  physics surfaces: concrete %zu, wood %zu, metal %zu, glass %zu, clip %zu\n", surf_tris[0], surf_tris[1],
           surf_tris[2], surf_tris[3], surf_tris[4]);
    for (int k = 0; k < 3; ++k)
        if (pbox.mn[k] < -16384.f || pbox.mx[k] > 16384.f) die("physics bounds outside Source 2 world limits (+-16384 in)");
    phys.file.clear();
    phys.file.shrink_to_fit();

    // ------------------------------------------------------------ entities
    std::string vents_path = dir + "/maps/" + map + "/entities/default_ents.vents";
    std::vector<Ent> ents = parse_vents(vents_path);
    struct SpawnC { CS2Spawn s; int prio; size_t order; };
    std::vector<SpawnC> ct, tt;
    bool have_sun = false;
    for (size_t i = 0; i < ents.size(); ++i) {
        const Ent& e = ents[i];
        std::string cls = ent_str(e, "classname");
        if (cls == "info_player_counterterrorist" || cls == "info_player_terrorist") {
            if (ent_str(e, "enabled") == "false") continue;
            auto o = ent_vec(e, "origin"), a = ent_vec(e, "angles");
            if (o.size() < 3) continue;
            SpawnC s{{{(float)o[0], (float)o[1], (float)o[2]}, a.size() >= 2 ? (float)a[1] : 0.0f},
                     (int)std::lround(ent_vec(e, "priority").empty() ? 0.0 : ent_vec(e, "priority")[0]), i};
            (cls == "info_player_counterterrorist" ? ct : tt).push_back(s);
        } else if (cls == "light_environment" && !have_sun) {
            auto a = ent_vec(e, "angles");
            auto col = ent_vec(e, "color");
            auto sky = ent_vec(e, "skycolor");
            if (a.size() < 2) continue;
            double R[3][3];
            angle_matrix(a[0], a[1], 0.0, R);
            // light travels along forward(pitch,yaw); sun_dir points toward the sun.
            for (int k = 0; k < 3; ++k) hdr.sun_dir[k] = (float)-R[k][0];
            for (int k = 0; k < 3; ++k) hdr.sun_color[k] = col.size() >= 3 ? (float)(col[(size_t)k] / 255.0) : 1.0f;
            float sk[3];
            for (int k = 0; k < 3; ++k) sk[k] = sky.size() >= 3 ? (float)(sky[(size_t)k] / 255.0) : 0.6f;
            for (int k = 0; k < 3; ++k) {
                hdr.sky_top[k] = sk[k];
                hdr.sky_horizon[k] = 0.55f * sk[k] + 0.45f * hdr.sun_color[k];  // derived: hazier/brighter horizon
            }
            have_sun = true;
            printf("  light_environment: angles (%.2f, %.2f) color [%g %g %g] skycolor [%g %g %g]\n", a[0], a[1],
                   col.size() > 2 ? col[0] : -1, col.size() > 2 ? col[1] : -1, col.size() > 2 ? col[2] : -1,
                   sky.size() > 2 ? sky[0] : -1, sky.size() > 2 ? sky[1] : -1, sky.size() > 2 ? sky[2] : -1);
        }
    }
    if (!have_sun) die("no light_environment in %s", vents_path.c_str());
    if (hdr.sun_dir[2] <= 0.2f) die("sun_dir.z = %.3f <= 0.2 (sun not above horizon)", hdr.sun_dir[2]);
    if (have_gltf_sun) {
        double dot = hdr.sun_dir[0] * gltf_sun[0] + hdr.sun_dir[1] * gltf_sun[1] + hdr.sun_dir[2] * gltf_sun[2];
        double ang = std::acos(std::clamp(dot, -1.0, 1.0)) * 180.0 / M_PI;
        printf("  sun_dir (%.4f %.4f %.4f); glTF light node gives (%.4f %.4f %.4f): %.3f deg apart\n", hdr.sun_dir[0],
               hdr.sun_dir[1], hdr.sun_dir[2], gltf_sun[0], gltf_sun[1], gltf_sun[2], ang);
        if (ang > 1.0) die("sun direction disagrees between .vents and glTF light node");
    }
    t0 = now_ms();
    SkyBake sky = bake_sky(sky_path, hdr.sun_dir);
    if (sky.ok) {
        hdr.sky_w = CS2_SKY_W;
        hdr.sky_h = CS2_SKY_H;
        hdr.sky_yaw_deg = sky.yaw_deg;
    }
    printf("  sky bake %.0f ms\n", now_ms() - t0);
    auto pick = [](std::vector<SpawnC>& v, CS2Spawn* out) {
        std::stable_sort(v.begin(), v.end(), [](const SpawnC& a, const SpawnC& b) { return a.prio > b.prio; });
        uint32_t n = (uint32_t)std::min<size_t>(v.size(), CS2_MAX_SPAWNS);
        for (uint32_t i = 0; i < n; ++i) out[i] = v[i].s;
        return n;
    };
    size_t n_ct_all = ct.size(), n_t_all = tt.size();
    hdr.num_ct_spawns = pick(ct, hdr.ct_spawns);
    hdr.num_t_spawns = pick(tt, hdr.t_spawns);
    printf("  spawns: CT %u (of %zu enabled), T %u (of %zu enabled), highest priority first\n", hdr.num_ct_spawns, n_ct_all,
           hdr.num_t_spawns, n_t_all);
    if (!hdr.num_ct_spawns || !hdr.num_t_spawns) die("missing spawns");

    // Bomb sites: world.glb func_bomb_target nodes > entity hull models > measured table.
    bool sites_ok = false;
    const char* site_src = "";
    if (glb_sites.size() >= 2) {
        std::sort(glb_sites.begin(), glb_sites.end(), [](auto& a, auto& b) {
            float ax = a.second.mn[0] + a.second.mx[0], bx = b.second.mn[0] + b.second.mx[0];
            return ax != bx ? ax > bx : a.second.mn[1] + a.second.mx[1] > b.second.mn[1] + b.second.mx[1];
        });
        for (int k = 0; k < 3; ++k) {
            hdr.site_a_min[k] = glb_sites[0].second.mn[k]; hdr.site_a_max[k] = glb_sites[0].second.mx[k];
            hdr.site_b_min[k] = glb_sites[1].second.mn[k]; hdr.site_b_max[k] = glb_sites[1].second.mx[k];
        }
        sites_ok = true;
        site_src = "world.glb func_bomb_target nodes (sorted by X desc)";
    }
    if (!sites_ok) {
        bvh::AABB site[2];
        int found = 0;
        for (const Ent& e : ents) {
            if (ent_str(e, "classname") != "func_bomb_target") continue;
            std::string des = ent_str(e, "bomb_site_designation");
            int which = des == "1" ? 1 : 0;
            std::string mdl = ent_str(e, "model");
            size_t c = mdl.find("resource_name:");
            if (c != std::string::npos) mdl = mdl.substr(c + 14);
            mdl.erase(std::remove(mdl.begin(), mdl.end(), '"'), mdl.end());
            if (mdl.size() > 5 && mdl.substr(mdl.size() - 5) == ".vmdl") mdl.resize(mdl.size() - 5);
            std::string hull = dir + "/" + mdl + "_physics.glb";
            if (!file_exists(hull)) continue;
            Glb hg = load_glb(hull);
            std::vector<PrimRef> pr;
            for (size_t ni = 0; ni < hg.json["nodes"].size(); ++ni) {
                const auto& node = hg.json["nodes"][ni];
                if (!hg.reachable[ni] || !node.has("mesh")) continue;
                for (size_t pi = 0; pi < hg.json["meshes"][(size_t)node["mesh"].as_int()]["primitives"].size(); ++pi)
                    pr.push_back({(int64_t)ni, node["mesh"].as_int(), (int64_t)pi, 0, 0});
            }
            auto o = ent_vec(e, "origin"), a = ent_vec(e, "angles"), s = ent_vec(e, "scales");
            double R[3][3];
            angle_matrix(a.size() > 0 ? a[0] : 0, a.size() > 1 ? a[1] : 0, a.size() > 2 ? a[2] : 0, R);
            for (auto& t : extract_tris(hg, pr, false, nullptr))
                for (auto& v : t.v) {
                    double l[3], w[3];
                    for (int k = 0; k < 3; ++k) l[k] = v[k] * (s.size() > (size_t)k ? s[(size_t)k] : 1.0);
                    for (int r = 0; r < 3; ++r)
                        w[r] = R[r][0] * l[0] + R[r][1] * l[1] + R[r][2] * l[2] + (o.size() > (size_t)r ? o[(size_t)r] : 0.0);
                    float wf[3] = {(float)w[0], (float)w[1], (float)w[2]};
                    site[which].grow(wf);
                }
            ++found;
        }
        if (found >= 2 && site[0].valid() && site[1].valid()) {
            for (int k = 0; k < 3; ++k) {
                hdr.site_a_min[k] = site[0].mn[k]; hdr.site_a_max[k] = site[0].mx[k];
                hdr.site_b_min[k] = site[1].mn[k]; hdr.site_b_max[k] = site[1].mx[k];
            }
            sites_ok = true;
            site_src = "func_bomb_target hull models (bomb_site_designation 0=A, 1=B)";
        }
    }
    // Merge solid map entity physics hulls (func_brush, func_clip_vphysics, prop_dynamic, etc.) into pt
    {
        size_t n_ent_hulls = 0, n_ent_tris = 0;
        for (const Ent& e : ents) {
            std::string cls = ent_str(e, "classname");
            bool is_solid_cls = (cls == "func_brush" || cls == "func_clip_vphysics" ||
                                 cls == "func_wall" || cls == "func_wall_toggle" ||
                                 cls == "prop_dynamic" || cls == "func_breakable" ||
                                 cls == "func_door_rotating");
            if (!is_solid_cls) continue;
            std::string sd = lower(ent_str(e, "StartDisabled") + ent_str(e, "startdisabled"));
            if (sd == "true" || sd == "1") continue;
            std::string tn = lower(ent_str(e, "targetname"));
            if (tn.find("2v2") != std::string::npos || tn.find("retake") != std::string::npos || tn.find("blocker") != std::string::npos) continue;
            std::string sol = lower(ent_str(e, "Solidity") + ent_str(e, "solidity"));
            if (sol == "1" || sol == "never") continue;
            std::string s6 = ent_str(e, "solid");
            if (s6 == "0") continue;
            std::string mdl = ent_str(e, "model");
            size_t c = mdl.find("resource_name:");
            if (c != std::string::npos) mdl = mdl.substr(c + 14);
            mdl.erase(std::remove(mdl.begin(), mdl.end(), '"'), mdl.end());
            if (mdl.empty()) continue;
            if (mdl.size() > 5 && mdl.substr(mdl.size() - 5) == ".vmdl") mdl.resize(mdl.size() - 5);
            std::string hull = dir + "/" + mdl + "_physics.glb";
            if (!file_exists(hull)) hull = dir + "/entities_phys/" + mdl + "_physics.glb";
            if (!file_exists(hull)) continue;
            Glb hg = load_glb(hull);
            std::vector<PrimRef> pr;
            uint32_t st = (cls == "func_clip_vphysics") ? CS2_SURF_CLIP : CS2_SURF_METAL;
            uint32_t fl = (cls == "func_clip_vphysics") ? PF_PLAYERCLIP : 0u;
            for (size_t ni = 0; ni < hg.json["nodes"].size(); ++ni) {
                const auto& node = hg.json["nodes"][ni];
                if (!hg.reachable[ni] || !node.has("mesh")) continue;
                for (size_t pi = 0; pi < hg.json["meshes"][(size_t)node["mesh"].as_int()]["primitives"].size(); ++pi)
                    if (hg.json["meshes"][(size_t)node["mesh"].as_int()]["primitives"][pi]["mode"].as_int(4) == 4)
                        pr.push_back({(int64_t)ni, node["mesh"].as_int(), (int64_t)pi, st, fl});
            }
            if (pr.empty()) continue;
            auto o = ent_vec(e, "origin"), a = ent_vec(e, "angles"), s = ent_vec(e, "scales");
            double R[3][3];
            angle_matrix(a.size() > 0 ? a[0] : 0, a.size() > 1 ? a[1] : 0, a.size() > 2 ? a[2] : 0, R);
            std::vector<Tri> et = extract_tris(hg, pr, false, nullptr);
            for (Tri& t : et) {
                for (int vi = 0; vi < 3; ++vi) {
                    double l[3], w[3];
                    for (int k = 0; k < 3; ++k) l[k] = t.v[vi][k] * (s.size() > (size_t)k ? s[(size_t)k] : 1.0);
                    for (int r = 0; r < 3; ++r)
                        w[r] = R[r][0] * l[0] + R[r][1] * l[1] + R[r][2] * l[2] + (o.size() > (size_t)r ? o[(size_t)r] : 0.0);
                    for (int k = 0; k < 3; ++k) t.v[vi][k] = (float)w[k];
                    pbox.grow(t.v[vi]);
                }
                pt.push_back(t);
                ++n_ent_tris;
            }
            ++n_ent_hulls;
        }
        if (n_ent_hulls > 0)
            printf("  entity physics hulls: merged %zu entities -> +%zu tris (total phys %zu)\n", n_ent_hulls, n_ent_tris, pt.size());
    }

    if (!sites_ok) {
        for (const SiteBox& sb : kKnownSites) {
            if (map != sb.map) continue;
            memcpy(hdr.site_a_min, sb.a_min, 12); memcpy(hdr.site_a_max, sb.a_max, 12);
            memcpy(hdr.site_b_min, sb.b_min, 12); memcpy(hdr.site_b_max, sb.b_max, 12);
            sites_ok = true;
            site_src = "built-in measured table (fallback)";
        }
    }
    if (!sites_ok) die("no bomb site bounds for %s", map.c_str());
    printf("  site A [%.0f %.0f %.0f]..[%.0f %.0f %.0f]  site B [%.0f %.0f %.0f]..[%.0f %.0f %.0f]  (%s)\n", hdr.site_a_min[0],
           hdr.site_a_min[1], hdr.site_a_min[2], hdr.site_a_max[0], hdr.site_a_max[1], hdr.site_a_max[2], hdr.site_b_min[0],
           hdr.site_b_min[1], hdr.site_b_min[2], hdr.site_b_max[0], hdr.site_b_max[1], hdr.site_b_max[2], site_src);

    // ------------------------------------------------------------ nav mesh
    NavBuild nb = build_nav(v2dir + "/navs/maps/" + map + ".nav");
    const uint32_t NA = (uint32_t)nb.areas.size();
    hdr.num_nav_areas = NA;
    hdr.nav_grid_res = CS2_NAV_GRID_RES;
    for (int d = 0; d < 2; ++d) { hdr.nav_grid_min[d] = nb.gmin[d]; hdr.nav_grid_max[d] = nb.gmax[d]; }
    {
        // Bomb-site areas: nearest walkable area to the site box center at floor level.
        float pa[3] = {0.5f * (hdr.site_a_min[0] + hdr.site_a_max[0]), 0.5f * (hdr.site_a_min[1] + hdr.site_a_max[1]), hdr.site_a_min[2]};
        float pb[3] = {0.5f * (hdr.site_b_min[0] + hdr.site_b_max[0]), 0.5f * (hdr.site_b_min[1] + hdr.site_b_max[1]), hdr.site_b_min[2]};
        int a = nav_find(nb, pa), b = nav_find(nb, pb);
        if (a < 0 || b < 0) die("no nav area near a bomb site");
        hdr.site_a_nav = (uint16_t)a;
        hdr.site_b_nav = (uint16_t)b;
        printf("  nav: site A -> area %d center (%.0f %.0f %.0f), site B -> area %d center (%.0f %.0f %.0f)\n", a,
               nb.areas[(size_t)a].center[0], nb.areas[(size_t)a].center[1], nb.areas[(size_t)a].center[2], b,
               nb.areas[(size_t)b].center[0], nb.areas[(size_t)b].center[1], nb.areas[(size_t)b].center[2]);
        // Reachability over the GPU next-hop table: CT<->T spawn pairs and spawn->site.
        std::vector<int> cta, ta;
        for (uint32_t i = 0; i < hdr.num_ct_spawns; ++i) cta.push_back(nav_find(nb, hdr.ct_spawns[i].pos));
        for (uint32_t i = 0; i < hdr.num_t_spawns; ++i) ta.push_back(nav_find(nb, hdr.t_spawns[i].pos));
        size_t ok = 0, tot = 0;
        int max_hops = 0;
        auto chk = [&](int s, int t) { int h = 0; bool r = s >= 0 && t >= 0 && nav_path(nb, s, t, &h); ok += r; ++tot; if (r) max_hops = std::max(max_hops, h); };
        for (int c : cta) for (int t : ta) { chk(c, t); chk(t, c); }
        for (int s : cta) { chk(s, a); chk(s, b); }
        for (int s : ta) { chk(s, a); chk(s, b); }
        printf("  nav: %zu / %zu spawn<->spawn and spawn->site paths reachable via next_hop (%.2f%%), longest %d hops\n", ok, tot,
               100.0 * ok / std::max<size_t>(tot, 1), max_hops);
        if (ok * 100 < tot * 95) die("nav connectivity below 95%%");
    }

    // ------------------------------------------------------------ BVHs
    std::vector<CS2BVHNode> pnodes, vnodes;
    std::vector<uint32_t> porder, vorder;
    bvh::Stats pst, vst;
    build_bvh(pt.size(), [&](size_t i, int c) { return pt[i].v[c]; }, pnodes, porder, pst);
    print_bvh("phys", pt.size(), pst);
    build_bvh(vt.size(), [&](size_t i, int c) { return vt[i].v[c]; }, vnodes, vorder, vst);
    print_bvh("vis", vt.size(), vst);

    // Reorder primitives to BVH leaf order and pack into file structs.
    std::vector<CS2PhysTri> ptris(pt.size());
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < pt.size(); ++i) {
        const Tri& t = pt[porder[i]];
        CS2PhysTri& o = ptris[i];
        memset(&o, 0, sizeof o);
        double area;
        float n[3] = {0, 0, 1};
        geom_normal(t.v, n, &area);
        for (int k = 0; k < 3; ++k) {
            o.v0[k] = t.v[0][k];
            o.e1[k] = t.v[1][k] - t.v[0][k];
            o.e2[k] = t.v[2][k] - t.v[0][k];
            o.normal[k] = n[k];
        }
        o.surf_type = t.mat;
        memcpy(&o.pad1, &t.flags, 4);
        o.area = (float)area;
    }
    std::vector<CS2TriGeom> vtris(vt.size());
    std::vector<CS2VisTriAttr> vattrs(vt.size());
    std::vector<uint8_t> vlmsrc(vt.size(), 0);  // bake-time receipt only: which TEXCOORD set fed the lightmap UV
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < vt.size(); ++i) {
        const Tri& t = vt[vorder[i]];
        CS2TriGeom& g = vtris[i];
        CS2VisTriAttr& a = vattrs[i];
        memset(&g, 0, sizeof g);
        memset(&a, 0, sizeof a);
        for (int k = 0; k < 3; ++k) {
            g.v0[k] = t.v[0][k];
            g.e1[k] = t.v[1][k] - t.v[0][k];
            g.e2[k] = t.v[2][k] - t.v[0][k];
            a.normal[k] = t.n[k];
        }
        a.mat_id = t.mat;
        memcpy(a.uv0, t.uv[0], 8);
        memcpy(a.uv1, t.uv[1], 8);
        memcpy(a.uv2, t.uv[2], 8);
        a.color_rgba8 = t.color;
        a.flags = t.flags;
        a.pad0 = (uint32_t)t.blend_w[0] | ((uint32_t)t.blend_w[1] << 8) | ((uint32_t)t.blend_w[2] << 16);
        if (t.has_lm) {
            memcpy(a.lmuv0, t.lmuv[0], 8);
            memcpy(a.lmuv1, t.lmuv[1], 8);
            memcpy(a.lmuv2, t.lmuv[2], 8);
            a.flags |= CS2_TRI_HAS_LM;
            vlmsrc[i] = t.lm_src;
        }
    }
    {
        // Lightmap orientation, ray-verified: for sun-facing lightmapped surfaces, cast a ray
        // from the centroid toward the sun through the physics BVH and compare "unoccluded"
        // with the baked sun mask, reading row v (as stored) and row 1-v (flipped).
        // Valve's direct_light_shadows R channel is shadow AMOUNT: 255 = sun occluded,
        // 0 = sun visible (down-facing ceilings average ~241). So "lit" == (R < 128).
        // Only sun-facing (N.L > 0.3) texels are compared.
        double t1 = now_ms();
        const size_t stride = std::max<size_t>(1, vtris.size() / 400000);
        size_t tested = 0, agree = 0, agree_flip = 0, lit_rays = 0, t_src2 = 0, a_src2 = 0;
#pragma omp parallel for schedule(dynamic, 1024) reduction(+ : tested, agree, agree_flip, lit_rays, t_src2, a_src2)
        for (size_t i = 0; i < vtris.size(); i += stride) {
            const CS2VisTriAttr& a = vattrs[i];
            if (!(a.flags & CS2_TRI_HAS_LM) || (a.flags & CS2_TRI_ALPHA_BLEND)) continue;
            float nl = a.normal[0] * hdr.sun_dir[0] + a.normal[1] * hdr.sun_dir[1] + a.normal[2] * hdr.sun_dir[2];
            if (nl < 0.3f) continue;
            const CS2TriGeom& g = vtris[i];
            float o[3];
            for (int k = 0; k < 3; ++k) o[k] = g.v0[k] + (g.e1[k] + g.e2[k]) / 3.0f + 1.0f * a.normal[k];
            bool lit = !phys_occluded(pnodes, ptris, o, hdr.sun_dir, 30000.0f);
            float u = (a.lmuv0[0] + a.lmuv1[0] + a.lmuv2[0]) / 3.0f, v = (a.lmuv0[1] + a.lmuv1[1] + a.lmuv2[1]) / 3.0f;
            bool s0 = LM.shd[lm_texel(LM, u, v) * 4] < 128, s1 = LM.shd[lm_texel(LM, u, 1.0f - v) * 4] < 128;
            ++tested;
            lit_rays += lit;
            agree += s0 == lit;
            agree_flip += s1 == lit;
            if (vlmsrc[i] == 2) { ++t_src2; a_src2 += s0 == lit; }
        }
        double a0 = 100.0 * agree / std::max<size_t>(tested, 1), a1 = 100.0 * agree_flip / std::max<size_t>(tested, 1);
        printf("  lightmap orientation (sun-ray vs baked shadow R on %zu sun-facing lightmapped tris, %.1f%% ray-lit): "
               "agreement %.2f%% as stored (row = v) vs %.2f%% flipped (row = 1-v); by UV set: TEXCOORD_1 %.2f%% of %zu, "
               "TEXCOORD_2 %.2f%% of %zu (%.0f ms)\n",
               tested, 100.0 * lit_rays / std::max<size_t>(tested, 1), a0, a1,
               100.0 * (agree - a_src2) / std::max<size_t>(tested - t_src2, 1), tested - t_src2,
               100.0 * a_src2 / std::max<size_t>(t_src2, 1), t_src2, now_ms() - t1);
        if (!((a0 > 60.0 && a0 > a1 + 8.0) || (a0 > 85.0 && a0 >= a1))) die("lightmap orientation check failed: as-stored lightmap UVs do not match the shadow map");
    }
    pt.clear(); pt.shrink_to_fit();
    vt.clear(); vt.shrink_to_fit();

    std::vector<uint8_t> texdata((size_t)layer_img.size() * S * S * 4);
    for (size_t l = 0; l < layer_img.size(); ++l)
        memcpy(&texdata[l * (size_t)S * S * 4], imgs[(size_t)layer_img[l]].rgba.data(), (size_t)S * S * 4);

    bvh::AABB wbox = pbox;
    wbox.grow(vbox);
    for (int k = 0; k < 3; ++k) { hdr.world_min[k] = wbox.mn[k]; hdr.world_max[k] = wbox.mx[k]; }
    printf("  visual bounds [%.0f %.0f %.0f]..[%.0f %.0f %.0f] in\n", vbox.mn[0], vbox.mn[1], vbox.mn[2], vbox.mx[0],
           vbox.mx[1], vbox.mx[2]);

    hdr.num_phys_nodes = (uint32_t)pnodes.size();
    hdr.num_phys_tris = (uint32_t)ptris.size();
    hdr.num_vis_nodes = (uint32_t)vnodes.size();
    hdr.num_vis_tris = (uint32_t)vtris.size();
    hdr.num_materials = (uint32_t)materials.size();
    hdr.num_textures = (uint32_t)layer_img.size();

    t0 = now_ms();
    write_sections(out_path, hdr,
                   {{pnodes.data(), pnodes.size() * sizeof(CS2BVHNode), &hdr.off_phys_nodes},
                    {ptris.data(), ptris.size() * sizeof(CS2PhysTri), &hdr.off_phys_tris},
                    {vnodes.data(), vnodes.size() * sizeof(CS2BVHNode), &hdr.off_vis_nodes},
                    {vtris.data(), vtris.size() * sizeof(CS2TriGeom), &hdr.off_vis_tris},
                    {vattrs.data(), vattrs.size() * sizeof(CS2VisTriAttr), &hdr.off_vis_attrs},
                    {materials.data(), materials.size() * sizeof(CS2Material), &hdr.off_materials},
                    {texdata.data(), texdata.size(), &hdr.off_textures},
                    {LM.irr.data(), LM.irr.size() * sizeof(uint16_t), &hdr.off_lm_irradiance},
                    {LM.shd.data(), LM.shd.size(), &hdr.off_lm_shadows},
                    {nb.areas.data(), nb.areas.size() * sizeof(CS2NavArea), &hdr.off_nav_areas},
                    {nb.next_hop.data(), nb.next_hop.size() * sizeof(uint16_t), &hdr.off_nav_next_hop},
                    {nb.grid.data(), nb.grid.size() * sizeof(int16_t), &hdr.off_nav_grid},
                    {pbrdata.data(), pbrdata.size(), &hdr.off_pbr_textures},
                    {sky.rgba16f.data(), sky.rgba16f.size() * sizeof(uint16_t), &hdr.off_sky}});
    // Human-readable sidecar: compact material id -> glTF material / shader / texture.
    if (FILE* mf = fopen((out_path + ".materials.txt").c_str(), "w")) {
        fprintf(mf, "# mat_id\ttex_layer\tflags\tgltf_index\tname\tshader\talphaMode\ttexture_uri\tpbr_layer\troughness\tmetallic\n");
        for (size_t m = 0; m <= n_gmat; ++m) {
            if (mat_out[m] < 0) continue;
            const CS2Material& cm = materials[(size_t)mat_out[m]];
            const auto& mat = J["materials"][m];
            fprintf(mf, "%d\t%d\t%u\t%zd\t%s\t%s\t%s\t%s\t%d\t%.2f\t%.2f\n", mat_out[m], cm.tex_layer, cm.flags,
                    m < n_gmat ? (ssize_t)m : (ssize_t)-1, m < n_gmat ? mat["name"].as_str().c_str() : "(default)",
                    mat["extras"]["vmat"]["ShaderName"].as_str().c_str(), mat["alphaMode"].as_str().c_str(), muri[m].c_str(),
                    cm.pbr_layer, cm.roughness, cm.metallic);
        }
        fclose(mf);
    }
    struct stat st;
    stat(out_path.c_str(), &st);
    printf("  wrote %s: %.1f MB (%u textures = %.1f MB, lightmaps %.1f MB, nav %u areas + next-hop %.1f MB) in %.0f ms\n",
           out_path.c_str(), st.st_size / 1048576.0, hdr.num_textures, texdata.size() / 1048576.0,
           (LM.irr.size() * 2 + LM.shd.size()) / 1048576.0, NA, nb.next_hop.size() * 2 / 1048576.0, now_ms() - t0);
    printf("cs2_bake %s done in %.2f s\n", map.c_str(), (now_ms() - t_start) / 1e3);
    return 0;
}
