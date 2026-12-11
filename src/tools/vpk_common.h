// Shared glTF / texture / BVH / file-writer helpers for cs2_bake (maps) and
// cs2_bake_models (characters + weapons). Header-only, one TU per binary.
//
// Coordinate pipeline: full node hierarchy (and skin) transform in double
// precision, then glTF Y-up meters -> Source 2 Z-up inches via
//   sx = gz/0.0254, sy = gx/0.0254, sz = gy/0.0254   (det = +1 cyclic rotation)
#pragma once
#include <omp.h>
#include <sys/stat.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "tools/bvh.h"
#include "engine/types.h"
#include "tools/json.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_TGA
#include "stb_image.h"
#pragma GCC diagnostic pop

static_assert(sizeof(CS2BVHNode) == 32, "CS2BVHNode layout");
static_assert(sizeof(CS2TriGeom) == 48, "CS2TriGeom layout");
static_assert(sizeof(CS2PhysTri) == 64, "CS2PhysTri layout");
static_assert(sizeof(CS2VisTriAttr) == 80, "CS2VisTriAttr layout");
static_assert(sizeof(CS2Material) == 64, "CS2Material layout (.cs2map v3 / .cs2mdl v5)");
static_assert(CS2_NUM_MODELS == 492, "CS2_NUM_MODELS (.cs2mdl v7)");
static_assert(sizeof(CS2MapHeader) % 8 == 0, "CS2MapHeader alignment");
static_assert(sizeof(CS2NavArea) == 32, "CS2NavArea layout");
static_assert(sizeof(CS2ModelDesc) == 96, "CS2ModelDesc layout (.cs2mdl v3)");

namespace bk {

inline const char*& tool_name() { static const char* n = "cs2_bake"; return n; }
inline double now_ms() { return omp_get_wtime() * 1e3; }

[[noreturn]] inline void die(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "%s: error: ", tool_name());
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    exit(1);
}

inline std::string lower(std::string s) {
    for (auto& c : s) c = (char)tolower((unsigned char)c);
    return s;
}
inline bool contains_any(const std::string& lower_s, const std::vector<const char*>& kws) {
    for (const char* k : kws)
        if (lower_s.find(k) != std::string::npos) return true;
    return false;
}
inline bool file_exists(const std::string& p) {
    struct stat st;
    return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}
inline std::vector<uint8_t> read_file(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) die("cannot open %s", path.c_str());
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf((size_t)n);
    if (n > 0 && fread(buf.data(), 1, (size_t)n, f) != (size_t)n) die("short read %s", path.c_str());
    fclose(f);
    return buf;
}
inline std::string uri_decode(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size() && isxdigit((unsigned char)s[i + 1]) && isxdigit((unsigned char)s[i + 2])) {
            o += (char)strtol(s.substr(i + 1, 2).c_str(), nullptr, 16);
            i += 2;
        } else {
            o += s[i];
        }
    }
    return o;
}

// ---------------------------------------------------------------- math (double)
struct M4 {
    double m[16];  // column-major, m[col*4 + row]
    static M4 identity() {
        M4 r{};
        r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0;
        return r;
    }
    double operator()(int row, int col) const { return m[col * 4 + row]; }
};
inline M4 mul(const M4& a, const M4& b) {
    M4 r{};
    for (int c = 0; c < 4; ++c)
        for (int rr = 0; rr < 4; ++rr) {
            double s = 0;
            for (int k = 0; k < 4; ++k) s += a(rr, k) * b(k, c);
            r.m[c * 4 + rr] = s;
        }
    return r;
}
inline void xform_point(const M4& a, const double p[3], double o[3]) {
    for (int r = 0; r < 3; ++r) o[r] = a(r, 0) * p[0] + a(r, 1) * p[1] + a(r, 2) * p[2] + a(r, 3);
}
// Inverse-transpose of the upper 3x3 (normal matrix). Returns false if singular.
inline bool normal_matrix(const M4& a, double n[9]) {
    double A[3][3];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) A[r][c] = a(r, c);
    double cof[3][3];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) {
            int r1 = (r + 1) % 3, r2 = (r + 2) % 3, c1 = (c + 1) % 3, c2 = (c + 2) % 3;
            cof[r][c] = A[r1][c1] * A[r2][c2] - A[r1][c2] * A[r2][c1];
        }
    double det = A[0][0] * cof[0][0] + A[0][1] * cof[0][1] + A[0][2] * cof[0][2];
    if (std::fabs(det) < 1e-30) return false;
    // inv(A)^T = cof(A) / det
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) n[r * 3 + c] = cof[r][c] / det;
    return true;
}
inline void xform_normal(const double n9[9], const double v[3], double o[3]) {
    for (int r = 0; r < 3; ++r) o[r] = n9[r * 3 + 0] * v[0] + n9[r * 3 + 1] * v[1] + n9[r * 3 + 2] * v[2];
}
// Affine inverse (upper 3x3 general, last row assumed 0 0 0 1).
inline M4 inv_affine(const M4& a) {
    double n9[9];
    if (!normal_matrix(a, n9)) die("singular affine matrix");
    M4 r = M4::identity();  // inv(A) = transpose(inv(A)^T)
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 3; ++col) r.m[col * 4 + row] = n9[col * 3 + row];
    for (int row = 0; row < 3; ++row)
        r.m[12 + row] = -(r(row, 0) * a(0, 3) + r(row, 1) * a(1, 3) + r(row, 2) * a(2, 3));
    return r;
}
inline M4 trs_matrix(const double t[3], const double q_in[4], const double s[3]) {
    double q[4] = {q_in[0], q_in[1], q_in[2], q_in[3]};
    double qn = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (qn > 0) for (double& v : q) v /= qn;
    const double x = q[0], y = q[1], z = q[2], w = q[3];
    const double R[3][3] = {{1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)},
                            {2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)},
                            {2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)}};
    M4 r = M4::identity();  // T * R * S
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) r.m[col * 4 + row] = R[row][col] * s[col];
        r.m[12 + row] = t[row];
    }
    return r;
}
// glTF node rest pose: TRS (animatable) or a fixed matrix.
struct NodeTRS {
    double t[3] = {0, 0, 0}, q[4] = {0, 0, 0, 1}, s[3] = {1, 1, 1};
    bool has_matrix = false;
    M4 mat = M4::identity();
};
inline NodeTRS node_trs(const mj::Value& node) {
    NodeTRS n;
    if (node.has("matrix")) {
        const auto& a = node["matrix"];
        if (a.size() != 16) die("node matrix must have 16 entries");
        n.has_matrix = true;
        for (int i = 0; i < 16; ++i) n.mat.m[i] = a[i].as_num();
        return n;
    }
    if (node.has("translation")) for (int i = 0; i < 3; ++i) n.t[i] = node["translation"][i].as_num();
    if (node.has("rotation")) for (int i = 0; i < 4; ++i) n.q[i] = node["rotation"][i].as_num();
    if (node.has("scale")) for (int i = 0; i < 3; ++i) n.s[i] = node["scale"][i].as_num(1.0);
    return n;
}
inline M4 trs_local(const NodeTRS& n) { return n.has_matrix ? n.mat : trs_matrix(n.t, n.q, n.s); }
inline M4 node_local(const mj::Value& node) { return trs_local(node_trs(node)); }
// glTF Y-up meters -> Source 2 Z-up inches (cyclic, det=+1)
constexpr double kInPerM = 1.0 / 0.0254;
inline void gltf_to_src_pos(const double g[3], float o[3]) {
    o[0] = (float)(g[2] * kInPerM);
    o[1] = (float)(g[0] * kInPerM);
    o[2] = (float)(g[1] * kInPerM);
}
inline void gltf_to_src_dir(const double g[3], float o[3]) {
    double l = std::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
    if (l < 1e-30) { o[0] = o[1] = 0; o[2] = 1; return; }
    o[0] = (float)(g[2] / l);
    o[1] = (float)(g[0] / l);
    o[2] = (float)(g[1] / l);
}

// ---------------------------------------------------------------- GLB
struct Glb {
    std::vector<uint8_t> file;
    mj::Value json;
    const uint8_t* bin = nullptr;
    size_t bin_size = 0;
    std::vector<M4> world;          // world matrix per node (identity if unreachable); CURRENT pose
    std::vector<uint8_t> reachable; // node reachable from the active scene
    std::vector<NodeTRS> rest;      // per-node default (bind) TRS
    std::vector<int64_t> roots;     // active scene root nodes
};

// world[] = forward kinematics of the given per-node local matrices (double precision).
inline void recompute_world(Glb& g, const std::vector<M4>& local) {
    const auto& nodes = g.json["nodes"];
    g.world.assign(nodes.size(), M4::identity());
    g.reachable.assign(nodes.size(), 0);
    std::vector<std::pair<int64_t, M4>> stack;
    for (int64_t r : g.roots) stack.push_back({r, M4::identity()});
    while (!stack.empty()) {
        auto [ni, parent] = stack.back();
        stack.pop_back();
        if (ni < 0 || (size_t)ni >= nodes.size()) die("bad node index");
        if (g.reachable[(size_t)ni]) die("node graph is not a tree");
        g.reachable[(size_t)ni] = 1;
        M4 w = mul(parent, local[(size_t)ni]);
        g.world[(size_t)ni] = w;
        for (const auto& c : nodes[(size_t)ni]["children"].arr) stack.push_back({c.as_int(), w});
    }
}
inline void pose_rest(Glb& g) {
    std::vector<M4> local(g.rest.size());
    for (size_t i = 0; i < g.rest.size(); ++i) local[i] = trs_local(g.rest[i]);
    recompute_world(g, local);
}

inline Glb load_glb(const std::string& path) {
    Glb g;
    g.file = read_file(path);
    const uint8_t* d = g.file.data();
    const size_t n = g.file.size();
    auto u32 = [&](size_t o) { uint32_t v; memcpy(&v, d + o, 4); return v; };
    if (n < 20 || u32(0) != 0x46546C67u) die("%s: not a GLB", path.c_str());
    if (u32(4) != 2) die("%s: GLB version %u unsupported", path.c_str(), u32(4));
    size_t off = 12;
    bool have_json = false;
    while (off + 8 <= n) {
        uint32_t len = u32(off), type = u32(off + 4);
        if (off + 8 + len > n) die("%s: truncated chunk", path.c_str());
        if (type == 0x4E4F534Au) {
            g.json = mj::parse((const char*)d + off + 8, len);
            have_json = true;
        } else if (type == 0x004E4942u && !g.bin) {
            g.bin = d + off + 8;
            g.bin_size = len;
        }
        off += 8 + ((len + 3u) & ~3u);
    }
    if (!have_json) die("%s: no JSON chunk", path.c_str());
    if (g.json["buffers"].size() > 1) die("%s: multiple buffers unsupported", path.c_str());

    // World matrices via scene traversal (rest pose).
    const auto& nodes = g.json["nodes"];
    const auto& scenes = g.json["scenes"];
    int64_t sc = g.json["scene"].as_int(0);
    if (scenes.size() > 0) {
        for (const auto& r : scenes[(size_t)sc]["nodes"].arr) g.roots.push_back(r.as_int());
    } else {
        for (size_t i = 0; i < nodes.size(); ++i) g.roots.push_back((int64_t)i);
    }
    g.rest.resize(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i) g.rest[i] = node_trs(nodes[i]);
    pose_rest(g);
    return g;
}

inline int64_t find_node(const Glb& g, const std::string& name) {
    const auto& nodes = g.json["nodes"];
    for (size_t i = 0; i < nodes.size(); ++i)
        if (nodes[i]["name"].as_str() == name) return (int64_t)i;
    return -1;
}
// Node `name` inside the subtree rooted at `root` (-1 if absent).
inline int64_t find_node_under(const Glb& g, int64_t root, const std::string& name) {
    const auto& nodes = g.json["nodes"];
    std::vector<int64_t> st{root};
    while (!st.empty()) {
        int64_t n = st.back();
        st.pop_back();
        if (nodes[(size_t)n]["name"].as_str() == name) return n;
        for (const auto& c : nodes[(size_t)n]["children"].arr) st.push_back(c.as_int());
    }
    return -1;
}

struct Accessor {
    const uint8_t* base = nullptr;
    size_t stride = 0, count = 0;
    int ctype = 5126, ncomp = 1, csize = 4;
    bool norm = false;

    double get(size_t i, int c) const {
        if (!base || c >= ncomp) return 0.0;
        const uint8_t* p = base + i * stride + (size_t)c * (size_t)csize;
        switch (ctype) {
            case 5126: { float v; memcpy(&v, p, 4); return v; }
            case 5121: return norm ? *p / 255.0 : *p;
            case 5120: { int8_t v = (int8_t)*p; return norm ? std::max(v / 127.0, -1.0) : v; }
            case 5123: { uint16_t v; memcpy(&v, p, 2); return norm ? v / 65535.0 : v; }
            case 5122: { int16_t v; memcpy(&v, p, 2); return norm ? std::max(v / 32767.0, -1.0) : v; }
            case 5125: { uint32_t v; memcpy(&v, p, 4); return v; }
        }
        return 0.0;
    }
    uint32_t get_u(size_t i, int c = 0) const { return (uint32_t)get(i, c); }
};

inline Accessor accessor(const Glb& g, int64_t idx) {
    Accessor a;
    const auto& acc = g.json["accessors"][(size_t)idx];
    if (acc.is_null()) die("bad accessor %lld", (long long)idx);
    if (acc.has("sparse")) die("sparse accessors unsupported");
    a.ctype = (int)acc["componentType"].as_int();
    a.count = (size_t)acc["count"].as_int(0);
    a.norm = acc["normalized"].type == mj::Value::Bool && acc["normalized"].b;
    const std::string& t = acc["type"].as_str();
    a.ncomp = t == "SCALAR" ? 1 : t == "VEC2" ? 2 : t == "VEC3" ? 3 : t == "VEC4" ? 4 : t == "MAT4" ? 16 : t == "MAT3" ? 9 : 4;
    a.csize = (a.ctype == 5120 || a.ctype == 5121) ? 1 : (a.ctype == 5122 || a.ctype == 5123) ? 2 : 4;
    if (!acc.has("bufferView")) return a;  // all zeros
    const auto& bv = g.json["bufferViews"][(size_t)acc["bufferView"].as_int()];
    size_t off = (size_t)bv["byteOffset"].as_int(0) + (size_t)acc["byteOffset"].as_int(0);
    size_t elem = (size_t)a.ncomp * (size_t)a.csize;
    a.stride = bv.has("byteStride") ? (size_t)bv["byteStride"].as_int() : elem;
    if (a.count && off + a.stride * (a.count - 1) + elem > g.bin_size) die("accessor %lld out of range", (long long)idx);
    a.base = g.bin + off;
    return a;
}

// ---------------------------------------------------------------- animation
inline int64_t find_animation(const Glb& g, const std::string& name) {
    const auto& anims = g.json["animations"];
    for (size_t i = 0; i < anims.size(); ++i)
        if (anims[i]["name"].as_str() == name) return (int64_t)i;
    return -1;
}
// Clip duration = max sampler input time.
inline double animation_duration(const Glb& g, int64_t ai) {
    const auto& an = g.json["animations"][(size_t)ai];
    double d = 0.0;
    for (const auto& s : an["samplers"].arr) {
        Accessor in = accessor(g, s["input"].as_int());
        if (in.count) d = std::max(d, in.get(in.count - 1, 0));
    }
    return d;
}
// Pose g at time t of animation ai: rest TRS, then each channel sampled (LINEAR lerp for
// translation/scale, normalized shortest-path slerp for rotation, STEP holds, CUBICSPLINE uses
// the keyframe values linearly), time clamped to the clip range; world[] recomputed in double.
inline void pose_animation(Glb& g, int64_t ai, double t) {
    std::vector<NodeTRS> cur = g.rest;
    const auto& an = g.json["animations"][(size_t)ai];
    const auto& samplers = an["samplers"];
    for (const auto& ch : an["channels"].arr) {
        const auto& tgt = ch["target"];
        if (!tgt.has("node")) continue;
        const size_t ni = (size_t)tgt["node"].as_int();
        if (ni >= cur.size() || cur[ni].has_matrix) continue;
        const std::string& path = tgt["path"].as_str();
        const int nc = path == "rotation" ? 4 : (path == "translation" || path == "scale") ? 3 : 0;
        if (!nc) continue;  // morph weights unsupported (none in Valve exports)
        const auto& smp = samplers[(size_t)ch["sampler"].as_int()];
        const std::string& interp = smp["interpolation"].as_str();
        const bool cubic = interp == "CUBICSPLINE", step = interp == "STEP";
        Accessor in = accessor(g, smp["input"].as_int()), out = accessor(g, smp["output"].as_int());
        if (!in.count) continue;
        auto val = [&](size_t k, int c) { return out.get(cubic ? 3 * k + 1 : k, c); };
        size_t k0 = 0, k1 = 0;
        double u = 0.0;
        if (t <= in.get(0, 0)) {
            k0 = k1 = 0;
        } else if (t >= in.get(in.count - 1, 0)) {
            k0 = k1 = in.count - 1;
        } else {
            size_t lo = 0, hi = in.count - 1;  // in[lo] <= t < in[hi]
            while (hi - lo > 1) {
                size_t mid = (lo + hi) / 2;
                if (in.get(mid, 0) <= t) lo = mid; else hi = mid;
            }
            k0 = lo; k1 = hi;
            double t0 = in.get(k0, 0), t1 = in.get(k1, 0);
            u = step ? 0.0 : (t1 > t0 ? (t - t0) / (t1 - t0) : 0.0);
        }
        double a[4], b[4], r[4];
        for (int c = 0; c < nc; ++c) { a[c] = val(k0, c); b[c] = val(k1, c); }
        if (nc == 4) {
            double na = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3]);
            double nb = std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2] + b[3] * b[3]);
            for (int c = 0; c < 4; ++c) { a[c] /= (na > 0 ? na : 1); b[c] /= (nb > 0 ? nb : 1); }
            double d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
            if (d < 0) { d = -d; for (double& v : b) v = -v; }  // shortest path
            double wa, wb;
            if (d > 0.9995) { wa = 1 - u; wb = u; }
            else {
                double th = std::acos(std::min(d, 1.0)), s = std::sin(th);
                wa = std::sin((1 - u) * th) / s; wb = std::sin(u * th) / s;
            }
            double n = 0;
            for (int c = 0; c < 4; ++c) { r[c] = wa * a[c] + wb * b[c]; n += r[c] * r[c]; }
            n = std::sqrt(n);
            for (int c = 0; c < 4; ++c) cur[ni].q[c] = r[c] / (n > 0 ? n : 1);
        } else {
            double* dst = path == "translation" ? cur[ni].t : cur[ni].s;
            for (int c = 0; c < 3; ++c) dst[c] = a[c] + (b[c] - a[c]) * u;
        }
    }
    std::vector<M4> local(cur.size());
    for (size_t i = 0; i < cur.size(); ++i) local[i] = trs_local(cur[i]);
    recompute_world(g, local);
}

// Bone frame of a glTF joint/world matrix A in Source 2: a point with bone-local coordinates
// (x, y, z) in inches (Valve bones: +X forward/barrel, +Z up) maps to org + fwd*x + left*y + up*z.
inline void src_frame(const M4& A, float org[3], float fwd[3], float left[3], float up[3]) {
    double o[3] = {A(0, 3), A(1, 3), A(2, 3)};
    gltf_to_src_pos(o, org);
    double c0[3] = {A(0, 0), A(1, 0), A(2, 0)}, c1[3] = {A(0, 1), A(1, 1), A(2, 1)}, c2[3] = {A(0, 2), A(1, 2), A(2, 2)};
    gltf_to_src_dir(c0, fwd);
    gltf_to_src_dir(c1, left);
    gltf_to_src_dir(c2, up);
}
// glTF matrix P^T (inverse of the glTF -> Source 2 permutation): extract_tris(M_extra = P^T * X)
// outputs the raw coordinates of X*v (in inches) instead of permuting them into Source 2 axes.
inline M4 src_unpermute() {
    M4 r{};
    r.m[15] = 1.0;
    // (P^T u) = (u_y, u_z, u_x): row0 col1, row1 col2, row2 col0
    r.m[1 * 4 + 0] = 1.0;
    r.m[2 * 4 + 1] = 1.0;
    r.m[0 * 4 + 2] = 1.0;
    return r;
}

// ---------------------------------------------------------------- triangle soup
struct Tri {
    float v[3][3];
    float n[3];       // unit normal (averaged vertex normal or geometric)
    float uv[3][2];
    float lmuv[3][2] = {{0, 0}, {0, 0}, {0, 0}};  // Valve lightmap UV, if has_lm
    bool has_lm = false;
    uint8_t lm_src = 0;  // glTF TEXCOORD_<n> the lightmap UV came from (1 or 2), 0 = none
    uint32_t color = 0xFFFFFFFFu;
    uint32_t mat = 0;     // compact material id (visual) / surface type (physics)
    uint32_t flags = 0;   // tri flags (visual) / collision flags (physics)
    uint8_t blend_w[3] = {0, 0, 0};  // Layer 2 terrain blend weight per vertex [0..255] from _TEXCOORD_4.x
    bool valid = false;
};

inline bool geom_normal(const float v[3][3], float n[3], double* area) {
    double e1[3], e2[3], c[3];
    for (int k = 0; k < 3; ++k) { e1[k] = (double)v[1][k] - v[0][k]; e2[k] = (double)v[2][k] - v[0][k]; }
    c[0] = e1[1] * e2[2] - e1[2] * e2[1];
    c[1] = e1[2] * e2[0] - e1[0] * e2[2];
    c[2] = e1[0] * e2[1] - e1[1] * e2[0];
    double l = std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
    if (area) *area = 0.5 * l;
    if (!(l > 1e-9)) return false;  // also rejects NaN
    for (int k = 0; k < 3; ++k) n[k] = (float)(c[k] / l);
    return true;
}

struct PrimRef {
    int64_t node, mesh, prim;
    uint32_t mat;    // output material id / surface type
    uint32_t flags;  // per-tri flags to stamp
    size_t first = 0, count = 0;
};

// Expand primitives into world-space Source-2 triangles (parallel over prims).
// Returns the max |composite - raw| position residual (only meaningful for physics).
// Skinned primitives use the CURRENT g.world of each joint times its inverse bind matrix, so
// posing g (pose_animation / editing g.world) before the call skins the mesh. M_extra (glTF
// space) is applied after the node/skin transform, before glTF -> Source 2.
inline std::vector<Tri> extract_tris(const Glb& g, std::vector<PrimRef>& prims, bool want_attrs, double* raw_residual,
                                     const M4* M_extra = nullptr) {
    size_t total = 0;
    for (auto& p : prims) {
        const auto& pr = g.json["meshes"][(size_t)p.mesh]["primitives"][(size_t)p.prim];
        size_t n = pr.has("indices") ? (size_t)g.json["accessors"][(size_t)pr["indices"].as_int()]["count"].as_int(0)
                                     : (size_t)g.json["accessors"][(size_t)pr["attributes"]["POSITION"].as_int()]["count"].as_int(0);
        p.first = total;
        p.count = n / 3;
        total += p.count;
    }
    std::vector<Tri> tris(total);
    double resid = 0.0;
    const auto& nodes = g.json["nodes"];

#pragma omp parallel for schedule(dynamic, 4) reduction(max : resid)
    for (size_t pi = 0; pi < prims.size(); ++pi) {
        const PrimRef& p = prims[pi];
        const auto& node = nodes[(size_t)p.node];
        const auto& pr = g.json["meshes"][(size_t)p.mesh]["primitives"][(size_t)p.prim];
        const auto& at = pr["attributes"];
        Accessor pos = accessor(g, at["POSITION"].as_int());
        Accessor nrm, uv, uv1, col, tc4, jnt, wgt, idx;
        bool has_n = at.has("NORMAL"), has_uv = at.has("TEXCOORD_0"), has_c = at.has("COLOR_0"), has_tc4 = at.has("_TEXCOORD_4");
        // Valve lightmap UV = the LAST exported TEXCOORD set: TEXCOORD_2 when present
        // (then TEXCOORD_1 is a blend-layer UV, all-zero or outside [0,1], e.g. Inferno's
        // csgo_environment[_blend]), else TEXCOORD_1. Rejected unless every value lies in
        // [0,1] and the set spans a non-zero range (all-zero placeholders carry no lightmap).
        bool has_uv1 = false;
        uint8_t lm_src = 0;
        if (want_attrs) {
            for (int n = 2; n >= 1 && !lm_src; --n) {
                const std::string nm = "TEXCOORD_" + std::to_string(n);
                if (!at.has(nm.c_str())) continue;
                Accessor a = accessor(g, at[nm.c_str()].as_int());
                double mn[2] = {1e30, 1e30}, mx[2] = {-1e30, -1e30};
                for (size_t i = 0; i < a.count; ++i)
                    for (int k = 0; k < 2; ++k) { double x = a.get(i, k); mn[k] = std::min(mn[k], x); mx[k] = std::max(mx[k], x); }
                bool ok = a.count > 0 && mn[0] >= -1e-3 && mn[1] >= -1e-3 && mx[0] <= 1.001 && mx[1] <= 1.001 &&
                          mx[0] - mn[0] > 1e-6 && mx[1] - mn[1] > 1e-6;
                if (!ok) break;  // the designated lightmap set is invalid -> no lightmap for this primitive
                uv1 = a;
                has_uv1 = true;
                lm_src = (uint8_t)n;
            }
        }
        bool has_idx = pr.has("indices");
        if (want_attrs) {
            if (has_n) nrm = accessor(g, at["NORMAL"].as_int());
            if (has_uv) uv = accessor(g, at["TEXCOORD_0"].as_int());
            if (has_c) col = accessor(g, at["COLOR_0"].as_int());
            if (has_tc4) tc4 = accessor(g, at["_TEXCOORD_4"].as_int());
        }
        if (has_idx) idx = accessor(g, pr["indices"].as_int());

        // Skinning (glTF: node transform ignored, joint world * inverse bind used).
        std::vector<M4> joint_mats;
        bool skinned = node.has("skin") && at.has("JOINTS_0") && at.has("WEIGHTS_0");
        if (skinned) {
            const auto& skin = g.json["skins"][(size_t)node["skin"].as_int()];
            Accessor ibm;
            bool has_ibm = skin.has("inverseBindMatrices");
            if (has_ibm) ibm = accessor(g, skin["inverseBindMatrices"].as_int());
            for (size_t j = 0; j < skin["joints"].size(); ++j) {
                M4 inv = M4::identity();
                if (has_ibm) for (int k = 0; k < 16; ++k) inv.m[k] = ibm.get(j, k);
                M4 jm = mul(g.world[(size_t)skin["joints"][j].as_int()], inv);
                joint_mats.push_back(M_extra ? mul(*M_extra, jm) : jm);
            }
            jnt = accessor(g, at["JOINTS_0"].as_int());
            wgt = accessor(g, at["WEIGHTS_0"].as_int());
        }
        const M4 W = M_extra ? mul(*M_extra, g.world[(size_t)p.node]) : g.world[(size_t)p.node];
        double N9[9];
        if (!normal_matrix(W, N9)) { for (int k = 0; k < 9; ++k) N9[k] = (k % 4 == 0) ? 1.0 : 0.0; }

        auto vtx_mat = [&](size_t vi, M4& out) {
            M4 acc{};
            double wsum = 0;
            for (int k = 0; k < 4; ++k) {
                double w = wgt.get(vi, k);
                if (w == 0.0) continue;
                uint32_t j = jnt.get_u(vi, k);
                if (j >= joint_mats.size()) continue;
                for (int e = 0; e < 16; ++e) acc.m[e] += w * joint_mats[j].m[e];
                wsum += w;
            }
            out = wsum > 0 ? acc : W;
        };

        for (size_t t = 0; t < p.count; ++t) {
            Tri& tr = tris[p.first + t];
            double nsum[3] = {0, 0, 0};
            for (int c = 0; c < 3; ++c) {
                size_t vi = has_idx ? idx.get_u(t * 3 + (size_t)c) : t * 3 + (size_t)c;
                if (vi >= pos.count) die("index out of range");
                double lp[3] = {pos.get(vi, 0), pos.get(vi, 1), pos.get(vi, 2)}, gp[3];
                M4 Mv;
                const M4* M = &W;
                const double* NM = N9;
                double NMv[9];
                if (skinned) {
                    vtx_mat(vi, Mv);
                    M = &Mv;
                    if (want_attrs && has_n && normal_matrix(Mv, NMv)) NM = NMv;
                }
                xform_point(*M, lp, gp);
                gltf_to_src_pos(gp, tr.v[c]);
                if (raw_residual)
                    for (int k = 0; k < 3; ++k) resid = std::max(resid, std::fabs((double)tr.v[c][k] - lp[k]));
                if (want_attrs) {
                    if (has_n) {
                        double ln[3] = {nrm.get(vi, 0), nrm.get(vi, 1), nrm.get(vi, 2)}, gn[3];
                        xform_normal(NM, ln, gn);
                        float sn[3];
                        gltf_to_src_dir(gn, sn);
                        for (int k = 0; k < 3; ++k) nsum[k] += sn[k];
                    }
                    tr.uv[c][0] = has_uv ? (float)uv.get(vi, 0) : 0.0f;
                    tr.uv[c][1] = has_uv ? (float)uv.get(vi, 1) : 0.0f;
                    if (has_uv1) {
                        tr.lmuv[c][0] = (float)uv1.get(vi, 0);
                        tr.lmuv[c][1] = (float)uv1.get(vi, 1);
                    }
                    if (has_tc4) {
                        double bw = std::clamp(tc4.get(vi, 0), 0.0, 1.0);
                        tr.blend_w[c] = (uint8_t)std::lround(bw * 255.0);
                    }
                }
            }
            float gn[3];
            double area;
            tr.valid = geom_normal(tr.v, gn, &area) && area > 1e-6;
            if (!tr.valid) continue;
            double nl = std::sqrt(nsum[0] * nsum[0] + nsum[1] * nsum[1] + nsum[2] * nsum[2]);
            if (want_attrs && has_n && nl > 1e-6) {
                for (int k = 0; k < 3; ++k) tr.n[k] = (float)(nsum[k] / nl);
            } else {
                memcpy(tr.n, gn, sizeof gn);
            }
            if (want_attrs && has_c) {
                double cc[4] = {0, 0, 0, 0};
                for (int c = 0; c < 3; ++c) {
                    size_t vi = has_idx ? idx.get_u(t * 3 + (size_t)c) : t * 3 + (size_t)c;
                    for (int k = 0; k < 4; ++k) cc[k] += (k < col.ncomp) ? col.get(vi, k) : 1.0;
                }
                uint32_t packed = 0;
                for (int k = 0; k < 4; ++k) {
                    int b = (int)std::lround(std::clamp(cc[k] / 3.0, 0.0, 1.0) * 255.0);
                    packed |= (uint32_t)b << (8 * k);
                }
                tr.color = packed;
            }
            tr.mat = p.mat;
            tr.flags = p.flags;
            tr.has_lm = want_attrs && has_uv1;
            tr.lm_src = tr.has_lm ? lm_src : 0;
        }
    }
    if (raw_residual) *raw_residual = resid;
    // compact (drop degenerate triangles) preserving order
    size_t w = 0;
    for (size_t i = 0; i < tris.size(); ++i)
        if (tris[i].valid) tris[w++] = tris[i];
    tris.resize(w);
    return tris;
}

// ---------------------------------------------------------------- textures
inline float srgb_to_lin(float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); }
inline float lin_to_srgb(float c) {
    c = std::clamp(c, 0.0f, 1.0f);
    return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}

// Per-axis resampling weights: box/area filter when shrinking, wrap-bilinear when growing.
struct Taps { std::vector<int> idx; std::vector<float> w; std::vector<int> start; };
inline Taps make_taps(int in, int out) {
    Taps t;
    const double s = (double)in / out;
    for (int o = 0; o < out; ++o) {
        t.start.push_back((int)t.idx.size());
        if (in >= out) {
            double a = o * s, b = (o + 1) * s;
            for (int i = (int)std::floor(a); i < (int)std::ceil(b); ++i) {
                double w = std::min(b, (double)i + 1) - std::max(a, (double)i);
                if (w <= 0) continue;
                t.idx.push_back(std::min(i, in - 1));
                t.w.push_back((float)(w / s));
            }
        } else {
            double x = (o + 0.5) * s - 0.5;
            int i0 = (int)std::floor(x);
            double f = x - i0;
            t.idx.push_back(((i0 % in) + in) % in);
            t.w.push_back((float)(1 - f));
            t.idx.push_back((((i0 + 1) % in) + in) % in);
            t.w.push_back((float)f);
        }
    }
    t.start.push_back((int)t.idx.size());
    return t;
}

// Resize RGBA8 to S x S, filtering color in linear light and alpha linearly.
inline void resize_rgba(const uint8_t* src, int w, int h, uint8_t* dst, int S) {
    static float lut[256];
    static bool init = [] { for (int i = 0; i < 256; ++i) lut[i] = srgb_to_lin(i / 255.0f); return true; }();
    (void)init;
    Taps tx = make_taps(w, S), ty = make_taps(h, S);
    std::vector<float> tmp((size_t)S * h * 4);
    for (int y = 0; y < h; ++y)
        for (int ox = 0; ox < S; ++ox) {
            float acc[4] = {0, 0, 0, 0};
            for (int k = tx.start[ox]; k < tx.start[ox + 1]; ++k) {
                const uint8_t* p = src + ((size_t)y * w + tx.idx[k]) * 4;
                float wt = tx.w[k];
                acc[0] += wt * lut[p[0]]; acc[1] += wt * lut[p[1]]; acc[2] += wt * lut[p[2]]; acc[3] += wt * (p[3] / 255.0f);
            }
            memcpy(&tmp[((size_t)y * S + ox) * 4], acc, sizeof acc);
        }
    for (int oy = 0; oy < S; ++oy)
        for (int ox = 0; ox < S; ++ox) {
            float acc[4] = {0, 0, 0, 0};
            for (int k = ty.start[oy]; k < ty.start[oy + 1]; ++k) {
                const float* p = &tmp[((size_t)ty.idx[k] * S + ox) * 4];
                for (int c = 0; c < 4; ++c) acc[c] += ty.w[k] * p[c];
            }
            uint8_t* o = dst + ((size_t)oy * S + ox) * 4;
            for (int c = 0; c < 3; ++c) o[c] = (uint8_t)std::lround(lin_to_srgb(acc[c]) * 255.0f);
            o[3] = (uint8_t)std::lround(std::clamp(acc[3], 0.0f, 1.0f) * 255.0f);
        }
}

// Resize 8-bit channels as plain linear data (normal maps, roughness/metal masks): no sRGB transfer.
inline void resize_raw4(const uint8_t* src, int w, int h, uint8_t* dst, int S) {
    Taps tx = make_taps(w, S), ty = make_taps(h, S);
    std::vector<float> tmp((size_t)S * h * 4);
    for (int y = 0; y < h; ++y)
        for (int ox = 0; ox < S; ++ox) {
            float acc[4] = {0, 0, 0, 0};
            for (int k = tx.start[ox]; k < tx.start[ox + 1]; ++k) {
                const uint8_t* p = src + ((size_t)y * w + tx.idx[k]) * 4;
                for (int c = 0; c < 4; ++c) acc[c] += tx.w[k] * p[c];
            }
            memcpy(&tmp[((size_t)y * S + ox) * 4], acc, sizeof acc);
        }
    for (int oy = 0; oy < S; ++oy)
        for (int ox = 0; ox < S; ++ox) {
            float acc[4] = {0, 0, 0, 0};
            for (int k = ty.start[oy]; k < ty.start[oy + 1]; ++k)
                for (int c = 0; c < 4; ++c) acc[c] += ty.w[k] * tmp[((size_t)ty.idx[k] * S + ox) * 4 + c];
            uint8_t* o = dst + ((size_t)oy * S + ox) * 4;
            for (int c = 0; c < 4; ++c) o[c] = (uint8_t)std::lround(std::clamp(acc[c], 0.0f, 255.0f));
        }
}

struct TexImage {
    std::string uri;
    bool ok = false;
    int src_w = 0, src_h = 0;
    float coverage = 1.0f;  // fraction of texels with alpha >= 0.5
    std::vector<uint8_t> rgba;  // S*S*4
};
// ---------------------------------------------------------------- BVH helpers
template <class GetV>
inline void build_bvh(size_t n, GetV getv, std::vector<CS2BVHNode>& nodes, std::vector<uint32_t>& order, bvh::Stats& st) {
    std::vector<bvh::AABB> boxes(n);
    std::vector<float> cen(3 * n);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        bvh::AABB b;
        for (int c = 0; c < 3; ++c) b.grow(getv(i, c));
        boxes[i] = b;
        for (int k = 0; k < 3; ++k) cen[3 * i + (size_t)k] = 0.5f * (b.mn[k] + b.mx[k]);
    }
    bvh::Builder(boxes, cen).build(nodes, order, st);
}

// ---------------------------------------------------------------- writer
inline void print_bvh(const char* name, size_t prims, const bvh::Stats& st) {
    printf("  %-5s BVH: %zu prims -> %u nodes (%u leaves, avg %.2f / max %u prims per leaf), depth max %u avg-leaf %.1f, SAH %.2f, %.0f ms\n",
           name, prims, st.nodes, st.leaves, st.avg_leaf, st.max_leaf, st.max_depth, st.avg_leaf_depth, st.sah_cost, st.build_ms);
}

struct Section { const void* data; size_t bytes; uint64_t* off; };

// Write header + 64-byte-aligned sections atomically (tmp + rename). Section
// offsets are assigned in order and stored through Section::off before writing.
template <class Hdr>
inline void write_sections(const std::string& out_path, Hdr& hdr, std::vector<Section> secs) {
    uint64_t off = (sizeof(Hdr) + 63) & ~uint64_t(63);
    for (auto& s : secs) {
        *s.off = off;
        off = (off + s.bytes + 63) & ~uint64_t(63);
    }
    const uint64_t total = off;
    std::string tmp = out_path + ".tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) die("cannot write %s", tmp.c_str());
    static const uint8_t zeros[64] = {0};
    auto put = [&](const void* d, size_t n) { if (n && fwrite(d, 1, n, f) != n) die("write failed"); };
    put(&hdr, sizeof hdr);
    uint64_t at = sizeof hdr;
    for (auto& s : secs) {
        put(zeros, *s.off - at);
        put(s.data, s.bytes);
        at = *s.off + s.bytes;
    }
    put(zeros, total - at);
    if (fclose(f) != 0) die("close failed");
    if (rename(tmp.c_str(), out_path.c_str()) != 0) die("rename to %s failed", out_path.c_str());
}

}  // namespace bk
