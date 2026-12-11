// Valve Source 2 .nav (versions 31..36) reader, following ValveResourceFormat
// NavMeshFile.cs / NavMeshArea.cs byte-for-byte up to and including the area list
// and ladder list. Sections after the ladders (transformed bounds, generation
// params, KV3 custom data) are not needed for pathfinding and are not parsed.
//
// Binary KV3 blobs (v36: MovableMeshSettings before the polygons, GameData before
// the areas) are skipped by their header sizes; only the KV3 v5 header layout
// ("\x05" "3VK") is accepted, uncompressed or compressed, without block streams.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace nav {

struct Connection { uint32_t area_id, edge_id; };

struct Area {
    uint32_t id = 0;
    uint64_t attr = 0;
    uint8_t hull = 0;
    uint32_t movable = 0xFFFFFFFFu;
    std::vector<float> corners;              // 3 * ncorners, Source inches
    std::vector<std::vector<Connection>> conn;  // per edge (corner)
    std::vector<uint32_t> ladders_above, ladders_below;
};

struct File {
    uint32_t version = 0, sub_version = 0;
    bool analyzed = false;
    std::vector<std::string> places;
    uint32_t num_corners = 0, num_polygons = 0;
    std::vector<Area> areas;   // file order, all hulls
    uint32_t num_ladders = 0;
    size_t kv3_skipped_bytes = 0;
    size_t end_of_ladders = 0;
};

struct Reader {
    const uint8_t* d;
    size_t n, p = 0;
    void need(size_t k) const {
        if (p + k > n) throw std::runtime_error("nav: truncated at " + std::to_string(p));
    }
    template <class T> T rd() { need(sizeof(T)); T v; memcpy(&v, d + p, sizeof(T)); p += sizeof(T); return v; }
    void skip(size_t k) { need(k); p += k; }
};

// Skip one binary KV3 v5 blob (8-byte aligned). Returns bytes skipped.
inline size_t skip_kv3(Reader& r) {
    r.p = (r.p + 7) & ~size_t(7);
    const size_t start = r.p;
    uint32_t magic = r.rd<uint32_t>();
    if (magic != 0x4B563305u) throw std::runtime_error("nav: expected KV3 v5 magic at " + std::to_string(start));
    r.skip(16);                                   // format GUID
    uint32_t compression = r.rd<uint32_t>();      // 0 none, 1 LZ4, 2 zstd
    r.rd<uint16_t>(); r.rd<uint16_t>();           // dictionary id, frame size
    r.rd<uint32_t>(); r.rd<uint32_t>(); r.rd<uint32_t>();  // bytes1, ints, eight-byte counts
    r.rd<uint32_t>();                             // string+types buffer size
    r.rd<uint16_t>(); r.rd<uint16_t>();           // object / array counts
    r.rd<int32_t>(); r.rd<int32_t>();             // total uncompressed / compressed
    int32_t blocks = r.rd<int32_t>();
    int32_t blob_bytes = r.rd<int32_t>();
    r.rd<int32_t>(); r.rd<int32_t>();             // v4: two-byte count, unknown
    int32_t u1 = r.rd<int32_t>(), c1 = r.rd<int32_t>(), u2 = r.rd<int32_t>(), c2 = r.rd<int32_t>();
    r.skip(8 * 4);                                // v5: buffer-2 counts and reserved
    if (r.p - start != 120) throw std::runtime_error("nav: KV3 header size");
    if (blocks != 0 || blob_bytes != 0) throw std::runtime_error("nav: KV3 block/blob streams unsupported");
    size_t body = compression == 0 ? (size_t)u1 + (size_t)u2 : (size_t)c1 + (size_t)c2;
    r.skip(body);
    uint32_t trailer;
    memcpy(&trailer, r.d + r.p - 4, 4);
    if (compression == 0 && trailer != 0xFFEEDD00u) throw std::runtime_error("nav: KV3 trailer mismatch");
    return r.p - start;
}

inline File parse(const std::vector<uint8_t>& buf) {
    File f;
    Reader r{buf.data(), buf.size()};
    if (r.rd<uint32_t>() != 0xFEEDFACEu) throw std::runtime_error("nav: bad magic");
    f.version = r.rd<uint32_t>();
    if (f.version < 31 || f.version > 36) throw std::runtime_error("nav: unsupported version " + std::to_string(f.version));
    f.sub_version = r.rd<uint32_t>();
    f.analyzed = r.rd<uint8_t>() != 0;
    uint16_t nplaces = r.rd<uint16_t>();
    for (uint16_t i = 0; i < nplaces; ++i) {
        uint16_t len = r.rd<uint16_t>();
        r.need(len);
        std::string s((const char*)r.d + r.p, len);
        r.p += len;
        while (!s.empty() && s.back() == '\0') s.pop_back();
        f.places.push_back(s);
    }
    r.rd<uint8_t>();  // has unnamed areas
    if (f.version >= 36) f.kv3_skipped_bytes += skip_kv3(r);  // MovableMeshSettings

    // Polygons over a shared corner array.
    f.num_corners = r.rd<uint32_t>();
    r.need((size_t)f.num_corners * 12);
    std::vector<float> corners((size_t)f.num_corners * 3);
    memcpy(corners.data(), r.d + r.p, corners.size() * 4);
    r.p += corners.size() * 4;
    f.num_polygons = r.rd<uint32_t>();
    std::vector<std::vector<uint32_t>> polys(f.num_polygons);
    std::vector<uint32_t> poly_mov(f.num_polygons, 0xFFFFFFFFu);
    for (uint32_t i = 0; i < f.num_polygons; ++i) {
        uint8_t nc = r.rd<uint8_t>();
        polys[i].resize(nc);
        for (uint8_t j = 0; j < nc; ++j) {
            uint32_t ci = r.rd<uint32_t>();
            if (ci >= f.num_corners) throw std::runtime_error("nav: corner index out of range");
            polys[i][j] = ci;
        }
        if (f.version >= 35) poly_mov[i] = r.rd<uint32_t>();
    }
    if (f.version >= 32) {
        uint32_t gflags = r.rd<uint32_t>();
        if (gflags & 1u) {
            uint32_t ng = r.rd<uint32_t>();
            r.skip((size_t)ng * 12);
        }
    }
    if (f.version >= 35) {
        uint32_t nmov = r.rd<uint32_t>();
        for (uint32_t i = 0; i < nmov; ++i) {
            while (r.rd<uint8_t>() != 0) {}
            r.skip(12 * 4);  // Matrix3x4
        }
    }
    if (f.version >= 36) f.kv3_skipped_bytes += skip_kv3(r);  // GameData

    uint32_t narea = r.rd<uint32_t>();
    f.areas.resize(narea);
    for (uint32_t i = 0; i < narea; ++i) {
        Area& a = f.areas[i];
        a.id = r.rd<uint32_t>();
        a.attr = r.rd<uint64_t>();
        a.hull = r.rd<uint8_t>();
        uint32_t pi = r.rd<uint32_t>();
        if (pi >= f.num_polygons) throw std::runtime_error("nav: polygon index out of range");
        a.movable = poly_mov[pi];
        a.corners.resize(polys[pi].size() * 3);
        for (size_t k = 0; k < polys[pi].size(); ++k)
            for (int c = 0; c < 3; ++c) a.corners[k * 3 + (size_t)c] = corners[(size_t)polys[pi][k] * 3 + (size_t)c];
        r.rd<float>();  // unused, always zero
        a.conn.resize(polys[pi].size());
        for (auto& e : a.conn) {
            uint32_t nc = r.rd<uint32_t>();
            if (nc > 4096) throw std::runtime_error("nav: implausible connection count");
            e.resize(nc);
            for (auto& c : e) { c.area_id = r.rd<uint32_t>(); c.edge_id = r.rd<uint32_t>(); }
        }
        uint8_t nhide = r.rd<uint8_t>();
        if (nhide) throw std::runtime_error("nav: inline hiding spots unsupported (CS2 stores them in CustomData)");
        if (r.rd<uint32_t>() != 0) throw std::runtime_error("nav: encounter paths unsupported");
        uint32_t la = r.rd<uint32_t>();
        for (uint32_t k = 0; k < la; ++k) a.ladders_above.push_back(r.rd<uint32_t>());
        uint32_t lb = r.rd<uint32_t>();
        for (uint32_t k = 0; k < lb; ++k) a.ladders_below.push_back(r.rd<uint32_t>());
    }
    f.num_ladders = r.rd<uint32_t>();
    f.end_of_ladders = r.p;
    return f;
}

}  // namespace nav
