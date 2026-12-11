// .cs2map v3 / .cs2mdl v4 host loader and CUDA uploader.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <vector>

#include "engine/map_loader.h"

// When the renderer (csrc/render/cs2_render.cu) is linked in, layered albedo textures are
// built through it (trilinear mips averaged in linear light). Weak so tools linking only the
// map loader (cs2_bake_test) still build and fall back to a single-level layered texture.
extern "C" int cs2_render_create_texture_array(const uint8_t* host_rgba, int num_layers, int tex_size,
                                               uint64_t* out_tex_obj, void** out_array) __attribute__((weak));
// V3: linear (sRGB = 0) mipmapped layered PBR texture and the RGBA16F equirectangular sky (same weak scheme).
extern "C" int cs2_render_create_linear_texture_array(const uint8_t* host_rgba, int num_layers, int tex_size,
                                                      uint64_t* out_tex_obj, void** out_array) __attribute__((weak));
extern "C" int cs2_render_create_sky_texture(const uint16_t* host_rgba16f, int w, int h,
                                             uint64_t* out_tex_obj, void** out_array) __attribute__((weak));

// tex_array is either a cudaArray_t (fallback) or a cudaMipmappedArray_t (renderer path).
static std::mutex g_mip_mu;
static std::unordered_set<void*> g_mip_arrays;

static thread_local char g_err[512] = "";

static int fail(int code, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_err, sizeof g_err, fmt, ap);
    va_end(ap);
    return code;
}

extern "C" const char* cs2_map_last_error(void) { return g_err; }

static int read_whole(const char* path, size_t min_size, void** out_buf, uint64_t* out_size) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return fail(CS2_MAP_ERR_IO, "cannot open %s", path);
    struct stat st;
    if (fstat(fd, &st) != 0 || (uint64_t)st.st_size < min_size) {
        close(fd);
        return fail(CS2_MAP_ERR_FORMAT, "%s: too small", path);
    }
    const uint64_t size = (uint64_t)st.st_size;
    // Zero-copy read-only mmap directly from the OS page cache (4 KB page-aligned >= 64 B section alignment).
    void* buf = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (buf == MAP_FAILED) {
        return fail(CS2_MAP_ERR_IO, "mmap failed (%llu bytes)", (unsigned long long)size);
    }
    madvise(buf, size, MADV_SEQUENTIAL);
    *out_buf = buf;
    *out_size = size;
    return CS2_MAP_OK;
}

static void unmap_whole(void* buf, uint64_t size) {
    if (buf && size) munmap(buf, size);
}

static bool section_ok(uint64_t off, uint64_t count, uint64_t elem, uint64_t file_size) {
    if (count == 0) return off <= file_size;
    if (off % 64 != 0) return false;
    if (count > (file_size / elem)) return false;
    return off <= file_size && count * elem <= file_size - off;
}

static bool bvh_root_ok(const CS2BVHNode* nodes, uint32_t nn, uint32_t nt) {
    if (!nn) return nt == 0;
    const CS2BVHNode& r = nodes[0];
    return r.count > 0 ? (r.left_first < 0 && (uint64_t)(-(int64_t)r.left_first - 1) + (uint64_t)r.count <= nt)
                       : (r.left_first >= 1 && (uint64_t)r.left_first + 1 < nn);
}

// ------------------------------------------------------------------ models (host)
extern "C" int cs2_models_load_host(const char* path, CS2ModelPack* mp) {
    if (!mp) return fail(CS2_MAP_ERR_IO, "null model pack");
    memset(mp, 0, sizeof *mp);
    void* buf = nullptr;
    uint64_t size = 0;
    int rc = read_whole(path, sizeof(CS2ModelPackHeader), &buf, &size);
    if (rc) return rc;
    const uint8_t* b = (const uint8_t*)buf;
    CS2ModelPackHeader h;
    memcpy(&h, b, sizeof h);
    const uint64_t tex_bytes = (uint64_t)h.tex_size * h.tex_size * 4;
    const uint64_t pbr_bytes = (uint64_t)h.pbr_tex_size * h.pbr_tex_size * 4;
    int err = CS2_MAP_OK;
    if (h.magic != CS2_MDL_MAGIC) err = fail(CS2_MAP_ERR_FORMAT, "%s: bad magic 0x%08x", path, h.magic);
    else if (h.version != CS2_MDL_VERSION) err = fail(CS2_MAP_ERR_FORMAT, "%s: unsupported version %u", path, h.version);
    else if (h.num_models != CS2_NUM_MODELS) err = fail(CS2_MAP_ERR_FORMAT, "%s: num_models %u != %d", path, h.num_models, CS2_NUM_MODELS);
    else if (h.tex_size != CS2_TEX_SIZE) err = fail(CS2_MAP_ERR_FORMAT, "%s: tex_size %u != %d", path, h.tex_size, CS2_TEX_SIZE);
    else if (h.num_pbr_textures && h.pbr_tex_size != CS2_PBR_TEX_SIZE)
        err = fail(CS2_MAP_ERR_FORMAT, "%s: pbr_tex_size %u != %d", path, h.pbr_tex_size, CS2_PBR_TEX_SIZE);
    else if (!section_ok(h.off_nodes, h.total_nodes, sizeof(CS2BVHNode), size) ||
             !section_ok(h.off_tris, h.total_tris, sizeof(CS2TriGeom), size) ||
             !section_ok(h.off_attrs, h.total_tris, sizeof(CS2VisTriAttr), size) ||
             !section_ok(h.off_materials, h.num_materials, sizeof(CS2Material), size) ||
             !section_ok(h.off_textures, h.num_textures, tex_bytes, size) ||
             !section_ok(h.off_pbr_textures, h.num_pbr_textures, pbr_bytes ? pbr_bytes : 1, size))
        err = fail(CS2_MAP_ERR_FORMAT, "%s: section out of bounds or misaligned", path);
    if (err == CS2_MAP_OK) {
        const CS2BVHNode* nodes = (const CS2BVHNode*)(b + h.off_nodes);
        for (uint32_t i = 0; i < h.num_models && err == CS2_MAP_OK; ++i) {
            const CS2ModelDesc& d = h.models[i];
            if ((uint64_t)d.node_offset + d.num_nodes > h.total_nodes || (uint64_t)d.tri_offset + d.num_tris > h.total_tris ||
                !d.num_nodes || !d.num_tris || !bvh_root_ok(nodes + d.node_offset, d.num_nodes, d.num_tris))
                err = fail(CS2_MAP_ERR_FORMAT, "%s: model %u descriptor/BVH root invalid", path, i);
        }
        const CS2Material* mats = (const CS2Material*)(b + h.off_materials);
        for (uint32_t i = 0; i < h.num_materials && err == CS2_MAP_OK; ++i)
            if (mats[i].tex_layer < -1 || mats[i].tex_layer >= (int32_t)h.num_textures)
                err = fail(CS2_MAP_ERR_FORMAT, "%s: material %u tex_layer %d out of range", path, i, mats[i].tex_layer);
            else if (mats[i].pbr_layer < -1 || mats[i].pbr_layer >= (int32_t)h.num_pbr_textures)
                err = fail(CS2_MAP_ERR_FORMAT, "%s: material %u pbr_layer %d out of range", path, i, mats[i].pbr_layer);
        const CS2VisTriAttr* at = (const CS2VisTriAttr*)(b + h.off_attrs);
        for (uint32_t i = 0; i < h.total_tris && err == CS2_MAP_OK; ++i)
            if (at[i].mat_id >= h.num_materials) err = fail(CS2_MAP_ERR_FORMAT, "%s: tri %u mat_id out of range", path, i);
    }
    if (err != CS2_MAP_OK) {
        unmap_whole(buf, size);
        return err;
    }
    mp->hdr.magic = h.magic; mp->hdr.version = h.version; mp->hdr.num_models = h.num_models;
    mp->hdr.total_nodes = h.total_nodes; mp->hdr.total_tris = h.total_tris;
    mp->hdr.num_materials = h.num_materials; mp->hdr.num_textures = h.num_textures; mp->hdr.tex_size = h.tex_size;
    mp->hdr.off_nodes = h.off_nodes; mp->hdr.off_tris = h.off_tris; mp->hdr.off_attrs = h.off_attrs;
    mp->hdr.off_materials = h.off_materials; mp->hdr.off_textures = h.off_textures;
    mp->hdr.num_pbr_textures = h.num_pbr_textures; mp->hdr.pbr_tex_size = h.pbr_tex_size; mp->hdr.off_pbr_textures = h.off_pbr_textures;
    mp->descs = ((const CS2ModelPackHeader*)b)->models;
    mp->nodes = (const CS2BVHNode*)(b + h.off_nodes);
    mp->tris = (const CS2TriGeom*)(b + h.off_tris);
    mp->attrs = (const CS2VisTriAttr*)(b + h.off_attrs);
    mp->materials = (const CS2Material*)(b + h.off_materials);
    mp->textures_host = b + h.off_textures;
    mp->pbr_textures_host = h.num_pbr_textures ? b + h.off_pbr_textures : nullptr;
    mp->file_buf = buf;
    mp->file_size = size;
    return CS2_MAP_OK;
}

extern "C" void cs2_models_free_host(CS2ModelPack* mp) {
    if (!mp) return;
    unmap_whole(mp->file_buf, mp->file_size);
    memset(mp, 0, sizeof *mp);
}

// ------------------------------------------------------------------ map (host)
// Reads + validates the .cs2map itself (no model pack). m is zeroed by the caller.
static int load_map_file(const char* path, CS2Map* m) {
    void* buf = nullptr;
    uint64_t size = 0;
    int rc = read_whole(path, sizeof(CS2MapHeader), &buf, &size);
    if (rc) return rc;
    const uint8_t* b = (const uint8_t*)buf;
    CS2MapHeader h;
    memcpy(&h, b, sizeof h);
    int err = CS2_MAP_OK;
    const uint64_t tex_bytes = (uint64_t)h.tex_size * h.tex_size * 4;
    const uint64_t lm_px = (uint64_t)h.lm_size * h.lm_size;
    const uint64_t NA = h.num_nav_areas;
    const uint64_t pbr_bytes = (uint64_t)h.pbr_tex_size * h.pbr_tex_size * 4;
    const uint64_t sky_px = (uint64_t)h.sky_w * h.sky_h;
    if (h.magic != CS2_MAP_MAGIC) err = fail(CS2_MAP_ERR_FORMAT, "%s: bad magic 0x%08x", path, h.magic);
    else if (h.version != CS2_MAP_VERSION) err = fail(CS2_MAP_ERR_FORMAT, "%s: unsupported version %u (need %u)", path, h.version, CS2_MAP_VERSION);
    else if (h.tex_size != CS2_TEX_SIZE) err = fail(CS2_MAP_ERR_FORMAT, "%s: tex_size %u != %d", path, h.tex_size, CS2_TEX_SIZE);
    else if (h.lm_size != 0 && h.lm_size != CS2_LM_SIZE) err = fail(CS2_MAP_ERR_FORMAT, "%s: lm_size %u != %d", path, h.lm_size, CS2_LM_SIZE);
    else if (h.num_pbr_textures && h.pbr_tex_size != CS2_PBR_TEX_SIZE)
        err = fail(CS2_MAP_ERR_FORMAT, "%s: pbr_tex_size %u != %d", path, h.pbr_tex_size, CS2_PBR_TEX_SIZE);
    else if (sky_px && (h.sky_w != CS2_SKY_W || h.sky_h != CS2_SKY_H || !(h.sky_yaw_deg > -360.f && h.sky_yaw_deg < 360.f)))
        err = fail(CS2_MAP_ERR_FORMAT, "%s: sky %ux%u yaw %.2f invalid", path, h.sky_w, h.sky_h, h.sky_yaw_deg);
    else if (NA && (h.nav_grid_res != CS2_NAV_GRID_RES || NA >= 0xFFFF || h.site_a_nav >= NA || h.site_b_nav >= NA ||
                    !(h.nav_grid_max[0] > h.nav_grid_min[0]) || !(h.nav_grid_max[1] > h.nav_grid_min[1])))
        err = fail(CS2_MAP_ERR_FORMAT, "%s: nav header invalid (areas %u, grid res %u)", path, h.num_nav_areas, h.nav_grid_res);
    else if (h.num_ct_spawns > CS2_MAX_SPAWNS || h.num_t_spawns > CS2_MAX_SPAWNS) err = fail(CS2_MAP_ERR_FORMAT, "%s: spawn count", path);
    else if (!section_ok(h.off_phys_nodes, h.num_phys_nodes, sizeof(CS2BVHNode), size) ||
             !section_ok(h.off_phys_tris, h.num_phys_tris, sizeof(CS2PhysTri), size) ||
             !section_ok(h.off_vis_nodes, h.num_vis_nodes, sizeof(CS2BVHNode), size) ||
             !section_ok(h.off_vis_tris, h.num_vis_tris, sizeof(CS2TriGeom), size) ||
             !section_ok(h.off_vis_attrs, h.num_vis_tris, sizeof(CS2VisTriAttr), size) ||
             !section_ok(h.off_materials, h.num_materials, sizeof(CS2Material), size) ||
             !section_ok(h.off_textures, h.num_textures, tex_bytes, size) ||
             !section_ok(h.off_lm_irradiance, lm_px, 8, size) ||
             !section_ok(h.off_lm_shadows, lm_px, 4, size) ||
             !section_ok(h.off_nav_areas, NA, sizeof(CS2NavArea), size) ||
             !section_ok(h.off_nav_next_hop, NA * NA, sizeof(uint16_t), size) ||
             !section_ok(h.off_nav_grid, NA ? (uint64_t)h.nav_grid_res * h.nav_grid_res : 0, sizeof(int16_t), size) ||
             !section_ok(h.off_pbr_textures, h.num_pbr_textures, pbr_bytes ? pbr_bytes : 1, size) ||
             !section_ok(h.off_sky, sky_px, 8, size))
        err = fail(CS2_MAP_ERR_FORMAT, "%s: section out of bounds or misaligned", path);
    else if ((h.num_phys_tris > 0) != (h.num_phys_nodes > 0) || (h.num_vis_tris > 0) != (h.num_vis_nodes > 0))
        err = fail(CS2_MAP_ERR_FORMAT, "%s: BVH/triangle count mismatch", path);
    if (err == CS2_MAP_OK) {
        if (!bvh_root_ok((const CS2BVHNode*)(b + h.off_phys_nodes), h.num_phys_nodes, h.num_phys_tris) ||
            !bvh_root_ok((const CS2BVHNode*)(b + h.off_vis_nodes), h.num_vis_nodes, h.num_vis_tris))
            err = fail(CS2_MAP_ERR_FORMAT, "%s: bad BVH root", path);
        const CS2Material* mats = (const CS2Material*)(b + h.off_materials);
        for (uint32_t i = 0; i < h.num_materials && err == CS2_MAP_OK; ++i)
            if (mats[i].tex_layer < -1 || mats[i].tex_layer >= (int32_t)h.num_textures)
                err = fail(CS2_MAP_ERR_FORMAT, "%s: material %u tex_layer %d out of range", path, i, mats[i].tex_layer);
            else if (mats[i].tex_layer2 < -1 || mats[i].tex_layer2 >= (int32_t)h.num_textures)
                err = fail(CS2_MAP_ERR_FORMAT, "%s: material %u tex_layer2 %d out of range", path, i, mats[i].tex_layer2);
            else if (mats[i].pbr_layer < -1 || mats[i].pbr_layer >= (int32_t)h.num_pbr_textures)
                err = fail(CS2_MAP_ERR_FORMAT, "%s: material %u pbr_layer %d out of range", path, i, mats[i].pbr_layer);
        const int16_t* grid = (const int16_t*)(b + h.off_nav_grid);
        for (uint64_t i = 0; NA && i < (uint64_t)h.nav_grid_res * h.nav_grid_res && err == CS2_MAP_OK; ++i)
            if (grid[i] < -1 || grid[i] >= (int64_t)NA) err = fail(CS2_MAP_ERR_FORMAT, "%s: nav_grid[%llu] out of range", path, (unsigned long long)i);
        const uint16_t* nh = (const uint16_t*)(b + h.off_nav_next_hop);
        for (uint64_t a = 0; a < NA && err == CS2_MAP_OK; ++a)
            if (nh[a * NA + a] != a) err = fail(CS2_MAP_ERR_FORMAT, "%s: nav_next_hop diagonal broken at %llu", path, (unsigned long long)a);
    }
    if (err != CS2_MAP_OK) {
        unmap_whole(buf, size);
        return err;
    }
    m->hdr = h;
    m->phys_nodes = (const CS2BVHNode*)(b + h.off_phys_nodes);
    m->phys_tris = (const CS2PhysTri*)(b + h.off_phys_tris);
    m->vis_nodes = (const CS2BVHNode*)(b + h.off_vis_nodes);
    m->vis_tris = (const CS2TriGeom*)(b + h.off_vis_tris);
    m->vis_attrs = (const CS2VisTriAttr*)(b + h.off_vis_attrs);
    m->materials = (const CS2Material*)(b + h.off_materials);
    m->textures_host = b + h.off_textures;
    m->lm_irr_host = h.lm_size ? (const uint16_t*)(b + h.off_lm_irradiance) : nullptr;
    m->lm_shd_host = h.lm_size ? (const uint8_t*)(b + h.off_lm_shadows) : nullptr;
    m->nav_areas = NA ? (const CS2NavArea*)(b + h.off_nav_areas) : nullptr;
    m->nav_next_hop = NA ? (const uint16_t*)(b + h.off_nav_next_hop) : nullptr;
    m->nav_grid = NA ? (const int16_t*)(b + h.off_nav_grid) : nullptr;
    m->pbr_textures_host = h.num_pbr_textures ? b + h.off_pbr_textures : nullptr;
    m->sky_host = sky_px ? (const uint16_t*)(b + h.off_sky) : nullptr;
    m->file_buf = buf;
    m->file_size = size;
    return CS2_MAP_OK;
}

extern "C" int cs2_map_load_host(const char* path, CS2Map* m) {
    if (!m) return fail(CS2_MAP_ERR_IO, "null map");
    memset(m, 0, sizeof *m);
    char mpath_buf[512];
    const char* mpath = getenv("CS2_MODELS_PATH");
    if (!mpath || !*mpath) {
        const char* sl = path ? strrchr(path, '/') : nullptr;
        if (sl) { size_t dlen = (size_t)(sl - path) + 1; if (dlen > 480) dlen = 480; snprintf(mpath_buf, sizeof(mpath_buf), "%.*scs2_models.cs2mdl", (int)dlen, path); mpath = mpath_buf; }
        else { const char* dd = getenv("CS2SIM_DATA_DIR"); if (dd && *dd) { snprintf(mpath_buf, sizeof(mpath_buf), "%s/cache/cs2_models.cs2mdl", dd); mpath = mpath_buf; } else mpath = CS2_MODELS_DEFAULT_PATH; }
    }
    // The ~1.1 GB V4 model pack is map-independent: read it concurrently with the map file
    // (serial map + pack + validation was ~95-120 ms; each read alone is ~40 ms).
    CS2ModelPack pack;
    memset(&pack, 0, sizeof pack);
    int mrc = CS2_MAP_OK;
    char merr[512] = "";
    std::thread mt([&]() {
        mrc = cs2_models_load_host(mpath, &pack);
        if (mrc != CS2_MAP_OK) snprintf(merr, sizeof merr, "%s", g_err);   // g_err is thread_local
    });
    const int rc = load_map_file(path, m);
    mt.join();
    if (rc != CS2_MAP_OK) {
        cs2_models_free_host(&pack);
        memset(m, 0, sizeof *m);
        return rc;
    }
    if (mrc != CS2_MAP_OK) {
        unmap_whole(m->file_buf, m->file_size);
        memset(m, 0, sizeof *m);
        return fail(mrc, "%s: model pack: %s", path, merr);
    }
    m->models = pack;
    return CS2_MAP_OK;
}

extern "C" void cs2_map_free_host(CS2Map* m) {
    if (!m) return;
    cs2_models_free_host(&m->models);
    unmap_whole(m->file_buf, m->file_size);
    memset(m, 0, sizeof *m);
}

// ------------------------------------------------------------------ GPU helpers
template <class T>
static cudaError_t upload(const T* src, size_t count, const T** dst) {
    *dst = nullptr;
    if (!count) return cudaSuccess;
    void* p = nullptr;
    cudaError_t e = cudaMalloc(&p, count * sizeof(T));
    if (e != cudaSuccess) return e;
    *dst = (const T*)p;
    return cudaMemcpy(p, src, count * sizeof(T), cudaMemcpyHostToDevice);
}

static void free_tex(uint64_t* obj, void** arr) {
    if (*obj) cudaDestroyTextureObject((cudaTextureObject_t)*obj);
    if (*arr) {
        bool mip;
        {
            std::lock_guard<std::mutex> lk(g_mip_mu);
            mip = g_mip_arrays.erase(*arr) > 0;
        }
        if (mip) cudaFreeMipmappedArray((cudaMipmappedArray_t)*arr);
        else cudaFreeArray((cudaArray_t)*arr);
    }
    *obj = 0;
    *arr = nullptr;
}

// Layered RGBA8 sRGB albedo -> texture object with hardware sRGB decode (sRGB = 1).
static cudaError_t make_layered_srgb(const uint8_t* host, int layers, int S, uint64_t* out_obj, void** out_arr) {
    *out_obj = 0;
    *out_arr = nullptr;
    if (layers <= 0) return cudaSuccess;
    if (cs2_render_create_texture_array && !getenv("CS2_NO_MIPMAPS")) {
        uint64_t tex = 0;
        void* arr = nullptr;
        int rc = cs2_render_create_texture_array(host, layers, S, &tex, &arr);
        if (rc != 0) return rc > 0 ? (cudaError_t)rc : cudaErrorMemoryAllocation;
        {
            std::lock_guard<std::mutex> lk(g_mip_mu);
            g_mip_arrays.insert(arr);
        }
        *out_obj = tex;
        *out_arr = arr;
        // Enforce the sRGB=1 contract on whatever descriptor the renderer chose.
        cudaTextureDesc td;
        cudaResourceDesc rd;
        cudaError_t e = cudaGetTextureObjectTextureDesc(&td, (cudaTextureObject_t)tex);
        if (e == cudaSuccess && !td.sRGB) {
            if ((e = cudaGetTextureObjectResourceDesc(&rd, (cudaTextureObject_t)tex)) != cudaSuccess) return e;
            cudaDestroyTextureObject((cudaTextureObject_t)tex);
            *out_obj = 0;
            td.sRGB = 1;
            cudaTextureObject_t t2 = 0;
            e = cudaCreateTextureObject(&t2, &rd, &td, nullptr);
            *out_obj = (uint64_t)t2;
        }
        return e;
    }
    cudaChannelFormatDesc ch = cudaCreateChannelDesc<uchar4>();
    cudaArray_t arr = nullptr;
    cudaError_t e = cudaMalloc3DArray(&arr, &ch, make_cudaExtent(S, S, layers), cudaArrayLayered);
    if (e != cudaSuccess) return e;
    *out_arr = arr;
    cudaMemcpy3DParms p;
    memset(&p, 0, sizeof p);
    p.srcPtr = make_cudaPitchedPtr((void*)host, (size_t)S * 4, S, S);
    p.dstArray = arr;
    p.extent = make_cudaExtent(S, S, layers);
    p.kind = cudaMemcpyHostToDevice;
    if ((e = cudaMemcpy3D(&p)) != cudaSuccess) return e;
    cudaResourceDesc rd;
    memset(&rd, 0, sizeof rd);
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = arr;
    cudaTextureDesc td;
    memset(&td, 0, sizeof td);
    td.addressMode[0] = td.addressMode[1] = td.addressMode[2] = cudaAddressModeWrap;
    td.filterMode = cudaFilterModeLinear;
    td.readMode = cudaReadModeNormalizedFloat;
    td.normalizedCoords = 1;
    td.sRGB = 1;
    cudaTextureObject_t tex = 0;
    e = cudaCreateTextureObject(&tex, &rd, &td, nullptr);
    *out_obj = (uint64_t)tex;
    return e;
}

// V3 PBR layers (nx, ny, roughness, metallic): linear RGBA8, sRGB = 0. Renderer path = trilinear mips
// (box-filtered in linear space); fallback = single level, same sampler state.
static cudaError_t make_layered_linear(const uint8_t* host, int layers, int S, uint64_t* out_obj, void** out_arr) {
    *out_obj = 0;
    *out_arr = nullptr;
    if (layers <= 0 || !host) return cudaSuccess;
    if (cs2_render_create_linear_texture_array && !getenv("CS2_NO_MIPMAPS")) {
        uint64_t tex = 0;
        void* arr = nullptr;
        int rc = cs2_render_create_linear_texture_array(host, layers, S, &tex, &arr);
        if (rc != 0) return rc > 0 ? (cudaError_t)rc : cudaErrorMemoryAllocation;
        {
            std::lock_guard<std::mutex> lk(g_mip_mu);
            g_mip_arrays.insert(arr);
        }
        *out_obj = tex;
        *out_arr = arr;
        return cudaSuccess;
    }
    cudaChannelFormatDesc ch = cudaCreateChannelDesc<uchar4>();
    cudaArray_t arr = nullptr;
    cudaError_t e = cudaMalloc3DArray(&arr, &ch, make_cudaExtent(S, S, layers), cudaArrayLayered);
    if (e != cudaSuccess) return e;
    *out_arr = arr;
    cudaMemcpy3DParms p;
    memset(&p, 0, sizeof p);
    p.srcPtr = make_cudaPitchedPtr((void*)host, (size_t)S * 4, S, S);
    p.dstArray = arr;
    p.extent = make_cudaExtent(S, S, layers);
    p.kind = cudaMemcpyHostToDevice;
    if ((e = cudaMemcpy3D(&p)) != cudaSuccess) return e;
    cudaResourceDesc rd;
    memset(&rd, 0, sizeof rd);
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = arr;
    cudaTextureDesc td;
    memset(&td, 0, sizeof td);
    td.addressMode[0] = td.addressMode[1] = td.addressMode[2] = cudaAddressModeWrap;
    td.filterMode = cudaFilterModeLinear;
    td.readMode = cudaReadModeNormalizedFloat;
    td.normalizedCoords = 1;
    td.sRGB = 0;
    cudaTextureObject_t tex = 0;
    e = cudaCreateTextureObject(&tex, &rd, &td, nullptr);
    *out_obj = (uint64_t)tex;
    return e;
}

// V3 sky: w x h RGBA16F equirectangular, wrap U (azimuth), clamp V (zenith..nadir), bilinear, sRGB = 0.
static cudaError_t make_sky(const uint16_t* host, int w, int h, uint64_t* out_obj, void** out_arr) {
    *out_obj = 0;
    *out_arr = nullptr;
    if (!host || w <= 0 || h <= 0) return cudaSuccess;
    if (cs2_render_create_sky_texture) {
        int rc = cs2_render_create_sky_texture(host, w, h, out_obj, out_arr);
        return rc == 0 ? cudaSuccess : (rc > 0 ? (cudaError_t)rc : cudaErrorMemoryAllocation);
    }
    cudaChannelFormatDesc ch = cudaCreateChannelDescHalf4();
    cudaArray_t arr = nullptr;
    cudaError_t e = cudaMallocArray(&arr, &ch, w, h);
    if (e != cudaSuccess) return e;
    *out_arr = arr;
    if ((e = cudaMemcpy2DToArray(arr, 0, 0, host, (size_t)w * 8, (size_t)w * 8, h, cudaMemcpyHostToDevice)) != cudaSuccess) return e;
    cudaResourceDesc rd;
    memset(&rd, 0, sizeof rd);
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = arr;
    cudaTextureDesc td;
    memset(&td, 0, sizeof td);
    td.addressMode[0] = cudaAddressModeWrap;
    td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModeLinear;
    td.readMode = cudaReadModeElementType;
    td.normalizedCoords = 1;
    cudaTextureObject_t tex = 0;
    e = cudaCreateTextureObject(&tex, &rd, &td, nullptr);
    *out_obj = (uint64_t)tex;
    return e;
}

// 2D lightmap texture (clamp, bilinear, normalized coords, sRGB = 0).
static cudaError_t make_lm(const void* host, int S, cudaChannelFormatDesc ch, size_t px_bytes, cudaTextureReadMode rm,
                           uint64_t* out_obj, void** out_arr) {
    cudaArray_t arr = nullptr;
    cudaError_t e = cudaMallocArray(&arr, &ch, S, S);
    if (e != cudaSuccess) return e;
    *out_arr = arr;
    if ((e = cudaMemcpy2DToArray(arr, 0, 0, host, (size_t)S * px_bytes, (size_t)S * px_bytes, S, cudaMemcpyHostToDevice)) != cudaSuccess)
        return e;
    cudaResourceDesc rd;
    memset(&rd, 0, sizeof rd);
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = arr;
    cudaTextureDesc td;
    memset(&td, 0, sizeof td);
    td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModeLinear;
    td.readMode = rm;
    td.normalizedCoords = 1;
    td.sRGB = 0;
    cudaTextureObject_t tex = 0;
    e = cudaCreateTextureObject(&tex, &rd, &td, nullptr);
    *out_obj = (uint64_t)tex;
    return e;
}

// ------------------------------------------------------------------ models (GPU)
extern "C" void cs2_models_free_gpu(CS2ModelPack* d) {
    if (!d) return;
    free_tex(&d->tex_obj, &d->tex_array);
    free_tex(&d->pbr_tex_obj, &d->pbr_tex_array);
    cudaFree((void*)d->nodes);
    cudaFree((void*)d->tris);
    cudaFree((void*)d->attrs);
    cudaFree((void*)d->materials);
    free((void*)d->descs);
    memset(d, 0, sizeof *d);
}

extern "C" int cs2_models_upload_gpu(const CS2ModelPack* h, CS2ModelPack* d) {
    if (!h || !d) return fail(CS2_MAP_ERR_CUDA, "models upload: null");
    memset(d, 0, sizeof *d);
    d->hdr = h->hdr;
    if (!h->file_buf) return CS2_MAP_OK;  // empty pack: renderer falls back
    if (h->descs) {
        CS2ModelDesc* dc = (CS2ModelDesc*)malloc(sizeof(CS2ModelDesc) * CS2_NUM_MODELS);
        if (!dc) return fail(CS2_MAP_ERR_CUDA, "models upload: OOM descs");
        memcpy(dc, h->descs, sizeof(CS2ModelDesc) * CS2_NUM_MODELS);
        d->descs = dc;
    }
    const CS2ModelPackMeta& H = h->hdr;
    cudaError_t e = cudaSuccess;
    if (e == cudaSuccess) e = upload(h->nodes, H.total_nodes, &d->nodes);
    if (e == cudaSuccess) e = upload(h->tris, H.total_tris, &d->tris);
    if (e == cudaSuccess) e = upload(h->attrs, H.total_tris, &d->attrs);
    if (e == cudaSuccess) e = upload(h->materials, H.num_materials, &d->materials);
    if (e == cudaSuccess) e = make_layered_srgb(h->textures_host, (int)H.num_textures, (int)H.tex_size, &d->tex_obj, &d->tex_array);
    if (e == cudaSuccess && H.num_pbr_textures)
        e = make_layered_linear(h->pbr_textures_host, (int)H.num_pbr_textures, (int)H.pbr_tex_size, &d->pbr_tex_obj, &d->pbr_tex_array);
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        cs2_models_free_gpu(d);
        return fail(CS2_MAP_ERR_CUDA, "models upload: %s", cudaGetErrorString(e));
    }
    return CS2_MAP_OK;
}

// ------------------------------------------------------------------ map (GPU)
extern "C" void cs2_map_free_gpu(CS2Map* d) {
    if (!d) return;
    free_tex(&d->tex_obj, &d->tex_array);
    free_tex(&d->lm_irr_obj, &d->lm_irr_array);
    free_tex(&d->lm_shd_obj, &d->lm_shd_array);
    free_tex(&d->pbr_tex_obj, &d->pbr_tex_array);
    free_tex(&d->sky_obj, &d->sky_array);
    cudaFree((void*)d->phys_nodes);
    cudaFree((void*)d->phys_tris);
    cudaFree((void*)d->vis_nodes);
    cudaFree((void*)d->vis_tris);
    cudaFree((void*)d->vis_attrs);
    cudaFree((void*)d->materials);
    cudaFree((void*)d->nav_areas);
    cudaFree((void*)d->nav_next_hop);
    cudaFree((void*)d->nav_grid);
    cs2_models_free_gpu(&d->models);
    memset(d, 0, sizeof *d);
}

extern "C" int cs2_map_upload_gpu(const CS2Map* h, CS2Map* d) {
    if (!h || !d || !h->file_buf) return fail(CS2_MAP_ERR_CUDA, "upload: invalid host map");
    memset(d, 0, sizeof *d);
    d->hdr = h->hdr;
    const CS2MapHeader& H = h->hdr;
    const size_t NA = H.num_nav_areas;
    cudaError_t e = cudaSuccess;
#define UP(field, n) \
    if (e == cudaSuccess) e = upload(h->field, (size_t)(n), &d->field);
    UP(phys_nodes, H.num_phys_nodes)
    UP(phys_tris, H.num_phys_tris)
    UP(vis_nodes, H.num_vis_nodes)
    UP(vis_tris, H.num_vis_tris)
    UP(vis_attrs, H.num_vis_tris)
    UP(materials, H.num_materials)
    UP(nav_areas, NA)
    UP(nav_next_hop, NA * NA)
    UP(nav_grid, NA ? (size_t)H.nav_grid_res * H.nav_grid_res : 0)
#undef UP
    if (e == cudaSuccess) e = make_layered_srgb(h->textures_host, (int)H.num_textures, (int)H.tex_size, &d->tex_obj, &d->tex_array);
    if (e == cudaSuccess && H.lm_size) {
        e = make_lm(h->lm_irr_host, (int)H.lm_size, cudaCreateChannelDescHalf4(), 8, cudaReadModeElementType, &d->lm_irr_obj,
                    &d->lm_irr_array);
        if (e == cudaSuccess)
            e = make_lm(h->lm_shd_host, (int)H.lm_size, cudaCreateChannelDesc<uchar4>(), 4, cudaReadModeNormalizedFloat,
                        &d->lm_shd_obj, &d->lm_shd_array);
    }
    if (e == cudaSuccess && H.num_pbr_textures)
        e = make_layered_linear(h->pbr_textures_host, (int)H.num_pbr_textures, (int)H.pbr_tex_size, &d->pbr_tex_obj, &d->pbr_tex_array);
    if (e == cudaSuccess && H.sky_w && H.sky_h) e = make_sky(h->sky_host, (int)H.sky_w, (int)H.sky_h, &d->sky_obj, &d->sky_array);
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        cs2_map_free_gpu(d);
        return fail(CS2_MAP_ERR_CUDA, "upload: %s", cudaGetErrorString(e));
    }
    if (cs2_models_upload_gpu(&h->models, &d->models) != CS2_MAP_OK) {
        char why[512];
        snprintf(why, sizeof why, "%s", g_err);
        cs2_map_free_gpu(d);
        return fail(CS2_MAP_ERR_CUDA, "upload: %s", why);
    }
    return CS2_MAP_OK;
}
