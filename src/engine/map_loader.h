/* .cs2map v3 / .cs2mdl v4 host loader + CUDA uploader. Writers: csrc/baker/cs2_bake.cpp
 * (maps) and csrc/baker/cs2_bake_models.cpp (shared character + weapon model pack).
 *
 * Data conventions (in addition to cs2_types.h):
 *  - Coordinates: Source 2 Z-up inches.
 *  - BVH: node 0 is the root; internal nodes have count == 0 and children at
 *    left_first, left_first + 1; leaves have count > 0 and first prim
 *    -(left_first + 1). Primitive arrays are stored in leaf order (no index array).
 *    Model sub-BVHs (CS2ModelDesc): node indices relative to node_offset, leaf
 *    primitive indices relative to tri_offset.
 *  - CS2PhysTri::surf_type is a CS2SurfaceType. CS2_SURF_CLIP means "blocks
 *    player movement only" (playerclip, sky clip, ladders, bullet-passable
 *    chainlink/railings); bullets should ignore it. CS2PhysTri::pad1 holds
 *    CS2_PHYS_FLAG_* bits (read with cs2_phys_flags()). Grenade-only clip and
 *    audio blockers are not baked.
 *  - CS2VisTriAttr::color_rgba8: averaged COLOR_0, byte 0 = R ... byte 3 = A.
 *    flags: CS2_TRI_ALPHA_TEST (glTF MASK, cut at material.alpha_cutoff), CS2_TRI_DOUBLE_SIDED,
 *    CS2_TRI_HAS_LM (lmuv0..2 valid), CS2_TRI_ALPHA_BLEND (glTF BLEND overlay: decals,
 *    signs, road striping, glass, water; material.flags carries the same bit).
 *  - Lightmap UVs come from the LAST exported TEXCOORD set of each primitive (TEXCOORD_2 if
 *    present, else TEXCOORD_1; values in [0,1]). Texel (x, y) = (u * lm_size, v * lm_size),
 *    row 0 = v 0 (same top-left origin as glTF UVs; ray-verified at bake time).
 *  - lm_irradiance: lm_size^2 RGBA16F linear HDR irradiance (A = 1).
 *  - lm_shadows: lm_size^2 RGBA8, Valve's direct_light_shadows bytes unchanged.
 *    R = SUN SHADOW AMOUNT: 255 = sun occluded, 0 = sun visible (ray-verified 79-87%
 *    agreement on all 4 maps; sun visibility = 1 - R). G/B/A are the other light slots.
 *  - Albedo textures: num_textures layers of tex_size^2 RGBA8, sRGB-encoded (resampled in
 *    linear light). GPU texture objects use sRGB = 1, so fetches return LINEAR albedo.
 *  - V3 PBR: num_pbr_textures layers of pbr_tex_size^2 (256) LINEAR RGBA8, one per unique (normal PNG,
 *    metallicRoughness PNG, roughnessFactor, metallicFactor): R,G = tangent-space normal x,y ([0,255] ->
 *    [-1,1], glTF +Y = +V convention), B = roughness, A = metallic (texture * factor already folded in
 *    when a texture is absent: B = roughnessFactor, A = metallicFactor). material.pbr_layer indexes it
 *    (-1 = none). GPU: sRGB = 0, wrap, trilinear mips (renderer path).
 *  - V3 sky: sky_w x sky_h (1024 x 512) RGBA16F linear HDR equirectangular (Valve skybox EXR, area-
 *    downsampled in linear light). Row 0 = zenith, v = acos(d.z) / pi; column u = (atan2(d.y, d.x) +
 *    sky_yaw_deg * pi / 180) / 2pi + 0.5 (wrap). GPU: wrap U, clamp V, bilinear.
 *  - Nav: num_nav_areas hull-0 areas from Valve's .nav v36. nav_next_hop[src * N + dst] = next
 *    area from src toward dst on the shortest path (edge weight = center distance, directed
 *    connections + ladders), 0xFFFF if unreachable, [a * N + a] = a. nav_grid[cy * res + cx]
 *    over [nav_grid_min, nav_grid_max] (cell = extent / res) = area containing the cell center
 *    (largest footprint where floors stack), else nearest within one cell diagonal, else -1.
 */
#pragma once
#include <string.h>

#include "engine/types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CS2_PHYS_FLAG_PLAYERCLIP  (1u << 0)
#define CS2_PHYS_FLAG_PASSBULLETS (1u << 1)
#define CS2_PHYS_FLAG_SKY         (1u << 2)
#define CS2_PHYS_FLAG_LADDER      (1u << 3)
#define CS2_PHYS_FLAG_WINDOW      (1u << 4)
#define CS2_PHYS_FLAG_NO_PLAYER   (1u << 5)

#define CS2_MODELS_DEFAULT_PATH "data/cache/cs2_models.cs2mdl"

static inline CS2_HD uint32_t cs2_phys_flags(const CS2PhysTri* t) {
    uint32_t f;
    memcpy(&f, &t->pad1, sizeof f);
    return f;
}

/* Error codes (0 = success). */
#define CS2_MAP_OK          0
#define CS2_MAP_ERR_IO     -1
#define CS2_MAP_ERR_FORMAT -2
#define CS2_MAP_ERR_CUDA   -3

/* Load a .cs2map v2 into host memory. Validates magic, version, tex_size, lm_size,
 * nav_grid_res, every section's bounds/alignment, BVH roots, material/texture index
 * ranges and nav index ranges. Also loads the model pack from $CS2_MODELS_PATH (if set)
 * else CS2_MODELS_DEFAULT_PATH into out_map->models; a missing/invalid pack fails the load. */
int  cs2_map_load_host(const char* path, CS2Map* out_map);
void cs2_map_free_host(CS2Map* map);

/* Upload a host map (and its models) to the current CUDA device. dev_map->hdr is a copy
 * of the host header; all array pointers are device pointers.
 *  - world textures: one layered sRGB=1 texture (wrap/linear/normalized float). When
 *    cs2_render_create_texture_array is linked in (any binary linking csrc/render) it is
 *    trilinear-mipmapped; otherwise single-level. CS2_NO_MIPMAPS=1 forces single-level.
 *  - lm_irr_obj: lm_size^2 RGBA16F tex2D, clamp, linear, normalized coords, element type.
 *  - lm_shd_obj: lm_size^2 RGBA8 tex2D, clamp, linear, normalized coords, normalized float.
 *  - nav_areas / nav_next_hop / nav_grid device buffers.
 *  - models: device nodes/tris/attrs/materials + their own sRGB=1 layered tex_obj. */
int  cs2_map_upload_gpu(const CS2Map* host_map, CS2Map* dev_map);
void cs2_map_free_gpu(CS2Map* dev_map);

/* Standalone model pack (.cs2mdl v4, 222 slots) load/upload/free. */
int  cs2_models_load_host(const char* path, CS2ModelPack* out);
void cs2_models_free_host(CS2ModelPack* mp);
int  cs2_models_upload_gpu(const CS2ModelPack* host, CS2ModelPack* dev);
void cs2_models_free_gpu(CS2ModelPack* dev);

/* Last error message (thread-local, never NULL). */
const char* cs2_map_last_error(void);

#ifdef __cplusplus
}
#endif
