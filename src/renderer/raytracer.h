#pragma once
/* cs2sim Lane C: batched CUDA BVH2 raytracer (sm_120), Zero-Crutch V2.
 *
 * Conventions
 *   - World: Source 2 Z-up inches. Player pos = feet origin; eye = pos.z + lerp(64.09, 46, duck_amount).
 *   - Angles in degrees. yaw about +Z (0 = +X); pitch positive = look DOWN (Source convention).
 *   - fov_deg is the HORIZONTAL field of view; vertical = 2*atan(tan(fov/2) * H / W).
 *   - Output rows top-to-bottom. RGB is sRGB-encoded uint8 after ACES filmic tone mapping of linear HDR
 *     radiance. Depth is fp16 planar view-space Z in inches (65504 = sky / miss). Viewmodel pixels report
 *     the viewmodel's own depth; smoke/fire/BLEND overlays do not change depth.
 *   - `dev_map` is a HOST-resident CS2Map whose array pointers point to DEVICE memory:
 *       vis_nodes/vis_tris/vis_attrs/materials + tex_obj: layered RGBA8 texture created by
 *         cs2_render_create_texture_array() (sRGB=1: fetches return LINEAR albedo; trilinear mips).
 *       lm_irr_obj / lm_shd_obj (optional, used when hdr.lm_size > 0): 2D normalized-coord textures,
 *         RGBA16F baked irradiance (read as float) and RGBA8 Valve direct_light_shadows mask
 *         (normalized float, R = sun shadow amount, visibility = 1 - R), e.g. from
 *         cs2_render_create_lightmaps(). Used for tris with CS2_TRI_HAS_LM.
 *       models (optional, used when models.hdr.num_models >= 2): CS2ModelPack with device nodes/tris/
 *         attrs/materials and its own sRGB layered tex_obj. Each CS2ModelDesc sub-BVH uses node indices
 *         relative to node_offset and leaf primitive indices relative to tri_offset. .cs2mdl v3 slots
 *         (cs2_types.h): 0..19 animated character poses (x-forward / y-left / z-up, feet at the origin,
 *         attach_* = animated `wpn` bone frame), 20..25 weapons in `weapon`-bone-local space (barrel +x),
 *         26..61 first-person viewmodels (gloved arms + weapon) in Source 2 eye space. Pose, viewmodel
 *         state and the AWP scope are chosen per frame from CS2PlayerState. With num_models == 0 a small
 *         capsule/procedural fallback is drawn instead.
 *   - Triangle flags: CS2_TRI_ALPHA_TEST cut at material.alpha_cutoff (0 -> 0.5) inside traversal;
 *     CS2_TRI_ALPHA_BLEND overlays are alpha-composited over the closest opaque hit (2 nearest kept)
 *     and cast no shadows.
 *   - Grenades / smokes / fires come from CS2EnvState; ttl and max_ttl are in SECONDS. Smoke clouds
 *     bloom over their first 0.5 s and fade over their last 2 s. players[controlled].flash_alpha in
 *     [0,1] blends the final frame toward white.
 *   - All d_* pointers are device pointers; cfg / cams-size args are host values.
 *   - Every int-returning function returns 0 on success, otherwise a cudaError_t / -1.
 */
#include <stdint.h>
#include <cuda_runtime.h>
#include "engine/types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int width;
    int height;
    float fov_deg;      /* default 90.0f */
    int shadows;        /* 0 = baked sun shadows only (lightmaps / probes); 1 = + ray-traced sun shadows */
    int draw_viewmodel; /* 1 = draw first-person weapon model + crosshair + muzzle flash */
    int draw_players;   /* 1 = draw real 3D CT/T player models with held weapons */
    int output_depth;   /* 1 = also write fp16 depth [N, H, W] */
    int aa_samples;     /* 0/1 = 1 SPP (fast RL/WM default, memset-0 safe); >= 2 = 2x rotated-grid SSAA
                           averaged in linear HDR before tone mapping */
    /* V6 configurable video, graphics, viewmodel, and skin settings (all 0 = CS2 default) */
    float exposure_override; /* <= 0 -> auto; > 0 -> scale multiplier on kExposure */
    float gamma;             /* <= 0 -> 2.2 (CS2 r_fullscreen_gamma) */
    float vm_fov_deg;        /* <= 0 -> 68.0 (CS2 viewmodel_fov) */
    float vm_off_x;          /* CS2 viewmodel_offset_x (active when vm_off_custom != 0) */
    float vm_off_y;          /* CS2 viewmodel_offset_y forward (active when vm_off_custom != 0) */
    float vm_off_z;          /* CS2 viewmodel_offset_z up/down (active when vm_off_custom != 0) */
    int   vm_off_custom;     /* 0 = Classic preset (2.5, 0.0, -1.5); 1 = use vm_off_x/y/z */
    float lut_strength;      /* [0,1] Valve 32x32x32 3D Color Correction LUT blend (0 = off) */
    float contact_ao;        /* [0,1] grounded foot contact shadow AO (0 -> off for RL, e.g. 0.45 for high) */
    int   weapon_skin;       /* 0=default, 1=fade, 2=crimson_web, 3=doppler_ruby, 4=asiimov, 5=redline, 6=printstream */
    int   glove_skin;        /* 0=default, 1=crimson_kimono, 2=sport_vice, 3=specialist_fade */
    /* V7 isolated post-processing & Valve .vpost lighting/fog/bloom/SSAO (all 0 = fast single-pass RL mode) */
    float ssao_strength;     /* [0,1] 12-tap Vogel-disk depth-buffer SSAO (0 = off, e.g. 0.30 for high) */
    float ssao_radius;       /* <= 0 -> 16.0 in world-space SSAO radius */
    float bloom_scale;       /* 0 = off; 1.0 = exact Valve .vpost_c 3-pass 1/4-res HDR bloom */
    int   use_vpost_tonemap; /* 0 = Hable W=11.2; 1 = Valve exact per-map .vpost_c curve (A..W) */
    int   use_vpost_fog;     /* 0 = aerial perspective; 1 = Valve env_cubemap_fog / env_gradient_fog */
    int   use_local_lights;  /* 0 = off; 1 = up to 64 Valve local lights on unlightmapped surfaces */
    /* V8 continuous GPU skeletal skinning + cosmetic knife override + decals (all 0 = RL fast path) */
    int   continuous_skinning; /* 0 = 49 baked poses (404k FPS RL); 1 = live GPU LBS + 14-level BVH refit */
    int   knife_id;            /* 0 = use player.knife_def_id; >=500 = override cosmetic knife (507=Karambit etc.) */
} CS2RenderConfig;

typedef struct {
    float pos[3];
    float radius;
    float normal[3];
    int32_t kind; /* 0 = bullet impact, 1 = blood splatter */
} CS2Decal;

typedef struct {
    float pos[3];
    float range;
    float color[3]; /* linear radiance (sRGB->lin * brightness) */
    float kind;     /* 0=omni2, 1=rect, 2=barn */
} CS2LocalLight;

typedef struct {
    uint32_t magic;       /* 0x50563243 'CVP2' */
    uint32_t version;     /* 1 */
    int32_t  has_tonemap;
    float    tm_A, tm_B, tm_C, tm_D, tm_E, tm_F, tm_W;
    float    min_exposure, max_exposure;
    int32_t  has_bloom;
    float    bloom_add_strength;
    float    bloom_screen_strength;
    float    bloom_threshold;
    float    bloom_threshold_width;
    float    fog_start, fog_end, fog_exp, fog_max_opacity;
    float    fog_color[3];
    float    sun_brightness;
    float    sky_brightness_scale;
    int32_t  num_lights;
    CS2LocalLight lights[64];
} CS2MapVisualProfile;

/* Load/clear Valve's 32x32x32 RGBA8 3D Color Correction LUT (131072 bytes from .vpost_c) onto the current GPU. */
int  cs2_render_load_lut32(const char* lut32_bin_path);
void cs2_render_clear_lut32(void);
/* Load/clear Valve's per-map binary visual profile (<map>_vprof.bin, 2156 bytes) into GPU __constant__ memory. */
int  cs2_render_load_visual_profile(const char* vprof_bin_path);
void cs2_render_clear_visual_profile(void);
/* Load/clear continuous GPU skeletal skinning bundle (cs2_skel.bin) onto current GPU. */
int  cs2_render_load_skeleton(const char* skel_bin_path);
void cs2_render_clear_skeleton(void);
/* Upload up to 32 live world combat decals (bullet holes & blood splatters) into GPU __constant__ memory. */
int  cs2_render_set_decals(const CS2Decal* decals, int count);

/* Render the controlled player's view of every env: d_rgb_out [num_envs, H, W, 3]. */
int cs2_render_batch_gpu(
    const CS2EnvState* d_envs,
    int num_envs,
    const CS2Map* dev_map,
    const CS2RenderConfig* cfg,
    uint8_t* d_rgb_out,    /* [num_envs, H, W, 3] uint8 RGB */
    uint16_t* d_depth_out, /* optional [num_envs, H, W] fp16 depth (may be NULL) */
    cudaStream_t stream
);

/* Render from explicit camera list [num_cams] (for hero screenshots / multi-view eval) */
typedef struct {
    float pos[3];  /* eye position (not feet) */
    float yaw;
    float pitch;
    float fov_deg; /* <= 0 -> use cfg->fov_deg */
} CS2Camera;

int cs2_render_cameras_gpu(
    const CS2Camera* d_cams,
    int num_cams,
    const CS2EnvState* d_env_optional, /* may be NULL; if set, draws players/grenades/smoke from env 0 */
    const CS2Map* dev_map,
    const CS2RenderConfig* cfg,
    uint8_t* d_rgb_out,
    uint16_t* d_depth_out,
    cudaStream_t stream
);

/* Build the layered, mipmapped texture the renderer expects from host RGBA8 [num_layers, size, size, 4]
 * (sRGB albedo, alpha = cutout/blend mask). Any tex_size works (full chain down to 1x1). Mips are box-
 * filtered in LINEAR light and re-encoded to sRGB8; alpha mips are plain coverage averages (the renderer
 * alpha-tests them with a hashed threshold beyond LOD 0, so distant fences keep true coverage). The texture
 * object has sRGB=1 (hardware decode on fetch). Free with cs2_render_destroy_texture_array. */
int cs2_render_create_texture_array(const uint8_t* host_rgba, int num_layers, int tex_size,
                                    uint64_t* out_tex_obj, void** out_array);
void cs2_render_destroy_texture_array(uint64_t tex_obj, void* array);

/* V3: same mip pipeline for LINEAR data (PBR layers: normal xy, roughness, metallic): raw box-filtered mips,
 * sRGB = 0. Free with cs2_render_destroy_texture_array. */
int cs2_render_create_linear_texture_array(const uint8_t* host_rgba, int num_layers, int tex_size,
                                           uint64_t* out_tex_obj, void** out_array);
/* V3: equirectangular RGBA16F sky [h, w, 4 half] (row 0 = zenith): wrap U, clamp V, bilinear, float reads.
 * Array is a cudaArray_t (free with cudaDestroyTextureObject + cudaFreeArray). */
int cs2_render_create_sky_texture(const uint16_t* host_rgba16f, int w, int h, uint64_t* out_tex_obj, void** out_array);

/* Build the two lightmap textures from host RGBA16F irradiance [lm_size^2 * 4 half] and RGBA8 shadow
 * mask [lm_size^2 * 4] (clamp, bilinear, normalized coords). Arrays are cudaArray_t. */
int cs2_render_create_lightmaps(const uint16_t* host_irr_rgba16f, const uint8_t* host_shd_rgba8, int lm_size,
                                uint64_t* out_irr_obj, void** out_irr_array,
                                uint64_t* out_shd_obj, void** out_shd_array);
void cs2_render_destroy_lightmaps(uint64_t irr_obj, void* irr_array, uint64_t shd_obj, void* shd_array);

/* Save host RGB [H, W, 3] or contact sheet [rows*H, cols*W, 3] to PNG using stb_image_write.h */
int cs2_save_rgb_png(const char* path, const uint8_t* rgb, int w, int h);
int cs2_save_contact_sheet_png(const char* path, const uint8_t* batch_rgb, int n, int w, int h, int cols);

#ifdef __cplusplus
}
#endif
