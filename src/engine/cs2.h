#pragma once
/* Zero-copy C ABI over the batched GPU CS2 simulator + renderer (out/bin/libcs2.so).
 * All *_into functions take caller-owned CUDA device pointers and enqueue asynchronously on stream_ptr. */
#include <stdint.h>
#include "engine/types.h"
#include "renderer/raytracer.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Render backends selectable via cs2_wm_set_render_config() */
#define CS2_WM_BACKEND_NATIVE    0   /* Full-fidelity CUDA raytracer (postFX, 2xAA, live skinning) */
#define CS2_WM_BACKEND_CUDA_FAST 1   /* Wavefront CUDA fast path (~334k FPS Dust2 @ 64x64, bit-exact) */
#define CS2_WM_BACKEND_OPTIX     2   /* OptiX 9 RT Cores fast path (~945k FPS Dust2 @ 64x64, 48.5 dB) */

const char* cs2_wm_last_error(void);
int         cs2_wm_api_version(void);

void* cs2_wm_create(const char* cs2map_path, int num_envs, int width, int height,
                    int shadows, int mode, uint32_t seed);

/* Cree une simulation sur une arene synthetique generee en memoire.
 * Aucun fichier .cs2map ni asset Steam requis. */
void* cs2_wm_create_synthetic(int num_envs, int width, int height,
                              int shadows, int mode, uint32_t seed);
void  cs2_wm_destroy(void* handle);
int   cs2_wm_reset(void* handle, uint32_t seed, uint64_t stream_ptr);

/* Configure all individual CS2RenderConfig knobs + backend (0=native, 1=cuda_fast, 2=optix). */
int   cs2_wm_set_render_config(void* handle, const CS2RenderConfig* cfg, int backend);
int   cs2_wm_load_config_yaml(void* handle, const char* yaml_path);
void  cs2_wm_set_render_flags(void* handle, int draw_viewmodel, int draw_players, int shadows);

/* Optional asset loaders (pass NULL to skip any asset). */
int   cs2_wm_load_visual_assets(void* handle, const char* vprof_path, const char* lut32_path,
                                const char* skel_path, const char* optixir_path);

int   cs2_wm_render_into(void* handle, void* d_rgb_u8, void* d_depth_u16, uint64_t stream_ptr);
int   cs2_wm_get_obs_into(void* handle, void* d_legal_obs_f32, void* d_priv_obs_f32, uint64_t stream_ptr);
int   cs2_wm_step_continuous_into(void* handle, const void* d_actions_f32_6, int ticks_per_step, int auto_reset,
                                  void* d_rgb_u8, void* d_depth_u16, void* d_legal_obs_f32, void* d_priv_obs_f32,
                                  void* d_rewards_f32, void* d_dones_u8, uint64_t stream_ptr);
int   cs2_wm_step_discrete_into(void* handle, const void* d_act_i32, int ticks_per_step, int auto_reset,
                                void* d_rgb_u8, void* d_depth_u16, void* d_legal_obs_f32, void* d_priv_obs_f32,
                                void* d_rewards_f32, void* d_dones_u8, uint64_t stream_ptr);

void  cs2_wm_get_map_info(void* handle, int* out_phys_tris, int* out_vis_tris, int* out_textures);
int   cs2_wm_get_map_info_v2(void* handle, int* out_i32, char* out_name);
int   cs2_wm_num_envs(void* handle);
int   cs2_wm_env_state_bytes(void);
void* cs2_wm_env_states_ptr(void* handle);
int   cs2_wm_num_discrete_actions(void);
int   cs2_wm_legal_obs_dim(void);
int   cs2_wm_priv_obs_dim(void);

#ifdef __cplusplus
}
#endif
