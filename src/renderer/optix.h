#pragma once
#include <cuda_runtime.h>
#include <stdint.h>
#include "engine/types.h"

#ifdef __cplusplus
extern "C" {
#endif

static constexpr int kCS2OptixMaxBlend = 4;

struct alignas(16) CS2OptixCam {
    float3 eye;
    float  tx;
    float3 fwd;
    float  ty;
    float3 right;
    float  pix_angle;
    float3 up;
    float  vm_tx;
    float3 vm_org;
    float  vm_ty;
    float3 vm_f;
    int32_t vm_slot;
    float3 vm_l;
    int32_t vm_wpn_slot;
    float3 vm_u;
    int32_t draw_vm;
    float3 vm_wpn_org;
    int32_t vm_px0;
    float3 vm_wpn_f;
    int32_t vm_py0;
    float3 vm_wpn_l;
    int32_t vm_px1;
    float3 vm_wpn_u;
    int32_t vm_py1;
};

struct alignas(16) CS2OptixPlayer {
    float3 pos;
    float  cy;
    float3 bmin;
    float  sy;
    float3 bmax;
    float  zs;
    float3 w_org;
    int32_t body;
    float3 w_f;
    int32_t wpn;
    float3 w_l;
    int32_t onscreen;
    float3 w_u;
    int32_t valid;
};

struct CS2OptixHit {
    float   t, b1, b2;
    int32_t tri;
};

struct CS2OptixVmHit {
    float   t, b1, b2;
    int32_t tri;
    int32_t hit_wpn;
};

struct CS2OptixPlayerHit {
    float   t, b1, b2;
    int32_t tri;
    int32_t player;
    int32_t part;   /* 10 = body mesh, 11 = weapon mesh */
};

struct CS2OptixBlendRec {
    float   t[kCS2OptixMaxBlend];
    float   b1[kCS2OptixMaxBlend];
    float   b2[kCS2OptixMaxBlend];
    int32_t tri[kCS2OptixMaxBlend];
    int32_t n;
};

struct CS2OptixLaunchParams {
    uint64_t                 gas;            /* World OptixTraversableHandle */
    const uint64_t*          model_gas;      /* [CS2_NUM_MODELS] OptixTraversableHandle */
    const uint32_t*          model_tri_off;  /* [CS2_NUM_MODELS] base tri offset in dev_map->models.tris */
    const float4*            model_bmin;     /* [CS2_NUM_MODELS] local AABB min */
    const float4*            model_bmax;     /* [CS2_NUM_MODELS] local AABB max */
    const CS2OptixCam*       cams;
    const CS2OptixPlayer*    players;        /* [num_envs * CS2_MAX_PLAYERS] */
    const int32_t*           any_player;     /* [num_envs] */
    uint8_t*                 vm_hit_mask;
    int32_t                  W, H, num_envs;
    int32_t                  num_mats;
    int32_t                  tex_size;
    int32_t                  mode;           /* 0=world, 1=vm, 2=players, 3=fused(vm+world+players) */
    const float4*            tris;
    const CS2VisTriAttr*     attrs;
    const CS2Material*       mats;
    uint64_t                 tex;
    CS2OptixHit*             out_hits;
    CS2OptixBlendRec*        out_blends;
    uint8_t*                 out_blend_n;
    CS2OptixVmHit*           out_vm;
    CS2OptixPlayerHit*       out_pl;
};

/* Initialize OptiX 9 context, build compacted world GAS + all 492 model GASes, and load optixir_path. */
int cs2_optix_world_init(const CS2Map* dev_map, const char* optixir_path);

/* mode: 0 = world only, 1 = viewmodel only, 2 = players only, 3 = fused (VM -> World -> Players) */
int cs2_optix_launch(int mode, const CS2OptixCam* d_cams, const CS2OptixPlayer* d_players,
                     const int32_t* d_any_player, int num_envs, int W, int H,
                     uint8_t* d_vm_hit_mask, CS2OptixVmHit* d_vm,
                     CS2OptixHit* d_hits, CS2OptixBlendRec* d_blends, uint8_t* d_blend_n,
                     CS2OptixPlayerHit* d_pl, cudaStream_t stream);

/* Backwards-compatible world-only helper */
int cs2_optix_world_trace(const CS2OptixCam* d_cams, int num_envs, int W, int H,
                          const uint8_t* d_vm_hit_mask,
                          CS2OptixHit* d_hits, CS2OptixBlendRec* d_blends, uint8_t* d_blend_n,
                          cudaStream_t stream);

/* Initialize single-pass OptiX raytrace+shade pipeline (call after cs2_optix_world_init). */
int cs2_optix_full_init(const char* full_optixir_path, const void* host_models_ref, size_t models_ref_bytes);

/* Launch single-pass OptiX raytrace+shade. First 4 uint64_t slots of fparams_host are filled with
 * (gas, d_model_gas, d_model_tri_off, d_models_ref) automatically. */
int cs2_optix_full_launch(void* fparams_host, size_t fparams_bytes, int W, int H, int num_envs, cudaStream_t stream);

void cs2_optix_world_shutdown(void);

#ifdef __cplusplus
}
#endif
