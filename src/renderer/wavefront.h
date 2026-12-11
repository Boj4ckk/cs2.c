#pragma once
#include <cuda_runtime.h>
#include <stdint.h>
#include "engine/types.h"
#include "renderer/raytracer.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Separate fast RL-oriented renderer (shares device helpers via cs2_render_common.cuh;
 * native full-fidelity cs2_render.cu stays intact).
 *   opt_level == 1: Pure-CUDA Wavefront + VM early-Z + ParProbe (~324k FPS Dust2, bit-exact)
 *   opt_level == 2: OptiX 9 RT Cores Packed VW + ParProbe (~964k FPS Dust2 / 743k Inferno, 48.5 / 56.3 dB)
 */
int cs2_render_fast_batch_gpu(const CS2EnvState* d_envs, int num_envs, const CS2Map* dev_map,
                              const CS2RenderConfig* cfg, int opt_level,
                              uint8_t* d_rgb_out, uint16_t* d_depth_out, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
