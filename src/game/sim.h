#pragma once
/* =========================================================================
 * cs2_sim.h -- C ABI for the batched CS2 simulator (CPU reference + CUDA).
 *
 * Map arguments:
 *   host_map : CS2Map whose array pointers are host memory.
 *   dev_map  : CS2Map whose array pointers are device memory. The CS2Map struct
 *              itself may live in host memory (passed by value to kernels) or in
 *              device memory (copied to host once per call).
 * All GPU entry points are asynchronous on `stream` and return a cudaError_t (as int).
 * Rewards/dones are optional (NULL allowed).
 * ========================================================================= */
#include <stdint.h>
#include <cuda_runtime_api.h>
#include "engine/types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---- CPU reference ---- */
void cs2_sim_reset_cpu(CS2EnvState* envs, int n, const CS2Map* host_map, uint32_t seed, uint8_t mode);
void cs2_sim_step_cpu(CS2EnvState* envs, const CS2Action* acts, int n, const CS2Map* host_map, int ticks_per_step);
void cs2_sim_step_cpu_ex(CS2EnvState* envs, const CS2Action* acts, float* rewards, uint8_t* dones, int n,
                         const CS2Map* host_map, int ticks_per_step, int auto_reset);
void cs2_sim_step_discrete_cpu(CS2EnvState* envs, const int32_t* act_ids, float* rewards, uint8_t* dones, int n,
                               const CS2Map* host_map, int ticks_per_step, int auto_reset);
void cs2_sim_extract_obs_cpu(const CS2EnvState* envs, float* legal_obs, float* priv_obs, int n, const CS2Map* host_map);

/* ---- CUDA batched ---- */
/* Threads per block used for env-per-thread kernels at batch n (shrinks so the grid covers >= 2x SMs). */
int cs2_sim_block_size(int n);
int cs2_sim_reset_gpu(CS2EnvState* d_envs, int n, const CS2Map* dev_map, uint32_t seed, uint8_t mode, cudaStream_t stream);
int cs2_sim_step_gpu(CS2EnvState* d_envs, const CS2Action* d_acts, float* d_rewards, uint8_t* d_dones, int n,
                     const CS2Map* dev_map, int ticks_per_step, int auto_reset, cudaStream_t stream);
int cs2_sim_step_discrete_gpu(CS2EnvState* d_envs, const int32_t* d_act_ids, float* d_rewards, uint8_t* d_dones, int n,
                              const CS2Map* dev_map, int ticks_per_step, int auto_reset, cudaStream_t stream);
int cs2_sim_extract_obs_gpu(const CS2EnvState* d_envs, float* d_legal_obs, float* d_priv_obs, int n,
                            const CS2Map* dev_map, cudaStream_t stream);

/* ---- Valve oracle replay (movement only, CPU) ----
 * Starts a lone player at pos0/vel0/yaw0/pitch0 (flags0: CS2_FL_* bits, duck0: 0..1,
 * weapon_id sets max speed) and applies acts[t] for t = 0..n_ticks-1, delta_yaw/pitch
 * applied in full each tick. Writes per-tick post-move pos/vel (n_ticks*3 floats) and
 * flags (n_ticks). Any output may be NULL. Returns ticks simulated. */
int cs2_sim_oracle_replay_cpu(const CS2Map* host_map, const float pos0[3], const float vel0[3],
                              float yaw0, float pitch0, uint32_t flags0, float duck0, int weapon_id,
                              const CS2Action* acts, int n_ticks,
                              float* out_pos, float* out_vel, uint16_t* out_flags);

#ifdef __cplusplus
}
#endif
