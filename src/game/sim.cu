/* cs2_sim.cu -- C ABI wrappers: CPU reference loops + CUDA batched kernels.
 * Build with: nvcc -O3 -arch=sm_120 --fmad=false (required for CPU==GPU bit parity). */
#include <string.h>
#include <cuda_runtime.h>
#include "game/sim.h"
#include "game/sim.cuh"

#define CS2_BLOCK 128

/* ---------------------------------------------------------------- CPU ---- */
extern "C" void cs2_sim_reset_cpu(CS2EnvState* envs, int n, const CS2Map* host_map, uint32_t seed, uint8_t mode) {
    for (int i = 0; i < n; ++i) {
        memset(&envs[i], 0, sizeof(CS2EnvState));
        cs2_env_reset(&envs[i], host_map, cs2_env_seed(seed, i), mode);
    }
}

extern "C" void cs2_sim_step_cpu_ex(CS2EnvState* envs, const CS2Action* acts, float* rewards, uint8_t* dones, int n,
                                    const CS2Map* host_map, int ticks_per_step, int auto_reset) {
    for (int i = 0; i < n; ++i) {
        CS2EnvState* e = &envs[i];
        float r = cs2_env_step(e, &acts[i], host_map, ticks_per_step);
        uint8_t d = e->done;
        if (rewards) rewards[i] = r;
        if (dones) dones[i] = d;
        if (d && auto_reset) cs2_env_auto_reset(e, host_map);
    }
}

extern "C" void cs2_sim_step_cpu(CS2EnvState* envs, const CS2Action* acts, int n, const CS2Map* host_map, int ticks_per_step) {
    cs2_sim_step_cpu_ex(envs, acts, NULL, NULL, n, host_map, ticks_per_step, 0);
}

extern "C" void cs2_sim_step_discrete_cpu(CS2EnvState* envs, const int32_t* act_ids, float* rewards, uint8_t* dones, int n,
                                          const CS2Map* host_map, int ticks_per_step, int auto_reset) {
    for (int i = 0; i < n; ++i) {
        CS2EnvState* e = &envs[i];
        CS2Action a = cs2_decode_discrete_action(act_ids[i]);
        float r = cs2_env_step(e, &a, host_map, ticks_per_step);
        uint8_t d = e->done;
        if (rewards) rewards[i] = r;
        if (dones) dones[i] = d;
        if (d && auto_reset) cs2_env_auto_reset(e, host_map);
    }
}

extern "C" void cs2_sim_extract_obs_cpu(const CS2EnvState* envs, float* legal_obs, float* priv_obs, int n, const CS2Map* host_map) {
    for (int i = 0; i < n; ++i) {
        if (legal_obs) cs2_extract_legal_obs(&envs[i], legal_obs + (size_t)i * CS2_LEGAL_OBS_DIM);
        if (priv_obs) cs2_extract_priv_obs(&envs[i], host_map, priv_obs + (size_t)i * CS2_PRIV_OBS_DIM);
    }
}

extern "C" int cs2_sim_oracle_replay_cpu(const CS2Map* host_map, const float pos0[3], const float vel0[3],
                                         float yaw0, float pitch0, uint32_t flags0, float duck0, int weapon_id,
                                         const CS2Action* acts, int n_ticks,
                                         float* out_pos, float* out_vel, uint16_t* out_flags) {
    CS2PlayerState p;
    float pz[3] = { pos0[0], pos0[1], pos0[2] };
    cs2_spawn_player(&p, 0, pz, yaw0, weapon_id, 0);
    p.vel[0] = vel0[0]; p.vel[1] = vel0[1]; p.vel[2] = vel0[2];
    p.pitch = pitch0;
    p.flags = (uint16_t)flags0;
    p.duck_amount = duck0;
    for (int t = 0; t < n_ticks; ++t) {
        cs2_step_movement_only(&p, &acts[t], host_map);
        if (out_pos) { out_pos[3 * t] = p.pos[0]; out_pos[3 * t + 1] = p.pos[1]; out_pos[3 * t + 2] = p.pos[2]; }
        if (out_vel) { out_vel[3 * t] = p.vel[0]; out_vel[3 * t + 1] = p.vel[1]; out_vel[3 * t + 2] = p.vel[2]; }
        if (out_flags) out_flags[t] = p.flags;
    }
    return n_ticks;
}

/* ---------------------------------------------------------------- GPU ---- */
/* Accept a CS2Map struct living in host or device memory; return a host copy. */
static cudaError_t cs2_resolve_map(const CS2Map* m, CS2Map* out) {
    cudaPointerAttributes at;
    cudaError_t e = cudaPointerGetAttributes(&at, m);
    if (e != cudaSuccess) { cudaGetLastError(); memcpy(out, m, sizeof(CS2Map)); return cudaSuccess; }
    if (at.type == cudaMemoryTypeDevice) return cudaMemcpy(out, m, sizeof(CS2Map), cudaMemcpyDeviceToHost);
    memcpy(out, m, sizeof(CS2Map));
    return cudaSuccess;
}

__global__ void cs2_k_reset(CS2EnvState* envs, int n, const __grid_constant__ CS2Map map, uint32_t seed, uint8_t mode) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    CS2EnvState e;
    memset(&e, 0, sizeof(CS2EnvState));
    cs2_env_reset(&e, &map, cs2_env_seed(seed, i), mode);
    envs[i] = e;
}

__global__ void cs2_k_step(CS2EnvState* envs, const CS2Action* acts, const int32_t* act_ids, float* rewards,
                           uint8_t* dones, int n, const __grid_constant__ CS2Map map, int ticks, int auto_reset) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    CS2EnvState e = envs[i];
    CS2Action a = act_ids ? cs2_decode_discrete_action(act_ids[i]) : acts[i];
    float r = cs2_env_step(&e, &a, &map, ticks);
    uint8_t d = e.done;
    if (rewards) rewards[i] = r;
    if (dones) dones[i] = d;
    if (d && auto_reset) cs2_env_auto_reset(&e, &map);
    envs[i] = e;
}

__global__ void cs2_k_obs(const CS2EnvState* envs, float* legal, float* priv, int n, const __grid_constant__ CS2Map map) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (legal) cs2_extract_legal_obs(&envs[i], legal + (size_t)i * CS2_LEGAL_OBS_DIM);
    if (priv) cs2_extract_priv_obs(&envs[i], &map, priv + (size_t)i * CS2_PRIV_OBS_DIM);
}

/* Env-per-thread kernels are latency/divergence bound: with few envs, 128-thread blocks leave most
 * SMs idle (4096 envs = 32 blocks on 188 SMs). Shrink the block until the grid covers >= 2x SMs. */
static int cs2_num_sms() {
    static int sms[64] = {0};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return 188;
    if (!sms[dev]) {
        int v = 0;
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        sms[dev] = v > 0 ? v : 188;
    }
    return sms[dev];
}
extern "C" int cs2_sim_block_size(int n) {
    /* measured (4096 duel envs, tps 4): bs 128 -> 513 ms sim/update, 32 -> 390, 16 -> 319, 8 -> 254, <8 flat */
    int bs = CS2_BLOCK, target = 2 * cs2_num_sms();
    while (bs > 8 && (n + bs - 1) / bs < target) bs >>= 1;
    return bs;
}
#undef CS2_BLOCK
#define CS2_BLOCK cs2_sim_block_size(n)
static inline int cs2_grid(int n) { return (n + CS2_BLOCK - 1) / CS2_BLOCK; }

extern "C" int cs2_sim_reset_gpu(CS2EnvState* d_envs, int n, const CS2Map* dev_map, uint32_t seed, uint8_t mode, cudaStream_t stream) {
    if (n <= 0) return cudaSuccess;
    CS2Map m;
    cudaError_t e = cs2_resolve_map(dev_map, &m);
    if (e != cudaSuccess) return (int)e;
    cs2_k_reset<<<cs2_grid(n), CS2_BLOCK, 0, stream>>>(d_envs, n, m, seed, mode);
    return (int)cudaGetLastError();
}

extern "C" int cs2_sim_step_gpu(CS2EnvState* d_envs, const CS2Action* d_acts, float* d_rewards, uint8_t* d_dones, int n,
                                const CS2Map* dev_map, int ticks_per_step, int auto_reset, cudaStream_t stream) {
    if (n <= 0) return cudaSuccess;
    CS2Map m;
    cudaError_t e = cs2_resolve_map(dev_map, &m);
    if (e != cudaSuccess) return (int)e;
    cs2_k_step<<<cs2_grid(n), CS2_BLOCK, 0, stream>>>(d_envs, d_acts, NULL, d_rewards, d_dones, n, m, ticks_per_step, auto_reset);
    return (int)cudaGetLastError();
}

extern "C" int cs2_sim_step_discrete_gpu(CS2EnvState* d_envs, const int32_t* d_act_ids, float* d_rewards, uint8_t* d_dones, int n,
                                         const CS2Map* dev_map, int ticks_per_step, int auto_reset, cudaStream_t stream) {
    if (n <= 0) return cudaSuccess;
    CS2Map m;
    cudaError_t e = cs2_resolve_map(dev_map, &m);
    if (e != cudaSuccess) return (int)e;
    cs2_k_step<<<cs2_grid(n), CS2_BLOCK, 0, stream>>>(d_envs, NULL, d_act_ids, d_rewards, d_dones, n, m, ticks_per_step, auto_reset);
    return (int)cudaGetLastError();
}

extern "C" int cs2_sim_extract_obs_gpu(const CS2EnvState* d_envs, float* d_legal_obs, float* d_priv_obs, int n,
                                       const CS2Map* dev_map, cudaStream_t stream) {
    if (n <= 0) return cudaSuccess;
    CS2Map m;
    cudaError_t e = cs2_resolve_map(dev_map, &m);
    if (e != cudaSuccess) return (int)e;
    cs2_k_obs<<<cs2_grid(n), CS2_BLOCK, 0, stream>>>(d_envs, d_legal_obs, d_priv_obs, n, m);
    return (int)cudaGetLastError();
}
