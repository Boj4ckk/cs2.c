#pragma once
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include "engine/types.h"

namespace cs2_skel {

constexpr int kMaxNodesPerPlayer = 19200;
constexpr int kMaxTrisPerPlayer  = 18000;
constexpr int kMaxJoints         = 96;
constexpr int kMaxNodesSkel      = 192;
constexpr float kInPerM          = 1.0f / 0.0254f;

struct SkelTeamDev {
    uint32_t V = 0, T = 0, N = 0, J = 0;
    uint32_t num_nodes = 0, num_leaves = 0, num_levels = 0, num_internal = 0;
    uint32_t num_clips = 0, num_frames = 0;
    float*    pos = nullptr;       /* V * 3 */
    float*    nrm = nullptr;       /* V * 3 */
    float*    uv  = nullptr;       /* V * 2 */
    uint16_t* jnt = nullptr;       /* V * 4 */
    float*    wgt = nullptr;       /* V * 4 */
    uint32_t* idx = nullptr;       /* T * 3 (reordered to BVH leaf order) */
    uint16_t* mat = nullptr;       /* T (exact .cs2mdl v7 mat_id) */
    int32_t*  parent = nullptr;    /* N */
    int32_t*  topo = nullptr;      /* N */
    int32_t*  joints = nullptr;    /* J */
    float*    ibm = nullptr;       /* J * 16 */
    float*    rest_s = nullptr;    /* N * 3 */
    int32_t*  key_nodes = nullptr; /* 12 */
    float*    clip_q = nullptr;    /* 11 * 24 * N * 4 */
    float*    clip_t = nullptr;    /* 11 * 24 * N * 3 */
    CS2BVHNode* rest_nodes = nullptr; /* num_nodes */
    int32_t*  leaf_nodes = nullptr;   /* num_leaves */
    int32_t*  flat_internal = nullptr;/* num_internal */
    std::vector<int32_t> h_level_offs;/* num_levels + 1 (host) */

    void free_gpu() {
        auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fr(pos); fr(nrm); fr(uv); fr(jnt); fr(wgt); fr(idx); fr(mat);
        fr(parent); fr(topo); fr(joints); fr(ibm); fr(rest_s); fr(key_nodes);
        fr(clip_q); fr(clip_t); fr(rest_nodes); fr(leaf_nodes); fr(flat_internal);
        h_level_offs.clear();
        V = T = N = J = 0;
    }
};

struct SkelTeamDevPod {
    uint32_t V, T, N, J, num_nodes, num_leaves, num_clips, num_frames;
    const float* pos;
    const float* nrm;
    const float* uv;
    const uint16_t* jnt;
    const float* wgt;
    const uint32_t* idx;
    const uint16_t* mat;
    const int32_t* parent;
    const int32_t* topo;
    const int32_t* joints;
    const float* ibm;
    const float* rest_s;
    const int32_t* key_nodes;
    const float* clip_q;
    const float* clip_t;
    const CS2BVHNode* rest_nodes;
    const int32_t* leaf_nodes;
    const int32_t* flat_internal;
};

struct SkelPlayerOut {
    int   valid;      /* 1 = live continuously skinned body in slot */
    int   team;
    float bmin[3];
    float bmax[3];
    float w_org[3], w_f[3], w_l[3], w_u[3];
    float bw_org[3], bw_f[3], bw_l[3], bw_u[3];
};

struct SkelRuntime {
    bool loaded = false;
    SkelTeamDev teams[2]; /* 0 = T (tm_phoenix), 1 = CT (ctm_sas) */
    int cap_slots = 0;
    CS2BVHNode*    d_nodes = nullptr;
    CS2TriGeom*    d_tris  = nullptr;
    CS2VisTriAttr* d_attrs = nullptr;
    float*         d_skin_mats = nullptr; /* cap_slots * kMaxJoints * 16 */
    SkelPlayerOut* d_pout = nullptr;      /* cap_slots */

    SkelTeamDevPod pod(int tm) const {
        const SkelTeamDev& s = teams[tm ? 1 : 0];
        return SkelTeamDevPod{s.V, s.T, s.N, s.J, s.num_nodes, s.num_leaves, s.num_clips, s.num_frames,
                              s.pos, s.nrm, s.uv, s.jnt, s.wgt, s.idx, s.mat, s.parent, s.topo, s.joints,
                              s.ibm, s.rest_s, s.key_nodes, s.clip_q, s.clip_t, s.rest_nodes, s.leaf_nodes, s.flat_internal};
    }

    int ensure_slots(int slots) {
        if (slots <= cap_slots) return 0;
        free_scratch();
        if (cudaMalloc(&d_nodes, (size_t)slots * kMaxNodesPerPlayer * sizeof(CS2BVHNode)) != cudaSuccess ||
            cudaMalloc(&d_tris,  (size_t)slots * kMaxTrisPerPlayer  * sizeof(CS2TriGeom)) != cudaSuccess ||
            cudaMalloc(&d_attrs, (size_t)slots * kMaxTrisPerPlayer  * sizeof(CS2VisTriAttr)) != cudaSuccess ||
            cudaMalloc(&d_skin_mats, (size_t)slots * kMaxJoints * 16 * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_pout,  (size_t)slots * sizeof(SkelPlayerOut)) != cudaSuccess) {
            free_scratch();
            return -1;
        }
        cap_slots = slots;
        return 0;
    }

    void free_scratch() {
        auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fr(d_nodes); fr(d_tris); fr(d_attrs); fr(d_skin_mats); fr(d_pout);
        cap_slots = 0;
    }

    void clear() {
        free_scratch();
        teams[0].free_gpu();
        teams[1].free_gpu();
        loaded = false;
    }
};

static inline int upload_arr(void** dst, const uint8_t*& cur, const uint8_t* end, size_t bytes) {
    if ((size_t)(end - cur) < bytes) return -1;
    if (cudaMalloc(dst, bytes) != cudaSuccess) { *dst = nullptr; return -1; }
    if (cudaMemcpy(*dst, cur, bytes, cudaMemcpyHostToDevice) != cudaSuccess) { cudaFree(*dst); *dst = nullptr; return -1; }
    cur += bytes;
    return 0;
}

static inline int load_team_blob(SkelTeamDev& s, const uint8_t* data, size_t sz) {
    s.free_gpu();
    if (sz < 40) return -1;
    uint32_t h[10];
    memcpy(h, data, 40);
    s.V = h[0]; s.T = h[1]; s.N = h[2]; s.J = h[3];
    s.num_nodes = h[4]; s.num_leaves = h[5]; s.num_levels = h[6]; s.num_internal = h[7];
    s.num_clips = h[8]; s.num_frames = h[9];
    if (s.T > (uint32_t)kMaxTrisPerPlayer || s.num_nodes > (uint32_t)kMaxNodesPerPlayer ||
        s.N > (uint32_t)kMaxNodesSkel || s.J > (uint32_t)kMaxJoints) return -1;
    const uint8_t* cur = data + 40;
    const uint8_t* end = data + sz;
    if (upload_arr((void**)&s.pos, cur, end, (size_t)s.V * 3 * 4) ||
        upload_arr((void**)&s.nrm, cur, end, (size_t)s.V * 3 * 4) ||
        upload_arr((void**)&s.uv,  cur, end, (size_t)s.V * 2 * 4) ||
        upload_arr((void**)&s.jnt, cur, end, (size_t)s.V * 4 * 2) ||
        upload_arr((void**)&s.wgt, cur, end, (size_t)s.V * 4 * 4) ||
        upload_arr((void**)&s.idx, cur, end, (size_t)s.T * 3 * 4) ||
        upload_arr((void**)&s.mat, cur, end, (size_t)s.T * 2)) { s.free_gpu(); return -1; }
    if (s.T & 1) cur += 2;
    if (upload_arr((void**)&s.parent, cur, end, (size_t)s.N * 4) ||
        upload_arr((void**)&s.topo,   cur, end, (size_t)s.N * 4) ||
        upload_arr((void**)&s.joints, cur, end, (size_t)s.J * 4) ||
        upload_arr((void**)&s.ibm,    cur, end, (size_t)s.J * 16 * 4) ||
        upload_arr((void**)&s.rest_s, cur, end, (size_t)s.N * 3 * 4) ||
        upload_arr((void**)&s.key_nodes, cur, end, 12 * 4) ||
        upload_arr((void**)&s.clip_q, cur, end, (size_t)s.num_clips * s.num_frames * s.N * 4 * 4) ||
        upload_arr((void**)&s.clip_t, cur, end, (size_t)s.num_clips * s.num_frames * s.N * 3 * 4) ||
        upload_arr((void**)&s.rest_nodes, cur, end, (size_t)s.num_nodes * sizeof(CS2BVHNode)) ||
        upload_arr((void**)&s.leaf_nodes, cur, end, (size_t)s.num_leaves * 4)) { s.free_gpu(); return -1; }
    size_t lo_bytes = (size_t)(s.num_levels + 1) * 4;
    if ((size_t)(end - cur) < lo_bytes) { s.free_gpu(); return -1; }
    s.h_level_offs.resize(s.num_levels + 1);
    memcpy(s.h_level_offs.data(), cur, lo_bytes);
    cur += lo_bytes;
    if (upload_arr((void**)&s.flat_internal, cur, end, (size_t)s.num_internal * 4)) { s.free_gpu(); return -1; }
    return 0;
}

static inline int load_bin(SkelRuntime& rt, const char* path) {
    rt.clear();
    if (!path || !*path) return -1;
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t hdr[4] = {};
    if (fread(hdr, 4, 4, f) != 4 || hdr[0] != 0x4B533243u || hdr[1] != 1u) { fclose(f); return -1; }
    std::vector<uint8_t> tb(hdr[2]), ctb(hdr[3]);
    bool ok = (fread(tb.data(), 1, tb.size(), f) == tb.size()) &&
              (fread(ctb.data(), 1, ctb.size(), f) == ctb.size());
    fclose(f);
    if (!ok) return -1;
    if (load_team_blob(rt.teams[0], tb.data(), tb.size()) != 0 ||
        load_team_blob(rt.teams[1], ctb.data(), ctb.size()) != 0) { rt.clear(); return -1; }
    rt.loaded = true;
    return 0;
}

/* ---- Device helpers: row-major 4x4 matmul ---- */
__device__ __forceinline__ void m4_mul(const float* A, const float* B, float* C) {
    for (int r = 0; r < 4; ++r) {
        const float a0 = A[r * 4 + 0], a1 = A[r * 4 + 1], a2 = A[r * 4 + 2], a3 = A[r * 4 + 3];
        C[r * 4 + 0] = a0 * B[0] + a1 * B[4] + a2 * B[8]  + a3 * B[12];
        C[r * 4 + 1] = a0 * B[1] + a1 * B[5] + a2 * B[9]  + a3 * B[13];
        C[r * 4 + 2] = a0 * B[2] + a1 * B[6] + a2 * B[10] + a3 * B[14];
        C[r * 4 + 3] = a0 * B[3] + a1 * B[7] + a2 * B[11] + a3 * B[15];
    }
}
__device__ __forceinline__ void m4_rot_x_about(float px, float py, float pz, float ang, float* M) {
    float s, c; sincosf(ang, &s, &c);
    M[0] = 1.f; M[1] = 0.f; M[2]  = 0.f; M[3]  = 0.f;
    M[4] = 0.f; M[5] = c;   M[6]  = -s;  M[7]  = py - (c * py - s * pz);
    M[8] = 0.f; M[9] = s;   M[10] = c;   M[11] = pz - (s * py + c * pz);
    M[12]= 0.f; M[13]= 0.f; M[14] = 0.f; M[15] = 1.f;
}

/* Kernel 1: Evaluate continuous skeleton FK + pitch deformation for each player in chunk */
__global__ void skel_eval_joints_kernel(SkelTeamDevPod t_skel, SkelTeamDevPod ct_skel,
                                        const CS2EnvState* envs, int item_off, int cnt,
                                        float* skin_mats_all, SkelPlayerOut* pout_all) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cnt * CS2_MAX_PLAYERS) return;
    const int b = idx / CS2_MAX_PLAYERS;
    const int j = idx % CS2_MAX_PLAYERS;
    const CS2EnvState& env = envs[item_off + b];
    SkelPlayerOut& po = pout_all[idx];
    po.valid = 0;
    if (j >= env.num_players || j == env.controlled_idx) return;
    const CS2PlayerState& p = env.players[j];
    if (!p.alive) return; /* fallen bodies keep baked death pose */

    const int tm = p.team ? 1 : 0;
    const SkelTeamDevPod& S = tm ? ct_skel : t_skel;
    po.team = tm;

    /* Pick exact Valve animation clip 0..10 and continuous phase */
    const float spd = hypotf(p.vel[0], p.vel[1]);
    const float yaw_r = p.yaw * 0.017453292f;
    float sy, cy; sincosf(yaw_r, &sy, &cy);
    const bool is_knife = (p.weapon_id == CS2_WPN_KNIFE || p.weapon_id == CS2_WPN_C4 ||
                           p.weapon_id >= CS2_WPN_FLASHBANG || p.weapon_id == 6 /* HE */);
    const bool is_pistol = (p.weapon_id == CS2_WPN_GLOCK || p.weapon_id == CS2_WPN_USPS ||
                            p.weapon_id == CS2_WPN_DEAGLE || p.weapon_id == CS2_WPN_FIVESEVEN ||
                            p.weapon_id == CS2_WPN_P250 || p.weapon_id == CS2_WPN_TEC9 ||
                            p.weapon_id == CS2_WPN_P2000 || p.weapon_id == CS2_WPN_ELITE ||
                            p.weapon_id == CS2_WPN_CZ75A || p.weapon_id == CS2_WPN_REVOLVER ||
                            p.weapon_id == CS2_WPN_TASER);
    int clip = 0;
    if (!(p.flags & CS2_FL_ONGROUND)) clip = 6;
    else if (p.duck_amount > 0.45f) clip = 5;
    else if (spd > 25.f) {
        const float vf = p.vel[0] * cy + p.vel[1] * sy;
        const float vr = p.vel[0] * sy - p.vel[1] * cy;
        if (is_knife) clip = 10;
        else if (is_pistol) clip = 8;
        else if (fabsf(vf) >= fabsf(vr)) clip = (vf >= 0.f) ? 1 : 4;
        else clip = (vr >= 0.f) ? 2 : 3;
    } else if (is_knife) clip = 9;
    else if (is_pistol) clip = 7;

    float phase = p.anim_phase;
    phase = phase - floorf(phase);
    const float fpos = phase * (float)S.num_frames;
    const int f0 = ((int)floorf(fpos)) % (int)S.num_frames;
    const int f1 = (f0 + 1) % (int)S.num_frames;
    const float u = fpos - floorf(fpos);

    /* Forward kinematics in local stack (183 * 16 floats = 11.7 KB) */
    float W[kMaxNodesSkel * 16];
    const size_t qbase0 = ((size_t)clip * S.num_frames + f0) * S.N;
    const size_t qbase1 = ((size_t)clip * S.num_frames + f1) * S.N;
    for (uint32_t ti = 0; ti < S.N; ++ti) {
        const int ni = S.topo[ti];
        const float* qa = S.clip_q + (qbase0 + ni) * 4;
        const float* qb = S.clip_q + (qbase1 + ni) * 4;
        float dotq = qa[0]*qb[0] + qa[1]*qb[1] + qa[2]*qb[2] + qa[3]*qb[3];
        float sgn = dotq < 0.f ? -1.f : 1.f;
        float qx = qa[0]*(1.f-u) + qb[0]*(u*sgn), qy = qa[1]*(1.f-u) + qb[1]*(u*sgn);
        float qz = qa[2]*(1.f-u) + qb[2]*(u*sgn), qw = qa[3]*(1.f-u) + qb[3]*(u*sgn);
        float il = rsqrtf(fmaxf(qx*qx + qy*qy + qz*qz + qw*qw, 1e-12f));
        qx *= il; qy *= il; qz *= il; qw *= il;
        const float* ta = S.clip_t + (qbase0 + ni) * 3;
        const float* tb = S.clip_t + (qbase1 + ni) * 3;
        const float* rs = S.rest_s + ni * 3;
        float M[16];
        M[0] = (1.f - 2.f*(qy*qy + qz*qz)) * rs[0]; M[1] = (2.f*(qx*qy - qz*qw)) * rs[1];       M[2] = (2.f*(qx*qz + qy*qw)) * rs[2];       M[3] = ta[0]*(1.f-u) + tb[0]*u;
        M[4] = (2.f*(qx*qy + qz*qw)) * rs[0];       M[5] = (1.f - 2.f*(qx*qx + qz*qz)) * rs[1]; M[6] = (2.f*(qy*qz - qx*qw)) * rs[2];       M[7] = ta[1]*(1.f-u) + tb[1]*u;
        M[8] = (2.f*(qx*qz - qy*qw)) * rs[0];       M[9] = (2.f*(qy*qz + qx*qw)) * rs[1];       M[10]= (1.f - 2.f*(qx*qx + qy*qy)) * rs[2]; M[11]= ta[2]*(1.f-u) + tb[2]*u;
        M[12]= 0.f; M[13] = 0.f; M[14] = 0.f; M[15] = 1.f;
        const int par = S.parent[ni];
        if (par >= 0) m4_mul(W + par * 16, M, W + ni * 16);
        else for (int k = 0; k < 16; ++k) W[ni * 16 + k] = M[k];
    }

    const int rm = S.key_nodes[0];
    if (rm >= 0) {
        const float rmx = W[rm * 16 + 3], rmz = W[rm * 16 + 11];
        for (uint32_t i = 0; i < S.N; ++i) { W[i * 16 + 3] -= rmx; W[i * 16 + 11] -= rmz; }
    }

    /* Continuous aim-pitch deformation across spine_1..3, neck_0, wpnPivot (exact Valve match) */
    const float pitch_clamped = fminf(fmaxf(p.pitch, -65.f), 65.f);
    if (fabsf(pitch_clamped) > 0.25f) {
        const float rad = pitch_clamped * 0.017453292f;
        const int sp_nodes[3] = {S.key_nodes[3], S.key_nodes[4], S.key_nodes[5]};
        const float sp_w[3] = {0.34f, 0.33f, 0.33f};
        auto apply_sub = [&](int root, const float* X) {
            if (root < 0) return;
            uint8_t mark[kMaxNodesSkel];
            for (uint32_t i = 0; i < S.N; ++i) mark[i] = 0;
            mark[root] = 1;
            for (uint32_t ti = 0; ti < S.N; ++ti) {
                int ni = S.topo[ti];
                int par = S.parent[ni];
                if (ni == root || (par >= 0 && mark[par])) {
                    mark[ni] = 1;
                    float tmp[16];
                    m4_mul(X, W + ni * 16, tmp);
                    for (int k = 0; k < 16; ++k) W[ni * 16 + k] = tmp[k];
                }
            }
        };
        float X_tot[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        for (int s = 0; s < 3; ++s) {
            int bi = sp_nodes[s];
            if (bi >= 0) {
                float Xi[16], tmp[16];
                m4_rot_x_about(W[bi*16+3], W[bi*16+7], W[bi*16+11], rad * sp_w[s], Xi);
                apply_sub(bi, Xi);
                m4_mul(Xi, X_tot, tmp);
                for (int k = 0; k < 16; ++k) X_tot[k] = tmp[k];
            }
        }
        apply_sub(S.key_nodes[8], X_tot);
        int nk = S.key_nodes[6];
        if (nk >= 0) {
            float Xn[16];
            m4_rot_x_about(W[nk*16+3], W[nk*16+7], W[nk*16+11], rad * 0.15f, Xn);
            apply_sub(nk, Xn);
        }
    }

    /* Compute final Source 2 inch skin matrices: skin[j] = P_inch * W[joints[j]] * ibm[j]
     * where P_inch permutes (x,y,z)_gltf -> (z, x, y)_src2 * kInPerM */
    float* out_sm = skin_mats_all + (size_t)idx * kMaxJoints * 16;
    for (uint32_t ji = 0; ji < S.J; ++ji) {
        float tmp[16];
        m4_mul(W + S.joints[ji] * 16, S.ibm + ji * 16, tmp);
        float* dst = out_sm + ji * 16;
        /* Row 0 (Src2 X) = Row 2 (glTF Z) * kInPerM */
        dst[0] = tmp[8]*kInPerM; dst[1] = tmp[9]*kInPerM; dst[2] = tmp[10]*kInPerM; dst[3] = tmp[11]*kInPerM;
        /* Row 1 (Src2 Y) = Row 0 (glTF X) * kInPerM */
        dst[4] = tmp[0]*kInPerM; dst[5] = tmp[1]*kInPerM; dst[6] = tmp[2]*kInPerM;  dst[7] = tmp[3]*kInPerM;
        /* Row 2 (Src2 Z) = Row 1 (glTF Y) * kInPerM */
        dst[8] = tmp[4]*kInPerM; dst[9] = tmp[5]*kInPerM; dst[10]= tmp[6]*kInPerM;  dst[11]= tmp[7]*kInPerM;
        dst[12]= 0.f; dst[13] = 0.f; dst[14] = 0.f; dst[15] = 1.f;
    }

    /* Extract body-local Source 2 inch held-weapon frame (kn[9]) and spine_2 back-weapon frame (kn[4]) */
    const int n_wpn = S.key_nodes[9];
    if (n_wpn >= 0) {
        const float* Mw = W + n_wpn * 16;
        po.w_org[0] = Mw[11]*kInPerM; po.w_org[1] = Mw[3]*kInPerM; po.w_org[2] = Mw[7]*kInPerM;
        po.w_f[0] = Mw[8];  po.w_f[1] = Mw[0]; po.w_f[2] = Mw[4];
        po.w_l[0] = Mw[9];  po.w_l[1] = Mw[1]; po.w_l[2] = Mw[5];
        po.w_u[0] = Mw[10]; po.w_u[1] = Mw[2]; po.w_u[2] = Mw[6];
    }
    const int n_sp2 = S.key_nodes[4];
    float spx = -7.2f, spy = -3.5f, spz = 48.f;
    if (n_sp2 >= 0) {
        const float* Ms = W + n_sp2 * 16;
        spx = Ms[11]*kInPerM - 7.2f; spy = Ms[3]*kInPerM - 3.5f; spz = Ms[7]*kInPerM + 2.5f;
    }
    po.bw_org[0] = spx; po.bw_org[1] = spy; po.bw_org[2] = spz;
    po.bw_f[0] = 0.06f;  po.bw_f[1] = 0.16f; po.bw_f[2] = 0.985f;
    po.bw_l[0] = -0.99f; po.bw_l[1] = 0.10f; po.bw_l[2] = 0.04f;
    po.bw_u[0] = -0.092f;po.bw_u[1] = -0.978f; po.bw_u[2] = 0.164f;
    po.valid = 1;
}

__device__ __forceinline__ float3 skin_vtx(const SkelTeamDevPod& S, const float* sm, uint32_t vi) {
    const float px = S.pos[vi * 3 + 0], py = S.pos[vi * 3 + 1], pz = S.pos[vi * 3 + 2];
    const uint16_t* j = S.jnt + vi * 4;
    const float* w = S.wgt + vi * 4;
    float ox = 0.f, oy = 0.f, oz = 0.f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float wk = w[k];
        if (wk > 1e-5f) {
            const float* M = sm + (int)j[k] * 16;
            ox += wk * (M[0]*px + M[1]*py + M[2]*pz  + M[3]);
            oy += wk * (M[4]*px + M[5]*py + M[6]*pz  + M[7]);
            oz += wk * (M[8]*px + M[9]*py + M[10]*pz + M[11]);
        }
    }
    return make_float3(ox, oy, oz);
}

/* Kernel 2: Skin all triangles for active players into CS2TriGeom + CS2VisTriAttr */
__global__ void skel_skin_tris_kernel(SkelTeamDevPod t_skel, SkelTeamDevPod ct_skel,
                                      const float* skin_mats_all, const SkelPlayerOut* pout_all,
                                      CS2TriGeom* tris_all, CS2VisTriAttr* attrs_all) {
    const int slot = blockIdx.y;
    const SkelPlayerOut& po = pout_all[slot];
    if (!po.valid) return;
    const SkelTeamDevPod& S = po.team ? ct_skel : t_skel;
    const uint32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
    if (ti >= S.T) return;

    const float* sm = skin_mats_all + (size_t)slot * kMaxJoints * 16;
    const uint32_t i0 = S.idx[ti * 3 + 0], i1 = S.idx[ti * 3 + 1], i2 = S.idx[ti * 3 + 2];
    const float3 p0 = skin_vtx(S, sm, i0);
    const float3 p1 = skin_vtx(S, sm, i1);
    const float3 p2 = skin_vtx(S, sm, i2);
    const float3 e1 = make_float3(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z);
    const float3 e2 = make_float3(p2.x - p0.x, p2.y - p0.y, p2.z - p0.z);
    float3 n = make_float3(e1.y*e2.z - e1.z*e2.y, e1.z*e2.x - e1.x*e2.z, e1.x*e2.y - e1.y*e2.x);
    float nl = rsqrtf(fmaxf(n.x*n.x + n.y*n.y + n.z*n.z, 1e-12f));
    n.x *= nl; n.y *= nl; n.z *= nl;

    const size_t toff = (size_t)slot * kMaxTrisPerPlayer + ti;
    CS2TriGeom& g = tris_all[toff];
    g.v0[0] = p0.x; g.v0[1] = p0.y; g.v0[2] = p0.z; g.pad0 = 0.f;
    g.e1[0] = e1.x; g.e1[1] = e1.y; g.e1[2] = e1.z; g.pad1 = 0.f;
    g.e2[0] = e2.x; g.e2[1] = e2.y; g.e2[2] = e2.z; g.pad2 = 0.f;

    CS2VisTriAttr& a = attrs_all[toff];
    a.normal[0] = n.x; a.normal[1] = n.y; a.normal[2] = n.z;
    a.mat_id = (uint32_t)S.mat[ti];
    a.uv0[0] = S.uv[i0*2]; a.uv0[1] = S.uv[i0*2+1];
    a.uv1[0] = S.uv[i1*2]; a.uv1[1] = S.uv[i1*2+1];
    a.uv2[0] = S.uv[i2*2]; a.uv2[1] = S.uv[i2*2+1];
    a.color_rgba8 = 0xffffffffu;
    a.flags = 0u;
    a.pad0 = 0u; a.pad1 = 0u;
}

/* Kernel 3a: Refit all BVH leaves from skinned triangles */
__global__ void skel_refit_leaves_kernel(SkelTeamDevPod t_skel, SkelTeamDevPod ct_skel,
                                         const SkelPlayerOut* pout_all, const CS2TriGeom* tris_all,
                                         CS2BVHNode* nodes_all) {
    const int slot = blockIdx.y;
    const SkelPlayerOut& po = pout_all[slot];
    if (!po.valid) return;
    const SkelTeamDevPod& S = po.team ? ct_skel : t_skel;
    const uint32_t li = blockIdx.x * blockDim.x + threadIdx.x;
    if (li >= S.num_leaves) return;
    const int nid = S.leaf_nodes[li];
    const CS2BVHNode rn = S.rest_nodes[nid];
    const int first = -(rn.left_first + 1);
    const int cnt = rn.count;
    const CS2TriGeom* tris = tris_all + (size_t)slot * kMaxTrisPerPlayer;
    float bmin[3] = {1e30f, 1e30f, 1e30f}, bmax[3] = {-1e30f, -1e30f, -1e30f};
    for (int k = 0; k < cnt; ++k) {
        const CS2TriGeom& g = tris[first + k];
        for (int c = 0; c < 3; ++c) {
            float v0 = g.v0[c], v1 = v0 + g.e1[c], v2 = v0 + g.e2[c];
            bmin[c] = fminf(bmin[c], fminf(v0, fminf(v1, v2)));
            bmax[c] = fmaxf(bmax[c], fmaxf(v0, fmaxf(v1, v2)));
        }
    }
    CS2BVHNode& out = nodes_all[(size_t)slot * kMaxNodesPerPlayer + nid];
    out.bmin[0] = bmin[0]; out.bmin[1] = bmin[1]; out.bmin[2] = bmin[2]; out.left_first = rn.left_first;
    out.bmax[0] = bmax[0]; out.bmax[1] = bmax[1]; out.bmax[2] = bmax[2]; out.count = cnt;
}

/* Kernel 3b: Refit one internal BVH level bottom-up */
__global__ void skel_refit_level_kernel(SkelTeamDevPod t_skel, SkelTeamDevPod ct_skel,
                                        int lo_t, int hi_t, int lo_ct, int hi_ct,
                                        SkelPlayerOut* pout_all, CS2BVHNode* nodes_all) {
    const int slot = blockIdx.y;
    SkelPlayerOut& po = pout_all[slot];
    if (!po.valid) return;
    const SkelTeamDevPod& S = po.team ? ct_skel : t_skel;
    const int lo = po.team ? lo_ct : lo_t;
    const int hi = po.team ? hi_ct : hi_t;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (lo + k >= hi) return;
    const int nid = S.flat_internal[lo + k];
    const CS2BVHNode rn = S.rest_nodes[nid];
    CS2BVHNode* nodes = nodes_all + (size_t)slot * kMaxNodesPerPlayer;
    const CS2BVHNode& L = nodes[rn.left_first];
    const CS2BVHNode& R = nodes[rn.left_first + 1];
    CS2BVHNode& out = nodes[nid];
    out.bmin[0] = fminf(L.bmin[0], R.bmin[0]); out.bmin[1] = fminf(L.bmin[1], R.bmin[1]); out.bmin[2] = fminf(L.bmin[2], R.bmin[2]);
    out.bmax[0] = fmaxf(L.bmax[0], R.bmax[0]); out.bmax[1] = fmaxf(L.bmax[1], R.bmax[1]); out.bmax[2] = fmaxf(L.bmax[2], R.bmax[2]);
    out.left_first = rn.left_first;
    out.count = 0;
    if (nid == 0) {
        po.bmin[0] = out.bmin[0]; po.bmin[1] = out.bmin[1]; po.bmin[2] = out.bmin[2];
        po.bmax[0] = out.bmax[0]; po.bmax[1] = out.bmax[1]; po.bmax[2] = out.bmax[2];
    }
}

static inline int run_skinning_chunk(SkelRuntime& rt, const CS2EnvState* envs, int item_off, int cnt, cudaStream_t stream) {
    const int slots = cnt * CS2_MAX_PLAYERS;
    if (rt.ensure_slots(slots) != 0) return -1;
    SkelTeamDevPod pt = rt.pod(0), pct = rt.pod(1);
    const int blk = 128;
    skel_eval_joints_kernel<<<(slots + blk - 1) / blk, blk, 0, stream>>>(pt, pct, envs, item_off, cnt, rt.d_skin_mats, rt.d_pout);
    const int max_t = (int)std::max(rt.teams[0].T, rt.teams[1].T);
    skel_skin_tris_kernel<<<dim3((max_t + blk - 1) / blk, slots), blk, 0, stream>>>(pt, pct, rt.d_skin_mats, rt.d_pout, rt.d_tris, rt.d_attrs);
    const int max_l = (int)std::max(rt.teams[0].num_leaves, rt.teams[1].num_leaves);
    skel_refit_leaves_kernel<<<dim3((max_l + blk - 1) / blk, slots), blk, 0, stream>>>(pt, pct, rt.d_pout, rt.d_tris, rt.d_nodes);
    const int max_lv = (int)std::max(rt.teams[0].num_levels, rt.teams[1].num_levels);
    for (int d = max_lv - 1; d >= 0; --d) {
        int lo_t = d < (int)rt.teams[0].num_levels ? rt.teams[0].h_level_offs[d] : 0;
        int hi_t = d < (int)rt.teams[0].num_levels ? rt.teams[0].h_level_offs[d + 1] : 0;
        int lo_c = d < (int)rt.teams[1].num_levels ? rt.teams[1].h_level_offs[d] : 0;
        int hi_c = d < (int)rt.teams[1].num_levels ? rt.teams[1].h_level_offs[d + 1] : 0;
        int n_lv = std::max(hi_t - lo_t, hi_c - lo_c);
        if (n_lv > 0) {
            skel_refit_level_kernel<<<dim3((n_lv + blk - 1) / blk, slots), blk, 0, stream>>>(
                pt, pct, lo_t, hi_t, lo_c, hi_c, rt.d_pout, rt.d_nodes);
        }
    }
    return (int)cudaGetLastError();
}

} // namespace cs2_skel
