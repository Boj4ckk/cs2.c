#pragma once
/* =========================================================================
 * cs2_sim_core.cuh -- single-source host/device CS2 simulation core.
 *
 * DETERMINISM CONTRACT (CPU == CUDA, bit for bit):
 *   - Only IEEE-exact float ops are used: + - * /, sqrtf, fabsf, floorf,
 *     fminf, fmaxf, int<->float casts. All transcendentals (sin/cos/atan2/
 *     exp/log/pow) are implemented below with explicit polynomials so libm
 *     and CUDA libdevice never get a say.
 *   - CUDA MUST be compiled with --fmad=false (no FMA contraction); never use
 *     --use_fast_math / -ffast-math. x86-64 host code has no FMA by default.
 *   - Everything that consumes randomness draws from the per-env PCG state in
 *     a fixed sequential order (one CUDA thread == one env).
 *
 * Conventions: Source 2 Z-up inches. yaw 0 = +X, yaw increases to the left
 * (CCW from above); pitch > 0 looks down. CS2Action.delta_yaw is mouse-like:
 * positive = turn right (yaw decreases); delta_pitch positive = look down.
 * ========================================================================= */
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "engine/types.h"
#include "game/weapons.cuh"

#define CS2_FN static inline CS2_HD
#ifdef __CUDACC__
#define CS2_NOINLINE static __noinline__ CS2_HD
#else
#define CS2_NOINLINE static inline
#endif

/* ---- Internal player flag bits (CS2PlayerState.flags bits 8+; header uses 0..3) ---- */
#define CS2_FLI_JUMP_HELD    (1u << 8)
#define CS2_FLI_ATTACK_HELD  (1u << 9)
#define CS2_FLI_RECOIL_SHIFT 10            /* bits 10..15: low 6 bits of the fixed-point recoil index */
#define CS2_FLI_RECOIL_MASK  (63u << CS2_FLI_RECOIL_SHIFT)

/* ---- Sim constants not in cs2_types.h ---- */
#define CS2_DIST_EPS            0.03125f   /* Source DIST_EPSILON / COORD_RESOLUTION */
#define CS2_NON_JUMP_VELOCITY   140.0f
#define CS2_FORWARD_SPEED       450.0f     /* cl_forwardspeed / cl_sidespeed */
#define CS2_DUCK_RATE           5.05f      /* CS2 measured duck rate (4.99/s down, 5.13/s up) */
#define CS2_FATAL_FALL_SPEED    1024.0f
#define CS2_STAMINA_SPEED_DIV   54.0f      /* CS2 landing stamina cap: maxspeed * (1 - stamina/54), +4.34 u/s/tk @ 250 */
#define CS2_LADDER_SPEED        156.0f /* Valve 200*0.78 */     /* Source 2 MAX_CLIMB_SPEED */
#define CS2_LADDER_JUMP_VEL     270.0f     /* Source 2 ladder jump-off impulse along ladder normal */
#define CS2_PHYS_LADDER_BIT     (1u << 3)  /* mirrors CS2_PHYS_FLAG_LADDER in cs2_map_io.h */
#define CS2_PHYS_NO_PLAYER_BIT  (1u << 5)  /* mirrors CS2_PHYS_FLAG_NO_PLAYER (Rubikon InteractExclude player) */
#define CS2_RECOIL_DECAY1_EXP   3.5f       /* weapon_recoil_decay1_exp (view punch; visual only, see note) */
#define CS2_RECOIL_DECAY_EXP    8.0f       /* weapon_recoil_decay2_exp */
#define CS2_RECOIL_DECAY_LIN    18.0f      /* weapon_recoil_decay2_lin */
#define CS2_RECOIL_VEL_DECAY    4.5f       /* weapon_recoil_vel_decay */
#define CS2_RECOIL_SCALE        2.0f       /* weapon_recoil_scale: bullets follow eye + aim_punch * 2 */
#define CS2_VIEW_PUNCH_EXTRA    0.055f     /* weapon_recoil_view_punch_extra */
#define CS2_VIEW_RECOIL_TRACKING 0.45f     /* view_recoil_tracking: camera = eye + aim_punch * 2 * 0.45 */
#define CS2_RECOIL_DECAY_COEF   2.0f       /* weapon_recoil_decay_coefficient (m_flRecoilIndex decay) */
#define CS2_RECOIL_DECAY_THRESH 1.10f      /* WEAPON_RECOIL_DECAY_THRESHOLD x cycle time */

/* ---- Grenades (cstrike15 basecsgrenade_projectile / weapon_basecsgrenade / *_projectile.cpp) ---- */
#define CS2_GREN_GRAVITY_SCALE  0.4f       /* GetGrenadeGravity(): 0.4 * sv_gravity = 320 u/s^2 */
#define CS2_GREN_ELASTICITY     0.45f      /* GetGrenadeElasticity() */
#define CS2_GREN_HALF           2.0f       /* projectile hull mins/maxs (-2,-2,-2)..(2,2,2) */
#define CS2_GREN_THROW_VEL      750.0f     /* vdata m_flThrowVelocity (all four grenades) */
#define CS2_GREN_SLEEP_SPEED2   400.0f     /* kSleepVelocity 20^2 */
#define CS2_GREN_MAX_BOUNCES    20         /* GRENADE_FAILSAFE_MAX_BOUNCES */
#define CS2_GREN_THINK_TICKS    13         /* SetNextThink(+0.2 s) -> 12.8 ticks, runs on tick 13 */
#define CS2_GREN_FUSE_TICKS     96         /* 1.5 s HE / flash DetonateTimer, smoke first think */
#define CS2_MOLO_THINK_TICKS    7          /* molotov DetonateThink every 0.1 s -> 6.4 -> 7 ticks */
#define CS2_MOLO_AIR_TICKS      128        /* molotov_throw_detonate_time 2.0 s */
#define CS2_MOLO_MIN_NZ         0.8660254f /* cos(weapon_molotov_maxdetonateslope = 30 deg) */
#define CS2_HE_DAMAGE           99.0f      /* vdata weapon_hegrenade m_nDamage */
#define CS2_HE_RADIUS           350.0f     /* vdata weapon_hegrenade m_flRange (= m_DmgRadius) */
#define CS2_HE_ARMOR_RATIO      1.2f       /* vdata weapon_hegrenade m_flArmorRatio */
#define CS2_FLASH_STRENGTH      3.0f       /* sv_flashbang_strength 3.55 read via GetInt() -> 3 */
#define CS2_FLASH_RADIUS        3000.0f    /* RadiusFlash static flRadius */
#define CS2_FLASH_MAX_BLIND     7.5f       /* max (hold + 0.5 fade) = 3*1.25 + 0.5*3*2.5 s */
#define CS2_SMOKE_RADIUS        144.0f     /* SmokeGrenadeRadius */
#define CS2_SMOKE_TTL           18.0f
#define CS2_SMOKE_MAX_SMOKED    (0.7f * CS2_SMOKE_RADIUS) /* LineGoesThroughSmoke maxSmokedLength */
#define CS2_FIRE_RADIUS         150.0f     /* inferno_max_range */
#define CS2_FIRE_TTL            7.0f       /* inferno_flame_lifetime */
#define CS2_FIRE_DPS            40.0f      /* inferno_damage (vdata weapon_molotov m_nDamage = 40) */
#define CS2_FIRE_DMG_PERIOD_DEN 5          /* damage every 0.2 s (kDamageTimerSeconds) */
#define CS2_FIRE_RAMP_TIME      2.0f       /* damageRampUpTime */
#define CS2_FIRE_HEIGHT         64.0f
#define CS2_GREN_KILL_AWARD     300
#define CS2_DEPLOY_TIME         1.0f
#define CS2_PLANT_TIME          3.2f
#define CS2_DEFUSE_TIME         10.0f
#define CS2_BOMB_TIMER          40.0f
#define CS2_TRACER_TTL          4
#define CS2_MUZZLE_TTL          3
#define CS2_HITMARK_TTL         8
#define CS2_TAG_RECOVERY        0.40f      /* m_flVelocityModifier recovery per second */
#define CS2_TAG_HEAVY           0.50f      /* tagging factor, m_flPenetration >= 2 (rifles, AWP, Deagle) */
#define CS2_TAG_LIGHT           0.65f      /* tagging factor, pistols / knife */
#define CS2_PEN_MAX_WALLS       4          /* HandleBulletPenetration hit limit */
#define CS2_PEN_STEP            4.0f       /* exit-face probe step (in) */
#define CS2_PEN_MIN_MULT        0.12f      /* bullet dies below this damage fraction */

#define CS2_HG_HEAD    1
#define CS2_HG_CHEST   2
#define CS2_HG_STOMACH 3
#define CS2_HG_LEGS    4

#define CS2_PI_F       3.14159265358979f
#define CS2_DEG2RAD    0.017453292519943295f
#define CS2_RAD2DEG    57.29577951308232f
#define CS2_BVH_STACK  64

/* =========================================================================
 * Bit casts + deterministic math
 * ========================================================================= */
CS2_FN uint32_t cs2_f2u(float f) {
#ifdef __CUDA_ARCH__
    return __float_as_uint(f);
#else
    uint32_t u; memcpy(&u, &f, 4); return u;
#endif
}
CS2_FN float cs2_u2f(uint32_t u) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    float f; memcpy(&f, &u, 4); return f;
#endif
}

CS2_FN float cs2_clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

/* sin & cos, |err| < 2e-7 for |x| < 1e4 (Cody-Waite reduction to [-pi/4, pi/4]). */
CS2_FN void cs2_sincosf(float x, float* s, float* c) {
    float q = floorf(x * 0.63661977236758134f + 0.5f);
    int iq = (int)q;
    float r = x - q * 1.5703125f;              /* 3-part Cody-Waite pi/2 (Cephes DP1..3 x2) */
    r = r - q * 4.837512969970703125e-4f;
    r = r - q * 7.54978995489188216e-8f;
    float r2 = r * r;
    float sp = r + r * r2 * (-1.6666667e-1f + r2 * (8.3333333e-3f + r2 * (-1.9841270e-4f + r2 * 2.7557319e-6f)));
    float cp = 1.0f + r2 * (-0.5f + r2 * (4.1666667e-2f + r2 * (-1.3888889e-3f + r2 * 2.4801587e-5f)));
    switch (iq & 3) {
        case 0:  *s = sp;  *c = cp;  break;
        case 1:  *s = cp;  *c = -sp; break;
        case 2:  *s = -sp; *c = -cp; break;
        default: *s = -cp; *c = sp;  break;
    }
}
CS2_FN float cs2_sinf(float x) { float s, c; cs2_sincosf(x, &s, &c); return s; }
CS2_FN float cs2_cosf(float x) { float s, c; cs2_sincosf(x, &s, &c); return c; }

/* atan for x in [0, 1] (Cephes atanf). */
CS2_FN float cs2_atan_unit(float x) {
    float y0 = 0.0f;
    if (x > 0.41421356237309503f) { y0 = 0.78539816339744831f; x = (x - 1.0f) / (x + 1.0f); }
    float z = x * x;
    return y0 + ((((8.05374449538e-2f * z - 1.38776856032e-1f) * z + 1.99777106478e-1f) * z
                  - 3.33329491539e-1f) * z * x + x);
}
CS2_FN float cs2_atan2f(float y, float x) {
    float ax = fabsf(x), ay = fabsf(y);
    if (ax == 0.0f && ay == 0.0f) return 0.0f;
    float a = (ax >= ay) ? cs2_atan_unit(ay / ax) : 1.5707963267948966f - cs2_atan_unit(ax / ay);
    if (x < 0.0f) a = 3.14159265358979f - a;
    if (y < 0.0f) a = -a;
    return a;
}

/* exp (Cephes expf), rel err ~1e-7. */
CS2_FN float cs2_expf(float x) {
    if (x > 88.0f) x = 88.0f;
    if (x < -87.0f) return 0.0f;
    float n = floorf(x * 1.44269504088896341f + 0.5f);
    float r = x - n * 0.693359375f;
    r = r - n * (-2.12194440e-4f);
    float r2 = r * r;
    float p = (((((1.9875691500e-4f * r + 1.3981999507e-3f) * r + 8.3334519073e-3f) * r
                 + 4.1665795894e-2f) * r + 1.6666665459e-1f) * r + 5.0000001201e-1f) * r2 + r + 1.0f;
    int ni = (int)n;
    return p * cs2_u2f((uint32_t)(ni + 127) << 23);
}

/* natural log (Cephes logf), x > 0 normal. */
CS2_FN float cs2_logf(float x) {
    if (!(x > 0.0f)) return -1.0e30f;
    uint32_t u = cs2_f2u(x);
    int e = (int)((u >> 23) & 0xffu) - 126;
    float m = cs2_u2f((u & 0x007fffffu) | 0x3f000000u); /* [0.5, 1) */
    if (m < 0.70710678118654752f) { e -= 1; m = m + m - 1.0f; } else { m = m - 1.0f; }
    float z = m * m;
    float y = ((((((((7.0376836292e-2f * m - 1.1514610310e-1f) * m + 1.1676998740e-1f) * m
                    - 1.2420140846e-1f) * m + 1.4249322787e-1f) * m - 1.6668057665e-1f) * m
                  + 2.0000714765e-1f) * m - 2.4999993993e-1f) * m + 3.3333331174e-1f) * m * z;
    float fe = (float)e;
    y = y + (-2.12194440e-4f) * fe;
    y = y + (-0.5f) * z;
    return m + y + 0.693359375f * fe;
}
CS2_FN float cs2_powf(float x, float y) {
    if (y == 0.0f) return 1.0f;
    if (!(x > 0.0f)) return 0.0f;
    return cs2_expf(y * cs2_logf(x));
}
CS2_FN float cs2_wrap180(float a) { return a - 360.0f * floorf((a + 180.0f) * (1.0f / 360.0f)); }

/* =========================================================================
 * Deterministic PCG32 (RXS-M-XS 32/32 variant: CS2EnvState.rng_state is u32)
 * ========================================================================= */
CS2_FN uint32_t cs2_rng_u32(uint32_t* s) {
    uint32_t st = *s;
    *s = st * 747796405u + 2891336453u;
    uint32_t w = ((st >> ((st >> 28u) + 4u)) ^ st) * 277803737u;
    return (w >> 22u) ^ w;
}
CS2_FN float cs2_rng_f32(uint32_t* s) { return (float)(cs2_rng_u32(s) >> 8) * (1.0f / 16777216.0f); }
CS2_FN float cs2_rng_range(uint32_t* s, float lo, float hi) { return lo + (hi - lo) * cs2_rng_f32(s); }
CS2_FN uint32_t cs2_hash_u32(uint32_t x) { uint32_t s = x; return cs2_rng_u32(&s); }

/* =========================================================================
 * Vec3
 * ========================================================================= */
typedef struct { float x, y, z; } CS2V3;
CS2_FN CS2V3 v3(float x, float y, float z) { CS2V3 r; r.x = x; r.y = y; r.z = z; return r; }
CS2_FN CS2V3 v3_ld(const float* p) { return v3(p[0], p[1], p[2]); }
CS2_FN void  v3_st(float* p, CS2V3 a) { p[0] = a.x; p[1] = a.y; p[2] = a.z; }
CS2_FN CS2V3 v3_add(CS2V3 a, CS2V3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
CS2_FN CS2V3 v3_sub(CS2V3 a, CS2V3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
CS2_FN CS2V3 v3_scale(CS2V3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
CS2_FN CS2V3 v3_neg(CS2V3 a) { return v3(-a.x, -a.y, -a.z); }
CS2_FN float v3_dot(CS2V3 a, CS2V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
CS2_FN CS2V3 v3_cross(CS2V3 a, CS2V3 b) {
    return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
CS2_FN float v3_len(CS2V3 a) { return sqrtf(v3_dot(a, a)); }
CS2_FN CS2V3 v3_norm(CS2V3 a) { float l = v3_len(a); return l > 0.0f ? v3_scale(a, 1.0f / l) : a; }

CS2_FN void cs2_angle_vectors(float yaw_deg, float pitch_deg, CS2V3* fwd, CS2V3* right, CS2V3* up) {
    float sy, cy, sp, cp;
    cs2_sincosf(yaw_deg * CS2_DEG2RAD, &sy, &cy);
    cs2_sincosf(pitch_deg * CS2_DEG2RAD, &sp, &cp);
    if (fwd)   *fwd = v3(cp * cy, cp * sy, -sp);
    if (right) *right = v3(sy, -cy, 0.0f);
    if (up)    *up = v3(sp * cy, sp * sy, cp);
}
CS2_FN void cs2_vector_angles(CS2V3 d, float* yaw, float* pitch) {
    *yaw = cs2_atan2f(d.y, d.x) * CS2_RAD2DEG;
    *pitch = -cs2_atan2f(d.z, sqrtf(d.x * d.x + d.y * d.y)) * CS2_RAD2DEG;
}

/* =========================================================================
 * BVH2 ray cast against map->phys_nodes / phys_tris (closest hit)
 * ========================================================================= */
CS2_FN float cs2_safe_inv(float d) { return 1.0f / (d != 0.0f ? d : 1.0e-30f); }

/* Read-only BVH loads: on the device, 128-bit __ldg through the non-coherent read-only cache (the
 * map is immutable during a kernel); on the host, a plain copy. Loads only, so arithmetic (and the
 * CPU == CUDA bit-exact gate) is unchanged. */
CS2_FN CS2BVHNode cs2_ld_node(const CS2BVHNode* p) {
#ifdef __CUDA_ARCH__
    const float4* q = (const float4*)p;
    float4 a = __ldg(q), b = __ldg(q + 1);
    CS2BVHNode n;
    n.bmin[0] = a.x; n.bmin[1] = a.y; n.bmin[2] = a.z; n.left_first = __float_as_int(a.w);
    n.bmax[0] = b.x; n.bmax[1] = b.y; n.bmax[2] = b.z; n.count = __float_as_int(b.w);
    return n;
#else
    return *p;
#endif
}
CS2_FN CS2PhysTri cs2_ld_tri(const CS2PhysTri* p) {
#ifdef __CUDA_ARCH__
    const float4* q = (const float4*)p;
    float4 a = __ldg(q), b = __ldg(q + 1), c = __ldg(q + 2), d = __ldg(q + 3);
    CS2PhysTri t;
    t.v0[0] = a.x; t.v0[1] = a.y; t.v0[2] = a.z; t.surf_type = __float_as_uint(a.w);
    t.e1[0] = b.x; t.e1[1] = b.y; t.e1[2] = b.z; t.pad1 = b.w;
    t.e2[0] = c.x; t.e2[1] = c.y; t.e2[2] = c.z; t.pad2 = c.w;
    t.normal[0] = d.x; t.normal[1] = d.y; t.normal[2] = d.z; t.area = d.w;
    return t;
#else
    return *p;
#endif
}

/* Slab test; returns 1 if [tnear, tfar] intersects [0, tmax]. */
CS2_FN int cs2_slab(const float* bmin, const float* bmax, float pad, CS2V3 o, CS2V3 inv, float tmax, float* tnear) {
    float tx0 = (bmin[0] - pad - o.x) * inv.x, tx1 = (bmax[0] + pad - o.x) * inv.x;
    float ty0 = (bmin[1] - pad - o.y) * inv.y, ty1 = (bmax[1] + pad - o.y) * inv.y;
    float tz0 = (bmin[2] - pad - o.z) * inv.z, tz1 = (bmax[2] + pad - o.z) * inv.z;
    float tn = fmaxf(fmaxf(fminf(tx0, tx1), fminf(ty0, ty1)), fminf(tz0, tz1));
    float tf = fminf(fminf(fmaxf(tx0, tx1), fmaxf(ty0, ty1)), fmaxf(tz0, tz1));
    *tnear = tn;
    return tf >= fmaxf(tn, 0.0f) && tn <= tmax;
}

/* Two-sided Moller-Trumbore. */
CS2_FN int cs2_ray_tri(const CS2PhysTri* tr, CS2V3 o, CS2V3 d, float tmax, float* t_out) {
    CS2V3 e1 = v3_ld(tr->e1), e2 = v3_ld(tr->e2);
    CS2V3 p = v3_cross(d, e2);
    float det = v3_dot(e1, p);
    if (fabsf(det) < 1.0e-12f) return 0;
    float inv = 1.0f / det;
    CS2V3 tv = v3_sub(o, v3_ld(tr->v0));
    float u = v3_dot(tv, p) * inv;
    if (u < 0.0f || u > 1.0f) return 0;
    CS2V3 q = v3_cross(tv, e1);
    float v = v3_dot(d, q) * inv;
    if (v < 0.0f || u + v > 1.0f) return 0;
    float t = v3_dot(e2, q) * inv;
    if (t < 0.0f || t >= tmax) return 0;
    *t_out = t;
    return 1;
}

/* Closest hit along o + t*d, t in [0, tmax). normal faces against d.
 * When skip_clip != 0, triangles tagged CS2_SURF_CLIP (playerclip, passbullets, ladder, sky) are ignored. */
CS2_FN int cs2_phys_raycast_ex(const CS2Map* map, const float o3[3], const float d3[3], float tmax,
                               int skip_clip, float* t_out, float n_out[3], uint32_t* surf_out) {
    if (map->hdr.num_phys_nodes == 0) return -1;
    const CS2BVHNode* nodes = map->phys_nodes;
    const CS2PhysTri* tris = map->phys_tris;
    CS2V3 o = v3_ld(o3), d = v3_ld(d3);
    CS2V3 inv = v3(cs2_safe_inv(d.x), cs2_safe_inv(d.y), cs2_safe_inv(d.z));
    float best = tmax, tn;
    int best_tri = -1;
    CS2BVHNode root = cs2_ld_node(&nodes[0]);
    if (!cs2_slab(root.bmin, root.bmax, 0.01f, o, inv, best, &tn)) return -1;
    int stack[CS2_BVH_STACK];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        const CS2BVHNode ndv = cs2_ld_node(&nodes[stack[--sp]]);
        const CS2BVHNode* nd = &ndv;
        if (nd->count > 0) {
            int first = -(nd->left_first + 1);
            for (int k = 0; k < nd->count; ++k) {
                float t;
                CS2PhysTri tv = cs2_ld_tri(&tris[first + k]);
                if (skip_clip && tv.surf_type == CS2_SURF_CLIP) continue;
                if (cs2_ray_tri(&tv, o, d, best, &t)) { best = t; best_tri = first + k; }
            }
        } else {
            int l = nd->left_first, r = l + 1;
            float tl, tr;
            CS2BVHNode nl = cs2_ld_node(&nodes[l]), nr = cs2_ld_node(&nodes[r]);
            int hl = cs2_slab(nl.bmin, nl.bmax, 0.01f, o, inv, best, &tl);
            int hr = cs2_slab(nr.bmin, nr.bmax, 0.01f, o, inv, best, &tr);
            if (hl && hr && sp + 2 <= CS2_BVH_STACK) {
                if (tl <= tr) { stack[sp++] = r; stack[sp++] = l; }
                else          { stack[sp++] = l; stack[sp++] = r; }
            } else if (hl && sp < CS2_BVH_STACK) stack[sp++] = l;
            else if (hr && sp < CS2_BVH_STACK) stack[sp++] = r;
        }
    }
    if (best_tri < 0) return -1;
    const CS2PhysTri* bt = &tris[best_tri];
    CS2V3 n = v3_ld(bt->normal);
    if (v3_dot(n, d) > 0.0f) n = v3_neg(n);
    if (t_out) *t_out = best;
    if (n_out) v3_st(n_out, n);
    if (surf_out) *surf_out = bt->surf_type;
    return best_tri;
}

CS2_FN int cs2_phys_raycast(const CS2Map* map, const float o3[3], const float d3[3], float tmax,
                            float* t_out, float n_out[3], uint32_t* surf_out) {
    return cs2_phys_raycast_ex(map, o3, d3, tmax, 0, t_out, n_out, surf_out);
}

CS2_FN int cs2_bullet_raycast(const CS2Map* map, const float o3[3], const float d3[3], float tmax,
                              float* t_out, float n_out[3], uint32_t* surf_out) {
    return cs2_phys_raycast_ex(map, o3, d3, tmax, 1, t_out, n_out, surf_out);
}

/* =========================================================================
 * Swept AABB vs triangle (13-axis continuous SAT) + BVH hull trace
 * ========================================================================= */
typedef struct {
    float fraction;      /* fraction of the move completed (backed off by CS2_DIST_EPS) */
    float endpos[3];
    float normal[3];     /* blocking plane normal, facing the mover */
    uint32_t surf;
    int hit;
    int startsolid;      /* started penetrating a triangle and moved deeper */
} CS2Trace;

/* One SAT axis. Box center at origin (half extents h) moves by d*t, t in [0,1];
 * triangle verts p0..p2 relative to box center. Returns 0 if separated on this axis
 * for the whole sweep. */
CS2_FN int cs2_sat_axis(CS2V3 L, CS2V3 p0, CS2V3 p1, CS2V3 p2, CS2V3 h, CS2V3 d,
                        float* te, float* tx, CS2V3* n, float* sn) {
    float a = v3_dot(L, p0), b = v3_dot(L, p1), c = v3_dot(L, p2);
    float tmin = fminf(a, fminf(b, c)), tmax = fmaxf(a, fmaxf(b, c));
    float r = h.x * fabsf(L.x) + h.y * fabsf(L.y) + h.z * fabsf(L.z);
    float s = v3_dot(L, d);
    if (s == 0.0f) return !(tmin > r || tmax < -r);
    float t0, t1;
    CS2V3 nn;
    if (s > 0.0f) { t0 = (tmin - r) / s; t1 = (tmax + r) / s; nn = v3_neg(L); }
    else          { t0 = (tmax + r) / s; t1 = (tmin - r) / s; nn = L; }
    if (t0 > *te) { *te = t0; *n = nn; *sn = s; }
    if (t1 < *tx) *tx = t1;
    return *te <= *tx && *te <= 1.0f && *tx >= 0.0f;
}

/* Edge cross axes (box axis x tri edge), normalized; skipped when degenerate. */
CS2_FN int cs2_sat_edges(CS2V3 E, CS2V3 p0, CS2V3 p1, CS2V3 p2, CS2V3 h, CS2V3 d,
                         float* te, float* tx, CS2V3* n, float* sn) {
    CS2V3 ax[3];
    ax[0] = v3(0.0f, -E.z, E.y);
    ax[1] = v3(E.z, 0.0f, -E.x);
    ax[2] = v3(-E.y, E.x, 0.0f);
    for (int k = 0; k < 3; ++k) {
        float l2 = v3_dot(ax[k], ax[k]);
        if (l2 < 1.0e-6f) continue;
        CS2V3 L = v3_scale(ax[k], 1.0f / sqrtf(l2));
        if (!cs2_sat_axis(L, p0, p1, p2, h, d, te, tx, n, sn)) return 0;
    }
    return 1;
}

/* Swept box vs triangle. Returns 1 on hit with time of impact te (<= 1),
 * normal n (facing mover), s_n = motion speed along n-axis, startsolid flag. */
CS2_FN int cs2_sweep_box_tri(const CS2PhysTri* tri, CS2V3 c0, CS2V3 h, CS2V3 d,
                             float* te_out, CS2V3* n_out, float* sn_out, int* ss_out) {
    CS2V3 p0 = v3_sub(v3_ld(tri->v0), c0);
    CS2V3 e1 = v3_ld(tri->e1), e2 = v3_ld(tri->e2);
    CS2V3 p1 = v3_add(p0, e1), p2 = v3_add(p0, e2);
    float te = -1.0e30f, tx = 1.0e30f, sn = 0.0f;
    CS2V3 n = v3(0.0f, 0.0f, 1.0f);
    if (!cs2_sat_axis(v3(1.0f, 0.0f, 0.0f), p0, p1, p2, h, d, &te, &tx, &n, &sn)) return 0;
    if (!cs2_sat_axis(v3(0.0f, 1.0f, 0.0f), p0, p1, p2, h, d, &te, &tx, &n, &sn)) return 0;
    if (!cs2_sat_axis(v3(0.0f, 0.0f, 1.0f), p0, p1, p2, h, d, &te, &tx, &n, &sn)) return 0;
    CS2V3 tn = v3_ld(tri->normal);
    if (!cs2_sat_axis(tn, p0, p1, p2, h, d, &te, &tx, &n, &sn)) return 0;
    if (!cs2_sat_edges(e1, p0, p1, p2, h, d, &te, &tx, &n, &sn)) return 0;
    if (!cs2_sat_edges(v3_sub(e2, e1), p0, p1, p2, h, d, &te, &tx, &n, &sn)) return 0;
    if (!cs2_sat_edges(e2, p0, p1, p2, h, d, &te, &tx, &n, &sn)) return 0;
    if (te >= 0.0f) { *te_out = te; *n_out = n; *sn_out = sn; *ss_out = 0; return 1; }
    /* Overlapping at t=0: block only if moving deeper into the triangle plane. */
    if (v3_dot(tn, p0) > 0.0f) tn = v3_neg(tn);   /* orient toward box center */
    float dn = v3_dot(d, tn);
    if (dn < 0.0f) { *te_out = 0.0f; *n_out = tn; *sn_out = dn; *ss_out = 1; return 1; }
    return 0;
}

/* Static box-triangle overlap (all 13 axes overlap). */
CS2_FN int cs2_box_tri_overlap(const CS2PhysTri* tri, CS2V3 c0, CS2V3 h) {
    CS2V3 p0 = v3_sub(v3_ld(tri->v0), c0);
    CS2V3 e1 = v3_ld(tri->e1), e2 = v3_ld(tri->e2);
    CS2V3 p1 = v3_add(p0, e1), p2 = v3_add(p0, e2);
    CS2V3 z = v3(0.0f, 0.0f, 0.0f);
    float a = -1.0e30f, b = 1.0e30f, s = 0.0f;
    CS2V3 nn = z;
    /* With d = 0 every axis returns overlap/separation only; a/b never update. */
    if (!cs2_sat_axis(v3(1.0f, 0.0f, 0.0f), p0, p1, p2, h, z, &a, &b, &nn, &s)) return 0;
    if (!cs2_sat_axis(v3(0.0f, 1.0f, 0.0f), p0, p1, p2, h, z, &a, &b, &nn, &s)) return 0;
    if (!cs2_sat_axis(v3(0.0f, 0.0f, 1.0f), p0, p1, p2, h, z, &a, &b, &nn, &s)) return 0;
    if (!cs2_sat_axis(v3_ld(tri->normal), p0, p1, p2, h, z, &a, &b, &nn, &s)) return 0;
    if (!cs2_sat_edges(e1, p0, p1, p2, h, z, &a, &b, &nn, &s)) return 0;
    if (!cs2_sat_edges(v3_sub(e2, e1), p0, p1, p2, h, z, &a, &b, &nn, &s)) return 0;
    if (!cs2_sat_edges(e2, p0, p1, p2, h, z, &a, &b, &nn, &s)) return 0;
    return 1;
}

/* Exact swept AABB [start+mins, start+maxs] -> end against phys tris (no tunneling:
 * continuous SAT gives the exact time of impact for any speed). */
CS2_NOINLINE void cs2_phys_trace_bbox_ex(const CS2Map* map, const float start[3], const float end[3],
                                         const float mins[3], const float maxs[3], uint32_t skip_flags, CS2Trace* tr) {
    tr->fraction = 1.0f;
    v3_st(tr->endpos, v3_ld(end));
    tr->normal[0] = tr->normal[1] = tr->normal[2] = 0.0f;
    tr->surf = 0; tr->hit = 0; tr->startsolid = 0;
    if (map->hdr.num_phys_nodes == 0) return;
    const CS2BVHNode* nodes = map->phys_nodes;
    const CS2PhysTri* tris = map->phys_tris;
    CS2V3 s0 = v3_ld(start);
    CS2V3 h = v3((maxs[0] - mins[0]) * 0.5f, (maxs[1] - mins[1]) * 0.5f, (maxs[2] - mins[2]) * 0.5f);
    CS2V3 c0 = v3(s0.x + (mins[0] + maxs[0]) * 0.5f, s0.y + (mins[1] + maxs[1]) * 0.5f, s0.z + (mins[2] + maxs[2]) * 0.5f);
    CS2V3 d = v3_sub(v3_ld(end), s0);
    CS2V3 inv = v3(cs2_safe_inv(d.x), cs2_safe_inv(d.y), cs2_safe_inv(d.z));
    float hp[3] = { h.x + 0.0625f, h.y + 0.0625f, h.z + 0.0625f };
    float best_te = 2.0f, best_sn = 1.0f;
    CS2V3 best_n = v3(0.0f, 0.0f, 0.0f);
    int best_tri = -1, best_ss = 0;
    int stack[CS2_BVH_STACK];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        const CS2BVHNode ndv = cs2_ld_node(&nodes[stack[--sp]]);
        const CS2BVHNode* nd = &ndv;
        float bmn[3] = { nd->bmin[0] - hp[0], nd->bmin[1] - hp[1], nd->bmin[2] - hp[2] };
        float bmx[3] = { nd->bmax[0] + hp[0], nd->bmax[1] + hp[1], nd->bmax[2] + hp[2] };
        float tn;
        if (!cs2_slab(bmn, bmx, 0.0f, c0, inv, fminf(best_te, 1.0f), &tn)) continue;
        if (nd->count > 0) {
            int first = -(nd->left_first + 1);
            for (int k = 0; k < nd->count; ++k) {
                float te, sn; CS2V3 n; int ss;
                CS2PhysTri tv = cs2_ld_tri(&tris[first + k]);
                if (skip_flags && (cs2_f2u(tv.pad1) & skip_flags)) continue;
                if (cs2_sweep_box_tri(&tv, c0, h, d, &te, &n, &sn, &ss) && te < best_te) {
                    best_te = te; best_n = n; best_sn = sn; best_ss = ss; best_tri = first + k;
                }
            }
        } else if (sp + 2 <= CS2_BVH_STACK) {
            stack[sp++] = nd->left_first + 1;
            stack[sp++] = nd->left_first;
        }
    }
    if (best_tri < 0) return;
    float frac = best_ss ? 0.0f : best_te - CS2_DIST_EPS / fabsf(best_sn);
    if (frac < 0.0f) frac = 0.0f;
    tr->fraction = frac;
    v3_st(tr->endpos, v3_add(s0, v3_scale(d, frac)));
    v3_st(tr->normal, best_n);
    tr->surf = tris[best_tri].surf_type;
    tr->hit = 1;
    tr->startsolid = best_ss;
}

CS2_FN void cs2_phys_trace_bbox(const CS2Map* map, const float start[3], const float end[3],
                                const float mins[3], const float maxs[3], CS2Trace* tr) {
    cs2_phys_trace_bbox_ex(map, start, end, mins, maxs, 0u, tr);
}

/* Does the box at pos (feet origin) overlap any phys triangle? */
CS2_NOINLINE int cs2_phys_box_overlaps(const CS2Map* map, const float pos[3], const float mins[3], const float maxs[3]) {
    if (map->hdr.num_phys_nodes == 0) return 0;
    const CS2BVHNode* nodes = map->phys_nodes;
    const CS2PhysTri* tris = map->phys_tris;
    CS2V3 h = v3((maxs[0] - mins[0]) * 0.5f - 0.01f, (maxs[1] - mins[1]) * 0.5f - 0.01f, (maxs[2] - mins[2]) * 0.5f - 0.01f);
    CS2V3 c = v3(pos[0] + (mins[0] + maxs[0]) * 0.5f, pos[1] + (mins[1] + maxs[1]) * 0.5f, pos[2] + (mins[2] + maxs[2]) * 0.5f);
    int stack[CS2_BVH_STACK];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        const CS2BVHNode ndv = cs2_ld_node(&nodes[stack[--sp]]);
        const CS2BVHNode* nd = &ndv;
        if (c.x + h.x < nd->bmin[0] || c.x - h.x > nd->bmax[0] ||
            c.y + h.y < nd->bmin[1] || c.y - h.y > nd->bmax[1] ||
            c.z + h.z < nd->bmin[2] || c.z - h.z > nd->bmax[2]) continue;
        if (nd->count > 0) {
            int first = -(nd->left_first + 1);
            for (int k = 0; k < nd->count; ++k) {
                CS2PhysTri tv = cs2_ld_tri(&tris[first + k]);
                if (cs2_f2u(tv.pad1) & CS2_PHYS_NO_PLAYER_BIT) continue;
                if (cs2_box_tri_overlap(&tv, c, h)) return 1;
            }
        } else if (sp + 2 <= CS2_BVH_STACK) {
            stack[sp++] = nd->left_first + 1;
            stack[sp++] = nd->left_first;
        }
    }
    return 0;
}

