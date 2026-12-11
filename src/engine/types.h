#pragma once
#include <stdint.h>

#ifdef __CUDACC__
#define CS2_HD __host__ __device__
#else
#define CS2_HD
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Exact Valve CS2 Constants (verified against CS2 dedicated server)
 * Unified coordinate system: Source 2 Z-up inches (1 m = 1 / 0.0254 in)
 * glTF -> Source 2 cyclic rotation (det = +1):
 *   sx = gz / 0.0254f, sy = gx / 0.0254f, sz = gy / 0.0254f
 * ========================================================================= */
#define CS2_TICK_RATE            64
#define CS2_DT                   0.015625f
#define CS2_GRAVITY              800.0f
#define CS2_ACCELERATE           5.5f
#define CS2_AIR_ACCELERATE       12.0f
#define CS2_FRICTION             5.2f
#define CS2_STOPSPEED            80.0f
#define CS2_JUMP_IMPULSE         298.86838f
#define CS2_MAX_SPEED            320.0f
#define CS2_STEP_SIZE            18.0f
#define CS2_MAX_VELOCITY         3500.0f
#define CS2_STAMINA_MAX          80.0f
#define CS2_STAMINA_JUMP_COST    0.08f
#define CS2_STAMINA_LAND_COST    0.05f
#define CS2_STAMINA_RECOVERY     60.0f
#define CS2_WALK_SPEED_FACTOR    0.52f
#define CS2_DUCK_SPEED_FACTOR    0.34f
#define CS2_SLOPE_MIN_NZ         0.7f
#define CS2_FALL_SAFE_SPEED      580.0f

#define CS2_PLAYER_HALF_W        16.0f
#define CS2_PLAYER_STAND_H       72.0f
#define CS2_PLAYER_DUCK_H        54.0f
#define CS2_EYE_STAND_Z          64.0f
#define CS2_EYE_DUCK_Z           46.0f
#define CS2_DEFAULT_FOV_16_9     106.260205f

#define CS2_MAX_PLAYERS          10
#define CS2_MAX_SPAWNS           16
#define CS2_MAX_WEAPONS          43
#define CS2_MAX_SMOKE_HOLES      16
#define CS2_MAX_GRENADES         8
#define CS2_MAX_SMOKES           4
#define CS2_MAX_FIRES            4

#define CS2_MAP_MAGIC            0x324D5343u /* "CSM2" */
#define CS2_MAP_VERSION          3u
#define CS2_MDL_MAGIC            0x32445343u /* "CSD2" */
#define CS2_MDL_VERSION          7u
#define CS2_TEX_SIZE             512
#define CS2_LM_SIZE              2048
#define CS2_PBR_TEX_SIZE         256   /* packed (nx, ny, roughness, metallic) linear RGBA8 layers */
#define CS2_SKY_W                1024  /* baked Valve HDR skybox, equirectangular RGBA16F */
#define CS2_SKY_H                512
#define CS2_SKY_U_SIGN           1.0f  /* sky u = (CS2_SKY_U_SIGN * atan2(d.y, d.x) + sky_yaw) / 2pi + 0.5 */
#define CS2_NAV_GRID_RES         128

/* Triangle flags in CS2VisTriAttr::flags */
#define CS2_TRI_ALPHA_TEST       (1u << 0)
#define CS2_TRI_DOUBLE_SIDED     (1u << 1)
#define CS2_TRI_HAS_LM           (1u << 2)
#define CS2_TRI_ALPHA_BLEND      (1u << 3)
#define CS2_TRI_SKY3D            (1u << 4)

/* Action button bits */
#define CS2_BTN_ATTACK           (1u << 0)
#define CS2_BTN_JUMP             (1u << 1)
#define CS2_BTN_DUCK             (1u << 2)
#define CS2_BTN_WALK             (1u << 3)
#define CS2_BTN_RELOAD           (1u << 4)
#define CS2_BTN_USE              (1u << 5)
#define CS2_BTN_ATTACK2          (1u << 6)
#define CS2_BTN_THROW_HE         (1u << 7)
#define CS2_BTN_THROW_FLASH      (1u << 8)
#define CS2_BTN_THROW_SMOKE      (1u << 9)
#define CS2_BTN_THROW_MOLOTOV    (1u << 10)

/* Player flags */
#define CS2_FL_ONGROUND          (1u << 0)
#define CS2_FL_DUCKING           (1u << 1)
#define CS2_FL_PLANTING          (1u << 2)
#define CS2_FL_DEFUSING          (1u << 3)
#define CS2_FL_ONLADDER          (1u << 4)

/* Weapon capability flags in CS2WeaponSpec::flags */
#define CS2_WPNF_SILENCER        (1u << 0)
#define CS2_WPNF_BURST           (1u << 1)
#define CS2_WPNF_ZOOM1           (1u << 2)
#define CS2_WPNF_ZOOM2           (1u << 3)
#define CS2_WPNF_UNZOOM_ON_SHOT  (1u << 4)
#define CS2_WPNF_MELEE           (1u << 5)
#define CS2_WPNF_TASER           (1u << 6)

/* Weapon IDs (0..17 preserved; 18..42 complete 43-weapon Valve CS2 roster from weapons.vdata) */
enum CS2WeaponId {
    CS2_WPN_KNIFE        = 0,
    CS2_WPN_GLOCK        = 1,
    CS2_WPN_USPS         = 2,
    CS2_WPN_DEAGLE       = 3,
    CS2_WPN_AK47         = 4,
    CS2_WPN_M4A4         = 5,
    CS2_WPN_AWP          = 6,
    CS2_WPN_C4           = 7,
    CS2_WPN_M4A1S        = 8,
    CS2_WPN_GALIL        = 9,
    CS2_WPN_FAMAS        = 10,
    CS2_WPN_MP9          = 11,
    CS2_WPN_MAC10        = 12,
    CS2_WPN_FIVESEVEN    = 13,
    CS2_WPN_P250         = 14,
    CS2_WPN_TEC9         = 15,
    CS2_WPN_SSG08        = 16,
    CS2_WPN_GRENADE      = 17,
    CS2_WPN_P2000        = 18,
    CS2_WPN_ELITE        = 19,
    CS2_WPN_CZ75A        = 20,
    CS2_WPN_REVOLVER     = 21,
    CS2_WPN_MP7          = 22,
    CS2_WPN_MP5SD        = 23,
    CS2_WPN_UMP45        = 24,
    CS2_WPN_P90          = 25,
    CS2_WPN_BIZON        = 26,
    CS2_WPN_NOVA         = 27,
    CS2_WPN_XM1014       = 28,
    CS2_WPN_MAG7         = 29,
    CS2_WPN_SAWEDOFF     = 30,
    CS2_WPN_M249         = 31,
    CS2_WPN_NEGEV        = 32,
    CS2_WPN_SG553        = 33,
    CS2_WPN_AUG          = 34,
    CS2_WPN_G3SG1        = 35,
    CS2_WPN_SCAR20       = 36,
    CS2_WPN_TASER        = 37,
    CS2_WPN_FLASHBANG    = 38,
    CS2_WPN_SMOKEGRENADE = 39,
    CS2_WPN_MOLOTOV      = 40,
    CS2_WPN_INCGRENADE   = 41,
    CS2_WPN_DECOY        = 42
};

/* Model slots in CS2ModelPack (.cs2mdl v5, 337 slots)
 *   0..85   third-person character poses, CS2_CHAR_POSES (43) per team (CT 0..42, T 43..85):
 *           0 idle_rifle, 1..12 run_n_rifle (k/12 of the clip), 13..18 run_e_rifle (k/6), 19..24 run_w_rifle,
 *           25..30 run_s_rifle, 31 idle_crouch_rifle, 32 jump_stand_rifle (t = 0.15 s), 33 idle_pistol,
 *           34 run_n_pistol (t = 0.25 dur), 35 fallen death pose, 36 idle_knife, 37..42 run_n_knife (k/6).
 *           Body-local Source 2 inches, Valve model origin between the feet; attach_* = animated `wpn` bone frame.
 *  86..96   third-person weapons (glock, usps, deagle, ak47, m4a4, awp, m4a1s, knife_ct, knife_t, grenade, c4)
 *           in `weapon`-bone-local space: world = attach_pos + attach_fwd*x + attach_left*y + attach_up*z.
 *  97..336  first-person viewmodels: gloved arms + sleeves + weapon, CS2_VM_FRAMES per (team, weapon), in
 *           Source 2 eye space (+X fwd, +Y left, +Z up, origin = eye); attach_pos = muzzle/tip.
 *           wpn_idx 0..9 = glock, usps, deagle, ak47, m4a4, awp, m4a1s, knife (CT/T), grenade, c4.
 *           frame 0 idle, 1..8 reload_* at (k + 0.5) / 8 of the clip, 9..10 draw_* at 0.22 / 0.62 of the
 *           clip, 11 shoot1_* (0.42 of the clip for the AWP bolt, 0.08 otherwise). */
#define CS2_CHAR_POSES           49
#define CS2_VM_FRAMES            12
#define CS2_VM_STATES            CS2_VM_FRAMES   /* legacy name */
#define CS2_WORLD_WEAPONS        52  /* all 43 CS2 weapons (CT+T knives distinct) + 8 cosmetic knives */
#define CS2_VM_FULL_WEAPONS      7   /* glock, usps, deagle, ak47, m4a4, awp, m4a1s (12 frames each) */
#define CS2_VM_SIMPLE_WEAPONS    3   /* knife, hegrenade, c4 (3 frames each: idle, draw0, draw1) */
#define CS2_VM_SIMPLE_FRAMES     3
#define CS2_VM_WEAPONS           (CS2_VM_FULL_WEAPONS + CS2_VM_SIMPLE_WEAPONS)
#define CS2_VM_ARMS_FULL         6   /* glock, hkp, deagle, ak, m4a4, awp arms-only (12 frames each) */
#define CS2_VM_ARMS_SIMPLE       2   /* grenade + knife arms-only (3 frames each) */
#define CS2_VM_ARMS_CLASSES      (CS2_VM_ARMS_FULL + CS2_VM_ARMS_SIMPLE)
#define CS2_VM_COMBINED_PER_TEAM (CS2_VM_FULL_WEAPONS * CS2_VM_FRAMES + CS2_VM_SIMPLE_WEAPONS * CS2_VM_SIMPLE_FRAMES)
#define CS2_VM_ARMS_PER_TEAM     (CS2_VM_ARMS_FULL * CS2_VM_FRAMES + CS2_VM_ARMS_SIMPLE * CS2_VM_SIMPLE_FRAMES)
#define CS2_VM_PER_TEAM          (CS2_VM_COMBINED_PER_TEAM + CS2_VM_ARMS_PER_TEAM)
#define CS2_RUN_N_FRAMES         12
#define CS2_RUN_SIDE_FRAMES      6
#define CS2_RUN_KNIFE_FRAMES     6
#define CS2_VM_RELOAD_FRAMES     8
#define CS2_VM_DRAW_FRAMES       2
#define CS2_DEATH_TIME           5.0f  /* s a killed player's body stays on the floor (render only) */
#define CS2_DRAW_TIME            0.6f  /* s of the draw_* viewmodel clip after a weapon switch (render only) */
#define CS2_ANIM_STRIDE          183.33f /* in of ground travel per run cycle (250 u/s * 0.7333 s) */
enum CS2ModelSlot {
    CS2_MDL_CT_SAS       = 0,
    CS2_MDL_T_PHOENIX    = CS2_CHAR_POSES,
    CS2_MDL_WPN_GLOCK    = 2 * CS2_CHAR_POSES,
    CS2_MDL_WPN_USPS     = CS2_MDL_WPN_GLOCK + 1,
    CS2_MDL_WPN_DEAGLE   = CS2_MDL_WPN_GLOCK + 2,
    CS2_MDL_WPN_AK47     = CS2_MDL_WPN_GLOCK + 3,
    CS2_MDL_WPN_M4A4     = CS2_MDL_WPN_GLOCK + 4,
    CS2_MDL_WPN_AWP      = CS2_MDL_WPN_GLOCK + 5,
    CS2_MDL_WPN_M4A1S    = CS2_MDL_WPN_GLOCK + 6,
    CS2_MDL_WPN_KNIFE_CT = CS2_MDL_WPN_GLOCK + 7,
    CS2_MDL_WPN_KNIFE_T  = CS2_MDL_WPN_GLOCK + 8,
    CS2_MDL_WPN_GRENADE      = CS2_MDL_WPN_GLOCK + 9,
    CS2_MDL_WPN_C4           = CS2_MDL_WPN_GLOCK + 10,
    CS2_MDL_WPN_GALIL        = CS2_MDL_WPN_GLOCK + 11,
    CS2_MDL_WPN_FAMAS        = CS2_MDL_WPN_GLOCK + 12,
    CS2_MDL_WPN_MP9          = CS2_MDL_WPN_GLOCK + 13,
    CS2_MDL_WPN_MAC10        = CS2_MDL_WPN_GLOCK + 14,
    CS2_MDL_WPN_FIVESEVEN    = CS2_MDL_WPN_GLOCK + 15,
    CS2_MDL_WPN_P250         = CS2_MDL_WPN_GLOCK + 16,
    CS2_MDL_WPN_TEC9         = CS2_MDL_WPN_GLOCK + 17,
    CS2_MDL_WPN_SSG08        = CS2_MDL_WPN_GLOCK + 18,
    CS2_MDL_WPN_P2000        = CS2_MDL_WPN_GLOCK + 19,
    CS2_MDL_WPN_ELITE        = CS2_MDL_WPN_GLOCK + 20,
    CS2_MDL_WPN_CZ75A        = CS2_MDL_WPN_GLOCK + 21,
    CS2_MDL_WPN_REVOLVER     = CS2_MDL_WPN_GLOCK + 22,
    CS2_MDL_WPN_MP7          = CS2_MDL_WPN_GLOCK + 23,
    CS2_MDL_WPN_MP5SD        = CS2_MDL_WPN_GLOCK + 24,
    CS2_MDL_WPN_UMP45        = CS2_MDL_WPN_GLOCK + 25,
    CS2_MDL_WPN_P90          = CS2_MDL_WPN_GLOCK + 26,
    CS2_MDL_WPN_BIZON        = CS2_MDL_WPN_GLOCK + 27,
    CS2_MDL_WPN_NOVA         = CS2_MDL_WPN_GLOCK + 28,
    CS2_MDL_WPN_XM1014       = CS2_MDL_WPN_GLOCK + 29,
    CS2_MDL_WPN_MAG7         = CS2_MDL_WPN_GLOCK + 30,
    CS2_MDL_WPN_SAWEDOFF     = CS2_MDL_WPN_GLOCK + 31,
    CS2_MDL_WPN_M249         = CS2_MDL_WPN_GLOCK + 32,
    CS2_MDL_WPN_NEGEV        = CS2_MDL_WPN_GLOCK + 33,
    CS2_MDL_WPN_SG553        = CS2_MDL_WPN_GLOCK + 34,
    CS2_MDL_WPN_AUG          = CS2_MDL_WPN_GLOCK + 35,
    CS2_MDL_WPN_G3SG1        = CS2_MDL_WPN_GLOCK + 36,
    CS2_MDL_WPN_SCAR20       = CS2_MDL_WPN_GLOCK + 37,
    CS2_MDL_WPN_TASER        = CS2_MDL_WPN_GLOCK + 38,
    CS2_MDL_WPN_FLASHBANG    = CS2_MDL_WPN_GLOCK + 39,
    CS2_MDL_WPN_SMOKEGRENADE = CS2_MDL_WPN_GLOCK + 40,
    CS2_MDL_WPN_MOLOTOV      = CS2_MDL_WPN_GLOCK + 41,
    CS2_MDL_WPN_INCGRENADE   = CS2_MDL_WPN_GLOCK + 42,
    CS2_MDL_WPN_DECOY        = CS2_MDL_WPN_GLOCK + 43,
    CS2_MDL_WPN_KNIFE_BAYONET   = CS2_MDL_WPN_GLOCK + 44, /* item 500 */
    CS2_MDL_WPN_KNIFE_KARAMBIT  = CS2_MDL_WPN_GLOCK + 45, /* item 507 */
    CS2_MDL_WPN_KNIFE_M9        = CS2_MDL_WPN_GLOCK + 46, /* item 508 */
    CS2_MDL_WPN_KNIFE_TACTICAL  = CS2_MDL_WPN_GLOCK + 47, /* item 509 */
    CS2_MDL_WPN_KNIFE_BUTTERFLY = CS2_MDL_WPN_GLOCK + 48, /* item 515 */
    CS2_MDL_WPN_KNIFE_CANIS     = CS2_MDL_WPN_GLOCK + 49, /* item 518 */
    CS2_MDL_WPN_KNIFE_STILETTO  = CS2_MDL_WPN_GLOCK + 50, /* item 522 */
    CS2_MDL_WPN_KNIFE_TALON     = CS2_MDL_WPN_GLOCK + 51, /* item 523 */
    CS2_MDL_VM_BASE          = CS2_MDL_WPN_GLOCK + CS2_WORLD_WEAPONS,
    CS2_NUM_MODELS           = CS2_MDL_VM_BASE + 2 * CS2_VM_PER_TEAM
};
enum CS2CharPose {
    CS2_POSE_IDLE_RIFLE  = 0,
    CS2_POSE_RUN_N0      = 1,   /* 1..12 */
    CS2_POSE_RUN0        = CS2_POSE_RUN_N0,
    CS2_POSE_RUN_E0      = 13,  /* 13..18 */
    CS2_POSE_RUN_W0      = 19,  /* 19..24 */
    CS2_POSE_RUN_S0      = 25,  /* 25..30 */
    CS2_POSE_CROUCH      = 31,
    CS2_POSE_JUMP        = 32,
    CS2_POSE_IDLE_PISTOL = 33,
    CS2_POSE_RUN_PISTOL  = 34,
    CS2_POSE_DEATH       = 35,
    CS2_POSE_IDLE_KNIFE       = 36,
    CS2_POSE_RUN_KNIFE0       = 37,  /* 37..42 */
    CS2_POSE_IDLE_RIFLE_UP    = 43,  /* -40 deg bone-skinned aim pitch */
    CS2_POSE_IDLE_RIFLE_DOWN  = 44,  /* +40 deg bone-skinned aim pitch */
    CS2_POSE_CROUCH_UP        = 45,  /* -40 deg crouch aim pitch */
    CS2_POSE_CROUCH_DOWN      = 46,  /* +40 deg crouch aim pitch */
    CS2_POSE_IDLE_PISTOL_UP   = 47,  /* -40 deg pistol aim pitch */
    CS2_POSE_IDLE_PISTOL_DOWN = 48   /* +40 deg pistol aim pitch */
};
enum CS2VmFrame {
    CS2_VM_IDLE    = 0,
    CS2_VM_RELOAD0 = 1,   /* 1..8 */
    CS2_VM_DRAW0   = 9,   /* 9..10 */
    CS2_VM_SHOOT   = 11
};
/* team: 1 = CT, 0 = T */
static inline CS2_HD int cs2_char_slot(int team, int pose) { return (team == 1 ? CS2_MDL_CT_SAS : CS2_MDL_T_PHOENIX) + pose; }
/* wpn_idx 0..9 = glock..c4, frame 0..CS2_VM_FRAMES-1 (CS2VmFrame) */
static inline CS2_HD int cs2_vm_slot(int team, int wpn_idx, int frame) {
    const int base = CS2_MDL_VM_BASE + (team ? 1 : 0) * CS2_VM_PER_TEAM;
    if (wpn_idx < CS2_VM_FULL_WEAPONS) return base + wpn_idx * CS2_VM_FRAMES + frame;
    const int sf = (frame >= CS2_VM_DRAW0 && frame < CS2_VM_SHOOT) ? (1 + (frame - CS2_VM_DRAW0)) : 0;
    return base + CS2_VM_FULL_WEAPONS * CS2_VM_FRAMES + (wpn_idx - CS2_VM_FULL_WEAPONS) * CS2_VM_SIMPLE_FRAMES + sf;
}
/* arms_cls 0..5 = glock/hkp/deagle/ak/m4/awp (12 frames), 6 = grenade (3 frames) */
static inline CS2_HD int cs2_vm_arms_slot(int team, int arms_cls, int frame) {
    const int base = CS2_MDL_VM_BASE + (team ? 1 : 0) * CS2_VM_PER_TEAM + CS2_VM_COMBINED_PER_TEAM;
    if (arms_cls < CS2_VM_ARMS_FULL) return base + arms_cls * CS2_VM_FRAMES + frame;
    const int sf = (frame >= CS2_VM_DRAW0 && frame < CS2_VM_SHOOT) ? (1 + (frame - CS2_VM_DRAW0)) : 0;
    return base + CS2_VM_ARMS_FULL * CS2_VM_FRAMES + (arms_cls - CS2_VM_ARMS_FULL) * CS2_VM_SIMPLE_FRAMES + sf;
}

/* Grenade types */
enum CS2GrenadeType {
    CS2_GREN_NONE    = 0,
    CS2_GREN_HE      = 1,
    CS2_GREN_FLASH   = 2,
    CS2_GREN_SMOKE   = 3,
    CS2_GREN_MOLOTOV = 4
};

/* Surface / physics group tags */
enum CS2SurfaceType {
    CS2_SURF_CONCRETE = 0,
    CS2_SURF_WOOD     = 1,
    CS2_SURF_METAL    = 2,
    CS2_SURF_GLASS    = 3,
    CS2_SURF_CLIP     = 4
};

/* Weapon specification (parsed from Valve scripts/weapons.vdata) */
typedef struct {
    float damage;
    float armor_ratio;
    float headshot_mult;
    float range;
    float range_modifier;
    float cycle_time;
    float max_speed;
    float spread;
    float inacc_stand;
    float inacc_crouch;
    float inacc_move;
    float inacc_fire;
    float inacc_jump;
    float recovery_stand;
    float recovery_crouch;
    float recoil_mag;
    float recoil_mag_var;
    float recoil_angle;
    float recoil_angle_var;
    float reload_time;
    int32_t recoil_seed;
    int32_t max_clip;
    int32_t max_reserve;
    int32_t full_auto;
    int32_t kill_award;
    float penetration;    /* vdata m_flPenetration (wallbang power) */
    uint16_t item_def_idx;/* Valve m_iItemDefinitionIndex */
    uint8_t num_bullets;  /* pellets per shot (1 rifles/pistols, 6..9 shotguns) */
    uint8_t flags;        /* CS2_WPNF_* */
    uint8_t pad_w;
    float max_speed_alt;
    float cycle_time_alt;
    float spread_alt;
    float inacc_stand_alt;
    float inacc_crouch_alt;
    float inacc_fire_alt;
    float inacc_land;
    float inacc_ladder;
    float flinch_large;
    float flinch_small;
    int32_t price;
} CS2WeaponSpec;

/* =========================================================================
 * Binary .cs2map v3 & .cs2mdl v4 Structures (GPU-aligned)
 * ========================================================================= */
typedef struct __attribute__((aligned(32))) {
    float bmin[3];
    int32_t left_first; /* >=0: internal left child (right = left+1); <0: leaf -(first+1) */
    float bmax[3];
    int32_t count;      /* 0: internal node; >0: leaf primitive count */
} CS2BVHNode;

/* Compact ray-intersectable triangle (48 bytes for float4 loads) */
typedef struct __attribute__((aligned(16))) {
    float v0[3];
    float pad0;
    float e1[3];        /* v1 - v0 */
    float pad1;
    float e2[3];        /* v2 - v0 */
    float pad2;
} CS2TriGeom;

/* Physics triangle with precomputed unit normal and surface type (64 bytes) */
typedef struct __attribute__((aligned(16))) {
    float v0[3];
    uint32_t surf_type;
    float e1[3];
    float pad1;         /* holds CS2_PHYS_FLAG_* bits */
    float e2[3];
    float pad2;
    float normal[3];
    float area;
} CS2PhysTri;

/* Visual triangle attributes (read ONLY on winning hit! 80 bytes, 16-byte aligned) */
typedef struct __attribute__((aligned(16))) {
    float normal[3];
    uint32_t mat_id;
    float uv0[2];
    float uv1[2];
    float uv2[2];
    uint32_t color_rgba8; /* averaged COLOR_0 */
    uint32_t flags;       /* CS2_TRI_* bitmask */
    float lmuv0[2];       /* TEXCOORD_1 Valve GI lightmap UVs */
    float lmuv1[2];
    float lmuv2[2];
    uint32_t pad0;        /* packed uint8 layer2 blend weights: w0 | (w1<<8) | (w2<<16) */
    uint32_t pad1;
} CS2VisTriAttr;

typedef struct __attribute__((aligned(16))) {
    float base_color[4];
    float uv_scale[2];
    float uv_offset[2];
    int32_t tex_layer;    /* albedo sRGB layer [-1..num_textures-1] */
    uint32_t flags;       /* bit 0: alpha_test, bit 1: emissive, bit 3: alpha_blend */
    float alpha_cutoff;   /* default 0.5f for MASK */
    int32_t pbr_layer;    /* packed linear RGBA8 layer: R=nx, G=ny, B=roughness, A=metallic; -1 if none */
    float roughness;      /* glTF roughnessFactor (default 0.85f) */
    float metallic;       /* glTF metallicFactor (default 0.0f) */
    float normal_scale;   /* glTF normalTexture.scale (default 1.0f) */
    int32_t tex_layer2;   /* optional Layer2 terrain blend albedo sRGB layer [-1..num_textures-1] */
} CS2Material;

typedef struct {
    float pos[3];
    float yaw;
} CS2Spawn;

/* Real Valve Source 2 .nav v36 navigation area (32 bytes) */
typedef struct __attribute__((aligned(16))) {
    float center[3];
    float min_z;
    float bmin[2];
    float bmax[2];
} CS2NavArea;

/* Real Valve 3D character/weapon/viewmodel sub-BVH descriptor (96 bytes, .cs2mdl v3/v4) */
typedef struct {
    float    bmin[3];
    float    bmax[3];
    uint32_t node_offset;
    uint32_t num_nodes;
    uint32_t tri_offset;
    uint32_t num_tris;
    float    attach_pos[3];   /* 3rd-person: wpn bone origin (Src2 in); viewmodel: barrel muzzle tip (Src2 eye in) */
    float    attach_fwd[3];   /* 3rd-person: wpn frame axis for weapon-local +X, unit, Src2 */
    float    attach_left[3];  /* 3rd-person: wpn frame axis for weapon-local +Y, unit, Src2 */
    float    attach_up[3];    /* 3rd-person: wpn frame axis for weapon-local +Z, unit, Src2 */
    float    reserved[2];     /* pads the descriptor to 96 bytes (zero) */
} CS2ModelDesc;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t num_models;
    uint32_t total_nodes;
    uint32_t total_tris;
    uint32_t num_materials;
    uint32_t num_textures;
    uint32_t tex_size;
    CS2ModelDesc models[CS2_NUM_MODELS];
    uint64_t off_nodes;
    uint64_t off_tris;
    uint64_t off_attrs;
    uint64_t off_materials;
    uint64_t off_textures;
    /* V5: packed PBR layers (nx, ny, roughness, metallic) for characters & weapons */
    uint32_t num_pbr_textures;
    uint32_t pbr_tex_size;
    uint64_t off_pbr_textures;
} CS2ModelPackHeader;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t num_models;
    uint32_t total_nodes;
    uint32_t total_tris;
    uint32_t num_materials;
    uint32_t num_textures;
    uint32_t tex_size;
    uint64_t off_nodes;
    uint64_t off_tris;
    uint64_t off_attrs;
    uint64_t off_materials;
    uint64_t off_textures;
    uint32_t num_pbr_textures;
    uint32_t pbr_tex_size;
    uint64_t off_pbr_textures;
} CS2ModelPackMeta;

typedef struct {
    CS2ModelPackMeta     hdr;
    const CS2ModelDesc*  descs;      /* host pointer to CS2_NUM_MODELS descriptors (in file_buf or malloc'd) */
    const CS2BVHNode*    nodes;
    const CS2TriGeom*    tris;
    const CS2VisTriAttr* attrs;
    const CS2Material*   materials;
    const uint8_t*       textures_host;
    uint64_t             tex_obj;    /* cudaTextureObject_t (sRGB=1 mipmapped layered) */
    void*                tex_array;  /* cudaArray_t / cudaMipmappedArray_t */
    const uint8_t*       pbr_textures_host;
    uint64_t             pbr_tex_obj;   /* cudaTextureObject_t (sRGB=0 mipmapped layered) */
    void*                pbr_tex_array;
    void*                file_buf;
    uint64_t             file_size;
} CS2ModelPack;

typedef struct {
    uint32_t magic;
    uint32_t version;
    char map_name[32];

    float world_min[3];
    float world_max[3];
    float sun_dir[3];
    float sun_color[3];
    float sky_top[3];
    float sky_horizon[3];

    float site_a_min[3];
    float site_a_max[3];
    float site_b_min[3];
    float site_b_max[3];

    uint32_t num_ct_spawns;
    uint32_t num_t_spawns;
    CS2Spawn ct_spawns[CS2_MAX_SPAWNS];
    CS2Spawn t_spawns[CS2_MAX_SPAWNS];

    uint32_t num_phys_nodes;
    uint32_t num_phys_tris;
    uint32_t num_vis_nodes;
    uint32_t num_vis_tris;
    uint32_t num_materials;
    uint32_t num_textures;
    uint32_t tex_size;        /* CS2_TEX_SIZE (512) */
    uint32_t lm_size;         /* CS2_LM_SIZE (2048), 0 if absent */

    uint32_t num_nav_areas;
    uint32_t nav_grid_res;    /* CS2_NAV_GRID_RES (128) */
    float nav_grid_min[2];
    float nav_grid_max[2];
    uint16_t site_a_nav;
    uint16_t site_b_nav;
    uint32_t pad_hdr[2];

    /* V3: packed PBR layers + baked Valve HDR skybox */
    uint32_t num_pbr_textures;  /* layers of pbr_tex_size^2 linear RGBA8 (nx, ny, roughness, metallic) */
    uint32_t pbr_tex_size;      /* CS2_PBR_TEX_SIZE (256) */
    uint32_t sky_w;             /* CS2_SKY_W (1024), 0 if absent */
    uint32_t sky_h;             /* CS2_SKY_H (512) */
    float    sky_yaw_deg;       /* azimuth offset: u = (atan2(d.y, d.x) + sky_yaw) / 2pi + 0.5 */
    uint32_t pad_v3;

    /* Byte offsets from start of .cs2map file (64-byte aligned) */
    uint64_t off_phys_nodes;
    uint64_t off_phys_tris;
    uint64_t off_vis_nodes;
    uint64_t off_vis_tris;
    uint64_t off_vis_attrs;
    uint64_t off_materials;
    uint64_t off_textures;      /* num_textures * tex_size^2 * 4 RGBA8 sRGB */
    uint64_t off_lm_irradiance; /* lm_size * lm_size * 4 * uint16 (RGBA16F HDR) */
    uint64_t off_lm_shadows;    /* lm_size * lm_size * 4 * uint8 (RGBA8) */
    uint64_t off_nav_areas;     /* num_nav_areas * sizeof(CS2NavArea) */
    uint64_t off_nav_next_hop;  /* num_nav_areas * num_nav_areas * sizeof(uint16_t) */
    uint64_t off_nav_grid;      /* nav_grid_res * nav_grid_res * sizeof(int16_t) */
    uint64_t off_pbr_textures;  /* num_pbr_textures * pbr_tex_size^2 * 4 RGBA8 linear */
    uint64_t off_sky;           /* sky_w * sky_h * 4 * uint16 (RGBA16F linear HDR, row 0 = zenith) */
} CS2MapHeader;

/* Host/Device map view (pointers either in host RAM or GPU VRAM) */
typedef struct {
    CS2MapHeader hdr;
    const CS2BVHNode*    phys_nodes;
    const CS2PhysTri*    phys_tris;
    const CS2BVHNode*    vis_nodes;
    const CS2TriGeom*    vis_tris;
    const CS2VisTriAttr* vis_attrs;
    const CS2Material*   materials;
    const uint8_t*       textures_host;
    uint64_t             tex_obj;       /* sRGB=1 layered mipmapped texture */
    void*                tex_array;

    /* V3 PBR (nx, ny, roughness, metallic) layers + Valve HDR skybox */
    const uint8_t*       pbr_textures_host;
    uint64_t             pbr_tex_obj;   /* sRGB=0 layered mipmapped texture */
    void*                pbr_tex_array;
    const uint16_t*      sky_host;
    uint64_t             sky_obj;       /* RGBA16F tex2D, wrap U, clamp V, linear */
    void*                sky_array;

    /* Real Valve GI Lightmaps */
    const uint16_t*      lm_irr_host;
    const uint8_t*       lm_shd_host;
    uint64_t             lm_irr_obj;    /* RGBA16F HDR irradiance tex2D */
    void*                lm_irr_array;
    uint64_t             lm_shd_obj;    /* RGBA8 direct shadows tex2D */
    void*                lm_shd_array;

    /* Real Valve .nav navigation mesh + O(1) GPU next-hop table */
    const CS2NavArea*    nav_areas;
    const uint16_t*      nav_next_hop;
    const int16_t*       nav_grid;

    /* Shared real Valve CT SAS / T Phoenix / 6 weapon 3D models */
    CS2ModelPack         models;

    void*                file_buf;
    uint64_t             file_size;
} CS2Map;

/* =========================================================================
 * Simulation State & Action Structs (Zero pointers inside, CUDA-resident)
 * ========================================================================= */
typedef struct {
    float move_fwd;     /* [-1, +1] */
    float move_right;   /* [-1, +1] */
    float delta_yaw;    /* degrees per step */
    float delta_pitch;  /* degrees per step */
    uint32_t buttons;   /* CS2_BTN_* bitmask */
    int32_t weapon_req; /* 0 = keep, 1..43 = select weapon */
    float subtick_when; /* 0 = full tick; (0,1) = Valve CS2 sub-tick input transition fraction */
} CS2Action;

#define CS2_MAX_GROUND_ITEMS 16
#define CS2_MAX_DYN_ENTS     16
#define CS2_DYN_NONE         0
#define CS2_DYN_BREAKABLE    1  /* func_breakable vents / glass / wood panels */
#define CS2_DYN_DOOR_ROT     2  /* func_door_rotating hinged map doors */

typedef struct {
    float pos[3];
    int16_t clip;
    int16_t reserve;
    uint8_t weapon_id;
    uint8_t is_c4;
    uint8_t active;
    uint8_t pad;
} CS2GroundItem;

typedef struct {
    float pivot[3];      /* world-space hinge (door) or center (breakable) */
    float local_min[3];  /* local AABB min relative to pivot */
    float local_max[3];  /* local AABB max relative to pivot */
    float yaw_closed;    /* closed yaw in degrees */
    float yaw_open;      /* open yaw in degrees */
    float cur_yaw;       /* current yaw in degrees */
    float hp;            /* remaining HP for CS2_DYN_BREAKABLE */
    uint8_t type;        /* CS2_DYN_* */
    uint8_t active;
    uint8_t broken;
    uint8_t is_open;
} CS2DynEntity;

typedef struct {
    float pos[3];
    float vel[3];
    float fuse;
    uint8_t type;       /* CS2GrenadeType */
    uint8_t owner;
    uint8_t team;
    uint8_t active;
    uint8_t bounces;
    uint8_t pad[3];
} CS2Grenade;

typedef struct {
    float pos[3];
    float radius;
    float ttl;
    float max_ttl;
    uint8_t active;
    uint8_t pad[3];
} CS2SmokeCloud;

/* CS2 volumetric smoke carved cavity (HE blast sphere or bullet tunnel segment) */
typedef struct {
    float p0[3];
    float p1[3];
    float radius;
    float ttl;
    uint8_t active;
    uint8_t pad[3];
} CS2SmokeHole;

typedef struct {
    float pos[3];
    float radius;
    float ttl;
    uint8_t owner;
    uint8_t team;
    uint8_t active;
    uint8_t pad;
} CS2FireZone;

typedef struct {
    float pos[3];
    float vel[3];
    float yaw;
    float pitch;

    float aim_punch_pitch;
    float aim_punch_yaw;
    float aim_punch_vel_pitch;
    float aim_punch_vel_yaw;

    float duck_amount;
    float stamina;
    float fire_cooldown;
    float reload_timer;
    float inaccuracy;
    float damage_dealt;
    float flash_alpha;   /* [0, 1] flashbang blind intensity */

    int16_t hp;
    int16_t armor;
    uint8_t team;        /* 0 = T, 1 = CT */
    uint8_t alive;
    uint8_t has_helmet;
    uint8_t weapon_id;
    int16_t clip;
    int16_t reserve;
    uint8_t shots_fired;
    uint8_t scoped;
    uint16_t flags;      /* CS2_FL_* */

    int32_t money;
    int16_t kills;
    int16_t deaths;
    uint8_t muzzle_ttl;
    uint8_t hit_marker_ttl;
    uint8_t is_bot;
    uint8_t he_count;
    uint8_t flash_count;
    uint8_t smoke_count;
    uint8_t molotov_count;
    uint8_t nav_goal_site; /* 0=A, 1=B */

    /* V4 state: vel_modifier is read by ground movement; the three timers are render only */
    float vel_modifier;  /* Valve m_flVelocityModifier: bullet tagging slowdown, recovers +0.4/s */
    float anim_phase;    /* continuous run-stride phase [0, 1), advances with ground speed */
    float death_timer;   /* s left of the fallen-body pose after death (CS2_DEATH_TIME) */
    float draw_timer;    /* s left of the draw_* viewmodel clip after a weapon switch (CS2_DRAW_TIME) */

    /* V5 exact Valve CCSPlayer_MovementServices state (lifted from libserver.so) */
    float duck_speed;        /* m_flDuckSpeed: starts 8.0, -2.0 on toggle (min 1.5), +3.0/s recovery */
    float surface_friction;  /* m_flSurfaceFriction (default 1.0) */
    float ladder_normal[3];  /* m_vecLadderNormal while CS2_FL_ONLADDER */
    float maxspeed_override; /* >0 overrides weapon max_speed (used by exact oracle lockstep) */
    uint8_t desires_duck;    /* m_bDesiresDuck */
    uint8_t ducked;          /* m_bDucked */
    uint8_t ducking;         /* m_bDucking */
    uint8_t pad_mv;
    int32_t last_land_tick;  /* CCSPlayerModernJump::m_nLastLandedTick (-10000 = none) */
    float last_land_vz;      /* CCSPlayerModernJump::m_flLastLandedVelocityZ (negative on fall) */
    int32_t sim_tick;        /* monotonic tick counter for ModernJump elapsed time */
    uint8_t has_defuser;     /* CT defuse kit: 5.0 s instead of 10.0 s */
    uint8_t burst_mode;      /* Glock/FAMAS 3-round burst enabled */
    uint8_t burst_shots_left;
    uint8_t decoy_count;
    float burst_timer;
    float flinch_stack;      /* Valve CCSPlayerPawn::m_flFlinchStack (0x15a3f00, starts 1.0) */
    float eye_z_offset;      /* Valve C_CSPlayerPawn::CalcView landing-dip + stair-step eye Z offset (in) */
    uint8_t back_weapon_id;  /* holstered primary weapon slung on back (0 = none, CS2_WPN_*) */
    uint8_t pad_vis6;
    uint16_t knife_def_id;   /* Valve cosmetic knife item def ID (0=default, 500/507/508/509/515/518/522/523) */
} CS2PlayerState;

typedef struct {
    CS2PlayerState players[CS2_MAX_PLAYERS];
    int32_t num_players;
    int32_t controlled_idx;
    int32_t tick;
    int32_t max_ticks;
    int32_t round_ticks_left;

    uint8_t bomb_planted;
    uint8_t bomb_site;
    uint8_t done;
    uint8_t winner;         /* 0=none, 1=T, 2=CT */
    uint8_t no_solid_teammates; /* 0 = solid teammates (Competitive), 1 = non-solid (Casual) */
    uint8_t loss_streak[2];     /* CS2 consecutive round loss bonus counter [0..4] per team */
    uint8_t round_win_reason;   /* 1=elim, 2=bomb_exploded, 3=bomb_defused, 4=time */
    CS2SmokeHole smoke_holes[CS2_MAX_SMOKE_HOLES];
    float bomb_timer;
    float bomb_pos[3];

    float last_reward;
    float ep_reward;
    uint32_t rng_state;
    uint32_t ep_count;

    float tracer_start[3];
    float tracer_end[3];
    uint8_t tracer_ttl;
    uint8_t mode;           /* 0=duel_1v1, 1=skirmish_2v2, 2=comp_5v5, 3=free_roam, 4=fullmap_1v1 */
    uint16_t pad1;

    CS2Grenade    grenades[CS2_MAX_GRENADES];
    CS2SmokeCloud smokes[CS2_MAX_SMOKES];
    CS2FireZone   fires[CS2_MAX_FIRES];
    CS2GroundItem ground_items[CS2_MAX_GROUND_ITEMS];
    CS2DynEntity  dyn_ents[CS2_MAX_DYN_ENTS];
    uint8_t       num_dyn_ents;
    uint8_t       pad_dyn[3];
} CS2EnvState;

/* Legal & Privileged Observation Dimensions */
#define CS2_LEGAL_OBS_DIM 16
#define CS2_PRIV_OBS_DIM  32

/* Discrete action space (24 base + 4 grenades = 28) */
#define CS2_NUM_DISCRETE_ACTIONS 28

#ifdef __cplusplus
}
#endif
