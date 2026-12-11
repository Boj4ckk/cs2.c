#pragma once
/* Shared device helpers for native cs2_render.cu and fast cs2_render_fast.cu. */

/* ------------------------------------------------------------------------------------------ */
/* Tunables                                                                                    */
/* ------------------------------------------------------------------------------------------ */
constexpr int   kBlockX        = 16;
constexpr int   kBlockY        = 8;
constexpr int   kStackSize     = 36;
constexpr float kRayEps        = 0.02f;   /* inches */
constexpr float kShadowBias    = 0.5f;    /* inches along normal */
constexpr float kViewPunch     = 0.9f;    /* weapon_recoil_scale(2) * view_recoil_tracking(0.45) */
constexpr float kDepthMiss     = 65504.0f;
constexpr float kInf           = 1e30f;
/* Photometric calibration (linear radiometric units of the Valve RGBA16F irradiance lightmaps).
 * Across dust2/mirage/inferno/nuke the baked irradiance (sky + bounce) has median 0.29..0.44; the sun
 * is Valve's dynamic direct light with a baked shadow mask, so it is added analytically on top. */
constexpr float kSunIntensity  = 3.2f;    /* sun irradiance at ndl=1 relative to lightmap units */
constexpr float kIrrScale      = 1.0f;    /* baked irradiance multiplier */
constexpr float kExposure      = 0.74f;   /* steady physical pre-ACES exposure calibrated to Valve CS2 luma */
/* Smooth indoor eye adaptation: gentle spatial-averaged baked-GI lift only (no single-ray sun jumps). */
constexpr float kMeterRef      = 0.25f;
constexpr float kMaxAdapt      = 1.32f;
constexpr float kEmissive      = 1.6f;    /* emissive materials (signs, lamps) */
constexpr float kFallbackIrr   = 0.42f;   /* unlit-area hemisphere irradiance when no lightmap/probe */
/* Viewmodel (camera space: x right, y up, z forward; inches). */
constexpr float kVmFovDeg      = 68.0f;   /* CS2 viewmodel_fov: 4:3 Hor+ (83.93 deg on 16:9) */
constexpr float kVmOffX        = 2.5f;    /* CS2 viewmodel_offset_x (Classic preset: +2.5 in right) */
constexpr float kVmOffY        = -1.5f;   /* CS2 viewmodel_offset_z (Classic preset: -1.5 in down) */
constexpr float kVmOffZ        = 0.0f;    /* CS2 viewmodel_offset_y (Classic preset: 0.0 in forward) */
constexpr float kVmNear        = 0.5f;    /* viewmodel near plane (inches, camera z; shared by box & rays) */
constexpr float kScopeFov      = 40.0f;   /* AWP zoom level 1 (weapons.vdata zoom_fov1) */
constexpr float kStridePeriod  = 0.7333f; /* Valve run_n_rifle / run_n_pistol cycle (s) */
constexpr float kVmBobX        = 0.35f;   /* inches of lateral figure-8 bob at 250 u/s */
constexpr float kVmBobY        = 0.20f;   /* inches of vertical bob at 250 u/s */
constexpr float kVmReloadRoll  = 7.0f;    /* deg of extra roll while reloading */
constexpr float kVmFwd         = 18.0f;   /* procedural fallback (knife / C4 / no pack) */
constexpr float kVmRight       = 6.5f;
constexpr float kVmDown        = 6.5f;
constexpr float kVmKick        = 1.6f;    /* deg of barrel pitch per deg of aim punch */
constexpr float kVmKickBack    = 0.9f;    /* inches pushed back per deg of aim punch */
/* V3 PBR / sky / shadows */
/* Valve skybox EXR radiance -> renderer linear units: `cs2sim_pixel_diff ... --sky-sweep` on de_dust2 (gain x
 * orientation x yaw over sky pixels): gain 2.0 sky MAE 10.1 vs 17.2 at 1.0 / 14.4 at 2.5; baked orientation. */
constexpr float kSkyScale      = 2.0f;
constexpr float kShadowNear    = 1100.f;  /* ray-traced sun shadows on lightmapped surfaces: full strength below */
constexpr float kShadowFar     = 1500.f;  /* ... and faded out by here (no pop-in), baked mask only beyond */
constexpr float kShadowGeoBias = 0.65f;   /* inches along the GEOMETRIC normal (normal maps never self-shadow) */
constexpr float kRoughMin      = 0.06f, kRoughMax = 0.98f;
constexpr float kPbrLodBias    = 1.0f;    /* PBR layers are 256^2 vs 512^2 albedo: log2(512/256) */
constexpr int   kSmokeSteps    = 10;
constexpr int   kFireSteps     = 6;
constexpr float kFireHeight    = 42.0f;

/* ------------------------------------------------------------------------------------------ */
/* float3 helpers                                                                              */
/* ------------------------------------------------------------------------------------------ */
__host__ __device__ __forceinline__ float3 f3(float x, float y, float z) { return make_float3(x, y, z); }
__host__ __device__ __forceinline__ float3 operator+(float3 a, float3 b) { return f3(a.x + b.x, a.y + b.y, a.z + b.z); }
__host__ __device__ __forceinline__ float3 operator-(float3 a, float3 b) { return f3(a.x - b.x, a.y - b.y, a.z - b.z); }
__host__ __device__ __forceinline__ float3 operator*(float3 a, float3 b) { return f3(a.x * b.x, a.y * b.y, a.z * b.z); }
__host__ __device__ __forceinline__ float3 operator*(float3 a, float s) { return f3(a.x * s, a.y * s, a.z * s); }
__host__ __device__ __forceinline__ float3 operator-(float3 a) { return f3(-a.x, -a.y, -a.z); }
__host__ __device__ __forceinline__ float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__host__ __device__ __forceinline__ float3 cross(float3 a, float3 b) {
    return f3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__host__ __device__ __forceinline__ float3 normalize(float3 a) {
    float l2 = dot(a, a);
    return l2 > 0.f ? a * (1.0f / sqrtf(l2)) : f3(0.f, 0.f, 1.f);
}
__host__ __device__ __forceinline__ float3 lerp3(float3 a, float3 b, float t) { return a + (b - a) * t; }
__host__ __device__ __forceinline__ float clamp01(float x) { return fminf(fmaxf(x, 0.f), 1.f); }
__host__ __device__ __forceinline__ float smooth01(float x) { x = clamp01(x); return x * x * (3.f - 2.f * x); }
__host__ __device__ __forceinline__ float3 ld3(const float* p) { return f3(p[0], p[1], p[2]); }
__host__ __device__ __forceinline__ float3 fmin3(float3 a, float3 b) { return f3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)); }
__host__ __device__ __forceinline__ float3 fmax3(float3 a, float3 b) { return f3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)); }
__device__ __forceinline__ float3 xyz(float4 a) { return f3(a.x, a.y, a.z); }

/* exact sRGB EOTF (host: material/vertex colors, sky/sun entity colors) */
__host__ __device__ __forceinline__ float srgb_eotf(float c) {
    return c <= 0.04045f ? c * (1.f / 12.92f) : powf((c + 0.055f) * (1.f / 1.055f), 2.4f);
}
__host__ __device__ __forceinline__ float srgb_oetf(float x) {
    return x <= 0.0031308f ? 12.92f * x : 1.055f * powf(x, 1.0f / 2.4f) - 0.055f;
}
/* vertex color bytes are sRGB; 256-entry LUT-free exact decode on device */
__device__ __forceinline__ float3 unpack_rgba8_linear(uint32_t c) {
    const float s = 1.0f / 255.0f;
    return f3(srgb_eotf((c & 0xff) * s), srgb_eotf(((c >> 8) & 0xff) * s), srgb_eotf(((c >> 16) & 0xff) * s));
}

/* Valve CS2 exact decompiled post_process_ps.glsl (Hable / Uncharted-2 filmic curve, 2.8 pre-scale) */
__device__ __forceinline__ float valve_hable_1(float x) {
    constexpr float A = 0.15f, B = 0.50f, C = 0.10f, D = 0.20f, E = 0.02f, F = 0.30f;
    constexpr float W = 11.2f;
    constexpr float W_RAW = ((W * (A * W + C * B) + D * E) / (W * (A * W + B) + D * F)) - E / F;
    constexpr float W_SCALE = 1.0f / W_RAW;
    float s = fminf(fmaxf(x, 0.f) * 2.79999995f, W);
    float num = s * (A * s + C * B) + D * E;
    float den = s * (A * s + B) + D * F;
    return clamp01((num / den - E / F) * W_SCALE);
}
static_assert(sizeof(CS2MapVisualProfile) == 2156, "CS2MapVisualProfile size mismatch");
__constant__ CS2MapVisualProfile c_vprof;
constexpr int kMaxDecals = 32;
__constant__ CS2Decal c_decals[kMaxDecals];
__constant__ int      c_num_decals;

/* Valve CS2 post_process_ps.glsl generalized Hable/Uncharted-2 filmic tone curve (per-map .vpost_c or W=11.2). */
__device__ __forceinline__ float3 valve_filmic_params(float3 c, float A, float B, float C, float D, float E, float F, float W) {
    c = f3(fmaxf(c.x, 0.f), fmaxf(c.y, 0.f), fmaxf(c.z, 0.f));
    /* Valve .vpost_c linear-bypass encoding (de_dust2 W=1.65, de_mirage/de_nuke W=1.50: A=0, D=E=F=1) */
    if (A < 1e-4f && E >= 0.99f && F >= 0.99f) {
        const float inv_w = 1.f / fmaxf(W, 0.5f);
        /* Soft shoulder above 0.85*W matches Source 2 whitepoint rolloff without hard clipping */
        auto s = [&](float x) -> float {
            float u = x * inv_w;
            return u <= 0.85f ? u : (0.85f + 0.15f * (1.f - __expf(-(u - 0.85f) * 6.6667f)));
        };
        return f3(clamp01(s(c.x)), clamp01(s(c.y)), clamp01(s(c.z)));
    }
    c = c * 2.79999995f;
    auto h = [&](float x) -> float {
        return ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F;
    };
    const float inv_w = 1.f / fmaxf(h(W), 1e-4f);
    return f3(clamp01(h(c.x) * inv_w), clamp01(h(c.y) * inv_w), clamp01(h(c.z) * inv_w));
}
__device__ __forceinline__ float3 valve_filmic(float3 c) {
    return f3(valve_hable_1(c.x), valve_hable_1(c.y), valve_hable_1(c.z));
}
[[maybe_unused]] __device__ __forceinline__ uint8_t encode_srgb8(float x) {
    return (uint8_t)__float2int_rn(clamp01(srgb_oetf(clamp01(x))) * 255.0f);
}

/* hashing + 3D value noise (smoke / fire) */
__host__ __device__ __forceinline__ uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
__device__ __forceinline__ float hash3i(int x, int y, int z) {
    return (hash_u32((uint32_t)x * 73856093u ^ (uint32_t)y * 19349663u ^ (uint32_t)z * 83492791u) & 0xffffffu) *
           (1.f / 16777216.f);
}
__device__ __forceinline__ float vnoise(float3 p) {
    float fx = floorf(p.x), fy = floorf(p.y), fz = floorf(p.z);
    int ix = (int)fx, iy = (int)fy, iz = (int)fz;
    float ux = p.x - fx, uy = p.y - fy, uz = p.z - fz;
    ux = ux * ux * (3.f - 2.f * ux); uy = uy * uy * (3.f - 2.f * uy); uz = uz * uz * (3.f - 2.f * uz);
    float a = hash3i(ix, iy, iz), b = hash3i(ix + 1, iy, iz), c = hash3i(ix, iy + 1, iz), d = hash3i(ix + 1, iy + 1, iz);
    float e = hash3i(ix, iy, iz + 1), f = hash3i(ix + 1, iy, iz + 1), g = hash3i(ix, iy + 1, iz + 1), h = hash3i(ix + 1, iy + 1, iz + 1);
    float x0 = a + (b - a) * ux, x1 = c + (d - c) * ux, x2 = e + (f - e) * ux, x3 = g + (h - g) * ux;
    float y0 = x0 + (x1 - x0) * uy, y1 = x2 + (x3 - x2) * uy;
    return y0 + (y1 - y0) * uz;
}
__device__ __forceinline__ float fbm3(float3 p) {
    return (vnoise(p) * 0.5f + vnoise(p * 2.03f + f3(17.1f, 3.7f, 9.2f)) * 0.25f +
            vnoise(p * 4.07f + f3(5.3f, 21.9f, 13.1f)) * 0.125f) * (1.f / 0.875f);
}

/* ------------------------------------------------------------------------------------------ */
/* Launch parameters (passed by value)                                                         */
/* ------------------------------------------------------------------------------------------ */
struct Geo {                      /* one triangle soup + BVH2 (world, or the shared model pack) */
    const float4*        nodes;   /* CS2BVHNode as 2 x float4 */
    const float4*        tris;    /* CS2TriGeom as 3 x float4 */
    const CS2VisTriAttr* attrs;
    const CS2Material*   mats;
    cudaTextureObject_t  tex;     /* sRGB=1 layered mipmapped: fetches return LINEAR albedo */
    cudaTextureObject_t  pbr;     /* V3 sRGB=0 layered mipmapped (nx, ny, roughness, metallic); 0 = none */
    int                  num_mats;
    float                tex_size;
};

/* a_*: .cs2mdl v3 attach frame. Character poses: animated `wpn` bone (body-local); weapons: muzzle
 * (weapon-local, a_pos only); viewmodels: muzzle (eye space) + weapon bone axes. */
struct ModelRef { float3 bmin, bmax; float3 a_pos, a_fwd, a_left, a_up; int node_off, tri_off, ok; };

__constant__ ModelRef c_models[CS2_NUM_MODELS];

struct RenderParams {
    Geo    world;
    int    has_bvh;
    Geo    mdl;
    int    use_models;            /* map.models.hdr.num_models >= 2 */
    cudaTextureObject_t lm_irr, lm_shd;
    int    has_lm;
    cudaTextureObject_t sky;      /* V3 Valve HDR equirect skybox (RGBA16F), 0 = procedural gradient */
    float  sky_yaw;               /* radians */
    int    aa;                    /* samples per pixel: 1, or 2 (rotated grid) */
    float3 sun_dir, sun_rad;      /* sun_rad = linear sun color * kSunIntensity */
    float3 sky_top, sky_hor, ground;
    float3 hemi_up, hemi_down;    /* fallback irradiance (unlightmapped, no probe) */
    float  fog_density, fog_max;
    int    W, H;
    float  fov_deg;
    int    shadows, players, viewmodel, depth;
    /* V6 configurable video/skin/LUT parameters */
    cudaTextureObject_t lut3d;
    float  lut_strength;
    float  exposure_scale;
    float  gamma_pow;
    float  vm_fov_deg;
    float3 vm_off;
    float  contact_ao;
    int    weapon_skin, glove_skin;
    /* V7 isolated post-processing + Valve .vpost parameters */
    int    has_vprof;
    float  ssao_strength;
    float  ssao_radius;
    float  bloom_scale;
    int    use_vpost_tonemap;
    int    use_vpost_fog;
    int    use_local_lights;
    /* V8 continuous GPU skeletal skinning + cosmetic knife override */
    int    knife_id;
    int    skel_active;
    const float4*               skel_nodes;
    const float4*               skel_tris;
    const CS2VisTriAttr*        skel_attrs;
    const cs2_skel::SkelPlayerOut* skel_pout;
};

/* Ambient cube (Valve's model-lighting basis): irradiance for normals along +x,-x,+y,-y,+z,-z. */
struct AmbCube { float3 e[6]; };

struct PlayerXf {
    float3 pos;
    float  cy, sy, zs;            /* yaw rotation, duck z-scale */
    int    body, wpn, back_wpn;   /* model slots (-1 none) */
    int    skel_slot;             /* >= 0 => live continuously skinned body in P.skel_* */
    float3 w_org, w_f, w_l, w_u;  /* held-weapon frame (world) */
    float3 bw_org, bw_f, bw_l, bw_u; /* holstered back-weapon frame (world) */
    float3 bmin, bmax;            /* world AABB of body + weapon */
    AmbCube amb;                  /* baked-GI ambient cube probe at the character */
    float  probe_vis;             /* baked sun visibility at the feet */
    float  cp, sp;                /* pitch (fallback capsule rifle) */
    float  muzzle;                /* third-person muzzle flash [0,1] */
    int    team, valid, onscreen;
};

struct Camera {
    float3 eye, fwd, right, up;
    float  tx, ty, pix_angle, time;
    /* viewmodel (camera space) */
    int    vm_slot;               /* combined or arms-only model slot, -1 = procedural fallback */
    int    vm_wpn_slot;           /* distinct 3D weapon slot when vm_slot is arms-only (-1 otherwise) */
    int    draw_vm;               /* P.viewmodel && not scoped */
    int    scoped;                /* AWP scope overlay (viewmodel suppressed, 40 deg FOV) */
    float3 vm_org, vm_f, vm_l, vm_u;
    float3 vm_wpn_org, vm_wpn_f, vm_wpn_l, vm_wpn_u;
    float  vm_tx, vm_ty;          /* viewmodel projection: tan(34 deg) horizontal (68 deg FOV), vm_tx*H/W */
    int    vm_px0, vm_py0, vm_px1, vm_py1;
    float3 muzzle_c, muzzle_w;
    float  flash, blind, hit_marker, tracer;
    float3 tr0, tr1;
    float3 sun_cam;
    AmbCube amb;                  /* ambient cube at the eye (viewmodel lighting + exposure meter) */
    float  probe_vis;
    float  expo;                  /* auto-exposure (incident-light metered) */
    int    team;
};

struct DynVis {
    float3 pivot, lmin, lmax;
    float  cy, sy;
    int    type;
};
struct GroundVis {
    float3 pos;
    float  cy, sy;
    int    slot;
};
struct Volumes {
    int    n_smoke, n_fire, n_gren, n_hole, n_dyn, n_gnd;
    float4 smoke[CS2_MAX_SMOKES];   /* xyz center, w radius (bloomed) */
    float  smoke_dens[CS2_MAX_SMOKES];
    float4 hole_p0[CS2_MAX_SMOKE_HOLES]; /* xyz p0, w radius^2 */
    float4 hole_p1[CS2_MAX_SMOKE_HOLES]; /* xyz p1, w strength */
    float4 fire[CS2_MAX_FIRES];     /* xyz base center, w radius */
    float  fire_int[CS2_MAX_FIRES];
    float4 gren[CS2_MAX_GRENADES];  /* xyz pos, w type */
    float3 gren_axis[CS2_MAX_GRENADES];
    DynVis    dyn[CS2_MAX_DYN_ENTS];
    GroundVis gnd[CS2_MAX_GROUND_ITEMS];
};

/* ------------------------------------------------------------------------------------------ */
/* Primitive intersection                                                                       */
/* ------------------------------------------------------------------------------------------ */
__device__ __forceinline__ float slab(float3 bmin, float3 bmax, float3 o, float3 inv, float tmin, float tmax) {
    float tx0 = (bmin.x - o.x) * inv.x, tx1 = (bmax.x - o.x) * inv.x;
    float ty0 = (bmin.y - o.y) * inv.y, ty1 = (bmax.y - o.y) * inv.y;
    float tz0 = (bmin.z - o.z) * inv.z, tz1 = (bmax.z - o.z) * inv.z;
    float tn = fmaxf(fmaxf(fminf(tx0, tx1), fminf(ty0, ty1)), fmaxf(fminf(tz0, tz1), tmin));
    float tf = fminf(fminf(fmaxf(tx0, tx1), fmaxf(ty0, ty1)), fminf(fmaxf(tz0, tz1), tmax));
    return tn <= tf ? tn : kInf;
}

__device__ __forceinline__ float3 safe_inv(float3 d) {
    const float e = 1e-12f;
    return f3(1.0f / (fabsf(d.x) > e ? d.x : copysignf(e, d.x)),
              1.0f / (fabsf(d.y) > e ? d.y : copysignf(e, d.y)),
              1.0f / (fabsf(d.z) > e ? d.z : copysignf(e, d.z)));
}

/* Moller-Trumbore on (v0, e1, e2); d need not be unit length (t is in units of |d|). */
__device__ __forceinline__ bool tri_hit(float3 o, float3 d, float3 v0, float3 e1, float3 e2,
                                        float tmin, float tmax, float& t, float& b1, float& b2) {
    float3 p = cross(d, e2);
    float det = dot(e1, p);
    if (fabsf(det) < 1e-18f) return false;
    float inv = 1.0f / det;
    float3 s = o - v0;
    b1 = dot(s, p) * inv;
    float3 q = cross(s, e1);
    b2 = dot(d, q) * inv;
    t = dot(e2, q) * inv;
    return b1 >= 0.f && b2 >= 0.f && b1 + b2 <= 1.f && t > tmin && t < tmax;
}

__device__ __forceinline__ float sphere_hit(float3 ro, float3 rd, float3 c, float r) {
    float3 oc = ro - c;
    float b = dot(oc, rd);
    float h = b * b - (dot(oc, oc) - r * r);
    if (h < 0.f) return -1.f;
    return -b - sqrtf(h);
}
/* entry/exit of a unit-direction ray with a sphere */
__device__ __forceinline__ bool sphere_span(float3 ro, float3 rd, float3 c, float r, float& t0, float& t1) {
    float3 oc = ro - c;
    float b = dot(oc, rd);
    float h = b * b - (dot(oc, oc) - r * r);
    if (h < 0.f) return false;
    h = sqrtf(h);
    t0 = -b - h; t1 = -b + h;
    return t1 > 0.f;
}

/* Capsule pa-pb radius ra (unit-length rd), Inigo Quilez formulation. */
__device__ __forceinline__ float capsule_hit(float3 ro, float3 rd, float3 pa, float3 pb, float ra) {
    float3 ba = pb - pa, oa = ro - pa;
    float baba = dot(ba, ba), bard = dot(ba, rd), baoa = dot(ba, oa);
    float rdoa = dot(rd, oa), oaoa = dot(oa, oa);
    float a = baba - bard * bard;
    float b = baba * rdoa - baoa * bard;
    float c = baba * oaoa - baoa * baoa - ra * ra * baba;
    float h = b * b - a * c;
    if (h < 0.f) return -1.f;
    float t = (-b - sqrtf(h)) / a;
    float y = baoa + t * bard;
    if (y > 0.f && y < baba) return t;
    float3 oc = (y <= 0.f) ? oa : ro - pb;
    b = dot(rd, oc);
    c = dot(oc, oc) - ra * ra;
    h = b * b - c;
    return h > 0.f ? -b - sqrtf(h) : -1.f;
}
__device__ __forceinline__ float3 capsule_normal(float3 p, float3 a, float3 b, float r) {
    float3 ba = b - a, pa = p - a;
    float h = clamp01(dot(pa, ba) / dot(ba, ba));
    return (pa - ba * h) * (1.0f / r);
}

/* ------------------------------------------------------------------------------------------ */
/* Materials                                                                                    */
/* ------------------------------------------------------------------------------------------ */
constexpr int kMaxBlend = 4;
struct Hit { float t, b1, b2; int tri; };
struct BlendRec { float t[kMaxBlend], b1[kMaxBlend], b2[kMaxBlend]; int tri[kMaxBlend]; int n; };

struct Surface {
    float3 albedo;   /* linear */
    float  alpha;
    float3 n;        /* unit, object space of the Geo (want_pbr: viewer-facing + normal-mapped shading normal) */
    float3 gn;       /* want_pbr: viewer-facing unperturbed geometric normal (shadow-ray bias, terminator) */
    float  rough, metal;
    uint32_t tflags;
    bool   emissive;
    float  lu, lv;   /* lightmap UV */
    float  lod;      /* texture LOD used (0 when untextured) */
};

/* Texture LOD from a ray cone: footprint (t * cone / |cos|) times texels-per-inch of this triangle's
 * UV mapping. |d| may be != 1 (model-local rays); everything here is ratio-invariant in |d|. */
__device__ __forceinline__ Surface fetch_surface(const Geo& G, int tri, float b1, float b2, float t_world,
                                                 float3 d, float cone, bool want_lm, bool want_pbr = false) {
    Surface s;
    s.rough = 0.85f; s.metal = 0.f;
    const float4* ap = reinterpret_cast<const float4*>(&G.attrs[tri]);
    float4 a0 = __ldg(ap + 0);  /* normal, mat_id */
    float4 a1 = __ldg(ap + 1);  /* uv0, uv1 */
    float4 a2 = __ldg(ap + 2);  /* uv2, color, flags */
    float4 g1 = __ldg(&G.tris[3 * tri + 1]), g2 = __ldg(&G.tris[3 * tri + 2]);
    uint32_t mat_id = __float_as_uint(a0.w);
    uint32_t color  = __float_as_uint(a2.z);
    s.tflags = __float_as_uint(a2.w);
    float3 gn = cross(xyz(g1), xyz(g2));
    float area2 = sqrtf(dot(gn, gn));
    s.n = f3(a0.x, a0.y, a0.z);
    s.n = normalize(dot(s.n, s.n) < 0.25f ? gn : s.n);
    s.emissive = false;
    s.alpha = 1.f;
    s.lu = s.lv = 0.f;
    s.lod = 0.f;
    float b0 = 1.f - b1 - b2;
    if (want_lm && (s.tflags & CS2_TRI_HAS_LM)) {
        float4 a3 = __ldg(ap + 3);  /* lmuv0, lmuv1 */
        float4 a4 = __ldg(ap + 4);  /* lmuv2, pad */
        s.lu = b0 * a3.x + b1 * a3.z + b2 * a4.x;
        s.lv = b0 * a3.y + b1 * a3.w + b2 * a4.y;
    }
    float u = b0 * a1.x + b1 * a1.z + b2 * a2.x;
    float v = b0 * a1.y + b1 * a1.w + b2 * a2.y;
    float3 vcol = unpack_rgba8_linear(color);
    float valpha = (float)(color >> 24) * (1.f / 255.f);
    if (want_pbr) {   /* viewer-facing geometric normal; normal mapping perturbs around it */
        s.n = dot(s.n, d) > 0.f ? -s.n : s.n;
        s.gn = s.n;
    }
    if (G.num_mats > 0) {
        const CS2Material& m = G.mats[mat_id < (uint32_t)G.num_mats ? mat_id : 0];
        float3 base = f3(m.base_color[0], m.base_color[1], m.base_color[2]);
        s.emissive = (m.flags & 2u) != 0;
        float a = m.base_color[3];
        const bool use_pbr = want_pbr && m.pbr_layer >= 0 && G.pbr != 0;
        /* roughness 0 = unset (zero-initialized / pre-V3 material): legacy matte 0.85 */
        if (want_pbr) { s.rough = m.roughness > 0.f ? m.roughness : 0.85f; s.metal = m.metallic; }
        if ((m.tex_layer >= 0 && G.tex != 0) || use_pbr) {
            float du1 = (a1.z - a1.x) * m.uv_scale[0], dv1 = (a1.w - a1.y) * m.uv_scale[1];
            float du2 = (a2.x - a1.x) * m.uv_scale[0], dv2 = (a2.y - a1.y) * m.uv_scale[1];
            float uv_det = du1 * dv2 - du2 * dv1;
            float uv_area2 = fabsf(uv_det);
            float dl = sqrtf(dot(d, d));
            float cosv = fmaxf(fabsf(dot(d, s.n)) / dl, 0.15f);
            /* world footprint at t_world in this Geo's object units: |d| converts world t to object t */
            float texels = G.tex_size * sqrtf(uv_area2 / fmaxf(area2, 1e-12f)) * (t_world * dl * cone / cosv);
            float lod = fmaxf(__log2f(fmaxf(texels, 1e-6f)), 0.f);
            if (s.tflags & CS2_TRI_ALPHA_TEST) lod = fmaxf(lod - 0.75f, 0.f);
            const float tu = u * m.uv_scale[0] + m.uv_offset[0], tv = v * m.uv_scale[1] + m.uv_offset[1];
            if (m.tex_layer >= 0 && G.tex != 0) {
                s.lod = lod;
                float4 tx = tex2DLayeredLod<float4>(G.tex, tu, tv, m.tex_layer, lod);
                float3 tc = xyz(tx);
                if (m.tex_layer2 >= 0) {
                    uint32_t bw = __ldg(&G.attrs[tri].pad0);
                    if (bw) {
                        float w = clamp01(b0 * ((bw & 0xffu) * (1.f / 255.f)) +
                                          b1 * (((bw >> 8) & 0xffu) * (1.f / 255.f)) +
                                          b2 * (((bw >> 16) & 0xffu) * (1.f / 255.f)));
                        if (w > 0.004f) {
                            float4 tx2 = tex2DLayeredLod<float4>(G.tex, tu, tv, m.tex_layer2, lod);
                            tc = lerp3(tc, xyz(tx2), w);
                        }
                    }
                }
                s.albedo = tc * base;   /* hardware sRGB decode: already linear */
                a *= tx.w;
            } else {
                s.albedo = base * vcol;
                a *= valpha;
            }
            if (use_pbr) {
                float4 pb = tex2DLayeredLod<float4>(G.pbr, tu, tv, m.pbr_layer, fmaxf(lod - kPbrLodBias, 0.f));
                s.rough = pb.z * (m.roughness > 0.f ? m.roughness : 0.85f);
                s.metal = pb.w * m.metallic;
                if (fabsf(uv_det) > 1e-10f) {
                    /* analytic tangent frame: dP/du, dP/dv from the edge / UV deltas; glTF normal-map +Y points
                     * up the image = -v, so the bitangent is -dP/dv. Gram-Schmidt against the facing normal. */
                    const float3 e1 = xyz(g1), e2 = xyz(g2);
                    const float r = 1.f / uv_det;
                    float3 T = (e1 * dv2 - e2 * dv1) * r;
                    float3 Bv = (e2 * du1 - e1 * du2) * r;
                    const float3 N = s.gn;
                    T = T - N * dot(N, T);
                    const float tl2 = dot(T, T);
                    if (tl2 > 1e-20f) {
                        T = T * rsqrtf(tl2);
                        float3 B = cross(N, T);
                        if (dot(B, Bv) > 0.f) B = -B;   /* B along -dP/dv, any UV handedness */
                        float nx = (pb.x * 2.f - 1.f) * m.normal_scale, ny = (pb.y * 2.f - 1.f) * m.normal_scale;
                        float nz = sqrtf(fmaxf(1.f - nx * nx - ny * ny, 0.01f));
                        float3 pn = normalize(T * nx + B * ny + N * nz);
                        const float c = dot(pn, N);
                        if (c < 0.1f) pn = normalize(pn + N * (0.1f - c));   /* never bend past the face */
                        s.n = pn;
                    }
                }
            }
        } else {
            s.albedo = base * vcol;
            a *= valpha;
        }
        s.alpha = a;
    } else {
        s.albedo = vcol;
        s.alpha = valpha;
    }
    s.rough = fminf(fmaxf(s.rough, kRoughMin), kRoughMax);
    s.metal = clamp01(s.metal);
    return s;
}

__device__ __forceinline__ float material_cutoff(const Geo& G, int tri) {
    if (G.num_mats <= 0) return 0.5f;
    uint32_t mat_id = __ldg(&G.attrs[tri].mat_id);
    float c = __ldg(&G.mats[mat_id < (uint32_t)G.num_mats ? mat_id : 0].alpha_cutoff);
    return c > 0.f ? c : 0.5f;
}

/* Record a translucent/coverage hit into BlendRec (keeps kMaxBlend nearest, sorted ascending by t). */
__device__ __forceinline__ void blend_insert(BlendRec* blend, float t, float b1, float b2, int tri) {
    int k = blend->n < kMaxBlend ? blend->n++ : kMaxBlend;
    if (k == kMaxBlend && t >= blend->t[kMaxBlend - 1]) return;
    if (k == kMaxBlend) k = kMaxBlend - 1;
    while (k > 0 && blend->t[k - 1] > t) {
        blend->t[k] = blend->t[k - 1]; blend->b1[k] = blend->b1[k - 1];
        blend->b2[k] = blend->b2[k - 1]; blend->tri[k] = blend->tri[k - 1];
        --k;
    }
    blend->t[k] = t; blend->b1[k] = b1; blend->b2[k] = b2; blend->tri[k] = tri;
}

/* ------------------------------------------------------------------------------------------ */
/* BVH traversal with in-traversal alpha test (MASK) and BLEND recording                        */
/* ------------------------------------------------------------------------------------------ */
/* kAnyHit: shadow rays (BLEND tris are ignored: translucent overlays cast no sun shadow).
 * blend != nullptr: record up to 2 nearest BLEND hits instead of treating them as blockers.
 * node_off / tri_off: base offsets of a sub-BVH inside G (model pack); world uses 0 / 0. */
template <bool kAnyHit>
__device__ __noinline__ bool trace_bvh(const Geo& G, int node_off, int tri_off, float3 o, float3 d,
                                          float tmin, float tmax, float t_scale, float cone, Hit& h, BlendRec* blend) {
    const float3 inv = safe_inv(d);
    h.t = tmax; h.tri = -1;
    Hit sky_h;
    sky_h.t = tmax; sky_h.tri = -1;
    {
        float4 a = __ldg(&G.nodes[2 * node_off]), b = __ldg(&G.nodes[2 * node_off + 1]);
        if (slab(xyz(a), xyz(b), o, inv, tmin, tmax) >= kInf) return false;
    }
    int   stack[kStackSize];
    float stack_t[kStackSize];
    int sp = 0;
    int node = 0;
    for (;;) {
        float4 nb = __ldg(&G.nodes[2 * (node_off + node) + 0]);
        float4 nc = __ldg(&G.nodes[2 * (node_off + node) + 1]);
        int left_first = __float_as_int(nb.w);
        int count      = __float_as_int(nc.w);
        if (count == 0) {
            int l = node_off + left_first, r = l + 1;
            float4 la = __ldg(&G.nodes[2 * l]), lb = __ldg(&G.nodes[2 * l + 1]);
            float4 ra = __ldg(&G.nodes[2 * r]), rb = __ldg(&G.nodes[2 * r + 1]);
            float tl = slab(xyz(la), xyz(lb), o, inv, tmin, h.t);
            float tr = slab(xyz(ra), xyz(rb), o, inv, tmin, h.t);
            bool hl = tl < kInf, hr = tr < kInf;
            if (hl && hr) {
                int near = tl <= tr ? left_first : left_first + 1, far = tl <= tr ? left_first + 1 : left_first;
                if (sp < kStackSize) { stack[sp] = far; stack_t[sp] = fmaxf(tl, tr); ++sp; }
                node = near;
                continue;
            }
            if (hl || hr) { node = hl ? left_first : left_first + 1; continue; }
        } else {
            int first = tri_off - (left_first + 1);
            /* Allow +0.5 in slack when collecting BLEND decals so coplanar signs/logos never Z-fight
             * behind their host opaque wall regardless of BVH visit order. */
            const float blend_slack = (!kAnyHit && blend) ? 0.5f : 0.f;
            for (int i = first; i < first + count; ++i) {
                uint32_t fl = __ldg(&G.attrs[i].flags);
                const bool is_sky3d = (fl & CS2_TRI_SKY3D) != 0;
                if (is_sky3d && (kAnyHit || !blend || h.tri >= 0)) continue;
                float4 g0 = __ldg(&G.tris[3 * i + 0]);
                float4 g1 = __ldg(&G.tris[3 * i + 1]);
                float4 g2 = __ldg(&G.tris[3 * i + 2]);
                float t, b1, b2;
                const float cap_t = is_sky3d ? sky_h.t : (h.t + blend_slack);
                if (!tri_hit(o, d, xyz(g0), xyz(g1), xyz(g2), tmin, cap_t, t, b1, b2)) continue;
                if (is_sky3d) {
                    if (fl & CS2_TRI_ALPHA_BLEND) continue;
                    if (fl & CS2_TRI_ALPHA_TEST) {
                        Surface s = fetch_surface(G, i, b1, b2, t * t_scale, d, cone, false);
                        if (s.alpha < material_cutoff(G, i)) continue;
                    }
                    sky_h.t = t; sky_h.b1 = b1; sky_h.b2 = b2; sky_h.tri = i;
                    continue;
                }
                if (fl & (CS2_TRI_ALPHA_BLEND | CS2_TRI_ALPHA_TEST)) {
                    if ((fl & CS2_TRI_ALPHA_BLEND) && (blend || kAnyHit)) {
                        if (blend) blend_insert(blend, t, b1, b2, i);
                        continue;
                    }
                    if (t >= h.t) continue;
                    Surface s = fetch_surface(G, i, b1, b2, t * t_scale, d, cone, false);
                    float cutoff = material_cutoff(G, i);
                    if (!kAnyHit && blend && s.lod > 0.35f) {
                        /* Distant alpha-tested fences/foliage: smooth anti-aliased mip coverage
                         * compositing instead of stochastic hash snow (zero temporal flicker). */
                        if (s.alpha <= 0.03f) continue;
                        if (s.alpha < 0.85f) {
                            blend_insert(blend, t, b1, b2, i);
                            continue;
                        }
                    } else {
                        if (s.alpha < (kAnyHit ? cutoff * 0.5f : cutoff)) continue;
                    }
                } else {
                    if (t >= h.t) continue;
                }
                h.t = t; h.b1 = b1; h.b2 = b2; h.tri = i;
                if (kAnyHit) return true;
            }
        }
        for (;;) {   /* pop, skipping subtrees whose entry is behind the current closest hit */
            if (sp == 0) {
                if (h.tri >= 0) return true;
                if (!kAnyHit && blend && sky_h.tri >= 0) { h = sky_h; return true; }
                return false;
            }
            --sp;
            if (stack_t[sp] < h.t) { node = stack[sp]; break; }
        }
    }
}

/* ------------------------------------------------------------------------------------------ */
/* Baked Valve GI                                                                               */
/* ------------------------------------------------------------------------------------------ */
__device__ __forceinline__ float3 lm_irradiance(const RenderParams& P, float lu, float lv) {
    float4 irr = tex2D<float4>(P.lm_irr, lu, lv);
    return fmax3(xyz(irr), f3(0.f, 0.f, 0.f)) * kIrrScale;
}
/* Valve direct_light_shadows: R = sun (light_environment) shadow AMOUNT (1 = occluded), so
 * visibility = 1 - R; G/B/A hold other baked lights' masks. */
__device__ __forceinline__ float lm_sun_vis(const RenderParams& P, float lu, float lv) {
    return 1.f - tex2D<float4>(P.lm_shd, lu, lv).x;
}

__device__ __forceinline__ float3 amb_eval(const AmbCube& A, float3 n) {
    float3 n2 = n * n;
    return A.e[n.x >= 0.f ? 0 : 1] * n2.x + A.e[n.y >= 0.f ? 2 : 3] * n2.y + A.e[n.z >= 0.f ? 4 : 5] * n2.z;
}

/* Re-emitted light of the surface a probe ray hit: albedo * (baked irradiance + sun * ndl * baked vis). */
__device__ float3 probe_bounce(const RenderParams& P, const Hit& h, float3 d, float3& irr_out, float& vis_out) {
    Surface s = fetch_surface(P.world, h.tri, h.b1, h.b2, h.t, d, 0.002f, true);
    float3 n = dot(s.n, d) > 0.f ? -s.n : s.n;
    float ndl = fmaxf(dot(n, P.sun_dir), 0.f);
    irr_out = lerp3(P.hemi_down, P.hemi_up, 0.5f + 0.5f * n.z);
    vis_out = 1.f;
    if (P.has_lm && (s.tflags & CS2_TRI_HAS_LM)) {
        irr_out = lm_irradiance(P, s.lu, s.lv);
        vis_out = lm_sun_vis(P, s.lu, s.lv);
    }
    return s.albedo * (irr_out + P.sun_rad * (ndl * vis_out));
}

/* Baked-GI ambient cube at a character: +z = the floor's lightmap irradiance (what an up-facing surface
 * there receives), -z = the floor's re-emitted light, and each horizontal axis blends the bounce light
 * of the nearest wall in that direction (by proximity) with the open-air mix of sky and ground.
 * `vis` = baked sun visibility at the feet. 5 rays per probe; probes run once per on-screen tile. */
__device__ void probe_at(const RenderParams& P, float3 p, AmbCube& A, float& vis) {
    for (int k = 0; k < 4; ++k) A.e[k] = (P.hemi_up + P.hemi_down) * 0.5f;
    A.e[4] = P.hemi_up; A.e[5] = P.hemi_down;
    vis = 1.f;
    if (!P.has_bvh) return;
    Hit h;
    const float3 dn = f3(0.f, 0.f, -1.f);
    if (trace_bvh<false>(P.world, 0, 0, p, dn, kRayEps, 400.f, 1.f, 0.002f, h, nullptr)) {
        float3 irr;
        A.e[5] = probe_bounce(P, h, dn, irr, vis);
        A.e[4] = irr;
    }
    const float3 open = (A.e[4] + A.e[5]) * 0.5f;
    const float3 dirs[4] = {f3(1.f, 0.f, 0.f), f3(-1.f, 0.f, 0.f), f3(0.f, 1.f, 0.f), f3(0.f, -1.f, 0.f)};
    for (int k = 0; k < 4; ++k) {
        A.e[k] = open;
        if (trace_bvh<false>(P.world, 0, 0, p + f3(0.f, 0.f, 8.f), dirs[k], kRayEps, 500.f, 1.f, 0.002f, h, nullptr)) {
            float3 irr; float v;
            float3 b = probe_bounce(P, h, dirs[k], irr, v);
            A.e[k] = lerp3(open, b, clamp01(1.f - h.t * (1.f / 500.f)));
        }
    }
}

/* ------------------------------------------------------------------------------------------ */
/* Players                                                                                      */
/* ------------------------------------------------------------------------------------------ */
struct PlayerHit { float t; int player; int part; int tri; float b1, b2; float3 nl; float3 pl; };
enum { kPartBody = 100, kPartWeapon = 101, kPartBackWeapon = 102 };

/* ---- fallback capsule player (only when the map has no model pack: synthetic unit tests) ---- */
enum PartId { kLegs, kBoots, kTorso, kPads, kArms, kGloves, kHead, kRifle };
__device__ __forceinline__ float capsule_player_hit(const PlayerXf& X, float3 ro, float3 rd, int& part, float3& nl) {
    const float3 rdir = f3(X.cp, 0.f, -X.sp);
    const float3 rbase = f3(3.f, -4.f, 50.f) - rdir * 8.f;
    const float3 hand_r = rbase + rdir * 11.f + f3(0.f, 0.f, -2.f);
    const float3 hand_l = rbase + rdir * 22.f + f3(0.f, 0.f, -1.5f);
    float best = kInf; int bp = -1; float3 a = f3(0, 0, 0), b = a; float rr = 1.f; bool sph = false;
#define CS2_CAP(PA, PB, R, PART) { float t_ = capsule_hit(ro, rd, PA, PB, R); \
        if (t_ > 0.f && t_ < best) { best = t_; bp = PART; a = PA; b = PB; rr = R; sph = false; } }
#define CS2_SPH(C, R, PART) { float t_ = sphere_hit(ro, rd, C, R); \
        if (t_ > 0.f && t_ < best) { best = t_; bp = PART; a = C; rr = R; sph = true; } }
    CS2_CAP(f3(0.f, 4.2f, 4.f), f3(0.5f, 3.9f, 33.f), 3.8f, kLegs);
    CS2_CAP(f3(0.f, -4.2f, 4.f), f3(0.5f, -3.9f, 33.f), 3.8f, kLegs);
    CS2_CAP(f3(0.f, 0.f, 38.f), f3(0.f, 0.f, 53.f), 8.0f, kTorso);
    CS2_CAP(f3(0.f, 8.f, 54.f), hand_l, 2.5f, kArms);
    CS2_CAP(f3(0.f, -8.f, 54.f), hand_r, 2.5f, kArms);
    CS2_SPH(f3(0.5f, 0.f, 64.5f), 4.8f, kHead);
    CS2_CAP(rbase, rbase + rdir * 36.f, 1.4f, kRifle);
#undef CS2_CAP
#undef CS2_SPH
    if (bp < 0) return -1.f;
    float3 p = ro + rd * best;
    nl = sph ? (p - a) * (1.0f / rr) : capsule_normal(p, a, b, rr);
    part = (bp == kLegs && p.z < 9.f) ? kBoots : bp;
    return best;
}
__device__ __forceinline__ float3 capsule_player_albedo(int team, int part) {
    const bool ct = team == 1;
    switch (part) {
        case kBoots: return f3(0.020f, 0.019f, 0.018f);
        case kLegs:  return ct ? f3(0.040f, 0.046f, 0.055f) : f3(0.100f, 0.085f, 0.060f);
        case kRifle: return f3(0.022f, 0.022f, 0.025f);
        case kArms:  return ct ? f3(0.045f, 0.060f, 0.095f) : f3(0.230f, 0.190f, 0.100f);
        case kTorso: return ct ? f3(0.040f, 0.055f, 0.100f) : f3(0.270f, 0.230f, 0.120f);
        case kHead:  return f3(0.330f, 0.220f, 0.150f);
    }
    return f3(0.1f, 0.1f, 0.1f);
}

/* body-local ray: translate by -pos, rotate by -yaw, compress z by duck. t stays world t. */
__device__ __forceinline__ void body_local(const PlayerXf& X, float3 o, float3 d, float3& lo, float3& ld) {
    float3 r = o - X.pos;
    const float izs = 1.f / X.zs;
    lo = f3(X.cy * r.x + X.sy * r.y, -X.sy * r.x + X.cy * r.y, r.z * izs);
    ld = f3(X.cy * d.x + X.sy * d.y, -X.sy * d.x + X.cy * d.y, d.z * izs);
}
__device__ __forceinline__ void frame_local(float3 org, float3 f, float3 l, float3 u, float3 o, float3 d, float3& lo, float3& ld) {
    float3 r = o - org;
    lo = f3(dot(r, f), dot(r, l), dot(r, u));
    ld = f3(dot(d, f), dot(d, l), dot(d, u));
}

/* closest (or any) player hit along a world ray (unit d) in (tmin, tmax). */
template <bool kAnyHit, bool kFast = false>
__device__ bool trace_players(const RenderParams& P, const PlayerXf* pl, bool onscreen_only, float3 o, float3 d,
                              float tmin, float tmax, float cone, PlayerHit& ph) {
    ph.t = tmax; ph.player = -1;
    const float3 inv = safe_inv(d);
    for (int j = 0; j < CS2_MAX_PLAYERS; ++j) {
        const PlayerXf& X = pl[j];
        if (!X.valid || (onscreen_only && !X.onscreen)) continue;
        if (slab(X.bmin, X.bmax, o, inv, tmin, ph.t) >= kInf) continue;
        if (P.use_models) {
            bool traced_skel = false;
            if constexpr (!kFast) { if (X.skel_slot >= 0) { traced_skel = true;
                const cs2_skel::SkelPlayerOut& po = P.skel_pout[X.skel_slot];
                float3 lo, ld;
                body_local(X, o, d, lo, ld);
                float3 sbmin = f3(po.bmin[0], po.bmin[1], po.bmin[2]);
                float3 sbmax = f3(po.bmax[0], po.bmax[1], po.bmax[2]);
                if (slab(sbmin, sbmax, lo, safe_inv(ld), tmin, ph.t) < kInf) {
                    Geo SG = P.mdl;
                    SG.nodes = P.skel_nodes; SG.tris = P.skel_tris; SG.attrs = P.skel_attrs;
                    Hit h;
                    if (trace_bvh<kAnyHit>(SG, X.skel_slot * cs2_skel::kMaxNodesPerPlayer,
                                           X.skel_slot * cs2_skel::kMaxTrisPerPlayer, lo, ld, tmin, ph.t, 1.f, cone, h, nullptr)) {
                        ph.t = h.t; ph.player = j; ph.part = kPartBody; ph.tri = h.tri; ph.b1 = h.b1; ph.b2 = h.b2;
                        ph.pl = ld;
                        if (kAnyHit) return true;
                    }
                }
            } }
            if (!traced_skel && X.body >= 0) {
                const ModelRef& M = c_models[X.body];
                float3 lo, ld;
                body_local(X, o, d, lo, ld);
                if (slab(M.bmin, M.bmax, lo, safe_inv(ld), tmin, ph.t) < kInf) {
                    Hit h;
                    if (trace_bvh<kAnyHit>(P.mdl, M.node_off, M.tri_off, lo, ld, tmin, ph.t, 1.f, cone, h, nullptr)) {
                        ph.t = h.t; ph.player = j; ph.part = kPartBody; ph.tri = h.tri; ph.b1 = h.b1; ph.b2 = h.b2;
                        ph.pl = ld;  /* keep local dir for LOD */
                        if (kAnyHit) return true;
                    }
                }
            }
            if (X.wpn >= 0) {
                const ModelRef& M = c_models[X.wpn];
                float3 lo, ld;
                frame_local(X.w_org, X.w_f, X.w_l, X.w_u, o, d, lo, ld);
                if (slab(M.bmin, M.bmax, lo, safe_inv(ld), tmin, ph.t) < kInf) {
                    Hit h;
                    if (trace_bvh<kAnyHit>(P.mdl, M.node_off, M.tri_off, lo, ld, tmin, ph.t, 1.f, cone, h, nullptr)) {
                        ph.t = h.t; ph.player = j; ph.part = kPartWeapon; ph.tri = h.tri; ph.b1 = h.b1; ph.b2 = h.b2;
                        ph.pl = ld;
                        if (kAnyHit) return true;
                    }
                }
            }
            if constexpr (!kFast) if (X.back_wpn >= 0) {
                const ModelRef& M = c_models[X.back_wpn];
                float3 lo, ld;
                frame_local(X.bw_org, X.bw_f, X.bw_l, X.bw_u, o, d, lo, ld);
                if (slab(M.bmin, M.bmax, lo, safe_inv(ld), tmin, ph.t) < kInf) {
                    Hit h;
                    if (trace_bvh<kAnyHit>(P.mdl, M.node_off, M.tri_off, lo, ld, tmin, ph.t, 1.f, cone, h, nullptr)) {
                        ph.t = h.t; ph.player = j; ph.part = kPartBackWeapon; ph.tri = h.tri; ph.b1 = h.b1; ph.b2 = h.b2;
                        ph.pl = ld;
                        if (kAnyHit) return true;
                    }
                }
            }
        } else {
            float3 lo, ld;
            body_local(X, o, d, lo, ld);
            float len = sqrtf(dot(ld, ld));
            float3 rd = ld * (1.0f / len);
            int part; float3 nl;
            float tl = capsule_player_hit(X, lo, rd, part, nl);
            if (tl <= 0.f) continue;
            float t = tl / len;
            if (t < ph.t && t > tmin) {
                ph.t = t; ph.player = j; ph.part = part; ph.nl = nl; ph.tri = -1;
                if (kAnyHit) return true;
            }
        }
    }
    return ph.player >= 0;
}

/* ------------------------------------------------------------------------------------------ */
/* Lighting                                                                                     */
/* ------------------------------------------------------------------------------------------ */
/* Valve HDR equirect skybox (row 0 = zenith): u = (sign * az + yaw) / 2pi + 0.5, v = acos(z) / pi. */
__device__ __forceinline__ float3 sky_tex(const RenderParams& P, float3 d) {
    const float az = CS2_SKY_U_SIGN * atan2f(d.y, d.x) + P.sky_yaw;
    const float u = az * (1.f / 6.2831853f) + 0.5f;
    const float v = acosf(fminf(fmaxf(d.z, -1.f), 1.f)) * (1.f / 3.14159265f);
    return xyz(tex2D<float4>(P.sky, u, v)) * kSkyScale;
}
/* disk = draw the analytic sun disk (primary rays only: reflections stay firefly-free) */
__device__ __forceinline__ float3 sky_color(const RenderParams& P, float3 d, bool disk = true) {
    const float cs = fmaxf(dot(d, P.sun_dir), 0.f);
    if (P.sky) return sky_tex(P, d) + P.sun_rad * ((disk && cs > 0.99985f) ? 4.f : 0.f);
    float up = d.z;
    float3 c = up >= 0.f ? lerp3(P.sky_hor, P.sky_top, sqrtf(up)) : lerp3(P.sky_hor, P.ground, clamp01(-up * 3.f));
    float halo = __powf(cs, 48.f) * 0.5f + __powf(cs, 6.f) * 0.08f;
    return c + P.sun_rad * (halo + ((disk && cs > 0.9996f) ? 6.f : 0.f));
}

/* Aerial perspective or exact Valve env_cubemap_fog / env_gradient_fog from .vpost profile. */
__device__ __forceinline__ float3 apply_fog(const RenderParams& P, float3 c, float t, float3 d) {
    if (P.use_vpost_fog && P.has_vprof && c_vprof.fog_max_opacity > 1e-4f) {
        float ft = clamp01((t - c_vprof.fog_start) / fmaxf(c_vprof.fog_end - c_vprof.fog_start, 1.f));
        float f = fminf(c_vprof.fog_max_opacity, __powf(ft, c_vprof.fog_exp) * c_vprof.fog_max_opacity);
        float3 fc = P.sky ? sky_tex(P, normalize(f3(d.x, d.y, 0.05f)))
                          : f3(c_vprof.fog_color[0], c_vprof.fog_color[1], c_vprof.fog_color[2]);
        return lerp3(c, fc, f);
    }
    float f = fminf(P.fog_max, 1.f - __expf(-t * P.fog_density));
    float3 fc = P.sky ? sky_tex(P, normalize(f3(d.x, d.y, 0.05f))) : P.sky_hor;
    return lerp3(c, fc, f);
}

/* Valve local point lights (light_omni2 / light_rect / light_barn) for unlightmapped surfaces & players. */
__device__ __forceinline__ float3 eval_local_lights(const RenderParams& P, float3 pos, float3 n) {
    if (!P.use_local_lights || !P.has_vprof || c_vprof.num_lights <= 0) return f3(0.f, 0.f, 0.f);
    float3 loc = f3(0.f, 0.f, 0.f);
    const int nl = c_vprof.num_lights < 64 ? c_vprof.num_lights : 64;
    for (int i = 0; i < nl; ++i) {
        const CS2LocalLight& L = c_vprof.lights[i];
        float3 dv = f3(L.pos[0] - pos.x, L.pos[1] - pos.y, L.pos[2] - pos.z);
        float d2 = dot(dv, dv);
        float rng = fmaxf(L.range, 64.f);
        if (d2 >= rng * rng) continue;
        float dist = sqrtf(fmaxf(d2, 1.f));
        float ndl = fmaxf(dot(n, dv * (1.f / dist)), 0.f);
        if (ndl <= 0.f) continue;
        float win = clamp01(1.f - dist / rng);
        float att = (win * win) / (1.f + d2 * 0.00018f);
        loc = loc + f3(L.color[0], L.color[1], L.color[2]) * (ndl * att * 0.16f);
    }
    return loc;
}

/* GGX / Cook-Torrance terms */
__device__ __forceinline__ float d_ggx(float ndh, float a) {
    const float a2 = a * a, k = ndh * ndh * (a2 - 1.f) + 1.f;
    return a2 / (3.14159265f * k * k + 1e-7f);
}
__device__ __forceinline__ float3 f_schlick(float c, float3 F0) {
    const float x = 1.f - clamp01(c), x5 = x * x * x * x * x;
    return F0 + (f3(1.f, 1.f, 1.f) - F0) * x5;
}
__device__ __forceinline__ float g_smith(float ndl, float ndv, float a) {   /* Schlick-GGX, k = a / 2 */
    const float k = a * 0.5f;
    return (ndl / (ndl * (1.f - k) + k)) * (ndv / (ndv * (1.f - k) + k));
}

/* Dynamic point lights: first-person muzzle flash and molotov fires (shadowed when cfg.shadows). */
__device__ float3 dynamic_lights(const RenderParams& P, const Camera& C, const Volumes& V, float3 pos, float3 n) {
    float3 e = f3(0.f, 0.f, 0.f);
    if (C.flash > 0.f) {
        float3 L = C.muzzle_w - pos;
        float d2 = dot(L, L);
        if (d2 < 200.f * 200.f) {
            float ndl = fmaxf(dot(n, L) * rsqrtf(d2), 0.f);
            if (ndl > 0.f) {
                float k = 450.f / (d2 + 900.f) * smooth01(1.f - d2 * (1.f / (180.f * 180.f)));
                e = e + f3(1.0f, 0.62f, 0.25f) * (k * ndl * C.flash);
            }
        }
    }
    for (int i = 0; i < V.n_fire; ++i) {
        float3 lp = xyz(V.fire[i]) + f3(0.f, 0.f, 20.f);
        float3 L = lp - pos;
        float d2 = dot(L, L);
        const float R = 260.f + V.fire[i].w;
        if (d2 > R * R) continue;
        float ndl = fmaxf(dot(n, L) * rsqrtf(d2), 0.f);
        if (ndl <= 0.f) continue;
        float flick = 0.8f + 0.2f * __sinf(C.time * 23.f + i * 1.7f) * __sinf(C.time * 7.3f + i);
        float k = 9000.f / (d2 + 1600.f) * smooth01(1.f - d2 / (R * R)) * V.fire_int[i] * flick;
        if (P.shadows && P.has_bvh) {
            float dl = sqrtf(d2);
            Hit h;
            if (trace_bvh<true>(P.world, 0, 0, pos + n * kShadowBias, L * (1.f / dl), kRayEps, dl - 1.f, 1.f, 0.f, h, nullptr)) continue;
        }
        e = e + f3(1.0f, 0.45f, 0.12f) * (k * ndl);
    }
    return e;
}

/* sun visibility from a world point: world BVH (alpha-tested) + player models */
__device__ __forceinline__ float sun_vis_ray(const RenderParams& P, const PlayerXf* PL, float3 sp, bool world, bool players) {
    Hit h;
    if (world && P.has_bvh && trace_bvh<true>(P.world, 0, 0, sp, P.sun_dir, kRayEps, kInf, 1.f, 0.f, h, nullptr)) return 0.f;
    if (players && P.players) {
        PlayerHit ph;
        if (trace_players<true>(P, PL, false, sp, P.sun_dir, kRayEps, kInf, 0.f, ph)) return 0.f;
    }
    return 1.f;
}

/* PBR shading of a world-BVH surface point (fetched with want_pbr: s.n = normal-mapped shading normal,
 * s.gn = geometric normal, both facing the viewer). d = unit view ray, t = hit distance.
 *   diffuse  : albedo (1 - metal) (E_gi + sun ndl vis) + dynamic lights
 *   sun spec : D_GGX F_Schlick(vdh) G_Smith / (4 ndl ndv) * sun ndl vis
 *   env spec : sky(reflect(d, n)) F_Schlick(ndv) (1 - rough)^2 vis_env  (vis_env from baked GI openness) */
template <bool kFast = false>
__device__ float3 shade_world_surface(const RenderParams& P, const Camera& C, const Volumes& V, const PlayerXf* PL,
                                      Surface s, float3 pos, float3 d, float t) {
    if (s.emissive) return s.albedo * kEmissive;
    const float3 gn = s.gn, n = s.n;
    const float geo_ndl = dot(gn, P.sun_dir);
    /* terminator follows the geometric normal so normal maps never light faces turned away from the sun */
    const float ndl = fmaxf(dot(n, P.sun_dir), 0.f) * smooth01(geo_ndl * 8.f);
    float3 E;
    float vis;
    const bool is_sky3d = (s.tflags & CS2_TRI_SKY3D) != 0;
    const bool lm = !is_sky3d && P.has_lm && (s.tflags & CS2_TRI_HAS_LM);
    if (is_sky3d) {
        E = lerp3(P.hemi_down, P.hemi_up, 0.5f + 0.5f * n.z);
        vis = ndl > 0.f ? 1.f : 0.f;
    } else if (lm) {
        E = lm_irradiance(P, s.lu, s.lv);
        vis = ndl > 0.f ? lm_sun_vis(P, s.lu, s.lv) : 0.f;
        if (P.shadows && vis > 0.01f) {
            /* Hybrid sun shadows: the 2048^2 baked mask misses cables, awnings, crate and railing detail, so
             * close/mid range also traces a crisp world + player shadow ray (biased along the geometric normal),
             * faded out between kShadowNear and kShadowFar; players-only ray beyond. */
            const float w = 1.f - smooth01((t - kShadowNear) * (1.f / (kShadowFar - kShadowNear)));
            const float3 sp = pos + gn * kShadowGeoBias;
            if (w > 0.f) vis = fminf(vis, 1.f - w * (1.f - sun_vis_ray(P, PL, sp, true, true)));
            else vis *= sun_vis_ray(P, PL, sp, false, true);
        }
    } else {
        E = lerp3(P.hemi_down, P.hemi_up, 0.5f + 0.5f * n.z);
        vis = (P.shadows && ndl > 0.f) ? sun_vis_ray(P, PL, pos + gn * kShadowBias, true, true) : 1.f;
    }
    if constexpr (!kFast) if (P.contact_ao > 0.f && P.players && !is_sky3d && gn.z > 0.5f) {
        float ao = 1.f;
        for (int j = 0; j < CS2_MAX_PLAYERS; ++j) {
            if (!PL[j].valid) continue;
            float dz = pos.z - PL[j].pos.z;
            if (dz < -8.f || dz > 10.f) continue;
            float dx = pos.x - PL[j].pos.x, dy = pos.y - PL[j].pos.y;
            float r2 = dx * dx + dy * dy;
            if (r2 < 24.f * 24.f) {
                float w = (1.f - r2 * (1.f / (24.f * 24.f)));
                ao = fminf(ao, 1.f - P.contact_ao * w * w);
            }
        }
        E = E * ao;
    }
    if constexpr (!kFast) if (!lm && !is_sky3d && P.use_local_lights) {
        E = E + eval_local_lights(P, pos, n);
    }
    /* Live combat decals (bullet holes & blood splatters stamped on world geometry) */
    if constexpr (!kFast) if (!is_sky3d && c_num_decals > 0) {
        const int nd = c_num_decals < kMaxDecals ? c_num_decals : kMaxDecals;
        for (int di = 0; di < nd; ++di) {
            const CS2Decal& dc = c_decals[di];
            float3 dv = pos - f3(dc.pos[0], dc.pos[1], dc.pos[2]);
            float r2 = dot(dv, dv);
            if (r2 < dc.radius * dc.radius) {
                float dn = gn.x * dc.normal[0] + gn.y * dc.normal[1] + gn.z * dc.normal[2];
                if (dn > 0.35f) {
                    float u = sqrtf(r2) / fmaxf(dc.radius, 0.1f);
                    float w = (1.f - u) * (1.f - u);
                    if (dc.kind == 0) { /* bullet impact crater */
                        s.albedo = lerp3(s.albedo, f3(0.015f, 0.015f, 0.016f), clamp01(w * 1.4f));
                        s.rough = fmaxf(s.rough, 0.92f);
                    } else { /* blood splatter */
                        s.albedo = lerp3(s.albedo, f3(0.18f, 0.008f, 0.008f), clamp01(w * 1.1f));
                        s.rough = fminf(s.rough, 0.35f);
                    }
                }
            }
        }
    }
    const float3 F0 = lerp3(f3(0.04f, 0.04f, 0.04f), s.albedo, s.metal);
    const float ndv = fmaxf(-dot(n, d), 1e-3f);
    float3 col = s.albedo * ((1.f - s.metal) * 1.f) * (E + P.sun_rad * (ndl * vis)) +
                 s.albedo * dynamic_lights(P, C, V, pos, n);
    const float a = s.rough * s.rough;
    if (ndl > 0.f && vis > 0.f) {
        const float3 h = normalize(P.sun_dir - d);
        const float ndh = fmaxf(dot(n, h), 0.f), vdh = fmaxf(-dot(d, h), 0.f);
        const float spec = d_ggx(ndh, a) * g_smith(ndl, ndv, a) / (4.f * ndl * ndv + 1e-4f);
        col = col + f_schlick(vdh, F0) * P.sun_rad * (spec * ndl * vis);
    }
    const float gloss = (1.f - s.rough) * (1.f - s.rough);
    if (gloss > 0.004f) {
        float3 r = d - n * (2.f * dot(d, n));
        if (dot(r, gn) < 0.02f) r = normalize(r + gn * (0.02f - dot(r, gn)));   /* stay above the face */
        const float gi = 0.2126f * E.x + 0.7152f * E.y + 0.0722f * E.z;
        const float hemi = 0.2126f * P.hemi_up.x + 0.7152f * P.hemi_up.y + 0.0722f * P.hemi_up.z;
        const float open = clamp01(gi / fmaxf(2.f * hemi, 1e-3f));
        const float vis_env = open * open;
        col = col + sky_color(P, r, false) * f_schlick(ndv, F0) * (gloss * vis_env);
    }
    return col;
}

/* ------------------------------------------------------------------------------------------ */
/* Procedural viewmodel fallback (no model pack): rifle capsules in reference camera space      */
/* ------------------------------------------------------------------------------------------ */
__device__ __forceinline__ float fallback_viewmodel_hit(float3 rd, float3& n) {
    const float3 A = f3(kVmRight, -kVmDown, kVmFwd - 6.f), ax = f3(-3.0f, 2.5f, 30.f);
    float best = kInf; float3 a = A, b = A; float rr = 1.f;
    float t;
    if ((t = capsule_hit(f3(0, 0, 0), rd, A, A + ax * 0.5f, 2.2f)) > 0.f && t < best) { best = t; a = A; b = A + ax * 0.5f; rr = 2.2f; }
    if ((t = capsule_hit(f3(0, 0, 0), rd, A + ax * 0.5f, A + ax, 0.6f)) > 0.f && t < best) { best = t; a = A + ax * 0.5f; b = A + ax; rr = 0.6f; }
    if ((t = capsule_hit(f3(0, 0, 0), rd, A + ax * 0.35f, A + ax * 0.35f + f3(0.f, -6.f, 2.f), 1.3f)) > 0.f && t < best) {
        best = t; a = A + ax * 0.35f; b = a + f3(0.f, -6.f, 2.f); rr = 1.3f;
    }
    if (best >= kInf) return -1.f;
    n = capsule_normal(rd * best, a, b, rr);
    return best;
}

/* ------------------------------------------------------------------------------------------ */
/* Per-block setup                                                                              */
/* ------------------------------------------------------------------------------------------ */
__device__ void basis_from_angles(Camera& c, float yaw_deg, float pitch_deg) {
    float y = yaw_deg * 0.017453292f, p = pitch_deg * 0.017453292f;
    float cy = cosf(y), sy = sinf(y), cp = cosf(p), sp = sinf(p);
    c.fwd   = f3(cp * cy, cp * sy, -sp);
    c.right = f3(sy, -cy, 0.f);
    c.up    = cross(c.right, c.fwd);
}

__device__ __forceinline__ int cosmetic_knife_slot(int knife_def_id) {
    switch (knife_def_id) {
        case 500: return CS2_MDL_WPN_KNIFE_BAYONET;
        case 507: return CS2_MDL_WPN_KNIFE_KARAMBIT;
        case 508: return CS2_MDL_WPN_KNIFE_M9;
        case 509: return CS2_MDL_WPN_KNIFE_TACTICAL;
        case 515: return CS2_MDL_WPN_KNIFE_BUTTERFLY;
        case 518: return CS2_MDL_WPN_KNIFE_CANIS;
        case 522: return CS2_MDL_WPN_KNIFE_STILETTO;
        case 523: return CS2_MDL_WPN_KNIFE_TALON;
        default:  return -1;
    }
}
__device__ __forceinline__ int weapon_slot(int weapon_id, int team) {
    switch (weapon_id) {
        case CS2_WPN_KNIFE:        return team ? CS2_MDL_WPN_KNIFE_CT : CS2_MDL_WPN_KNIFE_T;
        case CS2_WPN_GLOCK:        return CS2_MDL_WPN_GLOCK;
        case CS2_WPN_USPS:         return CS2_MDL_WPN_USPS;
        case CS2_WPN_DEAGLE:       return CS2_MDL_WPN_DEAGLE;
        case CS2_WPN_AK47:         return CS2_MDL_WPN_AK47;
        case CS2_WPN_M4A4:         return CS2_MDL_WPN_M4A4;
        case CS2_WPN_AWP:          return CS2_MDL_WPN_AWP;
        case CS2_WPN_C4:           return CS2_MDL_WPN_C4;
        case CS2_WPN_M4A1S:        return CS2_MDL_WPN_M4A1S;
        case CS2_WPN_GALIL:        return CS2_MDL_WPN_GALIL;
        case CS2_WPN_FAMAS:        return CS2_MDL_WPN_FAMAS;
        case CS2_WPN_MP9:          return CS2_MDL_WPN_MP9;
        case CS2_WPN_MAC10:        return CS2_MDL_WPN_MAC10;
        case CS2_WPN_FIVESEVEN:    return CS2_MDL_WPN_FIVESEVEN;
        case CS2_WPN_P250:         return CS2_MDL_WPN_P250;
        case CS2_WPN_TEC9:         return CS2_MDL_WPN_TEC9;
        case CS2_WPN_SSG08:        return CS2_MDL_WPN_SSG08;
        case CS2_WPN_GRENADE:      return CS2_MDL_WPN_GRENADE;
        case CS2_WPN_P2000:        return CS2_MDL_WPN_P2000;
        case CS2_WPN_ELITE:        return CS2_MDL_WPN_ELITE;
        case CS2_WPN_CZ75A:        return CS2_MDL_WPN_CZ75A;
        case CS2_WPN_REVOLVER:     return CS2_MDL_WPN_REVOLVER;
        case CS2_WPN_MP7:          return CS2_MDL_WPN_MP7;
        case CS2_WPN_MP5SD:        return CS2_MDL_WPN_MP5SD;
        case CS2_WPN_UMP45:        return CS2_MDL_WPN_UMP45;
        case CS2_WPN_P90:          return CS2_MDL_WPN_P90;
        case CS2_WPN_BIZON:        return CS2_MDL_WPN_BIZON;
        case CS2_WPN_NOVA:         return CS2_MDL_WPN_NOVA;
        case CS2_WPN_XM1014:       return CS2_MDL_WPN_XM1014;
        case CS2_WPN_MAG7:         return CS2_MDL_WPN_MAG7;
        case CS2_WPN_SAWEDOFF:     return CS2_MDL_WPN_SAWEDOFF;
        case CS2_WPN_M249:         return CS2_MDL_WPN_M249;
        case CS2_WPN_NEGEV:        return CS2_MDL_WPN_NEGEV;
        case CS2_WPN_SG553:        return CS2_MDL_WPN_SG553;
        case CS2_WPN_AUG:          return CS2_MDL_WPN_AUG;
        case CS2_WPN_G3SG1:        return CS2_MDL_WPN_G3SG1;
        case CS2_WPN_SCAR20:       return CS2_MDL_WPN_SCAR20;
        case CS2_WPN_TASER:        return CS2_MDL_WPN_TASER;
        case CS2_WPN_FLASHBANG:    return CS2_MDL_WPN_FLASHBANG;
        case CS2_WPN_SMOKEGRENADE: return CS2_MDL_WPN_SMOKEGRENADE;
        case CS2_WPN_MOLOTOV:      return CS2_MDL_WPN_MOLOTOV;
        case CS2_WPN_INCGRENADE:   return CS2_MDL_WPN_INCGRENADE;
        case CS2_WPN_DECOY:        return CS2_MDL_WPN_DECOY;
    }
    return -1;
}

/* >= 0: combined arms+weapon viewmodel (0..9); <= -2: arms-only class (-(ret+2) in 0..6) + distinct weapon_slot */
__device__ __forceinline__ int vm_weapon_idx(int weapon_id) {
    switch (weapon_id) {
        case CS2_WPN_GLOCK:        return 0;
        case CS2_WPN_USPS:         return 1;
        case CS2_WPN_DEAGLE:       return 2;
        case CS2_WPN_AK47:         return 3;
        case CS2_WPN_M4A4:         return 4;
        case CS2_WPN_AWP:          return 5;
        case CS2_WPN_M4A1S:        return 6;
        case CS2_WPN_KNIFE:        return 7;
        case CS2_WPN_GRENADE:      return 8;
        case CS2_WPN_C4:           return 9;
        /* arms_cls: 0=glock, 1=hkp, 2=deagle, 3=ak, 4=m4, 5=awp, 6=grenade -> encode as -(arms_cls + 2) */
        case CS2_WPN_P250:
        case CS2_WPN_TEC9:
        case CS2_WPN_ELITE:
        case CS2_WPN_CZ75A:
        case CS2_WPN_MAC10:        return -(0 + 2);
        case CS2_WPN_FIVESEVEN:
        case CS2_WPN_P2000:        return -(1 + 2);
        case CS2_WPN_REVOLVER:
        case CS2_WPN_TASER:        return -(2 + 2);
        case CS2_WPN_GALIL:
        case CS2_WPN_BIZON:
        case CS2_WPN_NOVA:
        case CS2_WPN_SAWEDOFF:
        case CS2_WPN_SG553:        return -(3 + 2);
        case CS2_WPN_FAMAS:
        case CS2_WPN_MP9:
        case CS2_WPN_MP7:
        case CS2_WPN_MP5SD:
        case CS2_WPN_UMP45:
        case CS2_WPN_P90:
        case CS2_WPN_XM1014:
        case CS2_WPN_MAG7:
        case CS2_WPN_M249:
        case CS2_WPN_NEGEV:
        case CS2_WPN_AUG:          return -(4 + 2);
        case CS2_WPN_SSG08:
        case CS2_WPN_G3SG1:
        case CS2_WPN_SCAR20:       return -(5 + 2);
        case CS2_WPN_FLASHBANG:
        case CS2_WPN_SMOKEGRENADE:
        case CS2_WPN_MOLOTOV:
        case CS2_WPN_INCGRENADE:
        case CS2_WPN_DECOY:        return -(6 + 2);
    }
    return -1;
}

__device__ __forceinline__ bool is_pistol_id(int wid) {
    return wid == CS2_WPN_GLOCK || wid == CS2_WPN_USPS || wid == CS2_WPN_DEAGLE ||
           wid == CS2_WPN_FIVESEVEN || wid == CS2_WPN_P250 || wid == CS2_WPN_TEC9 ||
           wid == CS2_WPN_P2000 || wid == CS2_WPN_ELITE || wid == CS2_WPN_CZ75A ||
           wid == CS2_WPN_REVOLVER || wid == CS2_WPN_TASER;
}
__device__ __forceinline__ bool is_knife_or_util(int wid) {
    return wid == CS2_WPN_KNIFE || wid == CS2_WPN_GRENADE || wid == CS2_WPN_C4 ||
           wid == CS2_WPN_FLASHBANG || wid == CS2_WPN_SMOKEGRENADE ||
           wid == CS2_WPN_MOLOTOV || wid == CS2_WPN_INCGRENADE || wid == CS2_WPN_DECOY;
}

/* viewmodel camera space (+X right, +Y up, +Z fwd) -> pixel; exact inverse of the per-pixel viewmodel ray
 * rref = normalize(sx_ndc * vm_tx, sy_ndc * vm_ty, 1) with sx_ndc = (px+0.5)/W*2-1, sy_ndc = 1-(py+0.5)/H*2 */
__device__ __forceinline__ void vm_project(const RenderParams& P, const Camera& C, float3 p, float& px, float& py) {
    px = (p.x / p.z / C.vm_tx * 0.5f + 0.5f) * P.W;
    py = (0.5f - p.y / p.z / C.vm_ty * 0.5f) * P.H;
}
__device__ __forceinline__ float3 rot_axis(float3 v, float3 k, float a) {   /* Rodrigues, unit axis k */
    float c = cosf(a), s = sinf(a);
    return v * c + cross(k, v) * s + k * (dot(k, v) * (1.f - c));
}
/* cycle_time per weapon id (weapons.vdata via cs2_weapons.cuh) for the shoot1 viewmodel state */
__device__ __forceinline__ float weapon_cycle(int id) {
    switch (id) {
        case CS2_WPN_GLOCK: return 0.15f;     case CS2_WPN_USPS: return 0.17f;      case CS2_WPN_DEAGLE: return 0.225f;
        case CS2_WPN_AK47:  return 0.10f;     case CS2_WPN_M4A4: return 0.09f;      case CS2_WPN_AWP:    return 1.455f;
        case CS2_WPN_M4A1S: return 0.10f;     case CS2_WPN_GALIL: return 0.09f;     case CS2_WPN_FAMAS:  return 0.09f;
        case CS2_WPN_MP9:   return 0.07f;     case CS2_WPN_MAC10: return 0.075f;    case CS2_WPN_FIVESEVEN: return 0.15f;
        case CS2_WPN_P250:  return 0.15f;     case CS2_WPN_TEC9:  return 0.12f;     case CS2_WPN_SSG08:  return 1.25f;
    }
    return 0.4f;
}
/* sim reload_time per weapon id (cs2_weapons.cuh), maps reload progress onto the 8 real reload_* frames */
__device__ __forceinline__ float weapon_reload(int id) {
    switch (id) {
        case CS2_WPN_GLOCK: return 2.2f;      case CS2_WPN_USPS: return 2.2f;       case CS2_WPN_DEAGLE: return 2.2f;
        case CS2_WPN_AK47:  return 2.5f;      case CS2_WPN_M4A4: return 3.1f;       case CS2_WPN_AWP:    return 3.67f;
        case CS2_WPN_M4A1S: return 3.07f;     case CS2_WPN_GALIL: return 3.03f;     case CS2_WPN_FAMAS:  return 3.30f;
        case CS2_WPN_MP9:   return 2.13f;     case CS2_WPN_MAC10: return 2.57f;     case CS2_WPN_FIVESEVEN: return 2.27f;
        case CS2_WPN_P250:  return 2.27f;     case CS2_WPN_TEC9:  return 2.57f;     case CS2_WPN_SSG08:  return 3.70f;
    }
    return 2.5f;
}

__device__ void setup_camera(const RenderParams& P, const CS2EnvState* env, const CS2Camera* cam, Camera& C) {
    float fov = P.fov_deg;
    C.flash = 0.f; C.blind = 0.f; C.hit_marker = 0.f; C.tracer = 0.f; C.team = 1;
    C.time = env ? (float)env->tick * CS2_DT : 0.f;
    float punch_p = 0.f, punch_y = 0.f;
    int wid = CS2_WPN_AK47, vm_state = 0, kid = P.knife_id;
    float speed01 = 0.f, reload_k = 0.f;
    C.scoped = 0;
    if (cam) {
        C.eye = ld3(cam->pos);
        if (cam->fov_deg > 0.f) fov = cam->fov_deg;
        basis_from_angles(C, cam->yaw, cam->pitch);
    } else {
        int ci = env->controlled_idx;
        ci = (ci >= 0 && ci < CS2_MAX_PLAYERS) ? ci : 0;
        const CS2PlayerState& pl = env->players[ci];
        float duck = clamp01(pl.duck_amount);
        C.eye = ld3(pl.pos) + f3(0.f, 0.f, CS2_EYE_STAND_Z + (CS2_EYE_DUCK_Z - CS2_EYE_STAND_Z) * duck + pl.eye_z_offset);
        basis_from_angles(C, pl.yaw + pl.aim_punch_yaw * kViewPunch, pl.pitch + pl.aim_punch_pitch * kViewPunch);
        punch_p = pl.aim_punch_pitch; punch_y = pl.aim_punch_yaw;
        C.flash = fminf((float)pl.muzzle_ttl, 3.f) * (1.f / 3.f);
        C.hit_marker = pl.hit_marker_ttl > 0 ? 1.f : 0.f;
        C.blind = clamp01(pl.flash_alpha);
        C.team = pl.team;
        wid = pl.weapon_id;
        if (kid <= 0) kid = (int)pl.knife_def_id;
        if (pl.scoped) { if (wid == CS2_WPN_AWP || wid == CS2_WPN_SSG08 || wid == CS2_WPN_G3SG1 || wid == CS2_WPN_SCAR20) { C.scoped = 1; fov = kScopeFov; } else if (wid == CS2_WPN_AUG || wid == CS2_WPN_SG553) { fov = 45.0f; } }
        /* V4 viewmodel frame: real Valve reload_* (8 frames over the sim's reload time) > draw_* (2 frames
         * over CS2_DRAW_TIME after a switch) > AWP shoot1 bolt pull > idle. Ordinary firing stays on the idle
         * frame and is driven by the smooth continuous recoil kickback below (no discrete mesh teleport). */
        if (pl.reload_timer > 0.02f) {
            const float u = clamp01(1.f - pl.reload_timer / weapon_reload(wid));
            vm_state = CS2_VM_RELOAD0 + min(CS2_VM_RELOAD_FRAMES - 1, (int)(u * (float)CS2_VM_RELOAD_FRAMES));
        } else if (pl.draw_timer > 0.02f) {
            const float u = clamp01(1.f - pl.draw_timer * (1.f / CS2_DRAW_TIME));
            vm_state = CS2_VM_DRAW0 + (u >= 0.5f ? 1 : 0);
        } else if (wid == CS2_WPN_AWP && pl.fire_cooldown > 0.25f && pl.fire_cooldown < 1.15f) {
            vm_state = CS2_VM_SHOOT;
        } else {
            vm_state = CS2_VM_IDLE;
        }
        if (pl.flags & CS2_FL_ONGROUND) speed01 = fminf(hypotf(pl.vel[0], pl.vel[1]) * (1.f / 250.f), 1.2f);
        reload_k = 0.f;   /* the real reload frames carry the motion; no procedural roll on top */
        /* Smooth shot-cycle kick pulse (peaks on fire, decays smoothly over cycle time) */
        const float cyc = weapon_cycle(wid);
        const float shot_pulse = cyc > 1e-3f ? clamp01(pl.fire_cooldown / cyc) : 0.f;
        punch_p -= shot_pulse * shot_pulse * 1.4f;
    }
    if (env && env->tracer_ttl > 0) {
        C.tracer = fminf((float)env->tracer_ttl, 4.f) * 0.25f;
        C.tr0 = ld3(env->tracer_start);
        C.tr1 = ld3(env->tracer_end);
    }
    C.tx = tanf(fov * 0.5f * 0.017453292f);
    C.ty = C.tx * (float)P.H / (float)P.W;
    C.pix_angle = 2.f * C.ty / (float)P.H;
    C.sun_cam = f3(dot(P.sun_dir, C.right), dot(P.sun_dir, C.up), dot(P.sun_dir, C.fwd));
    C.draw_vm = (P.viewmodel && !C.scoped) ? 1 : 0;
    /* CS2 viewmodel: configurable Hor+ viewmodel_fov (default 68 deg on 4:3 -> 83.93 deg on 16:9) */
    C.vm_tx = tanf(P.vm_fov_deg * 0.5f * 0.017453292f) * ((float)P.W / (float)P.H) * 0.75f;
    C.vm_ty = C.vm_tx * (float)P.H / (float)P.W;

    /* viewmodel slot: real Valve gloved arms + distinct 3D weapon for ALL 43 CS2 weapons */
    C.vm_slot = -1;
    C.vm_wpn_slot = -1;
    if (P.use_models) {
        int vi = vm_weapon_idx(wid);
        int ks = (wid == CS2_WPN_KNIFE && kid >= 500) ? cosmetic_knife_slot(kid) : -1;
        if (ks >= 0 && c_models[ks].ok) {
            int s = cs2_vm_arms_slot(C.team, 7 /* ArmKnife */, vm_state);
            if (c_models[s].ok) { C.vm_slot = s; C.vm_wpn_slot = ks; }
        } else if (vi >= 0) {
            int s = cs2_vm_slot(C.team, vi, vm_state);
            if (c_models[s].ok) C.vm_slot = s;
        } else if (vi <= -2) {
            int ac = -(vi + 2);
            int s = cs2_vm_arms_slot(C.team, ac, vm_state);
            int ws = weapon_slot(wid, C.team);
            if (c_models[s].ok) C.vm_slot = s;
            if (ws >= 0 && c_models[ws].ok) C.vm_wpn_slot = ws;
        }
    }
    {
        float3 f = f3(0.f, 0.f, 1.f), l = f3(-1.f, 0.f, 0.f), u = f3(0.f, 1.f, 0.f);
        const float kick = fmaxf(-punch_p, 0.f);
        const float pitch_up = kick * kVmKick * 0.017453292f;
        const float yaw = punch_y * kVmKick * 0.017453292f;
        const float roll = reload_k * kVmReloadRoll * 0.017453292f;
        const float3 ax_x = f3(1.f, 0.f, 0.f), ax_y = f3(0.f, 1.f, 0.f), ax_z = f3(0.f, 0.f, 1.f);
        f = rot_axis(f, ax_x, -pitch_up); l = rot_axis(l, ax_x, -pitch_up); u = rot_axis(u, ax_x, -pitch_up);
        f = rot_axis(f, ax_y, yaw);       l = rot_axis(l, ax_y, yaw);       u = rot_axis(u, ax_y, yaw);
        f = rot_axis(f, ax_z, -roll);     l = rot_axis(l, ax_z, -roll);     u = rot_axis(u, ax_z, -roll);
        C.vm_f = f; C.vm_l = l; C.vm_u = u;
        const float ph = C.time * (6.2831853f / kStridePeriod);
        const float3 bob = f3(sinf(ph) * kVmBobX, sinf(2.f * ph) * kVmBobY - kVmBobY, 0.f) * speed01;
        C.vm_org = P.vm_off + bob + f3(0.f, 0.f, -kick * kVmKickBack);
        if (C.vm_slot >= 0 && C.vm_wpn_slot >= 0) {
            const ModelRef& A = c_models[C.vm_slot];
            C.vm_wpn_org = C.vm_org + C.vm_f * A.a_pos.x + C.vm_l * A.a_pos.y + C.vm_u * A.a_pos.z;
            C.vm_wpn_f   = C.vm_f * A.a_fwd.x  + C.vm_l * A.a_fwd.y  + C.vm_u * A.a_fwd.z;
            C.vm_wpn_l   = C.vm_f * A.a_left.x + C.vm_l * A.a_left.y + C.vm_u * A.a_left.z;
            C.vm_wpn_u   = C.vm_f * A.a_up.x   + C.vm_l * A.a_up.y   + C.vm_u * A.a_up.z;
        }
    }
    C.vm_px0 = C.vm_py0 = 0; C.vm_px1 = C.vm_py1 = 0;
    if (C.draw_vm) {
        float x0 = 1e30f, y0 = 1e30f, x1 = -1e30f, y1 = -1e30f;
        auto acc = [&](float3 c) {
            float px, py;
            vm_project(P, C, c, px, py);
            x0 = fminf(x0, px); x1 = fmaxf(x1, px); y0 = fminf(y0, py); y1 = fmaxf(y1, py);
        };
        auto proj_box = [&](float3 bmin, float3 bmax, float3 org, float3 bf, float3 bl, float3 bu) {
            float3 pts[8];
            for (int k = 0; k < 8; ++k) {
                float3 q = f3((k & 1) ? bmax.x : bmin.x, (k & 2) ? bmax.y : bmin.y, (k & 4) ? bmax.z : bmin.z);
                pts[k] = org + bf * q.x + bl * q.y + bu * q.z;
            }
            for (int k = 0; k < 8; ++k) if (pts[k].z >= kVmNear) acc(pts[k]);
            for (int a = 0; a < 8; ++a)
                for (int bit = 1; bit < 8; bit <<= 1) {
                    int b = a | bit;
                    if (b == a) continue;
                    float za = pts[a].z - kVmNear, zb = pts[b].z - kVmNear;
                    if ((za < 0.f) != (zb < 0.f)) acc(pts[a] + (pts[b] - pts[a]) * (za / (za - zb)));
                }
        };
        if (C.vm_slot >= 0) {
            proj_box(c_models[C.vm_slot].bmin, c_models[C.vm_slot].bmax, C.vm_org, C.vm_f, C.vm_l, C.vm_u);
            if (C.vm_wpn_slot >= 0)
                proj_box(c_models[C.vm_wpn_slot].bmin, c_models[C.vm_wpn_slot].bmax, C.vm_wpn_org, C.vm_wpn_f, C.vm_wpn_l, C.vm_wpn_u);
        } else {
            proj_box(f3(0.f, -15.f, 9.f), f3(11.f, 0.f, 45.f), f3(0.f, 0.f, 0.f), f3(1.f, 0.f, 0.f), f3(0.f, 1.f, 0.f), f3(0.f, 0.f, 1.f));
        }
        if (x1 >= x0) {
            C.vm_px0 = max(0, (int)floorf(x0) - 4); C.vm_py0 = max(0, (int)floorf(y0) - 4);
            C.vm_px1 = min(P.W, (int)ceilf(x1) + 4); C.vm_py1 = min(P.H, (int)ceilf(y1) + 4);
        }
        if (C.vm_wpn_slot >= 0) {
            const float3 m = c_models[C.vm_wpn_slot].a_pos;
            C.muzzle_c = C.vm_wpn_org + C.vm_wpn_f * m.x + C.vm_wpn_l * m.y + C.vm_wpn_u * m.z;
        } else if (C.vm_slot >= 0) {
            const float3 m = c_models[C.vm_slot].a_pos;
            C.muzzle_c = C.vm_org + C.vm_f * m.x + C.vm_l * m.y + C.vm_u * m.z;
        } else {
            C.muzzle_c = f3(kVmRight - 3.f, -kVmDown + 2.5f, kVmFwd + 25.f);
        }
    } else {
        C.muzzle_c = f3(kVmRight, -kVmDown + 3.f, kVmFwd + 26.f);
        C.flash = 0.f;
    }
    C.muzzle_w = C.eye + C.right * C.muzzle_c.x + C.up * C.muzzle_c.y + C.fwd * C.muzzle_c.z;
}

__device__ void setup_player(const RenderParams& P, const CS2EnvState* env, const CS2Camera* cam, int j, int skip_idx,
                             PlayerXf& X) {
    X.valid = 0; X.onscreen = 0;
    if (j >= env->num_players || j == skip_idx) return;
    const CS2PlayerState& p = env->players[j];
    const bool dead_body = !p.alive && p.death_timer > 0.f;   /* V4: fallen body stays CS2_DEATH_TIME s */
    if (!p.alive && !dead_body) return;
    if (dead_body && !P.use_models) return;
    if (cam) {   /* hero camera placed at a player's eye: hide that player's own body */
        float3 e = ld3(cam->pos) - (ld3(p.pos) + f3(0.f, 0.f, CS2_EYE_STAND_Z));
        if (dot(e, e) < 24.f * 24.f) return;
    }
    float y = p.yaw * 0.017453292f, pt = p.pitch * 0.017453292f;
    X.pos = ld3(p.pos);
    X.cy = cosf(y); X.sy = sinf(y);
    X.cp = cosf(pt); X.sp = sinf(pt);
    X.zs = 1.f - 0.25f * clamp01(p.duck_amount);
    X.team = p.team;
    X.muzzle = fminf((float)p.muzzle_ttl, 3.f) * (1.f / 3.f);
    X.body = -1; X.wpn = -1; X.back_wpn = -1; X.skel_slot = -1;
    const float3 fwd = f3(X.cp * X.cy, X.cp * X.sy, -X.sp);
    const float3 left = f3(-X.sy, X.cy, 0.f);
    X.w_f = fwd; X.w_l = left; X.w_u = normalize(cross(fwd, left));
    /* hold point: +10 forward, 5 to the right (local y = -5), chest height */
    X.w_org = X.pos + f3(X.cy, X.sy, 0.f) * 10.f + left * -5.f + f3(0.f, 0.f, 46.f * X.zs);
    if (P.use_models) {
        /* real Valve worldmodel pose: airborne -> jump_stand_rifle, crouched -> idle_crouch_rifle (real
         * bent knees, so no z-squash), moving -> run_n_rifle phase at the 0.7333 s stride, else idle
         * (idle_pistol for pistols, idle_rifle for rifles) */
        const bool pistol = is_pistol_id(p.weapon_id);
        const bool knife = is_knife_or_util(p.weapon_id);
        int pose;
        float pose_pitch = 0.f;
        const float speed = hypotf(p.vel[0], p.vel[1]);
        if (dead_body) pose = CS2_POSE_DEATH;
        else if (!(p.flags & CS2_FL_ONGROUND)) pose = CS2_POSE_JUMP;
        else if (p.duck_amount > 0.45f) {
            if (p.pitch < -18.f) { pose = CS2_POSE_CROUCH_UP; pose_pitch = -40.f; }
            else if (p.pitch > 18.f) { pose = CS2_POSE_CROUCH_DOWN; pose_pitch = 40.f; }
            else pose = CS2_POSE_CROUCH;
        } else if (speed > 25.f) {
            const float vf = p.vel[0] * X.cy + p.vel[1] * X.sy;
            const float vr = p.vel[0] * X.sy - p.vel[1] * X.cy;
            float phase = p.anim_phase;
            if (phase == 0.f) phase = fmodf((float)env->tick * CS2_DT / kStridePeriod + (float)j * 0.17f, 1.0f);
            const int k12 = min(CS2_RUN_N_FRAMES - 1, (int)(phase * (float)CS2_RUN_N_FRAMES));
            const int k6 = min(CS2_RUN_SIDE_FRAMES - 1, (int)(phase * (float)CS2_RUN_SIDE_FRAMES));
            if (knife) pose = CS2_POSE_RUN_KNIFE0 + k6;
            else if (fabsf(vf) >= fabsf(vr)) pose = vf >= 0.f ? CS2_POSE_RUN_N0 + k12 : CS2_POSE_RUN_S0 + k6;
            else pose = vr >= 0.f ? CS2_POSE_RUN_E0 + k6 : CS2_POSE_RUN_W0 + k6;
        } else if (knife) {
            pose = CS2_POSE_IDLE_KNIFE;
        } else if (pistol) {
            if (p.pitch < -18.f) { pose = CS2_POSE_IDLE_PISTOL_UP; pose_pitch = -40.f; }
            else if (p.pitch > 18.f) { pose = CS2_POSE_IDLE_PISTOL_DOWN; pose_pitch = 40.f; }
            else pose = CS2_POSE_IDLE_PISTOL;
        } else {
            if (p.pitch < -18.f) { pose = CS2_POSE_IDLE_RIFLE_UP; pose_pitch = -40.f; }
            else if (p.pitch > 18.f) { pose = CS2_POSE_IDLE_RIFLE_DOWN; pose_pitch = 40.f; }
            else pose = CS2_POSE_IDLE_RIFLE;
        }
        int body = cs2_char_slot(p.team, pose);
        if (c_models[body].ok) X.body = body;
        X.zs = 1.f;
        int w = (p.weapon_id == CS2_WPN_KNIFE && p.knife_def_id >= 500)
                ? cosmetic_knife_slot((int)p.knife_def_id) : weapon_slot(p.weapon_id, p.team);
        if (w < 0) w = weapon_slot(p.weapon_id, p.team);
        if (w >= 0 && c_models[w].ok && !dead_body) X.wpn = w;
        if (!dead_body && p.back_weapon_id > 0 && p.back_weapon_id != p.weapon_id) {
            int bw = weapon_slot(p.back_weapon_id, p.team);
            if (bw >= 0 && c_models[bw].ok) {
                X.back_wpn = bw;
                auto yawv = [&](float3 v) { return f3(X.cy * v.x - X.sy * v.y, X.sy * v.x + X.cy * v.y, v.z); };
                float bz = (p.duck_amount > 0.45f) ? 34.f : 48.f;
                X.bw_org = X.pos + yawv(f3(-7.4f, -3.5f, bz));
                X.bw_f = normalize(yawv(f3(0.06f, 0.16f, 0.985f)));
                X.bw_l = normalize(yawv(f3(-0.99f, 0.10f, 0.04f)));
                X.bw_u = normalize(cross(X.bw_f, X.bw_l));
                X.bw_l = cross(X.bw_u, X.bw_f);
            }
        }
        if (dead_body) X.muzzle = 0.f;
        auto yawv = [&](float3 v) { return f3(X.cy * v.x - X.sy * v.y, X.sy * v.x + X.cy * v.y, v.z); };
        const int sk_idx = (int)blockIdx.z * CS2_MAX_PLAYERS + j;
        if (!dead_body && P.skel_active && P.skel_pout && P.skel_pout[sk_idx].valid) {
            X.skel_slot = sk_idx;
            const cs2_skel::SkelPlayerOut& po = P.skel_pout[sk_idx];
            X.w_org = X.pos + yawv(f3(po.w_org[0], po.w_org[1], po.w_org[2]));
            X.w_f   = normalize(yawv(f3(po.w_f[0], po.w_f[1], po.w_f[2])));
            X.w_l   = normalize(yawv(f3(po.w_l[0], po.w_l[1], po.w_l[2])));
            X.w_u   = normalize(yawv(f3(po.w_u[0], po.w_u[1], po.w_u[2])));
            if (X.back_wpn >= 0) {
                X.bw_org = X.pos + yawv(f3(po.bw_org[0], po.bw_org[1], po.bw_org[2]));
            }
        } else if (X.body >= 0) {   /* weapon locked to bone-skinned upper-body pose + fine residual aim pitch */
            const ModelRef& B = c_models[X.body];
            X.w_org = X.pos + yawv(B.a_pos);
            float3 wf0 = yawv(B.a_fwd), wl0 = yawv(B.a_left), wu0 = yawv(B.a_up);
            float rem = p.pitch - pose_pitch;
            if (!dead_body && fabsf(rem) > 0.5f) {
                float pr = -rem * (3.14159265f / 180.f) * 0.65f;
                float sp, cp; sincosf(pr, &sp, &cp);
                X.w_f = wf0 * cp + wu0 * sp;
                X.w_u = wu0 * cp - wf0 * sp;
                X.w_l = wl0;
            } else {
                X.w_f = wf0; X.w_l = wl0; X.w_u = wu0;
            }
        }
        float3 lo = f3(1e30f, 1e30f, 1e30f), hi = -lo;
        if (X.skel_slot >= 0) {
            const cs2_skel::SkelPlayerOut& po = P.skel_pout[X.skel_slot];
            for (int k = 0; k < 8; ++k) {
                float3 q = f3((k & 1) ? po.bmax[0] : po.bmin[0], (k & 2) ? po.bmax[1] : po.bmin[1], (k & 4) ? po.bmax[2] : po.bmin[2]);
                float3 w3 = X.pos + f3(X.cy * q.x - X.sy * q.y, X.sy * q.x + X.cy * q.y, q.z);
                lo = fmin3(lo, w3); hi = fmax3(hi, w3);
            }
        } else if (X.body >= 0) {
            const ModelRef& M = c_models[X.body];
            for (int k = 0; k < 8; ++k) {
                float3 q = f3((k & 1) ? M.bmax.x : M.bmin.x, (k & 2) ? M.bmax.y : M.bmin.y, (k & 4) ? M.bmax.z : M.bmin.z);
                float3 w3 = X.pos + f3(X.cy * q.x - X.sy * q.y, X.sy * q.x + X.cy * q.y, q.z * X.zs);
                lo = fmin3(lo, w3); hi = fmax3(hi, w3);
            }
        }
        if (X.wpn >= 0) {
            const ModelRef& M = c_models[X.wpn];
            for (int k = 0; k < 8; ++k) {
                float3 q = f3((k & 1) ? M.bmax.x : M.bmin.x, (k & 2) ? M.bmax.y : M.bmin.y, (k & 4) ? M.bmax.z : M.bmin.z);
                float3 w3 = X.w_org + X.w_f * q.x + X.w_l * q.y + X.w_u * q.z;
                lo = fmin3(lo, w3); hi = fmax3(hi, w3);
            }
        }
        if (X.back_wpn >= 0) {
            const ModelRef& M = c_models[X.back_wpn];
            for (int k = 0; k < 8; ++k) {
                float3 q = f3((k & 1) ? M.bmax.x : M.bmin.x, (k & 2) ? M.bmax.y : M.bmin.y, (k & 4) ? M.bmax.z : M.bmin.z);
                float3 w3 = X.bw_org + X.bw_f * q.x + X.bw_l * q.y + X.bw_u * q.z;
                lo = fmin3(lo, w3); hi = fmax3(hi, w3);
            }
        }
        if (X.body < 0 && X.wpn < 0) return;
        X.bmin = lo - f3(0.5f, 0.5f, 0.5f); X.bmax = hi + f3(0.5f, 0.5f, 0.5f);
    } else {
        const float r = 38.f;
        X.bmin = X.pos + f3(-r, -r, -1.f);
        X.bmax = X.pos + f3(r, r, 74.f * X.zs);
    }
    X.valid = 1;
}

/* conservative block-vs-projected-AABB overlap */
__device__ bool aabb_on_block(const RenderParams& P, const Camera& C, float3 lo, float3 hi, int bx0, int by0, int bx1, int by1) {
    float x0 = 1e30f, y0 = 1e30f, x1 = -1e30f, y1 = -1e30f;
    for (int k = 0; k < 8; ++k) {
        float3 q = f3((k & 1) ? hi.x : lo.x, (k & 2) ? hi.y : lo.y, (k & 4) ? hi.z : lo.z) - C.eye;
        float z = dot(q, C.fwd);
        if (z < 1.f) return true;   /* straddles the eye plane: keep */
        float sx = dot(q, C.right) / z, sy = dot(q, C.up) / z;
        float px = (sx / C.tx * 0.5f + 0.5f) * P.W, py = (0.5f - sy / C.ty * 0.5f) * P.H;
        x0 = fminf(x0, px); x1 = fmaxf(x1, px); y0 = fminf(y0, py); y1 = fmaxf(y1, py);
    }
    return x1 >= bx0 - 1 && x0 <= bx1 + 1 && y1 >= by0 - 1 && y0 <= by1 + 1;
}

__device__ void setup_volumes(const CS2EnvState* env, Volumes& V) {
    V.n_smoke = V.n_fire = V.n_gren = V.n_hole = V.n_dyn = V.n_gnd = 0;
    if (!env) return;
    for (int i = 0; i < CS2_MAX_SMOKES; ++i) {
        const CS2SmokeCloud& s = env->smokes[i];
        if (!s.active || s.radius <= 0.f || s.ttl <= 0.f) continue;
        float age = fmaxf(s.max_ttl - s.ttl, 0.f);
        float bloom = smooth01(age * 2.f);                   /* 0.5 s bloom */
        float fade = smooth01(s.ttl * 0.5f);                 /* last 2 s fade */
        V.smoke[V.n_smoke] = make_float4(s.pos[0], s.pos[1], s.pos[2], s.radius * (0.45f + 0.55f * bloom));
        V.smoke_dens[V.n_smoke] = (0.25f + 0.75f * bloom) * fade;
        ++V.n_smoke;
    }
    for (int i = 0; i < CS2_MAX_FIRES; ++i) {
        const CS2FireZone& f = env->fires[i];
        if (!f.active || f.radius <= 0.f || f.ttl <= 0.f) continue;
        V.fire[V.n_fire] = make_float4(f.pos[0], f.pos[1], f.pos[2], f.radius);
        V.fire_int[V.n_fire] = smooth01(f.ttl * 0.7f);       /* dies down over the last ~1.4 s */
        ++V.n_fire;
    }
    for (int i = 0; i < CS2_MAX_GRENADES; ++i) {
        const CS2Grenade& g = env->grenades[i];
        if (!g.active || g.type == CS2_GREN_NONE) continue;
        V.gren[V.n_gren] = make_float4(g.pos[0], g.pos[1], g.pos[2], (float)g.type);
        float3 v = ld3(g.vel);
        V.gren_axis[V.n_gren] = dot(v, v) > 1.f ? normalize(v) : f3(0.f, 0.f, 1.f);
        ++V.n_gren;
    }
    for (int i = 0; i < CS2_MAX_SMOKE_HOLES; ++i) {
        const CS2SmokeHole& h = env->smoke_holes[i];
        if (!h.active || h.ttl <= 0.f || h.radius <= 0.f) continue;
        float fade = clamp01(h.ttl * 3.0f);
        V.hole_p0[V.n_hole] = make_float4(h.p0[0], h.p0[1], h.p0[2], h.radius * h.radius);
        V.hole_p1[V.n_hole] = make_float4(h.p1[0], h.p1[1], h.p1[2], fade);
        ++V.n_hole;
    }
    for (int i = 0; i < CS2_MAX_DYN_ENTS; ++i) {
        const CS2DynEntity& e = env->dyn_ents[i];
        if (!e.active || e.broken || e.type == CS2_DYN_NONE) continue;
        DynVis& dv = V.dyn[V.n_dyn++];
        dv.pivot = ld3(e.pivot);
        dv.lmin = ld3(e.local_min);
        dv.lmax = ld3(e.local_max);
        float yr = e.cur_yaw * 0.017453292f;
        sincosf(yr, &dv.sy, &dv.cy);
        dv.type = (int)e.type;
    }
    for (int i = 0; i < CS2_MAX_GROUND_ITEMS; ++i) {
        const CS2GroundItem& g = env->ground_items[i];
        if (!g.active) continue;
        int sl = weapon_slot(g.is_c4 ? CS2_WPN_C4 : (int)g.weapon_id, 1);
        if (sl < 0 || !c_models[sl].ok) continue;
        GroundVis& gv = V.gnd[V.n_gnd++];
        gv.pos = ld3(g.pos) + f3(0.f, 0.f, 2.5f);
        float yr = (float)i * 1.13f;
        sincosf(yr, &gv.sy, &gv.cy);
        gv.slot = sl;
    }
}

/* ------------------------------------------------------------------------------------------ */
/* Volumetrics                                                                                  */
/* ------------------------------------------------------------------------------------------ */

/* Front-to-back raymarch of one smoke cloud over [t0, t1]; returns in-scattered radiance, writes T. */
__device__ float3 march_smoke(const RenderParams& P, const Camera& C, const Volumes& V, float3 c, float R, float dens_scale, float3 o,
                              float3 d, float t0, float t1, float jitter, float& T) {
    float3 acc = f3(0.f, 0.f, 0.f);
    T = 1.f;
    const float dt = (t1 - t0) / kSmokeSteps;
    const float sigma = 0.05f * dens_scale;
    const float invR = 1.f / R;
    /* lighting: sun-facing top lit warm-white, shadowed underside cool grey-blue */
    const float3 lit_top = P.sun_rad * 0.30f + P.hemi_up * 0.55f + f3(0.06f, 0.06f, 0.06f);
    const float3 lit_bot = P.hemi_up * f3(0.42f, 0.46f, 0.54f) + f3(0.02f, 0.025f, 0.035f);
    for (int k = 0; k < kSmokeSteps; ++k) {
        float t = t0 + (k + jitter) * dt;
        float3 p = o + d * t;
        float3 q = (p - c) * invR;
        q.z *= 1.25f;                                         /* squat dome hugging the ground */
        float r = sqrtf(dot(q, q));
        if (r >= 1.15f) continue;
        float3 np = p * 0.022f + f3(0.f, 0.f, -C.time * 0.12f);
        float n = fbm3(np);
        float dens = clamp01((1.f - r) * 2.6f + (n - 0.5f) * 2.0f);
        for (int hi = 0; hi < V.n_hole && dens > 0.f; ++hi) {
            float3 hp0 = xyz(V.hole_p0[hi]), hp1 = xyz(V.hole_p1[hi]);
            float3 ab = hp1 - hp0;
            float ab2 = dot(ab, ab);
            float ht = ab2 > 1e-6f ? clamp01(dot(p - hp0, ab) / ab2) : 0.f;
            float3 hd = p - (hp0 + ab * ht);
            float dist2 = dot(hd, hd);
            float r2 = V.hole_p0[hi].w;
            if (dist2 < r2) {
                float edge = clamp01((dist2 / r2 - 0.55f) * (1.f / 0.45f));
                dens *= (1.f - V.hole_p1[hi].w) * (1.f - edge) + edge;
            }
        }
        if (dens <= 0.f) continue;
        float a = 1.f - __expf(-sigma * dens * dt);
        float sunward = clamp01(0.5f + 0.5f * dot(q * (1.f / fmaxf(r, 1e-3f)), P.sun_dir));
        float h = clamp01(0.5f + 0.6f * q.z);
        float lightness = clamp01(0.55f * sunward + 0.45f * h) * (0.7f + 0.3f * n);
        float3 col = lerp3(lit_bot, lit_top, lightness);
        acc = acc + col * (T * a);
        T *= 1.f - a;
        if (T < 0.01f) { T = 0.f; break; }
    }
    return acc;
}

/* Additive molotov fire glow over the ray segment inside the flame cylinder (z .. z+42). */
__device__ float3 march_fire(const Camera& C, float4 fz, float inten, float3 o, float3 d, float tmax, float jitter,
                             float& t_entry) {
    t_entry = kInf;
    const float3 c = xyz(fz);
    const float R = fz.w;
    float a = d.x * d.x + d.y * d.y;
    float ox = o.x - c.x, oy = o.y - c.y;
    float t0 = -kInf, t1 = kInf;
    if (a > 1e-8f) {
        float b = ox * d.x + oy * d.y, cc = ox * ox + oy * oy - R * R;
        float h = b * b - a * cc;
        if (h < 0.f) return f3(0.f, 0.f, 0.f);
        h = sqrtf(h);
        t0 = (-b - h) / a; t1 = (-b + h) / a;
    } else if (ox * ox + oy * oy > R * R) {
        return f3(0.f, 0.f, 0.f);
    }
    if (fabsf(d.z) > 1e-8f) {
        float za = (c.z - 4.f - o.z) / d.z, zb = (c.z + kFireHeight - o.z) / d.z;
        t0 = fmaxf(t0, fminf(za, zb)); t1 = fminf(t1, fmaxf(za, zb));
    } else if (o.z < c.z - 4.f || o.z > c.z + kFireHeight) {
        return f3(0.f, 0.f, 0.f);
    }
    t0 = fmaxf(t0, 0.f); t1 = fminf(t1, tmax);
    if (t1 <= t0) return f3(0.f, 0.f, 0.f);
    t_entry = t0;
    float3 acc = f3(0.f, 0.f, 0.f);
    const float dt = (t1 - t0) / kFireSteps;
    for (int k = 0; k < kFireSteps; ++k) {
        float3 p = o + d * (t0 + (k + jitter) * dt);
        float rx = p.x - c.x, ry = p.y - c.y;
        float rr = sqrtf(rx * rx + ry * ry) / R;
        float hz = clamp01((p.z - c.z) * (1.f / kFireHeight));
        float n = fbm3(f3(p.x * 0.05f, p.y * 0.05f, p.z * 0.035f - C.time * 2.6f));
        /* carpet of flame: full at the core/floor, tapering with height, broken into tongues by noise */
        float prof = fmaxf(1.f - rr * rr, 0.f) * __powf(1.f - hz, 1.2f);
        float dens = clamp01(prof * 1.6f + (n - 0.5f) * 2.4f - 0.25f);
        if (dens <= 0.f) continue;
        /* blackbody-ish ramp: deep red-orange tongues, orange body, yellow-white only in the hottest cores */
        float heat = clamp01(dens * 1.2f + (1.f - hz) * 0.15f - 0.2f);
        float3 col = heat < 0.6f ? lerp3(f3(1.0f, 0.12f, 0.01f), f3(1.0f, 0.38f, 0.04f), heat * (1.f / 0.6f))
                                 : lerp3(f3(1.0f, 0.38f, 0.04f), f3(1.0f, 0.75f, 0.35f), (heat - 0.6f) * 2.5f);
        acc = acc + col * (dens * dt * 0.03f);
    }
    return acc * inten;
}

__device__ __forceinline__ float3 grenade_albedo(int type) {
    switch (type) {
        case CS2_GREN_HE:      return f3(0.060f, 0.075f, 0.035f);   /* olive drab body */
        case CS2_GREN_FLASH:   return f3(0.300f, 0.310f, 0.320f);   /* bare aluminum */
        case CS2_GREN_SMOKE:   return f3(0.110f, 0.120f, 0.125f);   /* grey canister */
        case CS2_GREN_MOLOTOV: return f3(0.180f, 0.090f, 0.030f);   /* amber glass bottle */
    }
    return f3(0.1f, 0.1f, 0.1f);
}

/* ------------------------------------------------------------------------------------------ */
