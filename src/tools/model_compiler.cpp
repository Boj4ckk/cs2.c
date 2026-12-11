// cs2_bake_models: bake the shared character + weapon + viewmodel pack (.cs2mdl v4).
//
//   cs2_bake_models [<anims_dir>] [<weapons_dir>] [<out.cs2mdl>]
//     defaults: /scratch/cs2sim/assets/exported_v3/anims  /scratch/cs2sim/assets/exported_v2/weapons_models
//               /scratch/cs2sim/cache/cs2_models.cs2mdl
//
// Slots (see CS2ModelSlot in cs2_types.h, 222 total):
//   0..71  third-person characters (CT ctm_sas 0..35, T tm_phoenix 36..71) skinned with real Valve
//          worldmodel clips: 0 idle_rifle, 1..12 run_n_rifle (k/12 of the clip), 13..18 run_e_rifle,
//          19..24 run_w_rifle, 25..30 run_s_rifle (k/6 each), 31 idle_crouch_rifle, 32 jump_stand_rifle
//          @ 0.15 s, 33 idle_pistol, 34 run_n_pistol @ 0.25 dur, 35 fallen death pose (skinned idle_rifle
//          rotated -86 deg about body-local +Y: head toward -X, chest up, min z = 1 in).
//          attach_* = animated `wpn` bone frame.
//  72..77  weapons (glock, usps, deagle, ak47, m4a4, awp) body_hd in `weapon`-bone-local space
//          (inv(W_wpn[weapon]) applied in glTF space). Placing them by a body pose's attach frame equals
//          the Valve attachment M = W_char_anim[wpn] * inv(W_wpn[weapon]). attach_pos = muzzle (local).
//  78..221 first-person viewmodels cs2_vm_slot(team, weapon, frame), 12 frames: 0 idle_*, 1..8 reload_*
//          at (k + 0.5) / 8 of the clip, 9..10 draw_* at 0.22 / 0.62, 11 shoot1_* at 0.42 (AWP bolt) or
//          0.08. Gloved arms + sleeves skinned by the Valve viewmodel clip + the weapon skinned on the
//          clip's animated weapon skeleton (magazine/bolt motion included), one BVH, Source 2 eye space.
//          attach_pos = muzzle.
// Materials: albedo only. Every material has pbr_layer = -1 (roughness 0.85, metallic 0, normal_scale 1):
// character/weapon normal + metalness maps are not packed in this pass.
//
// Geometry: full glTF node + skin transform in double precision, then glTF Y-up meters -> Source 2
// Z-up inches (sx = gz/0.0254, sy = gx/0.0254, sz = gy/0.0254). Each model gets its own binned-SAH
// BVH2; node indices are local to node_offset and leaf primitive indices local to tri_offset. Albedo
// textures are resized in linear light to 512x512 RGBA8 sRGB layers.
#include "tools/vpk_common.h"

using namespace bk;

namespace {

bool ends_with(const std::string& s, const char* suf) {
    size_t n = strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}
std::string dirname_of(const std::string& p) {
    size_t k = p.rfind('/');
    return k == std::string::npos ? "." : p.substr(0, k);
}

struct CharDef { const char* name; const char* rel; int team; };
const CharDef kChars[2] = {{"ct_sas", "ctm_sas/ctm_sas.glb", 1}, {"t_phoenix", "tm_phoenix/tm_phoenix.glb", 0}};

struct WpnDef {
    const char* name;
    const char* rel;        // under weapons dir (v2 or v4)
    const char* char_root;  // weapon skeleton root inside the character GLB
    std::vector<const char*> mesh_sufs;
};
const WpnDef kWorldWpns[CS2_WORLD_WEAPONS] = {
    {"glock",         "glock18/weapon_pist_glock18.glb",                      "glock18",          {".body_hd"}},
    {"usps",          "usp_silencer/weapon_pist_usp_silencer.glb",            "hkp2000",          {".body_hd"}},
    {"deagle",        "deagle/weapon_pist_deagle.glb",                        "deagle",           {".body_hd"}},
    {"ak47",          "ak47/weapon_rif_ak47.glb",                             "ak47",             {".body_hd"}},
    {"m4a4",          "m4a4/weapon_rif_m4a4.glb",                             "m4a4",             {".body_hd"}},
    {"awp",           "awp/weapon_snip_awp.glb",                              "awp",              {".body_hd"}},
    {"m4a1s",         "m4a1_silencer/weapon_rif_m4a1_silencer.glb",           "m4a4",             {".body_hd"}},
    {"knife_ct",      "knife/knife_default_ct/weapon_knife_default_ct.glb",   "knife_default_ct", {".body_legacy"}},
    {"knife_t",       "knife/knife_default_t/weapon_knife_default_t.glb",     "knife_default_t",  {".body_legacy"}},
    {"hegrenade",     "grenade/hegrenade/weapon_hegrenade.glb",               "smokegrenade",     {".body"}},
    {"c4",            "c4/weapon_c4.glb",                                     "c4",               {".body_hd", ".c4_screen"}},
    {"galil",         "galilar/weapon_rif_galilar.glb",                       "ak47",             {".body_hd"}},
    {"famas",         "famas/weapon_rif_famas.glb",                           "m4a4",             {".body_hd"}},
    {"mp9",           "mp9/weapon_smg_mp9.glb",                               "m4a4",             {".body_hd"}},
    {"mac10",         "mac10/weapon_smg_mac10.glb",                           "glock18",          {".body_hd"}},
    {"fiveseven",     "fiveseven/weapon_pist_fiveseven.glb",                  "hkp2000",          {".body_hd"}},
    {"p250",          "p250/weapon_pist_p250.glb",                            "glock18",          {".body_hd"}},
    {"tec9",          "tec9/weapon_pist_tec9.glb",                            "glock18",          {".body_hd"}},
    {"ssg08",         "ssg08/weapon_snip_ssg08.glb",                          "awp",              {".body_hd"}},
    {"p2000",         "hkp2000/weapon_pist_hkp2000.glb",                      "hkp2000",          {".body_hd"}},
    {"elite",         "elite/weapon_pist_elite.glb",                          "glock18",          {".body_hd"}},
    {"cz75a",         "cz75a/weapon_pist_cz75a.glb",                          "glock18",          {".body_hd"}},
    {"revolver",      "revolver/weapon_pist_revolver.glb",                    "deagle",           {".body_hd"}},
    {"mp7",           "mp7/weapon_smg_mp7.glb",                               "m4a4",             {".body_hd"}},
    {"mp5sd",         "mp5sd/weapon_smg_mp5sd.glb",                           "m4a4",             {".body_hd"}},
    {"ump45",         "ump45/weapon_smg_ump45.glb",                           "m4a4",             {".body_hd"}},
    {"p90",           "p90/weapon_smg_p90.glb",                               "m4a4",             {".body_hd"}},
    {"bizon",         "bizon/weapon_smg_bizon.glb",                           "ak47",             {".body_hd"}},
    {"nova",          "nova/weapon_shot_nova.glb",                            "ak47",             {".body_hd"}},
    {"xm1014",        "xm1014/weapon_shot_xm1014.glb",                        "m4a4",             {".body_hd"}},
    {"mag7",          "mag7/weapon_shot_mag7.glb",                            "m4a4",             {".body_hd"}},
    {"sawedoff",      "sawedoff/weapon_shot_sawedoff.glb",                    "ak47",             {".body_hd"}},
    {"m249",          "m249/weapon_mach_m249.glb",                            "m4a4",             {".body_hd"}},
    {"negev",         "negev/weapon_mach_negev.glb",                          "m4a4",             {".body_hd"}},
    {"sg553",         "sg556/weapon_rif_sg556.glb",                           "ak47",             {".body_hd"}},
    {"aug",           "aug/weapon_rif_aug.glb",                               "m4a4",             {".body_hd"}},
    {"g3sg1",         "g3sg1/weapon_snip_g3sg1.glb",                          "awp",              {".body_hd"}},
    {"scar20",        "scar20/weapon_snip_scar20.glb",                        "awp",              {".body_hd"}},
    {"taser",         "taser/weapon_pist_taser.glb",                          "deagle",           {".body_hd"}},
    {"flashbang",     "grenade/flashbang/weapon_flashbang.glb",               "smokegrenade",     {".body"}},
    {"smokegrenade",  "grenade/smokegrenade/weapon_smokegrenade.glb",         "smokegrenade",     {".body"}},
    {"molotov",       "grenade/molotov/weapon_molotov.glb",                   "smokegrenade",     {".body"}},
    {"incgrenade",    "grenade/incendiary/weapon_incendiarygrenade.glb",      "smokegrenade",     {".body"}},
    {"decoy",           "grenade/decoy/weapon_decoy.glb",                       "smokegrenade",     {".body"}},
    {"knife_bayonet",   "knife/knife_bayonet/weapon_knife_bayonet.glb",         "knife_default_ct", {".body_legacy"}},
    {"knife_karambit",  "knife/knife_karambit/weapon_knife_karambit.glb",       "knife_default_ct", {".body_legacy"}},
    {"knife_m9",        "knife/knife_m9/weapon_knife_m9.glb",                   "knife_default_ct", {".body_legacy"}},
    {"knife_tactical",  "knife/knife_tactical/weapon_knife_tactical.glb",       "knife_default_ct", {".body_legacy"}},
    {"knife_butterfly", "knife/knife_butterfly/weapon_knife_butterfly.glb",     "knife_default_ct", {".body_legacy"}},
    {"knife_canis",     "knife/knife_canis/weapon_knife_canis.glb",             "knife_default_ct", {".body_legacy"}},
    {"knife_stiletto",  "knife/knife_stiletto/weapon_knife_stiletto.glb",       "knife_default_ct", {".body_legacy"}},
    {"knife_talon",     "knife/knife_talon/weapon_knife_talon.glb",             "knife_default_ct", {".body_legacy"}},
};
struct VmArmsDef { const char* name; const char* vm_dir_ct; const char* vm_suf_ct; const char* vm_dir_t; const char* vm_suf_t; bool has_reload_shoot; };
const VmArmsDef kVmArmsDefs[CS2_VM_ARMS_CLASSES] = {
    {"arms_glock",   "animation/anims/viewmodel/pistol/pistol_glock18",          "glock",  "animation/anims/viewmodel/pistol/pistol_glock18",          "glock",     true},
    {"arms_hkp",     "animation/anims/viewmodel/pistol/pistol_hkp2000",          "hkp",    "animation/anims/viewmodel/pistol/pistol_hkp2000",          "hkp",       true},
    {"arms_deagle",  "animation/anims/viewmodel/pistol/pistol_deagle",           "deagle", "animation/anims/viewmodel/pistol/pistol_deagle",           "deagle",    true},
    {"arms_ak",      "animation/anims/viewmodel/rifle/rifle_ak",                 "ak",     "animation/anims/viewmodel/rifle/rifle_ak",                 "ak",        true},
    {"arms_m4a4",    "animation/anims/viewmodel/rifle/rifle_m4a4",               "m4a4",   "animation/anims/viewmodel/rifle/rifle_m4a4",               "m4a4",      true},
    {"arms_awp",     "animation/anims/viewmodel/rifle/rifle_awp",                "awp",    "animation/anims/viewmodel/rifle/rifle_awp",                "awp",       true},
    {"arms_grenade", "animation/anims/viewmodel/grenade/grenade_smokegrenade",   "smoke",  "animation/anims/viewmodel/grenade/grenade_smokegrenade",   "smoke",     false},
    {"arms_knife",   "animation/anims/viewmodel/knife/_default_knife",           "knife",  "animation/anims/viewmodel/knife/knife_default_t",          "default_t", false},
};

struct VmDef {
    const char* name;
    int world_wpn_ct;       // index into kWorldWpns for CT
    int world_wpn_t;        // index into kWorldWpns for T
    const char* vm_dir_ct;
    const char* vm_suf_ct;
    const char* vm_dir_t;
    const char* vm_suf_t;
    bool has_reload_shoot;  // true for guns (0..6), false for knife/grenade/c4 (share idle BVH)
};
const VmDef kVmDefs[CS2_VM_WEAPONS] = {
    {"glock",   0, 0, "animation/anims/viewmodel/pistol/pistol_glock18", "glock", "animation/anims/viewmodel/pistol/pistol_glock18", "glock", true},
    {"usps",    1, 1, "animation/anims/viewmodel/pistol/pistol_hkp2000", "hkp",   "animation/anims/viewmodel/pistol/pistol_hkp2000", "hkp",   true},
    {"deagle",  2, 2, "animation/anims/viewmodel/pistol/pistol_deagle",  "deagle","animation/anims/viewmodel/pistol/pistol_deagle",  "deagle",true},
    {"ak47",    3, 3, "animation/anims/viewmodel/rifle/rifle_ak",        "ak",    "animation/anims/viewmodel/rifle/rifle_ak",        "ak",    true},
    {"m4a4",    4, 4, "animation/anims/viewmodel/rifle/rifle_m4a4",      "m4a4",  "animation/anims/viewmodel/rifle/rifle_m4a4",      "m4a4",  true},
    {"awp",     5, 5, "animation/anims/viewmodel/rifle/rifle_awp",       "awp",   "animation/anims/viewmodel/rifle/rifle_awp",       "awp",   true},
    {"m4a1s",   6, 6, "animation/anims/viewmodel/rifle/rifle_m4a4",      "m4a4",  "animation/anims/viewmodel/rifle/rifle_m4a4",      "m4a4",  true},
    {"knife",   7, 8, "animation/anims/viewmodel/knife/_default_knife",  "knife", "animation/anims/viewmodel/knife/knife_default_t", "default_t", false},
    {"grenade", 9, 9, "animation/anims/viewmodel/grenade/grenade_smokegrenade", "smoke", "animation/anims/viewmodel/grenade/grenade_smokegrenade", "smoke", false},
    {"c4",     10,10, "animation/anims/viewmodel/equipment/c4",          "c4",    "animation/anims/viewmodel/equipment/c4",          "c4",    false},
};
// Viewmodel frame f -> (clip prefix, fraction of the clip duration); AWP shoot1 uses 0.42 (bolt pull).
struct VmFrameDef { const char* clip; double frac; };
VmFrameDef vm_frame_def(int f, int w) {
    if (f == CS2_VM_IDLE) return {"idle", 0.0};
    if (f < CS2_VM_DRAW0) return {"reload", (f - CS2_VM_RELOAD0 + 0.5) / CS2_VM_RELOAD_FRAMES};
    if (f < CS2_VM_SHOOT) return {"draw", f == CS2_VM_DRAW0 ? 0.22 : 0.62};
    return {"shoot1", w == 5 ? 0.42 : 0.08};
}

struct PoseDef { const char* clip; double t_abs; double frac; int kind; double pitch_deg; };  // kind: 0=rifle, 1=pistol, 2=knife
const char* kRifle = "animation/anims/world/rifle/_default_rifle/";
const char* kPistol = "animation/anims/world/pistol/_default_pistol/";
const char* kKnife = "animation/anims/world/knife/_default_knife/";
PoseDef pose_def(int p) {
    if (p == CS2_POSE_IDLE_RIFLE || p == CS2_POSE_DEATH) return {"idle_rifle", 0.0, 0.0, 0, 0.0};
    if (p < CS2_POSE_RUN_E0) return {"run_n_rifle", 0.0, (double)(p - CS2_POSE_RUN_N0) / CS2_RUN_N_FRAMES, 0, 0.0};
    if (p < CS2_POSE_RUN_W0) return {"run_e_rifle", 0.0, (double)(p - CS2_POSE_RUN_E0) / CS2_RUN_SIDE_FRAMES, 0, 0.0};
    if (p < CS2_POSE_RUN_S0) return {"run_w_rifle", 0.0, (double)(p - CS2_POSE_RUN_W0) / CS2_RUN_SIDE_FRAMES, 0, 0.0};
    if (p < CS2_POSE_CROUCH) return {"run_s_rifle", 0.0, (double)(p - CS2_POSE_RUN_S0) / CS2_RUN_SIDE_FRAMES, 0, 0.0};
    if (p == CS2_POSE_CROUCH) return {"idle_crouch_rifle", 0.0, 0.0, 0, 0.0};
    if (p == CS2_POSE_JUMP) return {"jump_stand_rifle", 0.15, 0.0, 0, 0.0};
    if (p == CS2_POSE_IDLE_PISTOL) return {"idle_pistol", 0.0, 0.0, 1, 0.0};
    if (p == CS2_POSE_RUN_PISTOL) return {"run_n_pistol", 0.0, 0.25, 1, 0.0};
    if (p == CS2_POSE_IDLE_KNIFE) return {"idle_knife", 0.0, 0.0, 2, 0.0};
    if (p == CS2_POSE_IDLE_RIFLE_UP) return {"idle_rifle", 0.0, 0.0, 0, -40.0};
    if (p == CS2_POSE_IDLE_RIFLE_DOWN) return {"idle_rifle", 0.0, 0.0, 0, 40.0};
    if (p == CS2_POSE_CROUCH_UP) return {"idle_crouch_rifle", 0.0, 0.0, 0, -40.0};
    if (p == CS2_POSE_CROUCH_DOWN) return {"idle_crouch_rifle", 0.0, 0.0, 0, 40.0};
    if (p == CS2_POSE_IDLE_PISTOL_UP) return {"idle_pistol", 0.0, 0.0, 1, -40.0};
    if (p == CS2_POSE_IDLE_PISTOL_DOWN) return {"idle_pistol", 0.0, 0.0, 1, 40.0};
    return {"run_n_knife", 0.0, (double)(p - CS2_POSE_RUN_KNIFE0) / CS2_RUN_KNIFE_FRAMES, 2, 0.0};
}
// Bone-driven upper-body aim pitch in glTF world space (+X = Source +Y left, +Y = Source +Z up, +Z = Source +X fwd).
// Rotates spine_1 -> spine_2 -> spine_3 sequentially about glTF +X, and applies the exact composite spine matrix
// to wpnPivot so wpn stays 100% locked to hand_R, plus a subtle extra head tilt on neck_0.
void apply_aim_pitch(Glb& g, double pitch_deg) {
    if (std::fabs(pitch_deg) < 1e-3) return;
    const auto& nodes = g.json["nodes"];
    auto rot_x_about = [](const double p[3], double ang_rad) -> M4 {
        double c = std::cos(ang_rad), s = std::sin(ang_rad);
        M4 R = M4::identity();
        R.m[5] = c;  R.m[9]  = -s;
        R.m[6] = s;  R.m[10] =  c;
        M4 T = M4::identity(), Ti = M4::identity();
        for (int j = 0; j < 3; ++j) { T.m[12 + j] = p[j]; Ti.m[12 + j] = -p[j]; }
        return mul(T, mul(R, Ti));
    };
    auto apply_subtree = [&](int64_t root, const M4& X) {
        if (root < 0) return;
        std::vector<int64_t> st{root};
        while (!st.empty()) {
            int64_t n = st.back(); st.pop_back();
            g.world[(size_t)n] = mul(X, g.world[(size_t)n]);
            for (const auto& ch : nodes[(size_t)n]["children"].arr) st.push_back(ch.as_int());
        }
    };
    const double rad = pitch_deg * M_PI / 180.0;
    const char* spines[3] = {"spine_1", "spine_2", "spine_3"};
    const double wts[3] = {0.34, 0.33, 0.33};
    M4 X_total = M4::identity();
    for (int i = 0; i < 3; ++i) {
        int64_t bn = find_node(g, spines[i]);
        if (bn < 0) continue;
        const M4& W = g.world[(size_t)bn];
        double piv[3] = {W(0, 3), W(1, 3), W(2, 3)};
        M4 Xi = rot_x_about(piv, rad * wts[i]);
        apply_subtree(bn, Xi);
        X_total = mul(Xi, X_total);
    }
    int64_t wp = find_node(g, "wpnPivot");
    if (wp >= 0) apply_subtree(wp, X_total);
    int64_t nk = find_node(g, "neck_0");
    if (nk >= 0) {
        const M4& W = g.world[(size_t)nk];
        double piv[3] = {W(0, 3), W(1, 3), W(2, 3)};
        apply_subtree(nk, rot_x_about(piv, rad * 0.15));
    }
}
// Death pose: keep the skinned idle_rifle body, but swing each arm chain (arm_upper_* and everything under
// it) rigidly about its shoulder so shoulder->hand points down along the body (slightly outward), and each
// leg chain about its hip so hip->ankle points straight down (closes the idle stance's 30 in foot split).
// Once the figure is laid on its back the limbs lie along the torso instead of sticking up. Operates on
// world[] in glTF space (Y up, Source +Y left = glTF +X); elbow/knee bends are preserved.
void relax_limbs(Glb& g) {
    const auto& nodes = g.json["nodes"];
    struct Side { const char* upper; const char* hand; double out_x; };
    for (const Side& sd : {Side{"arm_upper_L", "hand_L", 0.25}, Side{"arm_upper_R", "hand_R", -0.25},
                           Side{"leg_upper_L", "ankle_L", 0.06}, Side{"leg_upper_R", "ankle_R", -0.06}}) {
        const int64_t u = find_node(g, sd.upper), h = find_node(g, sd.hand);
        if (u < 0 || h < 0) die("relax_limbs: %s/%s missing", sd.upper, sd.hand);
        const M4& Wu = g.world[(size_t)u];
        const double s[3] = {Wu(0, 3), Wu(1, 3), Wu(2, 3)};
        const M4& Wh = g.world[(size_t)h];
        double v[3] = {Wh(0, 3) - s[0], Wh(1, 3) - s[1], Wh(2, 3) - s[2]};
        double t[3] = {sd.out_x, -1.0, 0.0};
        auto nrm = [](double* a) { double l = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); for (int k = 0; k < 3; ++k) a[k] /= l; };
        nrm(v);
        nrm(t);
        // Rodrigues rotation taking v onto t
        double k[3] = {v[1] * t[2] - v[2] * t[1], v[2] * t[0] - v[0] * t[2], v[0] * t[1] - v[1] * t[0]};
        const double sn = std::sqrt(k[0] * k[0] + k[1] * k[1] + k[2] * k[2]), c = v[0] * t[0] + v[1] * t[1] + v[2] * t[2];
        if (sn < 1e-9) continue;
        for (double& x : k) x /= sn;
        M4 R = M4::identity();
        for (int r = 0; r < 3; ++r)
            for (int cc = 0; cc < 3; ++cc) {
                const double kx[3][3] = {{0, -k[2], k[1]}, {k[2], 0, -k[0]}, {-k[1], k[0], 0}};
                double kk = 0;
                for (int j = 0; j < 3; ++j) kk += kx[r][j] * kx[j][cc];
                R.m[cc * 4 + r] = (r == cc ? 1.0 : 0.0) + sn * kx[r][cc] + (1.0 - c) * kk;
            }
        M4 T = M4::identity(), Ti = M4::identity();
        for (int j = 0; j < 3; ++j) { T.m[12 + j] = s[j]; Ti.m[12 + j] = -s[j]; }
        const M4 X = mul(T, mul(R, Ti));
        std::vector<int64_t> st{u};
        while (!st.empty()) {
            int64_t n = st.back();
            st.pop_back();
            g.world[(size_t)n] = mul(X, g.world[(size_t)n]);
            for (const auto& ch : nodes[(size_t)n]["children"].arr) st.push_back(ch.as_int());
        }
    }
}

constexpr double kDeathRotDeg = -86.0;   // about body-local +Y (Source 2: +X fwd, +Y left, +Z up)
constexpr float kDeathMinZ = 1.0f;

// Pose signature for "frames differ" checks: vertex centroid + AABB (robust to tri-count changes).
struct Sig { double c[3]; float mn[3], mx[3]; };
Sig signature(const std::vector<Tri>& tris) {
    Sig s{};
    bvh::AABB b;
    size_t n = 0;
    for (auto& t : tris) for (auto& v : t.v) { for (int k = 0; k < 3; ++k) s.c[k] += v[k]; b.grow(v); ++n; }
    for (int k = 0; k < 3; ++k) { s.c[k] /= (double)std::max<size_t>(n, 1); s.mn[k] = b.mn[k]; s.mx[k] = b.mx[k]; }
    return s;
}
double sig_diff(const Sig& a, const Sig& b) {
    double d = 0;
    for (int k = 0; k < 3; ++k)
        d = std::max({d, std::fabs(a.c[k] - b.c[k]), (double)std::fabs(a.mn[k] - b.mn[k]), (double)std::fabs(a.mx[k] - b.mx[k])});
    return d;
}
constexpr double kSigMin = 0.02;   // in: frames "differ" when centroid or a box face moves at least this much

// Global material / texture tables shared by every source GLB.
struct Pack {
    std::vector<CS2BVHNode> nodes;
    std::vector<CS2TriGeom> tris;
    std::vector<CS2VisTriAttr> attrs;
    std::vector<CS2Material> materials;
    std::vector<TexImage> imgs;
    std::unordered_map<std::string, int> path_to_img;
    std::vector<std::string> pbr_paths;
    std::unordered_map<std::string, int> path_to_pbr;
    std::vector<std::string> mat_names;
};

struct Src {
    std::string tag, path, dir;
    Glb g;
    std::vector<int32_t> gmat;
    std::vector<M4> bind_world;
};

Src load_src(const std::string& tag, const std::string& path) {
    Src s;
    s.tag = tag;
    s.path = path;
    s.dir = dirname_of(path);
    s.g = load_glb(path);
    s.gmat.assign(s.g.json["materials"].size() + 1, -1);
    s.bind_world = s.g.world;
    return s;
}

int32_t mat_id(Pack& pk, Src& s, int64_t gm) {
    const auto& J = s.g.json;
    const size_t ngm = J["materials"].size();
    size_t k = gm < 0 ? ngm : (size_t)gm;
    if (s.gmat[k] >= 0) return s.gmat[k];
    CS2Material cm;
    memset(&cm, 0, sizeof cm);
    cm.base_color[0] = cm.base_color[1] = cm.base_color[2] = cm.base_color[3] = 1.0f;
    cm.uv_scale[0] = cm.uv_scale[1] = 1.0f;
    cm.tex_layer = -1;
    cm.tex_layer2 = -1;
    cm.pbr_layer = -1;
    cm.roughness = 0.80f;
    cm.metallic = 0.0f;
    cm.normal_scale = 1.0f;
    std::string nm = "(default)";
    if (gm >= 0) {
        const auto& mat = J["materials"][(size_t)gm];
        nm = mat["name"].as_str();
        const auto& bcf = mat["pbrMetallicRoughness"]["baseColorFactor"];
        if (bcf.size() == 4) for (int c = 0; c < 4; ++c) cm.base_color[c] = (float)bcf[(size_t)c].as_num();
        const std::string& am = mat["alphaMode"].as_str();
        if (am == "MASK") { cm.flags |= CS2_TRI_ALPHA_TEST; cm.alpha_cutoff = (float)mat["alphaCutoff"].as_num(0.5); }
        if (am == "BLEND") { cm.flags |= CS2_TRI_ALPHA_BLEND; cm.alpha_cutoff = (float)mat["alphaCutoff"].as_num(0.0); }
        const auto& bct = mat["pbrMetallicRoughness"]["baseColorTexture"];
        if (!bct.is_null()) {
            const auto& img = J["images"][(size_t)J["textures"][(size_t)bct["index"].as_int()]["source"].as_int()];
            std::string ip = s.dir + "/" + uri_decode(img["uri"].as_str());
            auto it = pk.path_to_img.find(ip);
            int ii;
            if (it == pk.path_to_img.end()) {
                ii = (int)pk.imgs.size();
                pk.path_to_img[ip] = ii;
                pk.imgs.push_back(TexImage{ip, false, 0, 0, 1.0f, {}});
            } else ii = it->second;
            cm.tex_layer = ii;  // provisional: image index, compacted after decoding
        }
        const auto& nt = mat["normalTexture"];
        if (!nt.is_null()) {
            const auto& img = J["images"][(size_t)J["textures"][(size_t)nt["index"].as_int()]["source"].as_int()];
            std::string np = s.dir + "/" + uri_decode(img["uri"].as_str());
            if (file_exists(np)) {
                auto it = pk.path_to_pbr.find(np);
                int pi;
                if (it == pk.path_to_pbr.end()) {
                    pi = (int)pk.pbr_paths.size();
                    pk.path_to_pbr[np] = pi;
                    pk.pbr_paths.push_back(np);
                } else pi = it->second;
                cm.pbr_layer = pi;
                cm.normal_scale = (float)nt["scale"].as_num(1.0);
            }
        }
        // Subtle metallic/roughness calibration for weapons vs character gear
        const bool is_char = (s.tag == "ct_sas" || s.tag == "t_phoenix");
        const auto& vm = mat["extras"]["vmat"];
        if (!is_char) {
            cm.roughness = 0.45f;
            cm.metallic = 0.30f;
            if (lower(nm).find("knife") != std::string::npos) { cm.roughness = 0.28f; cm.metallic = 0.65f; }
            else if (lower(nm).find("c4") != std::string::npos) { cm.roughness = 0.65f; cm.metallic = 0.15f; }
        } else {
            cm.roughness = 0.80f;
            cm.metallic = 0.0f;
        }
        if (vm["FloatParams"].has("g_flMetalness")) {
            cm.metallic = (float)vm["FloatParams"]["g_flMetalness"].as_num(cm.metallic);
        }
    }
    s.gmat[k] = (int32_t)pk.materials.size();
    pk.materials.push_back(cm);
    pk.mat_names.push_back(s.tag + ":" + nm);
    return s.gmat[k];
}

std::vector<PrimRef> collect_prims(Pack& pk, Src& s, const std::vector<const char*>& suffixes, std::string* kept) {
    const auto& J = s.g.json;
    std::vector<PrimRef> prims;
    for (size_t ni = 0; ni < J["nodes"].size(); ++ni) {
        const auto& node = J["nodes"][ni];
        if (!s.g.reachable[ni] || !node.has("mesh")) continue;
        const std::string& nn = node["name"].as_str();
        bool keep = false;
        for (const char* suf : suffixes) keep |= ends_with(nn, suf);
        if (!keep) continue;
        if (kept) *kept += " " + nn;
        const auto& mesh = J["meshes"][(size_t)node["mesh"].as_int()];
        for (size_t pi = 0; pi < mesh["primitives"].size(); ++pi) {
            const auto& pr = mesh["primitives"][pi];
            if (pr["mode"].as_int(4) != 4) continue;
            int64_t gm = pr["material"].as_int(-1);
            if (gm >= 0 && lower(J["materials"][(size_t)gm]["name"].as_str()).find("sticker_gaps") != std::string::npos) continue;
            int32_t mid = mat_id(pk, s, gm);
            uint32_t fl = 0;
            if (gm >= 0) {
                const auto& mat = J["materials"][(size_t)gm];
                if (mat["alphaMode"].as_str() == "MASK") fl |= CS2_TRI_ALPHA_TEST;
                if (mat["alphaMode"].as_str() == "BLEND") fl |= CS2_TRI_ALPHA_BLEND;
                if (mat["doubleSided"].type == mj::Value::Bool && mat["doubleSided"].b) fl |= CS2_TRI_DOUBLE_SIDED;
            }
            prims.push_back({(int64_t)ni, node["mesh"].as_int(), (int64_t)pi, (uint32_t)mid, fl});
        }
    }
    if (prims.empty()) die("%s: no mesh nodes matched", s.path.c_str());
    return prims;
}

int64_t need_node(const Glb& g, const char* name, const std::string& where) {
    int64_t n = find_node(g, name);
    if (n < 0) die("%s: node %s not found", where.c_str(), name);
    return n;
}
int64_t need_anim(const Glb& g, const std::string& name, const std::string& where) {
    int64_t a = find_animation(g, name);
    if (a < 0) die("%s: animation %s not found", where.c_str(), name.c_str());
    return a;
}
void node_src_pos(const Glb& g, int64_t n, float o[3]) {
    const M4& W = g.world[(size_t)n];
    double p[3] = {W(0, 3), W(1, 3), W(2, 3)};
    gltf_to_src_pos(p, o);
}
void mat_src_pos(const M4& W, float o[3]) {
    double p[3] = {W(0, 3), W(1, 3), W(2, 3)};
    gltf_to_src_pos(p, o);
}
float dist3(const float a[3], const float b[3]) {
    return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));
}
void frame_place(const CS2ModelDesc& d, const float l[3], float o[3]) {
    for (int k = 0; k < 3; ++k) o[k] = d.attach_pos[k] + d.attach_fwd[k] * l[0] + d.attach_left[k] * l[1] + d.attach_up[k] * l[2];
}

void add_model(Pack& pk, CS2ModelDesc& d, const std::vector<Tri>& tris, bvh::AABB* out_box) {
    bvh::AABB box;
    for (auto& t : tris) for (auto& v : t.v) box.grow(v);
    std::vector<CS2BVHNode> nodes;
    std::vector<uint32_t> order;
    bvh::Stats st;
    build_bvh(tris.size(), [&](size_t i, int c) { return tris[i].v[c]; }, nodes, order, st);
    for (int k = 0; k < 3; ++k) { d.bmin[k] = box.mn[k]; d.bmax[k] = box.mx[k]; }
    d.node_offset = (uint32_t)pk.nodes.size();
    d.num_nodes = (uint32_t)nodes.size();
    d.tri_offset = (uint32_t)pk.tris.size();
    d.num_tris = (uint32_t)tris.size();
    pk.nodes.insert(pk.nodes.end(), nodes.begin(), nodes.end());
    for (size_t i = 0; i < tris.size(); ++i) {
        const Tri& t = tris[order[i]];
        CS2TriGeom gg;
        CS2VisTriAttr a;
        memset(&gg, 0, sizeof gg);
        memset(&a, 0, sizeof a);
        for (int k = 0; k < 3; ++k) {
            gg.v0[k] = t.v[0][k];
            gg.e1[k] = t.v[1][k] - t.v[0][k];
            gg.e2[k] = t.v[2][k] - t.v[0][k];
            a.normal[k] = t.n[k];
        }
        a.mat_id = t.mat;
        memcpy(a.uv0, t.uv[0], 8);
        memcpy(a.uv1, t.uv[1], 8);
        memcpy(a.uv2, t.uv[2], 8);
        a.color_rgba8 = t.color;
        a.flags = t.flags;
        pk.tris.push_back(gg);
        pk.attrs.push_back(a);
    }
    if (out_box) *out_box = box;
}

void print_box(const char* pre, const bvh::AABB& b) {
    printf("%s[%7.2f %7.2f %7.2f]..[%7.2f %7.2f %7.2f]", pre, b.mn[0], b.mn[1], b.mn[2], b.mx[0], b.mx[1], b.mx[2]);
}

// Muzzle tip heuristic from weapon tris: max-X 3% slab, centered Y, upper 80% Z of that slab.
void tip_heuristic(const std::vector<Tri>& w, float o[3]) {
    bvh::AABB b;
    for (auto& t : w) for (auto& v : t.v) b.grow(v);
    bvh::AABB f;
    const float cut = b.mx[0] - 0.03f * (b.mx[0] - b.mn[0]);
    for (auto& t : w) for (auto& v : t.v) if (v[0] >= cut) f.grow(v);
    o[0] = b.mx[0];
    o[1] = 0.5f * (f.mn[1] + f.mx[1]);
    o[2] = f.mn[2] + 0.8f * (f.mx[2] - f.mn[2]);
}

}  // namespace

int main(int argc, char** argv) {
    tool_name() = "cs2_bake_models";
    if (argc > 4) {
        fprintf(stderr, "usage: %s [<anims_dir>] [<weapons_dir>] [<out.cs2mdl>]\n", argv[0]);
        return 2;
    }
    const std::string aroot = argc > 1 ? argv[1] : "/scratch/cs2sim/assets/exported_v4/anims";
    const std::string wroot = argc > 2 ? argv[2] : "/scratch/cs2sim/assets/exported_v5/weapons";
    const std::string w4root = "/scratch/cs2sim/assets/exported_v4/weapons";
    const std::string out_path = argc > 3 ? argv[3] : "/scratch/cs2sim/cache/cs2_models.cs2mdl";
    const double t_start = now_ms();
    printf("cs2_bake_models  (%d threads, .cs2mdl v%u, %d slots)\n", omp_get_max_threads(), CS2_MDL_VERSION, CS2_NUM_MODELS);

    CS2ModelPackHeader hdr;
    memset(&hdr, 0, sizeof hdr);
    hdr.magic = CS2_MDL_MAGIC;
    hdr.version = CS2_MDL_VERSION;
    hdr.num_models = CS2_NUM_MODELS;
    hdr.tex_size = CS2_TEX_SIZE;
    Pack pk;
    int fails = 0;
    auto check = [&](bool ok, const char* fmt, ...) {
        va_list ap;
        va_start(ap, fmt);
        printf("      [%s] ", ok ? "PASS" : "FAIL");
        vprintf(fmt, ap);
        printf("\n");
        va_end(ap);
        if (!ok) ++fails;
    };

    // ---- sources
    std::vector<Src> chars, wpns;
    for (const auto& c : kChars) chars.push_back(load_src(c.name, aroot + "/" + c.rel));
    for (const auto& w : kWorldWpns) {
        std::string p = wroot + "/" + w.rel;
        if (!file_exists(p)) p = w4root + "/" + w.rel;
        wpns.push_back(load_src(w.name, p));
    }
    std::vector<int64_t> wpn_bone(CS2_WORLD_WEAPONS);
    for (int w = 0; w < CS2_WORLD_WEAPONS; ++w) wpn_bone[w] = need_node(wpns[w].g, "weapon", wpns[w].path);

    // ---- third-person weapons in `weapon`-bone-local space
    std::vector<std::vector<Tri>> wlocal(CS2_WORLD_WEAPONS);
    for (int w = 0; w < CS2_WORLD_WEAPONS; ++w) {
        Src& s = wpns[w];
        std::string kept;
        std::vector<PrimRef> prims = collect_prims(pk, s, kWorldWpns[w].mesh_sufs, &kept);
        // raw `weapon`-bone-local inches (bone axes: +X barrel, +Z up), not permuted into Src2 axes
        const M4 inv_bone = mul(src_unpermute(), inv_affine(s.bind_world[(size_t)wpn_bone[w]]));
        wlocal[w] = extract_tris(s.g, prims, true, nullptr, &inv_bone);
        CS2ModelDesc& d = hdr.models[CS2_MDL_WPN_GLOCK + w];
        // muzzle in weapon-local: character GLB rest skeleton (muzzle relative to its weapon bone), else tip heuristic
        const Glb& cg = chars[0].g;
        int64_t croot = find_node(cg, kWorldWpns[w].char_root);
        int64_t cw = croot >= 0 ? find_node_under(cg, croot, "weapon") : -1;
        int64_t cm = croot >= 0 ? find_node_under(cg, croot, "muzzle") : -1;
        if (cw >= 0 && cm >= 0) {
            M4 ml = mul(inv_affine(chars[0].bind_world[(size_t)cw]), chars[0].bind_world[(size_t)cm]);
            for (int k = 0; k < 3; ++k) d.attach_pos[k] = (float)(ml.m[12 + k] * kInPerM);
        } else {
            tip_heuristic(wlocal[w], d.attach_pos);
        }
        d.attach_fwd[0] = 1; d.attach_left[1] = 1; d.attach_up[2] = 1;
        bvh::AABB box;
        add_model(pk, d, wlocal[w], &box);
        printf("  [%2d] %-9s %s:%s -> %zu tris\n", CS2_MDL_WPN_GLOCK + w, s.tag.c_str(), kWorldWpns[w].rel, kept.c_str(), wlocal[w].size());
        print_box("       weapon-local ", box);
        printf("  size %.2f x %.2f x %.2f in, attach (%.2f %.2f %.2f)\n", box.mx[0] - box.mn[0], box.mx[1] - box.mn[1],
               box.mx[2] - box.mn[2], d.attach_pos[0], d.attach_pos[1], d.attach_pos[2]);
    }

    // ---- third-person character poses
    for (int ci = 0; ci < 2; ++ci) {
        Src& s = chars[(size_t)ci];
        std::string kept;
        std::vector<PrimRef> prims = collect_prims(pk, s, {".thirdperson_body", ".thirdperson_default_gloves"}, &kept);
        const int64_t n_wpn = need_node(s.g, "wpn", s.path), n_hr = need_node(s.g, "hand_R", s.path),
                      n_hl = need_node(s.g, "hand_L", s.path), n_rm = need_node(s.g, "root_motion", s.path);
        float rm_rest[3];
        node_src_pos(s.g, n_rm, rm_rest);
        printf("  %s: %s, nodes wpn=%lld hand_R=%lld hand_L=%lld root_motion=%lld\n", s.tag.c_str(), kept.c_str(), (long long)n_wpn,
               (long long)n_hr, (long long)n_hl, (long long)n_rm);
        std::vector<Sig> psig(CS2_CHAR_POSES);
        for (int p = 0; p < CS2_CHAR_POSES; ++p) {
            const PoseDef pd = pose_def(p);
            const char* pdir = pd.kind == 2 ? kKnife : (pd.kind == 1 ? kPistol : kRifle);
            std::string clip = std::string(pdir) + pd.clip;
            int64_t ai = need_anim(s.g, clip, s.path);
            double dur = animation_duration(s.g, ai), t = pd.t_abs + pd.frac * dur;
            pose_animation(s.g, ai, t);
            if (p == CS2_POSE_DEATH) relax_limbs(s.g);
            if (std::fabs(pd.pitch_deg) > 1e-3) apply_aim_pitch(s.g, pd.pitch_deg);
            std::vector<Tri> tris = extract_tris(s.g, prims, true, nullptr);
            // cancel horizontal root motion so every pose stays centered on the player origin
            float rm[3];
            node_src_pos(s.g, n_rm, rm);
            const float dx = rm[0] - rm_rest[0], dy = rm[1] - rm_rest[1];
            for (auto& tr : tris) for (auto& v : tr.v) { v[0] -= dx; v[1] -= dy; }
            const int slot = cs2_char_slot(kChars[ci].team, p);
            CS2ModelDesc& d = hdr.models[slot];
            src_frame(s.g.world[(size_t)n_wpn], d.attach_pos, d.attach_fwd, d.attach_left, d.attach_up);
            d.attach_pos[0] -= dx; d.attach_pos[1] -= dy;
            float hr[3], hl[3];
            node_src_pos(s.g, n_hr, hr);
            node_src_pos(s.g, n_hl, hl);
            for (float* h : {hr, hl}) { h[0] -= dx; h[1] -= dy; }
            if (p == CS2_POSE_DEATH) {
                const double a = kDeathRotDeg * M_PI / 180.0, c = std::cos(a), sn = std::sin(a);
                auto rot = [&](float* v) {
                    const double x = v[0], z = v[2];
                    v[0] = (float)(x * c + z * sn);
                    v[2] = (float)(-x * sn + z * c);
                };
                float zmin = 1e30f;
                for (auto& tr : tris) {
                    for (auto& v : tr.v) { rot(v); zmin = std::min(zmin, v[2]); }
                    rot(tr.n);
                }
                const float lift = kDeathMinZ - zmin;
                for (auto& tr : tris) for (auto& v : tr.v) v[2] += lift;
                for (float* v : {d.attach_pos, hr, hl}) { rot(v); v[2] += lift; }
                for (float* v : {d.attach_fwd, d.attach_left, d.attach_up}) rot(v);
            }
            bvh::AABB box;
            add_model(pk, d, tris, &box);
            psig[(size_t)p] = signature(tris);
            printf("  [%2d] %-9s pose %2d %-18s t=%.3f/%.3f s: %6zu tris", slot, s.tag.c_str(), p, pd.clip, t, dur, tris.size());
            print_box(" ", box);
            printf(" root drift (%.2f %.2f)\n", dx, dy);
            if (p == CS2_POSE_DEATH) {
                const float ex = box.mx[0] - box.mn[0], ez = box.mx[2] - box.mn[2];
                check(std::fabs(box.mn[2] - kDeathMinZ) < 0.05f && ez < 30.f && ex > 55.f,
                      "%s death pose lies flat: min z %.3f (want 1.0+-0.05), z extent %.2f < 30, x extent %.2f > 55", s.tag.c_str(), box.mn[2],
                      ez, ex);
                continue;
            }
            check(box.mn[2] > -3.f && box.mn[2] < 12.f && box.mx[2] > 40.f && box.mx[2] < 80.f, "feet near z=0 (%.2f), top %.2f", box.mn[2],
                  box.mx[2]);

            // ---- numeric Valve attachment checks against guns (rifle/pistol poses)
            if (pd.kind == 2) continue;
            const bool pistol_pose = (pd.kind == 1);
            for (int w = 0; w < 7; ++w) {
                if ((w < 3) != pistol_pose) continue;
                if (p != CS2_POSE_IDLE_RIFLE && p != CS2_POSE_IDLE_PISTOL && p != CS2_POSE_CROUCH && p != CS2_POSE_RUN_PISTOL &&
                    p != CS2_POSE_IDLE_RIFLE_UP && p != CS2_POSE_IDLE_RIFLE_DOWN &&
                    !(w == 3 && (p == CS2_POSE_RUN_N0 || p == CS2_POSE_RUN_E0 || p == CS2_POSE_RUN_W0 || p == CS2_POSE_RUN_S0)))
                    continue;
                Src& ws = wpns[w];
                const M4 M_attach = mul(s.g.world[(size_t)n_wpn], inv_affine(ws.bind_world[(size_t)wpn_bone[w]]));
                int64_t ag = need_node(ws.g, "ag1_hand_r", ws.path);
                M4 ag_w = mul(M_attach, ws.bind_world[(size_t)ag]);
                float ag_s[3];
                mat_src_pos(ag_w, ag_s);
                ag_s[0] -= dx; ag_s[1] -= dy;
                float tipl[3] = {-1e30f, 0, 0}, tailw[3] = {1e30f, 0, 0};
                for (auto& tr : wlocal[w]) for (auto& v : tr.v) {
                    if (v[0] > tipl[0]) memcpy(tipl, v, sizeof tipl);
                    if (v[0] < tailw[0]) memcpy(tailw, v, sizeof tailw);
                }
                float tip[3], tail[3];
                frame_place(d, tipl, tip);
                frame_place(d, tailw, tail);
                double maxerr = 0;
                {
                    std::vector<PrimRef> wp = collect_prims(pk, ws, kWorldWpns[w].mesh_sufs, nullptr);
                    std::vector<Tri> direct = extract_tris(ws.g, wp, false, nullptr, &M_attach);
                    bvh::AABB a, b;
                    for (auto& tr : direct) for (auto& v : tr.v) a.grow(v);
                    for (auto& tr : wlocal[w])
                        for (auto& v : tr.v) {
                            float pl[3];
                            frame_place(d, v, pl);
                            pl[0] += dx; pl[1] += dy;
                            b.grow(pl);
                        }
                    for (int k = 0; k < 3; ++k)
                        maxerr = std::max({maxerr, (double)std::fabs(a.mn[k] - b.mn[k]), (double)std::fabs(a.mx[k] - b.mx[k])});
                }
                float dir[3] = {tip[0] - tail[0], tip[1] - tail[1], tip[2] - tail[2]};
                float L = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
                check(dist3(ag_s, hr) < 6.f && maxerr < 1e-3, "%s %s: ag1_hand_r within 6 in of hand_R (%.2f), frame err %.4f",
                      s.tag.c_str(), kWorldWpns[w].name, dist3(ag_s, hr), maxerr);
                const bool running = (p >= CS2_POSE_RUN_N0 && p < CS2_POSE_CROUCH) || p == CS2_POSE_RUN_PISTOL;
                if (std::fabs(pd.pitch_deg) > 1e-3) {
                    const bool ok_z = pd.pitch_deg < 0.0 ? (dir[2] / L > 0.45f) : (dir[2] / L < -0.45f);
                    check(ok_z, "%s %s pose %d (pitch %.0f): barrel tilts Z (fwd.z %.3f)", s.tag.c_str(), kWorldWpns[w].name, p, pd.pitch_deg, dir[2] / L);
                } else if (!running) {
                    check(dir[0] / L > 0.85f, "%s %s pose %d: barrel points +X (fwd.x %.3f)", s.tag.c_str(), kWorldWpns[w].name, p, dir[0] / L);
                }
            }
        }
        // ---- every run frame differs from its neighbours (and from idle)
        struct RunSet { const char* name; int first, n, idle_pose; };
        for (const RunSet& rs : {RunSet{"run_n", CS2_POSE_RUN_N0, CS2_RUN_N_FRAMES, CS2_POSE_IDLE_RIFLE},
                                 RunSet{"run_e", CS2_POSE_RUN_E0, CS2_RUN_SIDE_FRAMES, CS2_POSE_IDLE_RIFLE},
                                 RunSet{"run_w", CS2_POSE_RUN_W0, CS2_RUN_SIDE_FRAMES, CS2_POSE_IDLE_RIFLE},
                                 RunSet{"run_s", CS2_POSE_RUN_S0, CS2_RUN_SIDE_FRAMES, CS2_POSE_IDLE_RIFLE},
                                 RunSet{"run_knife", CS2_POSE_RUN_KNIFE0, CS2_RUN_KNIFE_FRAMES, CS2_POSE_IDLE_KNIFE}}) {
            double dmin = 1e30;
            for (int a = 0; a < rs.n; ++a)
                for (int b = a + 1; b < rs.n; ++b) dmin = std::min(dmin, sig_diff(psig[(size_t)(rs.first + a)], psig[(size_t)(rs.first + b)]));
            double didle = 1e30;
            for (int a = 0; a < rs.n; ++a) didle = std::min(didle, sig_diff(psig[(size_t)(rs.first + a)], psig[(size_t)rs.idle_pose]));
            check(dmin > kSigMin && didle > kSigMin, "%s %s: %d frames pairwise distinct (min diff %.3f in), all differ from idle (min %.3f in)",
                  s.tag.c_str(), rs.name, rs.n, dmin, didle);
        }
        check(sig_diff(psig[CS2_POSE_RUN_PISTOL], psig[CS2_POSE_IDLE_PISTOL]) > kSigMin, "%s run_n_pistol differs from idle_pistol (%.3f in)",
              s.tag.c_str(), sig_diff(psig[CS2_POSE_RUN_PISTOL], psig[CS2_POSE_IDLE_PISTOL]));
        pose_rest(s.g);
    }

    // ---- first-person viewmodels (arms + sleeves + weapon), Source 2 eye space
    for (int ci = 0; ci < 2; ++ci) {
        Src& s = chars[(size_t)ci];
        std::string kept;
        std::vector<PrimRef> arm_prims = collect_prims(pk, s, {".firstperson_default_gloves_arms", ".firstperson_sleeves"}, &kept);
        const int64_t n_wpn = need_node(s.g, "wpn", s.path);
        const int team = kChars[ci].team;
        printf("  %s viewmodel arms:%s\n", s.tag.c_str(), kept.c_str());
        for (int w = 0; w < CS2_VM_WEAPONS; ++w) {
            const VmDef& vd = kVmDefs[w];
            const int wi = team ? vd.world_wpn_ct : vd.world_wpn_t;
            const char* vm_dir = team ? vd.vm_dir_ct : vd.vm_dir_t;
            const char* vm_suf = team ? vd.vm_suf_ct : vd.vm_suf_t;
            Src& ws = wpns[(size_t)wi];
            std::vector<PrimRef> wprims = collect_prims(pk, ws, kWorldWpns[wi].mesh_sufs, nullptr);
            const int64_t croot = find_node(s.g, kWorldWpns[wi].char_root);
            const int64_t c_weapon = croot >= 0 ? find_node_under(s.g, croot, "weapon") : -1;
            const int64_t c_muzzle = croot >= 0 ? find_node_under(s.g, croot, "muzzle") : -1;
            // weapon GLB skin joints -> same-named bones of the character's animated weapon skeleton
            const auto& skin = ws.g.json["skins"][(size_t)0];
            std::vector<int64_t> jmap;
            for (const auto& jn : skin["joints"].arr) {
                int64_t c = croot >= 0 ? find_node_under(s.g, croot, ws.g.json["nodes"][(size_t)jn.as_int()]["name"].as_str()) : -1;
                jmap.push_back(c);
            }
            std::vector<Sig> vsig(CS2_VM_FRAMES);
            for (int st = 0; st < CS2_VM_FRAMES; ++st) {
                const bool is_draw = (st >= CS2_VM_DRAW0 && st < CS2_VM_SHOOT);
                if (!vd.has_reload_shoot && st != CS2_VM_IDLE && !is_draw) {
                    vsig[(size_t)st] = vsig[CS2_VM_IDLE];
                    continue;
                }
                const int slot = cs2_vm_slot(team, w, st);
                const VmFrameDef fd = vm_frame_def(st, w);
                const std::string clip = std::string(vm_dir) + "/" + fd.clip + "_" + vm_suf;
                int64_t ai = need_anim(s.g, clip, s.path);
                const double dur = animation_duration(s.g, ai);
                const double t = fd.frac * dur;
                pose_animation(s.g, ai, t);
                std::vector<Tri> tris = extract_tris(s.g, arm_prims, true, nullptr);
                const size_t n_arm = tris.size();
                const M4& Wwpn = s.g.world[(size_t)n_wpn];
                const M4 M_attach = mul(Wwpn, inv_affine(ws.bind_world[(size_t)wpn_bone[(size_t)wi]]));
                const M4 rel = c_weapon >= 0 ? mul(Wwpn, inv_affine(s.g.world[(size_t)c_weapon])) : M4::identity();
                const auto& J = ws.g.json["skins"][(size_t)0]["joints"];
                for (size_t j = 0; j < J.size(); ++j) {
                    size_t wn = (size_t)J[j].as_int();
                    ws.g.world[wn] = (c_weapon >= 0 && jmap[j] >= 0) ? mul(rel, s.g.world[(size_t)jmap[j]]) : mul(M_attach, ws.bind_world[wn]);
                }
                std::vector<Tri> wt = extract_tris(ws.g, wprims, true, nullptr);
                ws.g.world = ws.bind_world;
                const size_t n_w = wt.size();
                CS2ModelDesc& d = hdr.models[slot];
                float muz[3], tip[3];
                tip_heuristic(wt, tip);
                if (c_weapon >= 0 && c_muzzle >= 0) mat_src_pos(mul(rel, s.g.world[(size_t)c_muzzle]), muz);
                else memcpy(muz, tip, sizeof muz);
                memcpy(d.attach_pos, muz, sizeof muz);
                float org[3];
                src_frame(Wwpn, org, d.attach_fwd, d.attach_left, d.attach_up);
                float ag_s[3], hr_s[3];
                int64_t ag_node = find_node(ws.g, "ag1_hand_r");
                if (ag_node >= 0) mat_src_pos(mul(M_attach, ws.bind_world[(size_t)ag_node]), ag_s);
                node_src_pos(s.g, need_node(s.g, "hand_R", s.path), hr_s);
                bvh::AABB abox, wbox;
                for (auto& tr : tris) for (auto& v : tr.v) abox.grow(v);
                for (auto& tr : wt) for (auto& v : tr.v) wbox.grow(v);
                tris.insert(tris.end(), wt.begin(), wt.end());
                bvh::AABB box;
                add_model(pk, d, tris, &box);
                vsig[(size_t)st] = signature(tris);
                float bx[3];
                {
                    float l0[3] = {0, 0, 0}, l1[3] = {1, 0, 0}, a0[3], a1[3];
                    CS2ModelDesc tmp = d;
                    memcpy(tmp.attach_pos, org, sizeof org);
                    frame_place(tmp, l0, a0);
                    frame_place(tmp, l1, a1);
                    for (int k = 0; k < 3; ++k) bx[k] = a1[k] - a0[k];
                }
                char fname[16];
                snprintf(fname, sizeof fname, "%s%d", fd.clip, st);
                if (st == CS2_VM_IDLE || st == CS2_VM_DRAW0 || st == CS2_VM_SHOOT) {
                    printf("  [%3d] vm %-9s %-7s %-8s t=%.3f/%.3f: arms %zu + wpn %zu tris", slot, s.tag.c_str(), vd.name, fname, t, dur, n_arm, n_w);
                    print_box(" eye-AABB ", box);
                    printf("\n");
                }
                if (ag_node >= 0 && vd.has_reload_shoot)
                    check(dist3(ag_s, hr_s) < 6.f, "%s %s %s: ag1_hand_r within 6 in of hand_R (%.2f)", s.tag.c_str(), vd.name, fname, dist3(ag_s, hr_s));
                const float zcap = (st == CS2_VM_IDLE || st == CS2_VM_SHOOT) ? 12.f : 18.f;
                check(muz[0] > 0.f && box.mx[2] < zcap, "%s %s %s: attach in front (x %.2f), arms below eye+%.0f (z_max %.2f)", s.tag.c_str(),
                      vd.name, fname, muz[0], zcap, box.mx[2]);
                if (st == 0 && vd.has_reload_shoot) {
                    const float wy = 0.5f * (wbox.mn[1] + wbox.mx[1]);
                    check(wbox.mn[0] > 0.f && box.mx[2] < 2.f && wy < 0.f && bx[0] > 0.85f,
                          "%s %s idle: weapon in front (x_min %.2f), all below eye (z_max %.2f), weapon right of center (y_mid %.2f), barrel fwd.x %.3f",
                          s.tag.c_str(), vd.name, wbox.mn[0], box.mx[2], wy, bx[0]);
                }
            }
            if (vd.has_reload_shoot) {
                double r_idle = 1e30, r_pair = 1e30, d_idle = 1e30;
                for (int a = CS2_VM_RELOAD0; a < CS2_VM_DRAW0; ++a) {
                    r_idle = std::min(r_idle, sig_diff(vsig[(size_t)a], vsig[CS2_VM_IDLE]));
                    for (int b = a + 1; b < CS2_VM_DRAW0; ++b) r_pair = std::min(r_pair, sig_diff(vsig[(size_t)a], vsig[(size_t)b]));
                }
                for (int a = CS2_VM_DRAW0; a < CS2_VM_SHOOT; ++a) d_idle = std::min(d_idle, sig_diff(vsig[(size_t)a], vsig[CS2_VM_IDLE]));
                check(r_idle > kSigMin && r_pair > kSigMin && d_idle > kSigMin,
                      "%s %s: reload 1..8 differ from idle (min %.3f in) and pairwise (min %.3f in); draw 9..10 differ from idle (min %.3f in)",
                      s.tag.c_str(), vd.name, r_idle, r_pair, d_idle);
            } else {
                double d_idle = 1e30;
                for (int a = CS2_VM_DRAW0; a < CS2_VM_SHOOT; ++a) d_idle = std::min(d_idle, sig_diff(vsig[(size_t)a], vsig[CS2_VM_IDLE]));
                check(d_idle > kSigMin, "%s %s: draw 9..10 differ from idle (min %.3f in)", s.tag.c_str(), vd.name, d_idle);
            }
        }
        // ---- arms-only class viewmodel slots (gloved arms + sleeves + exact Wwpn frame in attach_*)
        for (int ac = 0; ac < CS2_VM_ARMS_CLASSES; ++ac) {
            const VmArmsDef& ad = kVmArmsDefs[ac];
            for (int st = 0; st < CS2_VM_FRAMES; ++st) {
                const bool is_draw = (st >= CS2_VM_DRAW0 && st < CS2_VM_SHOOT);
                if (!ad.has_reload_shoot && st != CS2_VM_IDLE && !is_draw) continue;
                const int slot = cs2_vm_arms_slot(team, ac, st);
                const VmFrameDef fd = vm_frame_def(st, ac == 5 ? 5 : 0);
                const char* ad_dir = team == 1 ? ad.vm_dir_ct : ad.vm_dir_t;
                const char* ad_suf = team == 1 ? ad.vm_suf_ct : ad.vm_suf_t;
                const std::string clip = std::string(ad_dir) + "/" + fd.clip + "_" + ad_suf;
                int64_t ai = need_anim(s.g, clip, s.path);
                const double dur = animation_duration(s.g, ai);
                const double t = fd.frac * dur;
                pose_animation(s.g, ai, t);
                std::vector<Tri> tris = extract_tris(s.g, arm_prims, true, nullptr);
                CS2ModelDesc& d = hdr.models[slot];
                const M4& Wwpn = s.g.world[(size_t)n_wpn];
                src_frame(Wwpn, d.attach_pos, d.attach_fwd, d.attach_left, d.attach_up);
                bvh::AABB box;
                add_model(pk, d, tris, &box);
                if (st == CS2_VM_IDLE) {
                    printf("  [%3d] vm-arms %-9s %-12s idle: %zu tris, wpn=(%.2f %.2f %.2f)\n",
                           slot, s.tag.c_str(), ad.name, tris.size(), d.attach_pos[0], d.attach_pos[1], d.attach_pos[2]);
                }
            }
        }
        pose_rest(s.g);
    }

    // ---- textures
    double t0 = now_ms();
    const int S = CS2_TEX_SIZE;
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < pk.imgs.size(); ++i) {
        TexImage& ti = pk.imgs[i];
        int w, h, c;
        uint8_t* px = stbi_load(ti.uri.c_str(), &w, &h, &c, 4);
        if (!px) continue;
        ti.src_w = w;
        ti.src_h = h;
        ti.rgba.resize((size_t)S * S * 4);
        resize_rgba(px, w, h, ti.rgba.data(), S);
        stbi_image_free(px);
        ti.ok = true;
    }
    std::vector<int> img_layer(pk.imgs.size(), -1);
    std::vector<uint8_t> texdata;
    for (size_t i = 0; i < pk.imgs.size(); ++i) {
        if (!pk.imgs[i].ok) die("cannot decode texture %s", pk.imgs[i].uri.c_str());
        img_layer[i] = (int)(texdata.size() / ((size_t)S * S * 4));
        texdata.insert(texdata.end(), pk.imgs[i].rgba.begin(), pk.imgs[i].rgba.end());
        printf("  tex layer %2d: %dx%d -> %dx%d  %s\n", img_layer[i], pk.imgs[i].src_w, pk.imgs[i].src_h, S, S, pk.imgs[i].uri.c_str());
    }
    for (auto& m : pk.materials)
        if (m.tex_layer >= 0) m.tex_layer = img_layer[(size_t)m.tex_layer];
    printf("  textures: %zu unique albedo PNGs -> %dx%d RGBA8 sRGB layers (%.0f ms)\n", pk.imgs.size(), S, S, now_ms() - t0);
    // ---- PBR normal textures (256x256 linear RGBA8: nx, ny, 255, 255)
    t0 = now_ms();
    const int PS = CS2_PBR_TEX_SIZE;
    std::vector<uint8_t> pbrdata(pk.pbr_paths.size() * (size_t)PS * PS * 4, 255);
    std::vector<uint8_t> pbr_ok(pk.pbr_paths.size(), 0);
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < pk.pbr_paths.size(); ++i) {
        uint8_t* dst = &pbrdata[i * (size_t)PS * PS * 4];
        std::vector<uint8_t> nrm((size_t)PS * PS * 4, 128);
        int w, h, c;
        uint8_t* px = stbi_load(pk.pbr_paths[i].c_str(), &w, &h, &c, 4);
        if (!px) continue;
        resize_raw4(px, w, h, nrm.data(), PS);
        stbi_image_free(px);
        for (size_t k = 0; k < (size_t)PS * PS; ++k) {
            dst[k * 4 + 0] = nrm[k * 4 + 0];
            dst[k * 4 + 1] = nrm[k * 4 + 1];
            dst[k * 4 + 2] = 255;
            dst[k * 4 + 3] = 255;
        }
        pbr_ok[i] = 1;
    }
    for (size_t i = 0; i < pk.pbr_paths.size(); ++i)
        if (!pbr_ok[i]) die("cannot decode normal texture %s", pk.pbr_paths[i].c_str());
    printf("  pbr normals: %zu unique normal PNGs -> %dx%d linear RGBA8 layers (%.1f MB, %.0f ms)\n",
           pk.pbr_paths.size(), PS, PS, pbrdata.size() / 1048576.0, now_ms() - t0);

    for (size_t m = 0; m < pk.materials.size(); ++m)
        printf("  material %2zu: tex %2d pbr %2d rough %.2f metal %.2f flags %u  %s\n",
               m, pk.materials[m].tex_layer, pk.materials[m].pbr_layer, pk.materials[m].roughness, pk.materials[m].metallic,
               pk.materials[m].flags, pk.mat_names[m].c_str());

    for (int s = 0; s < CS2_NUM_MODELS; ++s)
        if (!hdr.models[s].num_tris) die("slot %d empty", s);
    hdr.total_nodes = (uint32_t)pk.nodes.size();
    hdr.total_tris = (uint32_t)pk.tris.size();
    hdr.num_materials = (uint32_t)pk.materials.size();
    hdr.num_textures = (uint32_t)pk.imgs.size();
    hdr.num_pbr_textures = (uint32_t)pk.pbr_paths.size();
    hdr.pbr_tex_size = PS;
    if (fails) die("%d attachment/pose checks failed; not writing %s", fails, out_path.c_str());
    write_sections(out_path, hdr,
                   {{pk.nodes.data(), pk.nodes.size() * sizeof(CS2BVHNode), &hdr.off_nodes},
                    {pk.tris.data(), pk.tris.size() * sizeof(CS2TriGeom), &hdr.off_tris},
                    {pk.attrs.data(), pk.attrs.size() * sizeof(CS2VisTriAttr), &hdr.off_attrs},
                    {pk.materials.data(), pk.materials.size() * sizeof(CS2Material), &hdr.off_materials},
                    {texdata.data(), texdata.size(), &hdr.off_textures},
                    {pbrdata.data(), pbrdata.size(), &hdr.off_pbr_textures}});
    struct stat st;
    stat(out_path.c_str(), &st);
    printf("  wrote %s: %.1f MB (%u models, %u nodes, %u tris, %u materials, %u albedo + %u pbr textures), all checks PASS\n", out_path.c_str(),
           st.st_size / 1048576.0, hdr.num_models, hdr.total_nodes, hdr.total_tris, hdr.num_materials, hdr.num_textures, hdr.num_pbr_textures);
    printf("cs2_bake_models done in %.2f s\n", (now_ms() - t_start) / 1e3);
    return 0;
}
