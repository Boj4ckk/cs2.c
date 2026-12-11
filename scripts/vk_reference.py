#!/usr/bin/env python3
"""Native Headless Vulkan SPIR-V Renderer for CS2Sim (v2 — Full Video/Graphics/Skin Settings + Valve .vpost).

Hardware-rasterized Vulkan 1.4 pipeline on RTX PRO 6000 (GPU 1 or GPU 3 — NEVER GPU 2):
  1. Valve sky_ps.glsl HDR equirectangular sky pass (per-map sky_brightness_scale + yaw)
  2. Valve csgo_environment_ps.glsl world pass (hardware 2D texture arrays, Layer2 blend, PBR normal/
     roughness/metallic, Valve RGBA16F GI irradiance + RGBA8 shadows, per-map light_environment.brightness,
     up to 64 real Valve local lights light_omni2/light_rect/light_barn, per-map Valve fog)
  3. True continuous GPU vertex-shader Linear Blend Skinning (JOINTS_0/WEIGHTS_0 x continuous Valve
     bone TRS interpolation + continuous exact player.pitch spine/neck/wpn deformation)
  4. Rigid model pass: all 43 distinct Valve 3D weapons + 8 real Valve cosmetic knives (karambit,
     butterfly, m9, canis, tactical, stiletto, talon, bayonet) + holstered primary rifle & C4 slung
     across player backs via animated spine_2 bone + configurable paintkit/glove finishes + Hor+ viewmodel
  5. Real GPU Multi-Pass HDR Bloom (bright-extract 1/4 res -> H-blur -> V-blur using exact .vpost params)
  6. Real GPU Depth-Buffer SSAO (12-tap Vogel-disk contact occlusion grounding vehicles, crates, boots)
  7. Valve exact decompiled post_process_ps.glsl per-map tonemapper (A..W from .vpost_c) + exact
     per-map 32x32x32 3D Color Correction LUT (texture_3d<f32>) + r_fullscreen_gamma + sRGB OETF!
"""
import argparse, dataclasses, json, math, os, pathlib, struct, time
import numpy as np
from PIL import Image
import wgpu

IN_PER_M = 1.0 / 0.0254
CACHE_DIR = pathlib.Path("/scratch/cs2sim/cache")
PROFILES_PATH = pathlib.Path("/scratch/cs2sim/oracle/map_visual_profiles.json")
KNIFE_GLB_DIR = pathlib.Path("/scratch/cs2sim/assets/exported_v5/weapons/knife")

CS2_MAX_SPAWNS = 16
CS2_NUM_MODELS = 478
CS2_TRI_ALPHA_TEST = 1 << 0
CS2_TRI_DOUBLE_SIDED = 1 << 1
CS2_TRI_HAS_LM = 1 << 2
CS2_TRI_ALPHA_BLEND = 1 << 3
CS2_TRI_SKY3D = 1 << 4

COSMETIC_KNIFE_GLBS = {
    500: "knife_bayonet/weapon_knife_bayonet.glb",
    507: "knife_karambit/weapon_knife_karambit.glb",
    508: "knife_m9/weapon_knife_m9.glb",
    509: "knife_tactical/weapon_knife_tactical.glb",
    515: "knife_butterfly/weapon_knife_butterfly.glb",
    518: "knife_canis/weapon_knife_canis.glb",
    522: "knife_stiletto/weapon_knife_stiletto.glb",
    523: "knife_talon/weapon_knife_talon.glb",
}

# Paintkit / glove finish presets: (tint_a_rgb, tint_b_rgb, blend_strength, metallic_override, rough_override)
FINISH_PRESETS = {
    "default":         ((1.0, 1.0, 1.0), (1.0, 1.0, 1.0), 0.00, -1.0, -1.0),
    "fade":            ((0.92, 0.20, 0.55), (0.98, 0.72, 0.12), 0.85, 0.85, 0.18),
    "crimson_web":     ((0.68, 0.06, 0.06), (0.22, 0.02, 0.02), 0.82, 0.45, 0.35),
    "doppler_ruby":    ((0.85, 0.04, 0.12), (0.35, 0.01, 0.05), 0.88, 0.90, 0.15),
    "doppler_sapphire":((0.08, 0.22, 0.95), (0.02, 0.06, 0.40), 0.88, 0.90, 0.15),
    "tiger_tooth":     ((0.95, 0.72, 0.12), (0.45, 0.28, 0.04), 0.82, 0.85, 0.20),
    "vanilla":         ((0.78, 0.80, 0.84), (0.65, 0.68, 0.72), 0.40, 0.85, 0.25),
    "asiimov":         ((0.96, 0.42, 0.06), (0.95, 0.95, 0.95), 0.75, 0.15, 0.40),
    "redline":         ((0.12, 0.12, 0.13), (0.80, 0.08, 0.08), 0.75, 0.25, 0.42),
    "printstream":     ((0.94, 0.94, 0.96), (0.85, 0.88, 0.95), 0.78, 0.35, 0.25),
    "crimson_kimono":  ((0.72, 0.08, 0.08), (0.14, 0.14, 0.15), 0.72, 0.05, 0.75),
    "sport_vice":      ((0.95, 0.28, 0.68), (0.15, 0.78, 0.92), 0.75, 0.05, 0.70),
    "specialist_fade": ((0.85, 0.22, 0.52), (0.20, 0.55, 0.88), 0.70, 0.10, 0.72),
}

@dataclasses.dataclass
class VideoSettings:
    use_vpost_tonemap: bool = False  # False = Hable filmic + auto-exposure + 3D LUT; True = exact per-map .vpost A..W
    use_vpost_lut: bool = True
    lut_strength: float = 1.0
    bloom_scale: float = 1.0
    ssao_strength: float = 0.30
    ssao_radius: float = 16.0
    use_local_lights: bool = True
    use_vpost_fog: bool = True
    exposure: float = -1.0       # < 0 => auto from map .vpost profile
    gamma: float = 2.2           # CS2 r_fullscreen_gamma
    sun_scale: float = 1.0
    gi_scale: float = 1.0

@dataclasses.dataclass
class LoadoutSettings:
    viewmodel_fov: float = 68.0
    viewmodel_offset: tuple = (2.5, 0.0, -1.5)  # CS2 viewmodel_offset_x, y(fwd), z(up)
    knife_id: int = 0            # 0=default, 500/507/508/509/515/518/522/523
    knife_finish: str = "default"
    glove_finish: str = "default"
    weapon_finish: str = "default"
    draw_back_weapons: bool = True

class ClientCameraSmoother:
    """Port of Valve C_CSPlayerPawn::CalcView landing dip + stair step smoothing."""
    def __init__(self):
        self.prev_gnd = True
        self.prev_vz = 0.0
        self.prev_pz = None
        self.dip = 0.0
        self.dip_vel = 0.0
        self.step_lag = 0.0

    def update(self, pos_z: float, vel_z: float, duck_amount: float, grounded: bool, dt: float) -> float:
        base_ez = pos_z + 63.90625 * (1.0 - duck_amount) + 46.0 * duck_amount
        if grounded and not self.prev_gnd and self.prev_vz < -150.0:
            self.dip_vel -= abs(self.prev_vz) * 0.22
        if grounded and self.prev_gnd and self.prev_pz is not None:
            dpz = pos_z - self.prev_pz
            if 2.5 < abs(dpz) <= 18.5:
                self.step_lag -= dpz
        omega = 13.0
        acc = -omega * omega * self.dip - 2.0 * omega * self.dip_vel
        self.dip_vel += acc * dt
        self.dip = max(-9.0, min(0.0, self.dip + self.dip_vel * dt))
        self.step_lag *= math.exp(-dt * 12.0)
        self.prev_gnd = grounded
        self.prev_vz = vel_z
        self.prev_pz = pos_z
        return base_ez + self.dip + self.step_lag

def srgb_to_lin(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))

def parse_cs2map(path: pathlib.Path):
    buf = path.read_bytes()
    magic, ver = struct.unpack_from("<II", buf, 0)
    assert magic == 0x324D5343 and ver == 3, f"Bad .cs2map header: {hex(magic)} v{ver}"
    name = buf[8:40].split(b"\x00", 1)[0].decode("ascii", "ignore")
    floats = struct.unpack_from("<30f", buf, 40)
    wmin = np.array(floats[0:3], np.float32)
    wmax = np.array(floats[3:6], np.float32)
    sun_dir = np.array(floats[6:9], np.float32)
    sun_col = np.array(floats[9:12], np.float32)
    sky_top = np.array(floats[12:15], np.float32)
    sky_hor = np.array(floats[15:18], np.float32)
    num_ct, num_t = struct.unpack_from("<II", buf, 160)
    ct_spawns = np.frombuffer(buf, dtype=np.float32, count=CS2_MAX_SPAWNS * 4, offset=168).reshape(CS2_MAX_SPAWNS, 4)[:num_ct].copy()
    t_spawns = np.frombuffer(buf, dtype=np.float32, count=CS2_MAX_SPAWNS * 4, offset=168 + 256).reshape(CS2_MAX_SPAWNS, 4)[:num_t].copy()
    (n_pnodes, n_ptris, n_vnodes, n_vtris, n_mats, n_tex, tex_sz, lm_sz) = struct.unpack_from("<8I", buf, 680)
    (n_nav, nav_res) = struct.unpack_from("<2I", buf, 712)
    (n_pbr, pbr_sz, sky_w, sky_h, sky_yaw, pad_v3) = struct.unpack_from("<4IfI", buf, 748)
    offs = struct.unpack_from("<14Q", buf, 776)
    (off_pnodes, off_ptris, off_vnodes, off_vtris, off_vattrs, off_mats, off_tex,
     off_lm_irr, off_lm_shd, off_nav_a, off_nav_nh, off_nav_g, off_pbr, off_sky) = offs

    vtris = np.frombuffer(buf, dtype=np.float32, count=n_vtris * 12, offset=off_vtris).reshape(n_vtris, 12)
    vattrs_f = np.frombuffer(buf, dtype=np.float32, count=n_vtris * 20, offset=off_vattrs).reshape(n_vtris, 20)
    vattrs_u = np.frombuffer(buf, dtype=np.uint32, count=n_vtris * 20, offset=off_vattrs).reshape(n_vtris, 20)
    mats_f = np.frombuffer(buf, dtype=np.float32, count=n_mats * 16, offset=off_mats).reshape(n_mats, 16)
    mats_i = np.frombuffer(buf, dtype=np.int32, count=n_mats * 16, offset=off_mats).reshape(n_mats, 16)

    textures = np.frombuffer(buf, dtype=np.uint8, count=n_tex * tex_sz * tex_sz * 4, offset=off_tex).reshape(n_tex, tex_sz, tex_sz, 4).copy()
    pbr = (np.frombuffer(buf, dtype=np.uint8, count=n_pbr * pbr_sz * pbr_sz * 4, offset=off_pbr).reshape(n_pbr, pbr_sz, pbr_sz, 4).copy()
           if n_pbr > 0 else np.zeros((1, 4, 4, 4), dtype=np.uint8))
    lm_irr = (np.frombuffer(buf, dtype=np.uint16, count=lm_sz * lm_sz * 4, offset=off_lm_irr).reshape(lm_sz, lm_sz, 4).copy()
              if lm_sz > 0 else np.zeros((4, 4, 4), dtype=np.uint16))
    lm_shd = (np.frombuffer(buf, dtype=np.uint8, count=lm_sz * lm_sz * 4, offset=off_lm_shd).reshape(lm_sz, lm_sz, 4).copy()
              if lm_sz > 0 else np.zeros((4, 4, 4), dtype=np.uint8))
    sky = (np.frombuffer(buf, dtype=np.uint16, count=sky_w * sky_h * 4, offset=off_sky).reshape(sky_h, sky_w, 4).copy()
           if sky_w > 0 and sky_h > 0 else np.zeros((4, 4, 4), dtype=np.uint16))

    return dict(
        name=name, wmin=wmin, wmax=wmax, sun_dir=sun_dir, sun_col=sun_col,
        sky_top=sky_top, sky_hor=sky_hor, ct_spawns=ct_spawns, t_spawns=t_spawns,
        n_vtris=n_vtris, vtris=vtris.copy(), vattrs_f=vattrs_f.copy(), vattrs_u=vattrs_u.copy(),
        n_mats=n_mats, mats_f=mats_f.copy(), mats_i=mats_i.copy(),
        textures=textures, tex_sz=tex_sz, pbr=pbr, pbr_sz=pbr_sz,
        lm_irr=lm_irr, lm_shd=lm_shd, lm_sz=lm_sz,
        sky=sky, sky_w=sky_w, sky_h=sky_h, sky_yaw_deg=sky_yaw,
    )

def parse_cs2mdl(path: pathlib.Path):
    buf = path.read_bytes()
    magic, ver, n_mdl, tot_nodes, tot_tris, n_mats, n_tex, tex_sz = struct.unpack_from("<8I", buf, 0)
    assert magic == 0x32445343 and ver == 6 and n_mdl == CS2_NUM_MODELS, f"Bad .cs2mdl: {hex(magic)} v{ver} n={n_mdl}"
    desc_off = 32
    descs = []
    for i in range(n_mdl):
        o = desc_off + i * 96
        vals = struct.unpack_from("<6f4I12f2f", buf, o)
        descs.append(dict(
            bmin=np.array(vals[0:3], np.float32), bmax=np.array(vals[3:6], np.float32),
            node_off=vals[6], num_nodes=vals[7], tri_off=vals[8], num_tris=vals[9],
            a_pos=np.array(vals[10:13], np.float32), a_fwd=np.array(vals[13:16], np.float32),
            a_left=np.array(vals[16:19], np.float32), a_up=np.array(vals[19:22], np.float32),
        ))
    tail_off = desc_off + n_mdl * 96
    off_nodes, off_tris, off_attrs, off_mats, off_tex, n_pbr, pbr_sz, off_pbr = struct.unpack_from("<5Q2IQ", buf, tail_off)
    tris = np.frombuffer(buf, dtype=np.float32, count=tot_tris * 12, offset=off_tris).reshape(tot_tris, 12).copy()
    attrs_f = np.frombuffer(buf, dtype=np.float32, count=tot_tris * 20, offset=off_attrs).reshape(tot_tris, 20).copy()
    attrs_u = np.frombuffer(buf, dtype=np.uint32, count=tot_tris * 20, offset=off_attrs).reshape(tot_tris, 20).copy()
    mats_f = np.frombuffer(buf, dtype=np.float32, count=n_mats * 16, offset=off_mats).reshape(n_mats, 16).copy()
    mats_i = np.frombuffer(buf, dtype=np.int32, count=n_mats * 16, offset=off_mats).reshape(n_mats, 16).copy()
    textures = np.frombuffer(buf, dtype=np.uint8, count=n_tex * tex_sz * tex_sz * 4, offset=off_tex).reshape(n_tex, tex_sz, tex_sz, 4).copy()
    return dict(descs=descs, tris=tris, attrs_f=attrs_f, attrs_u=attrs_u, mats_f=mats_f, mats_i=mats_i, textures=textures, tex_sz=tex_sz)

def load_glb_weapon_local(glb_path: pathlib.Path):
    """Load any Valve weapon/knife GLB in `weapon`-bone-local Source 2 inches + its 512x512 RGBA8 texture."""
    raw = glb_path.read_bytes()
    _, _, length = struct.unpack_from("<III", raw, 0)
    off = 12; js = None; bchunk = b""
    while off < length:
        clen, ctype = struct.unpack_from("<II", raw, off); off += 8
        if ctype == 0x4E4F534A: js = json.loads(raw[off:off + clen])
        elif ctype == 0x004E4942: bchunk = raw[off:off + clen]
        off += clen
    comp_dt = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    tc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
    def racc(idx):
        a = js["accessors"][idx]; bv = js["bufferViews"][a["bufferView"]]
        dt = np.dtype(comp_dt[a["componentType"]]); nc = tc[a["type"]]; cnt = a["count"]
        base = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride", nc * dt.itemsize)
        if stride == nc * dt.itemsize:
            return np.frombuffer(bchunk, dtype=dt, count=cnt * nc, offset=base).reshape(cnt, nc).copy()
        out = np.empty((cnt, nc), dtype=dt)
        for i in range(cnt): out[i] = np.frombuffer(bchunk, dtype=dt, count=nc, offset=base + i * stride)
        return out
    nodes = js["nodes"]; N = len(nodes)
    parent = [-1] * N
    for i, n in enumerate(nodes):
        for c in n.get("children", []): parent[c] = i
    topo = []; vis = set()
    def visit(u):
        if u in vis or u < 0: return
        if parent[u] >= 0: visit(parent[u])
        vis.add(u); topo.append(u)
    for i in range(N): visit(i)
    W = [np.eye(4, dtype=np.float64) for _ in range(N)]
    for i in topo:
        n = nodes[i]
        if "matrix" in n: L = np.array(n["matrix"], np.float64).reshape(4, 4).T
        else:
            t = n.get("translation", [0, 0, 0]); q = n.get("rotation", [0, 0, 0, 1]); s = n.get("scale", [1, 1, 1])
            L = quat_to_mat(q).astype(np.float64)
            L[:3, 0] *= s[0]; L[:3, 1] *= s[1]; L[:3, 2] *= s[2]; L[:3, 3] = t
        W[i] = W[parent[i]] @ L if parent[i] >= 0 else L
    wb = next((i for i, n in enumerate(nodes) if n.get("name") == "weapon"), 0)
    inv_wb = np.linalg.inv(W[wb])
    verts = []; tex_img = np.full((1, 512, 512, 4), 190, dtype=np.uint8)
    for ni, node in enumerate(nodes):
        if "mesh" not in node: continue
        mesh = js["meshes"][node["mesh"]]
        M_loc = inv_wb @ W[ni]
        for pr in mesh["primitives"]:
            if pr.get("mode", 4) != 4: continue
            attrs = pr["attributes"]
            p = racc(attrs["POSITION"]).astype(np.float64)
            nm = racc(attrs["NORMAL"]).astype(np.float64)
            uv = racc(attrs["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in attrs else np.zeros((len(p), 2), np.float32)
            idx = racc(pr["indices"]).reshape(-1).astype(np.uint32) if "indices" in pr else np.arange(len(p), dtype=np.uint32)
            ph = np.concatenate([p, np.ones((len(p), 1))], axis=1)
            pl = (ph @ M_loc.T)[:, :3] * IN_PER_M
            nl = nm @ M_loc[:3, :3].T
            nl /= np.maximum(np.linalg.norm(nl, axis=1, keepdims=True), 1e-8)
            out = np.zeros((len(idx), 9), dtype=np.float32)
            out[:, 0:3] = pl[idx].astype(np.float32)
            out[:, 3:6] = nl[idx].astype(np.float32)
            out[:, 6:8] = uv[idx]
            verts.append(out)
            gm = pr.get("material", -1)
            if gm >= 0:
                bct = js["materials"][gm].get("pbrMetallicRoughness", {}).get("baseColorTexture")
                if bct is not None:
                    uri = js["images"][js["textures"][bct["index"]]["source"]]["uri"]
                    ip = glb_path.parent / uri
                    if ip.exists():
                        tex_img[0] = np.asarray(Image.open(ip).convert("RGBA").resize((512, 512), Image.Resampling.BILINEAR), np.uint8)
    return np.concatenate(verts, axis=0), tex_img

# ----------------------------------------------------------------------------
# WGSL Shaders compiled directly to Vulkan SPIR-V via naga on RTX PRO 6000
# ----------------------------------------------------------------------------
WGSL_WORLD = """
struct FrameUni {
    view_proj: mat4x4<f32>,
    eye_gi: vec4<f32>,          // xyz eye, w gi_scale
    sun_dir_haslm: vec4<f32>,   // xyz sun_dir, w has_lm
    sun_rad_sky: vec4<f32>,     // xyz sun_rad, w sky_yaw_rad
    hemi_up_fstart: vec4<f32>,  // xyz hemi_up, w fog_start
    hemi_dn_fend: vec4<f32>,    // xyz hemi_down, w fog_end
    fog_col_fmax: vec4<f32>,    // xyz fog_color, w fog_max_opacity
    sky_extra: vec4<f32>,       // x fog_exp, y has_sky, z sky_scale, w num_lights
};
struct MatGpu {
    base_color: vec4<f32>,
    uv_so: vec4<f32>,
    layers: vec4<i32>,          // x tex_layer, y tex_layer2, z pbr_layer, w flags
    pbr_params: vec4<f32>,      // x alpha_cutoff, y roughness, z metallic, w normal_scale
};
struct LocalLight {
    pos_range: vec4<f32>,       // xyz pos, w range
    col_bright: vec4<f32>,      // rgb color (linear), w brightness
};
@group(0) @binding(0) var<uniform> F: FrameUni;
@group(0) @binding(1) var<storage, read> mats: array<MatGpu>;
@group(0) @binding(2) var t_albedo: texture_2d_array<f32>;
@group(0) @binding(3) var t_pbr: texture_2d_array<f32>;
@group(0) @binding(4) var t_lm_irr: texture_2d<f32>;
@group(0) @binding(5) var t_lm_shd: texture_2d<f32>;
@group(0) @binding(6) var t_sky: texture_2d<f32>;
@group(0) @binding(7) var s_lin: sampler;
@group(0) @binding(8) var s_clamp: sampler;
@group(0) @binding(9) var<storage, read> lights: array<LocalLight>;

struct VIn {
    @location(0) pos: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) lmuv: vec2<f32>,
    @location(4) vmeta: vec4<f32>,
};
struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) wpos: vec3<f32>,
    @location(1) wnrm: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) lmuv: vec2<f32>,
    @location(4) @interpolate(flat) mat_id: u32,
    @location(5) @interpolate(flat) tflags: u32,
    @location(6) w2: f32,
};

@vertex fn vs_main(v: VIn) -> VOut {
    var o: VOut;
    o.clip = F.view_proj * vec4<f32>(v.pos, 1.0);
    o.wpos = v.pos;
    o.wnrm = v.nrm;
    o.uv = v.uv;
    o.lmuv = v.lmuv;
    o.mat_id = u32(v.vmeta.x + 0.5);
    o.tflags = u32(v.vmeta.y + 0.5);
    o.w2 = v.vmeta.z;
    return o;
}

fn sample_sky(d: vec3<f32>) -> vec3<f32> {
    if (F.sky_extra.y < 0.5) {
        let t = clamp(d.z * 0.5 + 0.5, 0.0, 1.0);
        return mix(F.hemi_dn_fend.xyz, F.fog_col_fmax.xyz, t);
    }
    let az = atan2(d.y, d.x) + F.sun_rad_sky.w;
    let u = fract(az * 0.15915494 + 0.5);
    let v = clamp(acos(clamp(d.z, -1.0, 1.0)) * 0.31830989, 0.001, 0.999);
    return textureSampleLevel(t_sky, s_clamp, vec2<f32>(u, v), 0.0).rgb * F.sky_extra.z;
}

fn d_ggx(ndh: f32, a: f32) -> f32 {
    let a2 = max(a * a, 1e-4);
    let d = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / (3.14159265 * d * d + 1e-6);
}
fn g_smith(ndl: f32, ndv: f32, a: f32) -> f32 {
    let k = (a + 1.0) * (a + 1.0) * 0.125;
    return (ndl / (ndl * (1.0 - k) + k)) * (ndv / (ndv * (1.0 - k) + k));
}
fn f_schlick(cos_t: f32, f0: vec3<f32>) -> vec3<f32> {
    let t = clamp(1.0 - cos_t, 0.0, 1.0);
    let t2 = t * t;
    return f0 + (vec3<f32>(1.0) - f0) * (t2 * t2 * t);
}

@fragment fn fs_main(i: VOut) -> @location(0) vec4<f32> {
    let to_eye = F.eye_gi.xyz - i.wpos;
    let dist = length(to_eye);
    let vdir = to_eye / max(dist, 1e-5);
    var gn = normalize(i.wnrm);
    let is_ds = (i.tflags & 2u) != 0u;
    if (dot(gn, vdir) <= 0.0) {
        if (!is_ds) { discard; }
        gn = -gn;
    }
    let m = mats[i.mat_id];
    let uv = i.uv * m.uv_so.xy + m.uv_so.zw;
    var alb = m.base_color.rgb;
    var alpha = m.base_color.a;
    if (m.layers.x >= 0) {
        let s = textureSample(t_albedo, s_lin, uv, m.layers.x);
        alb = s.rgb * m.base_color.rgb;
        alpha = s.a * m.base_color.a;
    }
    if (m.layers.y >= 0 && i.w2 > 0.004) {
        let s2 = textureSample(t_albedo, s_lin, uv, m.layers.y);
        alb = mix(alb, s2.rgb, clamp(i.w2, 0.0, 1.0));
    }
    if ((i.tflags & 1u) != 0u || (u32(m.layers.w) & 1u) != 0u) {
        let cut = select(m.pbr_params.x, 0.5, m.pbr_params.x <= 0.0);
        if (alpha < cut) { discard; }
    }
    if ((u32(m.layers.w) & 2u) != 0u) {
        return vec4<f32>(alb * 1.6, alpha);
    }
    var rough = clamp(m.pbr_params.y, 0.06, 0.98);
    var metal = clamp(m.pbr_params.z, 0.0, 1.0);
    if (m.layers.z >= 0) {
        let p = textureSample(t_pbr, s_lin, uv, m.layers.z);
        rough = clamp(p.b * m.pbr_params.y, 0.06, 0.98);
        metal = clamp(p.a * m.pbr_params.z, 0.0, 1.0);
    }
    let sun_dir = F.sun_dir_haslm.xyz;
    let sun_rad = F.sun_rad_sky.xyz;
    let ndl = max(dot(gn, sun_dir), 0.0);
    let ndv = max(dot(gn, vdir), 1e-3);
    let is_sky3d = (i.tflags & 16u) != 0u;
    let has_lm = (!is_sky3d) && (F.sun_dir_haslm.w > 0.5) && ((i.tflags & 4u) != 0u);
    var E: vec3<f32>;
    var vis: f32;
    if (has_lm) {
        let lm_uv = clamp(i.lmuv, vec2<f32>(0.0), vec2<f32>(1.0));
        E = max(textureSampleLevel(t_lm_irr, s_clamp, lm_uv, 0.0).rgb, vec3<f32>(0.0)) * F.eye_gi.w;
        vis = select(0.0, 1.0 - textureSampleLevel(t_lm_shd, s_clamp, lm_uv, 0.0).r, ndl > 0.0);
    } else {
        E = mix(F.hemi_dn_fend.xyz, F.hemi_up_fstart.xyz, 0.5 + 0.5 * gn.z) * F.eye_gi.w;
        vis = select(0.0, 1.0, ndl > 0.0);
    }
    // Add real Valve local omni/rect/barn point lights ONLY to unlightmapped props (baked GI already has static lights)
    let n_lights = u32(F.sky_extra.w + 0.5);
    if (!is_sky3d && !has_lm && n_lights > 0u) {
        var loc = vec3<f32>(0.0);
        for (var li = 0u; li < n_lights; li = li + 1u) {
            let L = lights[li];
            let dv = L.pos_range.xyz - i.wpos;
            let d2 = dot(dv, dv);
            let r2 = L.pos_range.w * L.pos_range.w;
            if (d2 < r2) {
                let d_len = sqrt(d2) + 1e-3;
                let nd = max(dot(gn, dv / d_len), 0.0);
                let att = (1.0 - d2 / r2);
                loc = loc + L.col_bright.rgb * (L.col_bright.w * nd * att * att * 0.08);
            }
        }
        E = E + loc;
    }
    let f0 = mix(vec3<f32>(0.04), alb, metal);
    var col = alb * (1.0 - metal) * (E + sun_rad * (ndl * vis));
    let a = rough * rough;
    if (ndl > 0.0 && vis > 0.0) {
        let hv = normalize(sun_dir + vdir);
        let ndh = max(dot(gn, hv), 0.0);
        let vdh = max(dot(vdir, hv), 0.0);
        let spec = d_ggx(ndh, a) * g_smith(ndl, ndv, a) / (4.0 * ndl * ndv + 1e-4);
        col = col + f_schlick(vdh, f0) * sun_rad * (spec * ndl * vis);
    }
    let gloss = (1.0 - rough) * (1.0 - rough);
    if (gloss > 0.004) {
        let refl = reflect(-vdir, gn);
        let gi = dot(E, vec3<f32>(0.2126, 0.7152, 0.0722));
        let hemi = max(dot(F.hemi_up_fstart.xyz, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-3);
        let open = clamp(gi / (2.0 * hemi), 0.0, 1.0);
        col = col + sample_sky(refl) * f_schlick(ndv, f0) * (gloss * open * open);
    }
    // Valve env_cubemap_fog / env_gradient_fog
    if (F.fog_col_fmax.w > 0.001) {
        let fdist = select(dist, dist * 0.12, is_sky3d);
        let u_fog = clamp((fdist - F.hemi_up_fstart.w) / max(F.hemi_dn_fend.w - F.hemi_up_fstart.w, 100.0), 0.0, 1.0);
        let fog = min(F.fog_col_fmax.w, pow(u_fog, max(F.sky_extra.x, 0.5)));
        let fog_rgb = mix(F.fog_col_fmax.xyz, sample_sky(-vdir) * 0.55, 0.45);
        col = mix(col, fog_rgb, fog);
    }
    return vec4<f32>(col, alpha);
}
"""

WGSL_SKY = """
struct SkyUni {
    fwd_yaw: vec4<f32>,
    rtx_has: vec4<f32>,
    uty_scale: vec4<f32>,
    hor_pad: vec4<f32>,
    top_pad: vec4<f32>,
};
@group(0) @binding(0) var<uniform> S: SkyUni;
@group(0) @binding(1) var t_sky: texture_2d<f32>;
@group(0) @binding(2) var s_clamp: sampler;

struct VOut { @builtin(position) pos: vec4<f32>, @location(0) ndc: vec2<f32>, };
@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VOut {
    var pts = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var o: VOut; o.ndc = pts[vid]; o.pos = vec4<f32>(pts[vid], 0.99999, 1.0); return o;
}
@fragment fn fs_main(i: VOut) -> @location(0) vec4<f32> {
    let d = normalize(S.fwd_yaw.xyz + S.rtx_has.xyz * i.ndc.x + S.uty_scale.xyz * i.ndc.y);
    if (S.rtx_has.w < 0.5) {
        let t = clamp(d.z, 0.0, 1.0);
        return vec4<f32>(mix(S.hor_pad.xyz, S.top_pad.xyz, pow(t, 0.6)), 1.0);
    }
    let az = atan2(d.y, d.x) + S.fwd_yaw.w;
    let u = fract(az * 0.15915494 + 0.5);
    let v = clamp(acos(clamp(d.z, -1.0, 1.0)) * 0.31830989, 0.001, 0.999);
    let c = textureSampleLevel(t_sky, s_clamp, vec2<f32>(u, v), 0.0).rgb * S.uty_scale.w;
    return vec4<f32>(max(c, vec3<f32>(0.0)), 1.0);
}
"""

WGSL_SKEL = """
struct SkelUni {
    view_proj: mat4x4<f32>,
    model_mat: mat4x4<f32>,
    eye_rough: vec4<f32>,
    sun_dir_vis: vec4<f32>,
    sun_rad_met: vec4<f32>,
    hemi_up_pad: vec4<f32>,
    hemi_dn_pad: vec4<f32>,
};
@group(0) @binding(0) var<uniform> U: SkelUni;
@group(0) @binding(1) var<storage, read> bones: array<mat4x4<f32>>;
@group(0) @binding(2) var t_char: texture_2d_array<f32>;
@group(0) @binding(3) var s_lin: sampler;

struct VIn {
    @location(0) pos: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
    @location(5) tex_layer: u32,
};
struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) wpos: vec3<f32>,
    @location(1) wnrm: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) layer: u32,
};

@vertex fn vs_main(v: VIn) -> VOut {
    let M = bones[v.joints.x] * v.weights.x
          + bones[v.joints.y] * v.weights.y
          + bones[v.joints.z] * v.weights.z
          + bones[v.joints.w] * v.weights.w;
    let gp = (M * vec4<f32>(v.pos, 1.0)).xyz;
    let gn = normalize((M * vec4<f32>(v.nrm, 0.0)).xyz);
    let in_per_m = 39.37007874;
    let sp = vec3<f32>(gp.z * in_per_m, gp.x * in_per_m, gp.y * in_per_m);
    let sn = normalize(vec3<f32>(gn.z, gn.x, gn.y));
    let wp = (U.model_mat * vec4<f32>(sp, 1.0)).xyz;
    let wn = normalize((U.model_mat * vec4<f32>(sn, 0.0)).xyz);
    var o: VOut;
    o.clip = U.view_proj * vec4<f32>(wp, 1.0);
    o.wpos = wp; o.wnrm = wn; o.uv = v.uv; o.layer = v.tex_layer;
    return o;
}

@fragment fn fs_main(i: VOut) -> @location(0) vec4<f32> {
    let alb = textureSample(t_char, s_lin, i.uv, i32(i.layer)).rgb;
    let vdir = normalize(U.eye_rough.xyz - i.wpos);
    var n = normalize(i.wnrm);
    if (dot(n, vdir) < 0.0) { n = -n; }
    let ndl = max(dot(n, U.sun_dir_vis.xyz), 0.0);
    let E = mix(U.hemi_dn_pad.xyz, U.hemi_up_pad.xyz, 0.5 + 0.5 * n.z)
          + U.sun_rad_met.xyz * (ndl * U.sun_dir_vis.w);
    return vec4<f32>(alb * E, 1.0);
}
"""

WGSL_RIGID = """
struct RigidUni {
    view_proj: mat4x4<f32>,
    model_mat: mat4x4<f32>,
    eye_rough: vec4<f32>,
    sun_dir_vis: vec4<f32>,
    sun_rad_met: vec4<f32>,
    hemi_up_pad: vec4<f32>,
    hemi_dn_pad: vec4<f32>,
    finish_a: vec4<f32>,     // rgb tint A, w blend_strength
    finish_b: vec4<f32>,     // rgb tint B, w pad
};
@group(0) @binding(0) var<uniform> U: RigidUni;
@group(0) @binding(1) var t_mdl: texture_2d_array<f32>;
@group(0) @binding(2) var s_lin: sampler;

struct VIn {
    @location(0) pos: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tex_layer: u32,
};
struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) wpos: vec3<f32>,
    @location(1) wnrm: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) lpos: vec3<f32>,
    @location(4) @interpolate(flat) layer: u32,
};
@vertex fn vs_main(v: VIn) -> VOut {
    let wp = (U.model_mat * vec4<f32>(v.pos, 1.0)).xyz;
    let wn = normalize((U.model_mat * vec4<f32>(v.nrm, 0.0)).xyz);
    var o: VOut;
    o.clip = U.view_proj * vec4<f32>(wp, 1.0);
    o.wpos = wp; o.wnrm = wn; o.uv = v.uv; o.lpos = v.pos; o.layer = v.tex_layer;
    return o;
}
@fragment fn fs_main(i: VOut) -> @location(0) vec4<f32> {
    var alb = textureSample(t_mdl, s_lin, i.uv, i32(i.layer)).rgb;
    if (U.finish_a.w > 0.001) {
        let g = clamp(i.uv.x * 0.7 + i.uv.y * 0.3, 0.0, 1.0);
        let paint = mix(U.finish_a.rgb, U.finish_b.rgb, g);
        let lum = dot(alb, vec3<f32>(0.3, 0.59, 0.11));
        alb = mix(alb, paint * (0.35 + 0.85 * lum), U.finish_a.w);
    }
    let vdir = normalize(U.eye_rough.xyz - i.wpos);
    var n = normalize(i.wnrm);
    if (dot(n, vdir) < 0.0) { n = -n; }
    let ndl = max(dot(n, U.sun_dir_vis.xyz), 0.0);
    let E = mix(U.hemi_dn_pad.xyz, U.hemi_up_pad.xyz, 0.5 + 0.5 * n.z)
          + U.sun_rad_met.xyz * (ndl * U.sun_dir_vis.w);
    let rough = U.eye_rough.w;
    let metal = U.sun_rad_met.w;
    let f0 = mix(vec3<f32>(0.04), alb, metal);
    var col = alb * (1.0 - metal) * E;
    if (ndl > 0.0 && U.sun_dir_vis.w > 0.0) {
        let hv = normalize(U.sun_dir_vis.xyz + vdir);
        let ndh = max(dot(n, hv), 0.0);
        let a = rough * rough;
        let a2 = max(a * a, 1e-4);
        let d = ndh * ndh * (a2 - 1.0) + 1.0;
        let spec = (a2 / (3.14159265 * d * d + 1e-6)) * 0.25;
        col = col + f0 * U.sun_rad_met.xyz * (spec * ndl * U.sun_dir_vis.w);
    }
    return vec4<f32>(col, 1.0);
}
"""

# Real GPU Multi-Pass HDR Bloom (Extract + Separable Gaussian Blur)
WGSL_BLOOM = """
struct BloomUni {
    params: vec4<f32>, // x threshold, y width, z dir_x, w dir_y
    inv_sz: vec4<f32>, // xy 1/w, 1/h, z mode (0=extract, 1=blur), w pad
};
@group(0) @binding(0) var<uniform> B: BloomUni;
@group(0) @binding(1) var t_in: texture_2d<f32>;
@group(0) @binding(2) var s_lin: sampler;
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32>, };
@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VOut {
    var pts = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var o: VOut; o.pos = vec4<f32>(pts[vid], 0.0, 1.0);
    o.uv = vec2<f32>(pts[vid].x * 0.5 + 0.5, 0.5 - pts[vid].y * 0.5); return o;
}
@fragment fn fs_main(i: VOut) -> @location(0) vec4<f32> {
    if (B.inv_sz.z < 0.5) {
        let c = max(textureSample(t_in, s_lin, i.uv).rgb, vec3<f32>(0.0));
        let lum = max(c.r, max(c.g, c.b));
        let w = smoothstep(B.params.x, B.params.x + max(B.params.y, 0.2), lum);
        return vec4<f32>(c * w, 1.0);
    }
    let dir = vec2<f32>(B.params.z, B.params.w) * B.inv_sz.xy;
    var acc = textureSample(t_in, s_lin, i.uv).rgb * 0.227027;
    let offs = array<f32, 4>(1.384615, 3.230769, 5.153846, 7.076923);
    let wts = array<f32, 4>(0.246216, 0.110270, 0.025000, 0.005000);
    for (var k = 0; k < 4; k = k + 1) {
        acc = acc + textureSample(t_in, s_lin, i.uv + dir * offs[k]).rgb * wts[k];
        acc = acc + textureSample(t_in, s_lin, i.uv - dir * offs[k]).rgb * wts[k];
    }
    return vec4<f32>(acc, 1.0);
}
"""

# Valve post_process_ps.glsl + Depth SSAO + Per-Map Exact Tonemap (A..W) + Multi-Pass Bloom + 32x32x32 3D LUT!
WGSL_POST = """
struct PostUni {
    expo_gamma: vec4<f32>,   // x exposure, y gamma, z blind, w lut_strength
    tm_abcd: vec4<f32>,      // A, B, C, D
    tm_efw_ps: vec4<f32>,    // E, F, W, prescale (2.8)
    bloom_ssao: vec4<f32>,   // x bloom_add, y bloom_screen, z ssao_strength, w ssao_radius
    proj_inv: vec4<f32>,     // x near (4.0), y far (16384.0), z 1/W, w 1/H
};
@group(0) @binding(0) var<uniform> P: PostUni;
@group(0) @binding(1) var t_hdr: texture_2d<f32>;
@group(0) @binding(2) var t_bloom: texture_2d<f32>;
@group(0) @binding(3) var t_depth: texture_depth_2d;
@group(0) @binding(4) var t_lut: texture_3d<f32>;
@group(0) @binding(5) var s_lin: sampler;
@group(0) @binding(6) var s_pt: sampler;

struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32>, };
@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VOut {
    var pts = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var o: VOut; o.pos = vec4<f32>(pts[vid], 0.0, 1.0);
    o.uv = vec2<f32>(pts[vid].x * 0.5 + 0.5, 0.5 - pts[vid].y * 0.5); return o;
}

fn lin_depth(uv: vec2<f32>) -> f32 {
    let dim = vec2<f32>(textureDimensions(t_depth));
    let ic = clamp(vec2<i32>(uv * dim), vec2<i32>(0), vec2<i32>(dim) - vec2<i32>(1));
    let z = textureLoad(t_depth, ic, 0);
    if (z >= 0.9999) { return P.proj_inv.y; }
    let n = P.proj_inv.x; let f = P.proj_inv.y;
    return (n * f) / max(f - z * (f - n), 1e-4);
}

fn valve_tonemap(x: vec3<f32>) -> vec3<f32> {
    let A = P.tm_abcd.x; let B = P.tm_abcd.y; let C = P.tm_abcd.z; let D = P.tm_abcd.w;
    let E = P.tm_efw_ps.x; let F = P.tm_efw_ps.y; let W = P.tm_efw_ps.z;
    let w_raw = ((W * (A * W + C * B) + D * E) / (W * (A * W + B) + D * F)) - E / F;
    let s = min(max(x, vec3<f32>(0.0)) * P.tm_efw_ps.w, vec3<f32>(W));
    let num = s * (A * s + C * B) + D * E;
    let den = s * (A * s + B) + D * F;
    return clamp((num / den - E / F) / w_raw, vec3<f32>(0.0), vec3<f32>(1.0));
}
fn srgb_oetf(c: f32) -> f32 {
    if (c <= 0.0031308) { return c * 12.92; }
    return 1.055 * pow(c, 0.41666666) - 0.055;
}

@fragment fn fs_main(i: VOut) -> @location(0) vec4<f32> {
    var hdr = max(textureSample(t_hdr, s_pt, i.uv).rgb, vec3<f32>(0.0));
    // 1. Depth-buffer SSAO (12-tap Vogel disk) grounding vehicles, crates, corners, and boots
    if (P.bloom_ssao.z > 0.001) {
        let d0 = lin_depth(i.uv);
        if (d0 < 2400.0 && d0 > 12.0) {
            let rad_px = clamp(P.bloom_ssao.w * 260.0 / d0, 3.0, 26.0);
            let px_uv = vec2<f32>(P.proj_inv.z, P.proj_inv.w) * rad_px;
            var occ = 0.0;
            for (var k = 0; k < 12; k = k + 1) {
                let fk = f32(k);
                let ang = fk * 2.3999632 + fract(sin(dot(i.uv * 4096.0, vec2<f32>(12.9898, 78.233))) * 43758.5453) * 6.283185;
                let rr = sqrt((fk + 0.5) / 12.0);
                let ds = lin_depth(i.uv + vec2<f32>(cos(ang), sin(ang)) * (px_uv * rr));
                let delta = d0 - ds;
                if (delta > 1.2 && delta < P.bloom_ssao.w * 3.0) {
                    occ = occ + (1.0 - delta / (P.bloom_ssao.w * 3.0));
                }
            }
            let ao = clamp(1.0 - (occ / 12.0) * P.bloom_ssao.z, 0.35, 1.0);
            hdr = hdr * ao;
        }
    }
    // 2. HDR Bloom (additive or screen blend matching Valve .vpost)
    let bl = max(textureSample(t_bloom, s_lin, i.uv).rgb, vec3<f32>(0.0));
    hdr = hdr * P.expo_gamma.x;
    if (P.bloom_ssao.x > 0.001) {
        hdr = hdr + bl * (P.bloom_ssao.x * P.expo_gamma.x);
    }
    // 3. Per-map exact Valve .vpost tonemapper
    var m = valve_tonemap(hdr);
    if (P.bloom_ssao.y > 0.001) {
        let bl_tm = valve_tonemap(bl * P.expo_gamma.x);
        m = 1.0 - (1.0 - m) * (1.0 - bl_tm * P.bloom_ssao.y);
    }
    // 4. Exact sRGB OETF
    var s = vec3<f32>(srgb_oetf(m.r), srgb_oetf(m.g), srgb_oetf(m.b));
    // 5. Valve 32x32x32 3D Color Correction LUT (trilinear hardware texture_3d sample in sRGB!)
    if (P.expo_gamma.w > 0.001) {
        let lut_uv = clamp(s, vec3<f32>(0.0), vec3<f32>(1.0)) * (31.0 / 32.0) + vec3<f32>(0.5 / 32.0);
        let graded = textureSample(t_lut, s_lin, lut_uv).rgb;
        s = mix(s, graded, P.expo_gamma.w);
    }
    // 6. Flashbang fade + r_fullscreen_gamma
    if (P.expo_gamma.z > 0.0) {
        s = mix(s, vec3<f32>(1.0), clamp(P.expo_gamma.z, 0.0, 1.0));
    }
    let gpow = P.expo_gamma.y * 0.45454544;
    if (abs(gpow - 1.0) > 0.002) {
        s = pow(max(s, vec3<f32>(0.0)), vec3<f32>(gpow));
    }
    return vec4<f32>(clamp(s, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"""

def quat_to_mat(q):
    x, y, z, w = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w),     0.0],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w),     0.0],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y), 0.0],
        [0.0,               0.0,               0.0,               1.0],
    ], dtype=np.float32)

def eval_continuous_skeleton(skel, prefix: str, clip_idx: int, phase: float, pitch_deg: float):
    """Evaluate continuous bone palette (J, 4, 4), Source 2 wpn-bone 4x4, AND spine_2 back-weapon 4x4!"""
    ct = skel[f"{prefix}_clip_t"][clip_idx]
    cq = skel[f"{prefix}_clip_q"][clip_idx]
    rs = skel[f"{prefix}_rest_s"]
    parent = skel[f"{prefix}_parent"]
    topo = skel[f"{prefix}_topo"]
    joints = skel[f"{prefix}_joints"]
    ibm = skel[f"{prefix}_ibm"]
    kn = skel[f"{prefix}_key_nodes"]

    K, N, _ = ct.shape
    f = (phase % 1.0) * K
    k0 = int(f) % K; k1 = (k0 + 1) % K; u = float(f - math.floor(f))
    lt = ct[k0] * (1.0 - u) + ct[k1] * u
    q0, q1 = cq[k0], cq[k1]
    q1 = np.where(np.sum(q0 * q1, axis=-1, keepdims=True) < 0.0, -q1, q1)
    lq = q0 * (1.0 - u) + q1 * u
    lq = lq / np.maximum(np.linalg.norm(lq, axis=-1, keepdims=True), 1e-8)

    W = np.zeros((N, 4, 4), dtype=np.float32)
    for ni in topo:
        M = quat_to_mat(lq[ni])
        M[:3, 0] *= rs[ni, 0]; M[:3, 1] *= rs[ni, 1]; M[:3, 2] *= rs[ni, 2]
        M[:3, 3] = lt[ni]
        W[ni] = W[parent[ni]] @ M if parent[ni] >= 0 else M

    rm = int(kn[0])
    if rm >= 0:
        W[:, 0, 3] -= float(W[rm, 0, 3])
        W[:, 2, 3] -= float(W[rm, 2, 3])

    if abs(pitch_deg) > 1e-3:
        children = [[] for _ in range(N)]
        for i in range(N):
            if parent[i] >= 0: children[parent[i]].append(i)
        def rot_x_about(piv, ang):
            c, s = math.cos(ang), math.sin(ang)
            R = np.eye(4, dtype=np.float32)
            R[1, 1] = c; R[1, 2] = -s; R[2, 1] = s; R[2, 2] = c
            T = np.eye(4, dtype=np.float32); T[:3, 3] = piv
            Ti = np.eye(4, dtype=np.float32); Ti[:3, 3] = -piv
            return T @ R @ Ti
        def apply_sub(root, X):
            st = [root]
            while st:
                n = st.pop()
                W[n] = X @ W[n]
                st.extend(children[n])
        rad = math.radians(pitch_deg)
        X_tot = np.eye(4, dtype=np.float32)
        for bi, wt in zip([int(kn[3]), int(kn[4]), int(kn[5])], [0.34, 0.33, 0.33]):
            if bi >= 0:
                Xi = rot_x_about(W[bi, :3, 3].copy(), rad * wt)
                apply_sub(bi, Xi)
                X_tot = Xi @ X_tot
        wp = int(kn[8])
        if wp >= 0: apply_sub(wp, X_tot)
        nk = int(kn[6])
        if nk >= 0: apply_sub(nk, rot_x_about(W[nk, :3, 3].copy(), rad * 0.15))

    skin_mats = np.einsum("nij,njk->nik", W[joints], ibm).astype(np.float32)
    P = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float32)
    wpn_mat = np.eye(4, dtype=np.float32)
    n_wpn = int(kn[9])
    if n_wpn >= 0:
        Ms = P @ W[n_wpn]
        wpn_mat[:3, :3] = Ms[:3, :3]; wpn_mat[:3, 3] = Ms[:3, 3] * IN_PER_M
    # Diagonal back-sling mount on spine_2 (Source 2 inches: behind torso -X ~7.5 in, diagonal across back)
    back_mat = np.eye(4, dtype=np.float32)
    n_sp2 = int(kn[4])
    if n_sp2 >= 0:
        sp_pos = (P @ W[n_sp2])[:3, 3] * IN_PER_M
        # Rifle slung nearly vertical along right shoulder blade (matches real CS2 holstered primary)
        fx = np.array([0.06, 0.16, 0.985], np.float32); fx /= np.linalg.norm(fx)
        fy = np.array([-0.99, 0.10, 0.04], np.float32); fy /= np.linalg.norm(fy)
        fz = np.cross(fx, fy); fz /= np.linalg.norm(fz)
        fy = np.cross(fz, fx)
        back_mat[:3, 0] = fx; back_mat[:3, 1] = fy; back_mat[:3, 2] = fz
        back_mat[:3, 3] = sp_pos + np.array([-7.2, -3.5, 2.5], np.float32)
    return skin_mats, wpn_mat, back_mat

def make_view_proj(eye, yaw_deg, pitch_deg, fov_deg, width, height, near=4.0, far=16384.0):
    y = math.radians(yaw_deg); p = math.radians(pitch_deg)
    cy, sy = math.cos(y), math.sin(y); cp, sp = math.cos(p), math.sin(p)
    fwd = np.array([cp * cy, cp * sy, -sp], dtype=np.float32)
    right = np.array([sy, -cy, 0.0], dtype=np.float32)
    up = np.cross(right, fwd)
    V = np.eye(4, dtype=np.float32)
    V[0, :3] = right; V[0, 3] = -np.dot(right, eye)
    V[1, :3] = up;    V[1, 3] = -np.dot(up, eye)
    V[2, :3] = fwd;   V[2, 3] = -np.dot(fwd, eye)
    tx = math.tan(math.radians(fov_deg) * 0.5)
    ty = tx * (height / width)
    P = np.zeros((4, 4), dtype=np.float32)
    P[0, 0] = 1.0 / tx; P[1, 1] = 1.0 / ty
    P[2, 2] = far / (far - near); P[2, 3] = -(far * near) / (far - near); P[3, 2] = 1.0
    return (P @ V).astype(np.float32)

class CS2VulkanRenderer:
    def __init__(self, map_path: pathlib.Path, mdl_path: pathlib.Path, skel_path: pathlib.Path, gpu_index: int = 1):
        assert gpu_index != 2, "SAFETY BLOCK: NEVER touch physical GPU 2 (VLLM::EngineCore)!"
        ads = [a for a in wgpu.gpu.enumerate_adapters_sync() if a.info["adapter_type"] == "DiscreteGPU" and a.info["backend_type"] == "Vulkan"]
        assert gpu_index < len(ads), f"Requested Vulkan GPU {gpu_index}, only found {len(ads)} discrete Vulkan adapters"
        self.adapter = ads[gpu_index]
        self.device = self.adapter.request_device_sync(required_limits={
            "max_buffer_size": 1024 * 1024 * 1024,
            "max_storage_buffer_binding_size": 512 * 1024 * 1024,
            "max_texture_array_layers": 2048,
        })
        self.queue = self.device.queue
        self.s_lin = self.device.create_sampler(address_mode_u="repeat", address_mode_v="repeat", mag_filter="linear", min_filter="linear")
        self.s_clamp = self.device.create_sampler(address_mode_u="clamp-to-edge", address_mode_v="clamp-to-edge", address_mode_w="clamp-to-edge", mag_filter="linear", min_filter="linear")
        self.s_pt = self.device.create_sampler(mag_filter="nearest", min_filter="nearest")

        self.map_data = parse_cs2map(map_path)
        self.map_name = map_path.stem
        self.mdl_data = parse_cs2mdl(mdl_path)
        self.skel = dict(np.load(skel_path, allow_pickle=True))
        self.profile = None
        if PROFILES_PATH.exists():
            profs = json.loads(PROFILES_PATH.read_text())
            self.profile = profs.get(self.map_name)
        self._upload_world()
        self._build_gi_probe_grid()
        self._upload_vpost_lut_and_lights()
        self._upload_models_and_skeletons()
        self._build_pipelines()
        self._targets = {}
        self._cosmetic_knife_cache = {}

    def _build_gi_probe_grid(self):
        """Build fast 128x128 spatial floor probe grid from baked Valve lightmaps for player & viewmodel GI!"""
        M = self.map_data
        G = 128
        self._gi_res = G
        self._gi_min = M["wmin"][:2].astype(np.float32)
        self._gi_ext = np.maximum((M["wmax"][:2] - M["wmin"][:2]).astype(np.float32), 1.0)
        self._gi_irr = np.zeros((G, G, 3), dtype=np.float32)
        self._gi_vis = np.full((G, G), 0.5, dtype=np.float32)
        self._gi_cnt = np.zeros((G, G), dtype=np.int32)
        if M["lm_sz"] <= 0: return
        vt = M["vtris"]; af = M["vattrs_f"]; au = M["vattrs_u"]
        # Upward-facing lightmapped floor triangles (n.z > 0.65)
        fl = (au[:, 11] & CS2_TRI_HAS_LM) != 0
        up = fl & (af[:, 2] > 0.65)
        idx = np.nonzero(up)[0]
        if len(idx) == 0: return
        # Sample centroid XY and centroid lmuv
        cxy = vt[idx, 0:2] + (vt[idx, 4:6] + vt[idx, 8:10]) / 3.0
        lmuv = (af[idx, 12:14] + af[idx, 14:16] + af[idx, 16:18]) / 3.0
        lm_sz = M["lm_sz"]
        lu = np.clip((lmuv[:, 0] * lm_sz).astype(np.int32), 0, lm_sz - 1)
        lv = np.clip((lmuv[:, 1] * lm_sz).astype(np.int32), 0, lm_sz - 1)
        irr = np.maximum(M["lm_irr"].view(np.float16)[lv, lu, :3].astype(np.float32), 0.0)
        vis = 1.0 - M["lm_shd"][lv, lu, 0].astype(np.float32) / 255.0
        gx = np.clip(((cxy[:, 0] - self._gi_min[0]) / self._gi_ext[0] * G).astype(np.int32), 0, G - 1)
        gy = np.clip(((cxy[:, 1] - self._gi_min[1]) / self._gi_ext[1] * G).astype(np.int32), 0, G - 1)
        np.add.at(self._gi_irr, (gy, gx), irr)
        np.add.at(self._gi_vis, (gy, gx), vis)
        np.add.at(self._gi_cnt, (gy, gx), 1)
        valid = self._gi_cnt > 0
        self._gi_irr[valid] /= self._gi_cnt[valid, None]
        self._gi_vis[valid] = (self._gi_vis[valid] - 0.5) / self._gi_cnt[valid]

    def probe_gi(self, pos_xyz, hemi_up, hemi_dn):
        G = self._gi_res
        gx = int(np.clip((pos_xyz[0] - self._gi_min[0]) / self._gi_ext[0] * G, 0, G - 1))
        gy = int(np.clip((pos_xyz[1] - self._gi_min[1]) / self._gi_ext[1] * G, 0, G - 1))
        # 3x3 neighborhood average for smooth indoor/outdoor transition
        y0, y1 = max(0, gy - 1), min(G, gy + 2)
        x0, x1 = max(0, gx - 1), min(G, gx + 2)
        cnt = self._gi_cnt[y0:y1, x0:x1] > 0
        if np.any(cnt):
            irr = self._gi_irr[y0:y1, x0:x1][cnt].mean(axis=0)
            vis = float(self._gi_vis[y0:y1, x0:x1][cnt].mean())
            return np.maximum(irr * 1.05, 0.04).astype(np.float32), np.maximum(irr * 0.45, 0.02).astype(np.float32), float(np.clip(vis, 0.0, 1.0))
        return hemi_up, hemi_dn, 0.5

    def _upload_tex_array(self, arr_u8: np.ndarray, fmt: str):
        layers, h, w, _ = arr_u8.shape
        tex = self.device.create_texture(size=(w, h, layers), format=fmt, usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        self.queue.write_texture(dict(texture=tex), arr_u8.tobytes(), dict(bytes_per_row=w * 4, rows_per_image=h), (w, h, layers))
        return tex.create_view(dimension="2d-array")

    def _upload_vpost_lut_and_lights(self):
        # 32x32x32 3D Color Correction LUT (identity fallback if absent)
        idx = np.linspace(0, 255, 32, dtype=np.float32)
        B, G, R = np.meshgrid(idx, idx, idx, indexing="ij")
        lut = np.stack([R, G, B, np.full_like(R, 255.0)], axis=-1).astype(np.uint8)
        if self.profile and self.profile.get("lut32_path") and os.path.exists(self.profile["lut32_path"]):
            raw = pathlib.Path(self.profile["lut32_path"]).read_bytes()
            if len(raw) == 32 * 32 * 32 * 4:
                lut = np.frombuffer(raw, dtype=np.uint8).reshape(32, 32, 32, 4).copy()
        t_lut = self.device.create_texture(size=(32, 32, 32), dimension="3d", format=wgpu.TextureFormat.rgba8unorm,
                                           usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        self.queue.write_texture(dict(texture=t_lut), lut.tobytes(), dict(bytes_per_row=32 * 4, rows_per_image=32), (32, 32, 32))
        self.v_lut = t_lut.create_view(dimension="3d")

        # Map local lights (light_omni2 / light_rect / light_barn)
        llist = self.profile["vents"].get("local_lights", []) if self.profile else []
        self.n_local_lights = len(llist)
        larr = np.zeros((max(len(llist), 1), 8), dtype=np.float32)
        for i, L in enumerate(llist):
            larr[i, 0:3] = L["pos"]; larr[i, 3] = L["range"]
            larr[i, 4:7] = srgb_to_lin(np.array(L["color"], np.float32))
            larr[i, 7] = min(float(L["brightness"]), 6.0)
        self.sb_lights = self.device.create_buffer_with_data(data=larr.tobytes(), usage=wgpu.BufferUsage.STORAGE)

    def _upload_world(self):
        M = self.map_data
        vt = M["vtris"]; v0 = vt[:, 0:3]; v1 = v0 + vt[:, 4:7]; v2 = v0 + vt[:, 8:11]
        af = M["vattrs_f"]; au = M["vattrs_u"]; nrm = af[:, 0:3]
        mat_id = au[:, 3].astype(np.float32); tflags = au[:, 11].astype(np.float32)
        wpack = au[:, 18]
        w0 = (wpack & 0xFF).astype(np.float32) / 255.0
        w1 = ((wpack >> 8) & 0xFF).astype(np.float32) / 255.0
        w2 = ((wpack >> 16) & 0xFF).astype(np.float32) / 255.0

        def build_verts(mask):
            idx = np.nonzero(mask)[0]; k = len(idx)
            if k == 0: return np.zeros((3, 14), dtype=np.float32), 0
            out = np.empty((k, 3, 14), dtype=np.float32)
            out[:, 0, 0:3] = v0[idx]; out[:, 1, 0:3] = v1[idx]; out[:, 2, 0:3] = v2[idx]
            out[:, :, 3:6] = nrm[idx, None, :]
            out[:, 0, 6:8] = af[idx, 4:6]; out[:, 1, 6:8] = af[idx, 6:8]; out[:, 2, 6:8] = af[idx, 8:10]
            out[:, 0, 8:10] = af[idx, 12:14]; out[:, 1, 8:10] = af[idx, 14:16]; out[:, 2, 8:10] = af[idx, 16:18]
            out[:, :, 10] = mat_id[idx, None]; out[:, :, 11] = tflags[idx, None]
            out[:, 0, 12] = w0[idx]; out[:, 1, 12] = w1[idx]; out[:, 2, 12] = w2[idx]
            out[:, :, 13] = 1.0
            return out.reshape(-1, 14), k * 3

        is_blend = (au[:, 11] & CS2_TRI_ALPHA_BLEND) != 0
        op_v, self.world_opaque_cnt = build_verts(~is_blend)
        bl_v, self.world_blend_cnt = build_verts(is_blend)
        max_verts_chunk = (400 * 1024 * 1024) // (14 * 4); max_verts_chunk -= max_verts_chunk % 3
        self.vb_world_op_chunks = []
        for s0 in range(0, max(len(op_v), 1), max_verts_chunk):
            sl = op_v[s0:s0 + max_verts_chunk]
            if len(sl) == 0: continue
            self.vb_world_op_chunks.append((self.device.create_buffer_with_data(data=sl.tobytes(), usage=wgpu.BufferUsage.VERTEX), len(sl)))
        self.vb_world_bl = self.device.create_buffer_with_data(data=bl_v.tobytes(), usage=wgpu.BufferUsage.VERTEX)

        nm = M["n_mats"]
        mat_buf = np.zeros((nm, 16), dtype=np.float32); mat_i32 = mat_buf.view(np.int32)
        mf, mi = M["mats_f"], M["mats_i"]
        mat_buf[:, 0:4] = mf[:, 0:4]; mat_buf[:, 4:8] = mf[:, 4:8]
        mat_i32[:, 8] = mi[:, 8]; mat_i32[:, 9] = mi[:, 15]; mat_i32[:, 10] = mi[:, 11]; mat_i32[:, 11] = mi[:, 9]
        mat_buf[:, 12] = mf[:, 10]; mat_buf[:, 13] = mf[:, 12]; mat_buf[:, 14] = mf[:, 13]; mat_buf[:, 15] = mf[:, 14]
        self.sb_mats = self.device.create_buffer_with_data(data=mat_buf.tobytes(), usage=wgpu.BufferUsage.STORAGE)

        self.v_albedo = self._upload_tex_array(M["textures"], wgpu.TextureFormat.rgba8unorm_srgb)
        self.v_pbr = self._upload_tex_array(M["pbr"], wgpu.TextureFormat.rgba8unorm)

        lm_sz = max(M["lm_sz"], 4)
        t_irr = self.device.create_texture(size=(lm_sz, lm_sz, 1), format=wgpu.TextureFormat.rgba16float, usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        self.queue.write_texture(dict(texture=t_irr), M["lm_irr"].tobytes(), dict(bytes_per_row=lm_sz * 8, rows_per_image=lm_sz), (lm_sz, lm_sz, 1))
        self.v_lm_irr = t_irr.create_view()

        t_shd = self.device.create_texture(size=(lm_sz, lm_sz, 1), format=wgpu.TextureFormat.rgba8unorm, usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        self.queue.write_texture(dict(texture=t_shd), M["lm_shd"].tobytes(), dict(bytes_per_row=lm_sz * 4, rows_per_image=lm_sz), (lm_sz, lm_sz, 1))
        self.v_lm_shd = t_shd.create_view()

        sw, sh = max(M["sky_w"], 4), max(M["sky_h"], 4)
        t_sky = self.device.create_texture(size=(sw, sh, 1), format=wgpu.TextureFormat.rgba16float, usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        self.queue.write_texture(dict(texture=t_sky), M["sky"].tobytes(), dict(bytes_per_row=sw * 8, rows_per_image=sh), (sw, sh, 1))
        self.v_sky = t_sky.create_view()

    def _upload_models_and_skeletons(self):
        MD = self.mdl_data
        self.v_mdl_tex = self._upload_tex_array(MD["textures"], wgpu.TextureFormat.rgba8unorm_srgb)
        self._rigid_cache = {}
        self.char_gpu = {}
        for prefix in ("ct", "t"):
            pos = self.skel[f"{prefix}_pos"]; nrm = self.skel[f"{prefix}_nrm"]; uv = self.skel[f"{prefix}_uv"]
            jnt = self.skel[f"{prefix}_jnt"].astype(np.uint32); wgt = self.skel[f"{prefix}_wgt"]
            tri_idx = self.skel[f"{prefix}_idx"].reshape(-1, 3); flat_v = tri_idx.reshape(-1)
            layers = np.repeat(self.skel[f"{prefix}_mat"], 3).astype(np.uint32)
            nv = len(flat_v)
            vbuf = np.zeros((nv, 17), dtype=np.float32); vbuf_u = vbuf.view(np.uint32)
            vbuf[:, 0:3] = pos[flat_v]; vbuf[:, 3:6] = nrm[flat_v]; vbuf[:, 6:8] = uv[flat_v]
            vbuf_u[:, 8:12] = jnt[flat_v]; vbuf[:, 12:16] = wgt[flat_v]; vbuf_u[:, 16] = layers
            vb = self.device.create_buffer_with_data(data=vbuf.tobytes(), usage=wgpu.BufferUsage.VERTEX)
            tpaths = [str(x) for x in self.skel[f"{prefix}_tex_paths"]]
            tarr = np.full((max(len(tpaths), 1), 512, 512, 4), 200, dtype=np.uint8)
            for li, tp in enumerate(tpaths):
                if tp and os.path.exists(tp):
                    tarr[li] = np.asarray(Image.open(tp).convert("RGBA").resize((512, 512), Image.Resampling.BILINEAR), np.uint8)
            tv = self._upload_tex_array(tarr, wgpu.TextureFormat.rgba8unorm_srgb)
            self.char_gpu[prefix] = dict(vb=vb, nverts=nv, tex_view=tv)

    def _get_rigid_vb(self, slot: int):
        if slot in self._rigid_cache: return self._rigid_cache[slot]
        MD = self.mdl_data; d = MD["descs"][slot]; t0, nt = d["tri_off"], d["num_tris"]
        vt = MD["tris"][t0:t0 + nt]; af = MD["attrs_f"][t0:t0 + nt]; au = MD["attrs_u"][t0:t0 + nt]
        v0 = vt[:, 0:3]; v1 = v0 + vt[:, 4:7]; v2 = v0 + vt[:, 8:11]; nrm = af[:, 0:3]
        tex_layers = MD["mats_i"][au[:, 3], 8].clip(0, MD["textures"].shape[0] - 1).astype(np.uint32)
        out = np.zeros((nt, 3, 9), dtype=np.float32); out_u = out.view(np.uint32)
        out[:, 0, 0:3] = v0; out[:, 1, 0:3] = v1; out[:, 2, 0:3] = v2
        out[:, :, 3:6] = nrm[:, None, :]
        out[:, 0, 6:8] = af[:, 4:6]; out[:, 1, 6:8] = af[:, 6:8]; out[:, 2, 6:8] = af[:, 8:10]
        out_u[:, :, 8] = tex_layers[:, None]
        vb = self.device.create_buffer_with_data(data=out.reshape(-1, 9).tobytes(), usage=wgpu.BufferUsage.VERTEX)
        self._rigid_cache[slot] = (vb, nt * 3)
        return vb, nt * 3

    def _get_cosmetic_knife(self, knife_id: int):
        if knife_id in self._cosmetic_knife_cache: return self._cosmetic_knife_cache[knife_id]
        rel = COSMETIC_KNIFE_GLBS.get(knife_id)
        if not rel or not (KNIFE_GLB_DIR / rel).exists(): return None
        v_arr, tex_u8 = load_glb_weapon_local(KNIFE_GLB_DIR / rel)
        vb = self.device.create_buffer_with_data(data=v_arr.tobytes(), usage=wgpu.BufferUsage.VERTEX)
        tv = self._upload_tex_array(tex_u8, wgpu.TextureFormat.rgba8unorm_srgb)
        self._cosmetic_knife_cache[knife_id] = (vb, len(v_arr), tv)
        return vb, len(v_arr), tv

    def _build_pipelines(self):
        sm_sky = self.device.create_shader_module(code=WGSL_SKY)
        self.p_sky = self.device.create_render_pipeline(
            layout="auto", vertex=dict(module=sm_sky, entry_point="vs_main"),
            fragment=dict(module=sm_sky, entry_point="fs_main", targets=[dict(format=wgpu.TextureFormat.rgba16float)]),
            depth_stencil=dict(format=wgpu.TextureFormat.depth32float, depth_write_enabled=False, depth_compare="always"),
        )
        sm_w = self.device.create_shader_module(code=WGSL_WORLD)
        w_vbuf = [dict(array_stride=14 * 4, attributes=[
            dict(format="float32x3", offset=0, shader_location=0), dict(format="float32x3", offset=12, shader_location=1),
            dict(format="float32x2", offset=24, shader_location=2), dict(format="float32x2", offset=32, shader_location=3),
            dict(format="float32x4", offset=40, shader_location=4),
        ])]
        self.p_world_op = self.device.create_render_pipeline(
            layout="auto", vertex=dict(module=sm_w, entry_point="vs_main", buffers=w_vbuf),
            fragment=dict(module=sm_w, entry_point="fs_main", targets=[dict(format=wgpu.TextureFormat.rgba16float)]),
            depth_stencil=dict(format=wgpu.TextureFormat.depth32float, depth_write_enabled=True, depth_compare="less"),
        )
        self.p_world_bl = self.device.create_render_pipeline(
            layout="auto", vertex=dict(module=sm_w, entry_point="vs_main", buffers=w_vbuf),
            fragment=dict(module=sm_w, entry_point="fs_main", targets=[dict(
                format=wgpu.TextureFormat.rgba16float,
                blend=dict(color=dict(src_factor="src-alpha", dst_factor="one-minus-src-alpha", operation="add"),
                           alpha=dict(src_factor="one", dst_factor="one-minus-src-alpha", operation="add")),
            )]),
            depth_stencil=dict(format=wgpu.TextureFormat.depth32float, depth_write_enabled=False, depth_compare="less-equal"),
        )
        sm_sk = self.device.create_shader_module(code=WGSL_SKEL)
        sk_vbuf = [dict(array_stride=17 * 4, attributes=[
            dict(format="float32x3", offset=0, shader_location=0), dict(format="float32x3", offset=12, shader_location=1),
            dict(format="float32x2", offset=24, shader_location=2), dict(format="uint32x4", offset=32, shader_location=3),
            dict(format="float32x4", offset=48, shader_location=4), dict(format="uint32", offset=64, shader_location=5),
        ])]
        self.p_skel = self.device.create_render_pipeline(
            layout="auto", vertex=dict(module=sm_sk, entry_point="vs_main", buffers=sk_vbuf),
            fragment=dict(module=sm_sk, entry_point="fs_main", targets=[dict(format=wgpu.TextureFormat.rgba16float)]),
            depth_stencil=dict(format=wgpu.TextureFormat.depth32float, depth_write_enabled=True, depth_compare="less"),
        )
        sm_rg = self.device.create_shader_module(code=WGSL_RIGID)
        rg_vbuf = [dict(array_stride=9 * 4, attributes=[
            dict(format="float32x3", offset=0, shader_location=0), dict(format="float32x3", offset=12, shader_location=1),
            dict(format="float32x2", offset=24, shader_location=2), dict(format="uint32", offset=32, shader_location=3),
        ])]
        self.p_rigid = self.device.create_render_pipeline(
            layout="auto", vertex=dict(module=sm_rg, entry_point="vs_main", buffers=rg_vbuf),
            fragment=dict(module=sm_rg, entry_point="fs_main", targets=[dict(format=wgpu.TextureFormat.rgba16float)]),
            depth_stencil=dict(format=wgpu.TextureFormat.depth32float, depth_write_enabled=True, depth_compare="less"),
        )
        sm_bl = self.device.create_shader_module(code=WGSL_BLOOM)
        self.p_bloom = self.device.create_render_pipeline(
            layout="auto", vertex=dict(module=sm_bl, entry_point="vs_main"),
            fragment=dict(module=sm_bl, entry_point="fs_main", targets=[dict(format=wgpu.TextureFormat.rgba16float)]),
        )
        sm_pp = self.device.create_shader_module(code=WGSL_POST)
        self.p_post = self.device.create_render_pipeline(
            layout="auto", vertex=dict(module=sm_pp, entry_point="vs_main"),
            fragment=dict(module=sm_pp, entry_point="fs_main", targets=[dict(format=wgpu.TextureFormat.rgba8unorm)]),
        )

    def _get_targets(self, w: int, h: int):
        if (w, h) in self._targets: return self._targets[(w, h)]
        hdr = self.device.create_texture(size=(w, h, 1), format=wgpu.TextureFormat.rgba16float,
                                         usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING)
        depth = self.device.create_texture(size=(w, h, 1), format=wgpu.TextureFormat.depth32float,
                                           usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING)
        depth_vm = self.device.create_texture(size=(w, h, 1), format=wgpu.TextureFormat.depth32float,
                                              usage=wgpu.TextureUsage.RENDER_ATTACHMENT)
        bw, bh = max(w // 4, 8), max(h // 4, 8)
        bl_a = self.device.create_texture(size=(bw, bh, 1), format=wgpu.TextureFormat.rgba16float,
                                          usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING)
        bl_b = self.device.create_texture(size=(bw, bh, 1), format=wgpu.TextureFormat.rgba16float,
                                          usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING)
        ldr = self.device.create_texture(size=(w, h, 1), format=wgpu.TextureFormat.rgba8unorm,
                                         usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)
        res = (hdr, hdr.create_view(), depth.create_view(), depth_vm.create_view(),
               bl_a.create_view(), bl_b.create_view(), bw, bh, ldr, ldr.create_view())
        self._targets[(w, h)] = res
        return res

    def render_frame(self, eye, yaw_deg, pitch_deg, width=1280, height=720, fov_deg=0.0,
                     players=None, vm_slot=-1, vm_wpn_slot=-1, blind=0.0,
                     video: VideoSettings = None, loadout: LoadoutSettings = None):
        video = video or VideoSettings()
        loadout = loadout or LoadoutSettings()
        M = self.map_data
        prof = self.profile
        if fov_deg <= 1.0:
            fov_deg = 2.0 * math.degrees(math.atan(0.75 * width / height))
        eye = np.asarray(eye, dtype=np.float32)
        vp = make_view_proj(eye, yaw_deg, pitch_deg, fov_deg, width, height)

        sd = M["sun_dir"].copy(); sd /= max(float(np.linalg.norm(sd)), 1e-6)
        if sd[2] < 0.0: sd = -sd
        sc = M["sun_col"] if np.max(M["sun_col"]) > 0 else np.array([1.0, 0.95, 0.85], np.float32)
        sun_br = float(prof["vents"]["sun_brightness"]) if (prof and prof["vents"]["sun_brightness"] > 0.0) else 3.2
        sun_rad = srgb_to_lin(sc) * (min(max(sun_br, 2.2), 4.2) * video.sun_scale)
        sky_top = srgb_to_lin(M["sky_top"] if np.max(M["sky_top"]) > 0 else np.array([0.45, 0.65, 0.90], np.float32))
        sky_hor = srgb_to_lin(M["sky_hor"] if np.max(M["sky_hor"]) > 0 else np.array([0.80, 0.84, 0.88], np.float32))
        sky_avg = 0.5 * (sky_top + sky_hor)
        lum = max(0.2126 * sky_avg[0] + 0.7152 * sky_avg[1] + 0.0722 * sky_avg[2], 1e-3)
        hemi_up = sky_avg * (0.42 / lum)
        hemi_dn = sun_rad * (0.30 * 0.25 * max(float(sd[2]), 0.0)) + hemi_up * 0.12
        sky_yaw_rad = math.radians(M["sky_yaw_deg"])
        has_sky = 1.0 if (M["sky_w"] > 0 and M["sky_h"] > 0) else 0.0
        has_lm = 1.0 if M["lm_sz"] > 0 else 0.0
        sky_scale = 2.0 * (float(prof["vents"].get("sky_brightness_scale", 1.0)) if prof else 1.0)

        # Fog params from Valve default_ents.vents
        if video.use_vpost_fog and prof:
            fv = prof["vents"]
            fog_start = float(fv.get("fog_start", 512.0))
            fog_end = float(fv.get("fog_end", 9000.0))
            fog_exp = float(fv.get("fog_exp", 1.3))
            fog_max = min(float(fv.get("fog_max_opacity", 0.4)), 0.45)
            fog_col = srgb_to_lin(np.array(fv.get("fog_color", [0.75, 0.78, 0.82]), np.float32))
        else:
            fog_start, fog_end, fog_exp, fog_max = 512.0, 9000.0, 1.3, 0.0
            fog_col = sky_hor * 0.65

        n_loc = self.n_local_lights if video.use_local_lights else 0
        f_uni = np.concatenate([
            vp.T.reshape(-1),
            np.array([eye[0], eye[1], eye[2], video.gi_scale], np.float32),
            np.array([sd[0], sd[1], sd[2], has_lm], np.float32),
            np.array([sun_rad[0], sun_rad[1], sun_rad[2], sky_yaw_rad], np.float32),
            np.array([hemi_up[0], hemi_up[1], hemi_up[2], fog_start], np.float32),
            np.array([hemi_dn[0], hemi_dn[1], hemi_dn[2], fog_end], np.float32),
            np.array([fog_col[0], fog_col[1], fog_col[2], fog_max], np.float32),
            np.array([fog_exp, has_sky, sky_scale, float(n_loc)], np.float32),
        ]).astype(np.float32)
        ub_frame = self.device.create_buffer_with_data(data=f_uni.tobytes(), usage=wgpu.BufferUsage.UNIFORM)
        world_entries = [
            dict(binding=0, resource=dict(buffer=ub_frame)),
            dict(binding=1, resource=dict(buffer=self.sb_mats)),
            dict(binding=2, resource=self.v_albedo),
            dict(binding=3, resource=self.v_pbr),
            dict(binding=4, resource=self.v_lm_irr),
            dict(binding=5, resource=self.v_lm_shd),
            dict(binding=6, resource=self.v_sky),
            dict(binding=7, resource=self.s_lin),
            dict(binding=8, resource=self.s_clamp),
            dict(binding=9, resource=dict(buffer=self.sb_lights)),
        ]
        bg_world = self.device.create_bind_group(layout=self.p_world_op.get_bind_group_layout(0), entries=world_entries)

        y_r = math.radians(yaw_deg); p_r = math.radians(pitch_deg)
        cy_c, sy_c = math.cos(y_r), math.sin(y_r); cp_c, sp_c = math.cos(p_r), math.sin(p_r)
        cam_fwd = np.array([cp_c * cy_c, cp_c * sy_c, -sp_c], np.float32)
        cam_right = np.array([sy_c, -cy_c, 0.0], np.float32)
        cam_up = np.cross(cam_right, cam_fwd)
        tx_c = math.tan(math.radians(fov_deg) * 0.5); ty_c = tx_c * (height / width)
        s_uni = np.concatenate([
            np.array([cam_fwd[0], cam_fwd[1], cam_fwd[2], sky_yaw_rad], np.float32),
            np.array([cam_right[0] * tx_c, cam_right[1] * tx_c, cam_right[2] * tx_c, has_sky], np.float32),
            np.array([cam_up[0] * ty_c, cam_up[1] * ty_c, cam_up[2] * ty_c, sky_scale], np.float32),
            np.array([sky_hor[0], sky_hor[1], sky_hor[2], 0.0], np.float32),
            np.array([sky_top[0], sky_top[1], sky_top[2], 0.0], np.float32),
        ]).astype(np.float32)
        ub_sky = self.device.create_buffer_with_data(data=s_uni.tobytes(), usage=wgpu.BufferUsage.UNIFORM)
        bg_sky = self.device.create_bind_group(layout=self.p_sky.get_bind_group_layout(0), entries=[
            dict(binding=0, resource=dict(buffer=ub_sky)), dict(binding=1, resource=self.v_sky), dict(binding=2, resource=self.s_clamp),
        ])

        hdr, hdr_v, depth_v, depth_vm_v, bl_a_v, bl_b_v, bw, bh, ldr, ldr_v = self._get_targets(width, height)
        enc = self.device.create_command_encoder()

        def finish_vecs(name: str, def_r: float, def_m: float):
            ta, tb, bs, mo, ro = FINISH_PRESETS.get(name, FINISH_PRESETS["default"])
            return (np.array([ta[0], ta[1], ta[2], bs], np.float32),
                    np.array([tb[0], tb[1], tb[2], 0.0], np.float32),
                    ro if ro >= 0.0 else def_r,
                    mo if mo >= 0.0 else def_m)

        # Pass 1: Sky + World + Continuously Skinned Players + Held & Holstered Back Weapons
        rp = enc.begin_render_pass(
            color_attachments=[dict(view=hdr_v, load_op="clear", store_op="store", clear_value=(0.0, 0.0, 0.0, 1.0))],
            depth_stencil_attachment=dict(view=depth_v, depth_load_op="clear", depth_store_op="store", depth_clear_value=1.0),
        )
        rp.set_pipeline(self.p_sky); rp.set_bind_group(0, bg_sky); rp.draw(3)
        rp.set_pipeline(self.p_world_op); rp.set_bind_group(0, bg_world)
        for vb, vcnt in self.vb_world_op_chunks:
            rp.set_vertex_buffer(0, vb); rp.draw(vcnt)

        if players:
            for pl in players:
                prefix = "ct" if pl.get("team", 1) == 1 else "t"
                cg = self.char_gpu[prefix]
                skin_mats, wpn_local, back_local = eval_continuous_skeleton(
                    self.skel, prefix, int(pl.get("clip", 0)), float(pl.get("phase", 0.0)), float(pl.get("pitch", 0.0))
                )
                sb_bones = self.device.create_buffer_with_data(data=np.transpose(skin_mats, (0, 2, 1)).astype(np.float32).tobytes(), usage=wgpu.BufferUsage.STORAGE)
                pyaw = math.radians(float(pl.get("yaw", 0.0))); cy, sy = math.cos(pyaw), math.sin(pyaw)
                ppos = np.asarray(pl["pos"], dtype=np.float32)
                M_pl = np.array([[cy, -sy, 0.0, ppos[0]], [sy, cy, 0.0, ppos[1]], [0.0, 0.0, 1.0, ppos[2]], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
                p_hup, p_hdn, p_vis = self.probe_gi(ppos, hemi_up, hemi_dn)
                sk_u = np.concatenate([
                    vp.T.reshape(-1), M_pl.T.reshape(-1),
                    np.array([eye[0], eye[1], eye[2], 0.80], np.float32),
                    np.array([sd[0], sd[1], sd[2], p_vis], np.float32),
                    np.array([sun_rad[0], sun_rad[1], sun_rad[2], 0.0], np.float32),
                    np.array([p_hup[0], p_hup[1], p_hup[2], 0.0], np.float32),
                    np.array([p_hdn[0], p_hdn[1], p_hdn[2], 0.0], np.float32),
                ]).astype(np.float32)
                ub_sk = self.device.create_buffer_with_data(data=sk_u.tobytes(), usage=wgpu.BufferUsage.UNIFORM)
                bg_sk = self.device.create_bind_group(layout=self.p_skel.get_bind_group_layout(0), entries=[
                    dict(binding=0, resource=dict(buffer=ub_sk)), dict(binding=1, resource=dict(buffer=sb_bones)),
                    dict(binding=2, resource=cg["tex_view"]), dict(binding=3, resource=self.s_lin),
                ])
                rp.set_pipeline(self.p_skel); rp.set_bind_group(0, bg_sk); rp.set_vertex_buffer(0, cg["vb"]); rp.draw(cg["nverts"])

                def draw_pl_rigid(slot, M_loc, finish_name="default"):
                    if slot < 0: return
                    wvb, wcnt = self._get_rigid_vb(slot)
                    fa, fb, rgh, met = finish_vecs(finish_name, 0.42, 0.35)
                    M_w = (M_pl @ M_loc).astype(np.float32)
                    rg_u = np.concatenate([
                        vp.T.reshape(-1), M_w.T.reshape(-1),
                        np.array([eye[0], eye[1], eye[2], rgh], np.float32),
                        np.array([sd[0], sd[1], sd[2], p_vis], np.float32),
                        np.array([sun_rad[0], sun_rad[1], sun_rad[2], met], np.float32),
                        np.array([p_hup[0], p_hup[1], p_hup[2], 0.0], np.float32),
                        np.array([p_hdn[0], p_hdn[1], p_hdn[2], 0.0], np.float32),
                        fa, fb,
                    ]).astype(np.float32)
                    ub_rg = self.device.create_buffer_with_data(data=rg_u.tobytes(), usage=wgpu.BufferUsage.UNIFORM)
                    bg_rg = self.device.create_bind_group(layout=self.p_rigid.get_bind_group_layout(0), entries=[
                        dict(binding=0, resource=dict(buffer=ub_rg)), dict(binding=1, resource=self.v_mdl_tex), dict(binding=2, resource=self.s_lin),
                    ])
                    rp.set_pipeline(self.p_rigid); rp.set_bind_group(0, bg_rg); rp.set_vertex_buffer(0, wvb); rp.draw(wcnt)

                draw_pl_rigid(int(pl.get("wpn_slot", -1)), wpn_local, pl.get("finish", "default"))
                # Holstered primary rifle slung diagonally across player back!
                if loadout.draw_back_weapons:
                    bslot = int(pl.get("back_wpn_slot", -1))
                    if bslot >= 0:
                        draw_pl_rigid(bslot, back_local, pl.get("back_finish", "default"))

        if self.world_blend_cnt > 0:
            bg_world_bl = self.device.create_bind_group(layout=self.p_world_bl.get_bind_group_layout(0), entries=world_entries)
            rp.set_pipeline(self.p_world_bl); rp.set_bind_group(0, bg_world_bl)
            rp.set_vertex_buffer(0, self.vb_world_bl); rp.draw(self.world_blend_cnt)
        rp.end()

        # Pass 2: First-person viewmodel (uses SEPARATE depth_vm_v so world depth_v stays intact for SSAO!)
        if vm_slot >= 0:
            rp_vm = enc.begin_render_pass(
                color_attachments=[dict(view=hdr_v, load_op="load", store_op="store")],
                depth_stencil_attachment=dict(view=depth_vm_v, depth_load_op="clear", depth_store_op="store", depth_clear_value=1.0),
            )
            vm_tx = math.tan(math.radians(loadout.viewmodel_fov) * 0.5) * (width / height) * 0.75
            vm_ty = vm_tx * (height / width)
            near_vm, far_vm = 0.5, 200.0
            P_vm = np.zeros((4, 4), dtype=np.float32)
            P_vm[0, 0] = 1.0 / vm_tx; P_vm[1, 1] = 1.0 / vm_ty
            P_vm[2, 2] = far_vm / (far_vm - near_vm); P_vm[2, 3] = -(far_vm * near_vm) / (far_vm - near_vm); P_vm[3, 2] = 1.0
            ox, oy, oz = loadout.viewmodel_offset  # CS2 x=right, y=fwd, z=up
            M_eye2cam = np.array([
                [0.0, -1.0, 0.0, ox],
                [0.0,  0.0, 1.0, oz],
                [1.0,  0.0, 0.0, oy],
                [0.0,  0.0, 0.0, 1.0],
            ], dtype=np.float32)
            sd_cam = np.array([np.dot(sd, cam_right), np.dot(sd, cam_up), np.dot(sd, cam_fwd)], np.float32)

            vm_hup, vm_hdn, vm_vis = self.probe_gi(eye, hemi_up, hemi_dn)
            def draw_vm_vb(vb, cnt, tex_view, M_local, finish_name, def_r, def_m):
                fa, fb, rgh, met = finish_vecs(finish_name, def_r, def_m)
                rg_u = np.concatenate([
                    P_vm.T.reshape(-1), M_local.T.reshape(-1),
                    np.array([0.0, 0.0, 0.0, rgh], np.float32),
                    np.array([sd_cam[0], sd_cam[1], sd_cam[2], vm_vis], np.float32),
                    np.array([sun_rad[0], sun_rad[1], sun_rad[2], met], np.float32),
                    np.array([vm_hup[0], vm_hup[1], vm_hup[2], 0.0], np.float32),
                    np.array([vm_hdn[0], vm_hdn[1], vm_hdn[2], 0.0], np.float32),
                    fa, fb,
                ]).astype(np.float32)
                ub = self.device.create_buffer_with_data(data=rg_u.tobytes(), usage=wgpu.BufferUsage.UNIFORM)
                bg = self.device.create_bind_group(layout=self.p_rigid.get_bind_group_layout(0), entries=[
                    dict(binding=0, resource=dict(buffer=ub)), dict(binding=1, resource=tex_view), dict(binding=2, resource=self.s_lin),
                ])
                rp_vm.set_pipeline(self.p_rigid); rp_vm.set_bind_group(0, bg); rp_vm.set_vertex_buffer(0, vb); rp_vm.draw(cnt)

            # Support real Valve cosmetic knives (500/507/508/509/515/518/522/523) paired with gloved arms!
            ck = self._get_cosmetic_knife(loadout.knife_id) if (loadout.knife_id >= 500 and vm_wpn_slot == -2) else None
            vb_a, cnt_a = self._get_rigid_vb(vm_slot)
            arm_fin = loadout.glove_finish if (vm_wpn_slot >= 0 or ck is not None) else loadout.weapon_finish
            draw_vm_vb(vb_a, cnt_a, self.v_mdl_tex, M_eye2cam, arm_fin, 0.65, 0.15)
            if ck is not None:
                kvb, kcnt, ktv = ck
                ad = self.mdl_data["descs"][vm_slot]
                A_eye = np.eye(4, dtype=np.float32)
                A_eye[:3, 0] = ad["a_fwd"]; A_eye[:3, 1] = ad["a_left"]; A_eye[:3, 2] = ad["a_up"]; A_eye[:3, 3] = ad["a_pos"]
                # Place cosmetic knife cleanly in right-hand CS2 knife pose (eye space: +X fwd, +Y left, +Z up)
                M_kn = np.array([
                    [0.35, -0.30,  0.88, 13.5],
                    [0.85,  0.45, -0.25, -5.5],
                    [-0.38, 0.84,  0.39, -5.0],
                    [0.0,   0.0,   0.0,   1.0],
                ], dtype=np.float32)
                draw_vm_vb(kvb, kcnt, ktv, (M_eye2cam @ M_kn).astype(np.float32), loadout.knife_finish, 0.28, 0.75)
            elif vm_wpn_slot >= 0:
                vb_w, cnt_w = self._get_rigid_vb(vm_wpn_slot)
                ad = self.mdl_data["descs"][vm_slot]
                A_eye = np.eye(4, dtype=np.float32)
                A_eye[:3, 0] = ad["a_fwd"]; A_eye[:3, 1] = ad["a_left"]; A_eye[:3, 2] = ad["a_up"]; A_eye[:3, 3] = ad["a_pos"]
                draw_vm_vb(vb_w, cnt_w, self.v_mdl_tex, (M_eye2cam @ A_eye).astype(np.float32), loadout.weapon_finish, 0.42, 0.35)
            rp_vm.end()

        # Pass 3: Multi-Pass HDR Bloom (Extract -> H-blur -> V-blur at 1/4 resolution)
        bl_cfg = prof["bloom"] if prof else {}
        bl_thr = float(bl_cfg.get("threshold", 1.1))
        bl_wid = float(bl_cfg.get("threshold_width", 1.5))
        def run_bloom_pass(in_v, out_v, pvec, ivec):
            ub = self.device.create_buffer_with_data(data=np.array(pvec + ivec, np.float32).tobytes(), usage=wgpu.BufferUsage.UNIFORM)
            bg = self.device.create_bind_group(layout=self.p_bloom.get_bind_group_layout(0), entries=[
                dict(binding=0, resource=dict(buffer=ub)), dict(binding=1, resource=in_v), dict(binding=2, resource=self.s_clamp),
            ])
            rpb = enc.begin_render_pass(color_attachments=[dict(view=out_v, load_op="clear", store_op="store", clear_value=(0, 0, 0, 1))])
            rpb.set_pipeline(self.p_bloom); rpb.set_bind_group(0, bg); rpb.draw(3); rpb.end()

        run_bloom_pass(hdr_v, bl_a_v, [bl_thr, bl_wid, 0.0, 0.0], [1.0 / bw, 1.0 / bh, 0.0, 0.0])
        run_bloom_pass(bl_a_v, bl_b_v, [0.0, 0.0, 1.0, 0.0], [1.0 / bw, 1.0 / bh, 1.0, 0.0])
        run_bloom_pass(bl_b_v, bl_a_v, [0.0, 0.0, 0.0, 1.0], [1.0 / bw, 1.0 / bh, 1.0, 0.0])

        # Pass 4: Valve post_process_ps.glsl + Depth SSAO + Per-Map Exact Tonemap + Bloom + 32x32x32 3D LUT!
        e_hup, _, e_vis = self.probe_gi(eye, hemi_up, hemi_dn)
        scene_lum = float(0.2126 * e_hup[0] + 0.7152 * e_hup[1] + 0.0722 * e_hup[2]) + 0.18 * e_vis * float(sun_br / 3.0)
        if video.use_vpost_tonemap and prof and prof["tonemap"].get("has_tonemap", False):
            tm = prof["tonemap"]
            A, B, C, D, E, F, W = tm["A"], tm["B"], tm["C"], tm["D"], tm["E"], tm["F"], tm["W"]
            # Real Valve env_tonemap_controller auto-exposure clamped to map [min_exposure, max_exposure]
            adapt = float(np.clip(math.pow(0.32 / max(scene_lum, 0.08), 0.28), 0.78, 1.32))
            if prof and prof["vents"]["min_exposure"] > 0.0:
                lo_e = min(prof["vents"]["min_exposure"], prof["vents"]["max_exposure"])
                hi_e = max(prof["vents"]["min_exposure"], prof["vents"]["max_exposure"])
                adapt = float(np.clip(adapt, lo_e, max(hi_e, lo_e + 0.15)))
            auto_exp = (0.45 if W < 2.2 else 0.66) * adapt
        else:
            A, B, C, D, E, F, W = 0.15, 0.50, 0.10, 0.20, 0.02, 0.30, 11.2
            adapt = float(np.clip(math.pow(0.36 / max(scene_lum, 0.08), 0.28), 0.98, 1.32))
            auto_exp = 0.99 * adapt
        expo = video.exposure if video.exposure > 0.0 else auto_exp
        bl_add = float(bl_cfg.get("add_strength", 0.0)) * video.bloom_scale
        bl_scr = float(bl_cfg.get("screen_strength", 0.12)) * video.bloom_scale
        lut_w = video.lut_strength if video.use_vpost_lut else 0.0
        pp_u = np.array([
            expo, video.gamma, blind, lut_w,
            A, B, C, D,
            E, F, W, 2.79999995,
            bl_add, bl_scr, video.ssao_strength, video.ssao_radius,
            4.0, 16384.0, 1.0 / width, 1.0 / height,
        ], dtype=np.float32)
        ub_pp = self.device.create_buffer_with_data(data=pp_u.tobytes(), usage=wgpu.BufferUsage.UNIFORM)
        bg_pp = self.device.create_bind_group(layout=self.p_post.get_bind_group_layout(0), entries=[
            dict(binding=0, resource=dict(buffer=ub_pp)),
            dict(binding=1, resource=hdr_v),
            dict(binding=2, resource=bl_a_v),
            dict(binding=3, resource=depth_v),
            dict(binding=4, resource=self.v_lut),
            dict(binding=5, resource=self.s_clamp),
            dict(binding=6, resource=self.s_pt),
        ])
        rp_pp = enc.begin_render_pass(color_attachments=[dict(view=ldr_v, load_op="clear", store_op="store", clear_value=(0, 0, 0, 1))])
        rp_pp.set_pipeline(self.p_post); rp_pp.set_bind_group(0, bg_pp); rp_pp.draw(3); rp_pp.end()

        self.queue.submit([enc.finish()])
        bpr = ((width * 4 + 255) // 256) * 256
        raw = self.queue.read_texture(dict(texture=ldr), dict(bytes_per_row=bpr, rows_per_image=height), (width, height, 1))
        return np.frombuffer(raw, dtype=np.uint8).reshape(height, bpr)[:, :width * 4].reshape(height, width, 4)[:, :, :3].copy()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="de_dust2")
    ap.add_argument("--out", default="/tmp/vk_v2_test.png")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--knife-id", type=int, default=515)
    ap.add_argument("--knife-finish", default="fade")
    ap.add_argument("--glove-finish", default="crimson_kimono")
    args = ap.parse_args()
    r = CS2VulkanRenderer(CACHE_DIR / f"{args.map}.cs2map", CACHE_DIR / "cs2_models.cs2mdl", CACHE_DIR / "cs2_skel.npz", gpu_index=args.gpu)
    sp = r.map_data["ct_spawns"][0]
    eye = sp[:3] + np.array([0.0, 0.0, 63.90625], np.float32)
    load = LoadoutSettings(knife_id=args.knife_id, knife_finish=args.knife_finish, glove_finish=args.glove_finish)
    # Use CT grenade/knife arms slot (403 + 72 = 475) + cosmetic knife (-2)
    img = r.render_frame(eye, float(sp[3]), -4.0, vm_slot=475, vm_wpn_slot=-2, loadout=load)
    Image.fromarray(img).save(args.out)
    print(f"Saved {args.out}: mean_luma={img.mean():.1f}")
