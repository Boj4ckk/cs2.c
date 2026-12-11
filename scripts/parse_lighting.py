#!/usr/bin/env python3
"""Parse all 7 Active Duty maps' Valve .vpost_c dumps (tonemap A..W, bloom, 32x32x32 3D color LUT)
and default_ents.vents (exposure bounds, fog, light_environment, local omni/rect/barn lights) into
/scratch/cs2sim/oracle/map_visual_profiles.json + /scratch/cs2sim/oracle/vpost/<map>_lut32.bin.
"""
import json, math, pathlib, re
import numpy as np

VPOST_DIR = pathlib.Path("/scratch/cs2sim/oracle/vpost")
EXPORT_DIR = pathlib.Path("/scratch/cs2sim/assets/exported")
OUT_JSON = pathlib.Path("/scratch/cs2sim/oracle/map_visual_profiles.json")
MAPS = ["de_dust2", "de_mirage", "de_inferno", "de_nuke", "de_ancient", "de_anubis", "de_train"]

def parse_kv3_float(txt: str, key: str, default: float = 0.0) -> float:
    m = re.search(rf"\b{key}\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", txt)
    return float(m.group(1)) if m else default

def parse_kv3_bool(txt: str, key: str, default: bool = False) -> bool:
    m = re.search(rf"\b{key}\s*=\s*(true|false)", txt)
    return (m.group(1) == "true") if m else default

def parse_kv3_str(txt: str, key: str, default: str = "") -> str:
    m = re.search(rf'\b{key}\s*=\s*"([^"]*)"', txt)
    return m.group(1) if m else default

def parse_lut32(txt: str):
    m = re.search(r"m_colorCorrectionVolumeData\s*=\s*#\[(.*?)\]", txt, re.S)
    if not m:
        return None
    hex_tokens = re.findall(r"[0-9A-Fa-f]{2}", m.group(1))
    raw = bytes(int(h, 16) for h in hex_tokens)
    if len(raw) != 32 * 32 * 32 * 4:
        print(f"  WARN: LUT len {len(raw)} != {32*32*32*4}")
        return None
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(32, 32, 32, 4).copy()
    return arr

def parse_vec3(s: str, default=(0.0, 0.0, 0.0)):
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
    return [float(x) for x in nums[:3]] if len(nums) >= 3 else list(default)

def parse_vents(map_name: str):
    p = EXPORT_DIR / map_name / "maps" / map_name / "entities/default_ents.vents"
    txt = p.read_text(errors="ignore")
    blocks = re.split(r"====\d+====", txt)
    info = {
        "min_exposure": 0.85, "max_exposure": 1.15,
        "sun_brightness": 3.0, "sky_brightness_scale": 1.0,
        "fog_start": 512.0, "fog_end": 9000.0, "fog_exp": 1.3, "fog_max_opacity": 0.4,
        "fog_color": [0.75, 0.78, 0.82],
        "local_lights": [],
    }
    lights = []
    for b in blocks:
        m_cn = re.search(r'classname\s+"([^"]+)"', b)
        if not m_cn: continue
        cn = m_cn.group(1)
        kv = {}
        for line in b.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                kv[parts[0].lower()] = parts[1].strip('"')
        if kv.get("startdisabled", "false").lower() == "true":
            continue
        if cn == "post_processing_volume":
            if "minexposure" in kv: info["min_exposure"] = float(kv["minexposure"])
            if "maxexposure" in kv: info["max_exposure"] = float(kv["maxexposure"])
        elif cn == "light_environment":
            if "brightness" in kv:
                try: info["sun_brightness"] = float(kv["brightness"])
                except ValueError: pass
            if "skytexturescale" in kv:
                try: info["sky_brightness_scale"] = float(kv["skytexturescale"])
                except ValueError: pass
        elif cn == "env_cubemap_fog":
            if "cubemapfogstartdistance" in kv: info["fog_start"] = float(kv["cubemapfogstartdistance"])
            if "cubemapfogenddistance" in kv: info["fog_end"] = float(kv["cubemapfogenddistance"])
            if "cubemapfogfalloffexponent" in kv: info["fog_exp"] = float(kv["cubemapfogfalloffexponent"])
            if "cubemapfogmaxopacity" in kv: info["fog_max_opacity"] = float(kv["cubemapfogmaxopacity"])
        elif cn == "env_gradient_fog":
            if "fogcolor" in kv:
                c = parse_vec3(kv["fogcolor"], (190, 200, 210))
                info["fog_color"] = [x / 255.0 for x in c]
            if "fogstart" in kv: info["fog_start"] = min(info["fog_start"], float(kv["fogstart"]))
            if "fogend" in kv: info["fog_end"] = min(info["fog_end"], float(kv["fogend"]))
            if "fogmaxopacity" in kv: info["fog_max_opacity"] = min(info["fog_max_opacity"], float(kv["fogmaxopacity"]))
        elif cn in ("light_omni2", "light_rect", "light_barn"):
            if "origin" not in kv: continue
            org = parse_vec3(kv["origin"])
            col = [x / 255.0 for x in parse_vec3(kv.get("color", "255 240 220"), (255, 240, 220))]
            br = float(kv.get("brightness", "1.0") or 1.0)
            rng = float(kv.get("range", "512.0") or 512.0)
            if br > 0.05 and rng > 32.0:
                lights.append({"pos": org, "color": col, "brightness": br, "range": min(rng, 1024.0), "kind": cn})
    # Keep up to 64 brightest local lights for real-time indoor point-light shading
    lights.sort(key=lambda x: x["brightness"] * x["range"], reverse=True)
    info["local_lights"] = lights[:64]
    return info

def main():
    out = {}
    for m in MAPS:
        kv3 = (VPOST_DIR / f"{m}.kv3").read_text(errors="ignore")
        tm = {
            "has_tonemap": parse_kv3_bool(kv3, "m_bHasTonemapParams", True),
            "exposure_bias": parse_kv3_float(kv3, "m_flExposureBias", 0.0),
            "A": parse_kv3_float(kv3, "m_flShoulderStrength", 0.15),
            "B": parse_kv3_float(kv3, "m_flLinearStrength", 0.50),
            "C": parse_kv3_float(kv3, "m_flLinearAngle", 0.10),
            "D": parse_kv3_float(kv3, "m_flToeStrength", 0.20),
            "E": parse_kv3_float(kv3, "m_flToeNum", 0.02),
            "F": parse_kv3_float(kv3, "m_flToeDenom", 0.30),
            "W": parse_kv3_float(kv3, "m_flWhitePoint", 4.0),
        }
        bl = {
            "has_bloom": parse_kv3_bool(kv3, "m_bHasBloomParams", True),
            "blend_mode": parse_kv3_str(kv3, "m_blendMode", "BLOOM_BLEND_SCREEN"),
            "add_strength": parse_kv3_float(kv3, "m_flBloomStrength", 0.0),
            "screen_strength": parse_kv3_float(kv3, "m_flScreenBloomStrength", 0.15),
            "threshold": parse_kv3_float(kv3, "m_flBloomThreshold", 1.0),
            "threshold_width": parse_kv3_float(kv3, "m_flBloomThresholdWidth", 1.5),
            "skybox_strength": parse_kv3_float(kv3, "m_flSkyboxBloomStrength", 1.0),
        }
        lut = parse_lut32(kv3)
        lut_path = ""
        lut_diff = 0.0
        if lut is not None:
            lp = VPOST_DIR / f"{m}_lut32.bin"
            lp.write_bytes(lut.tobytes())
            lut_path = str(lp)
            # Measure how non-identity Valve's 3D color LUT is!
            idx = np.linspace(0, 255, 32)
            B, G, R = np.meshgrid(idx, idx, idx, indexing="ij")
            ident = np.stack([R, G, B], axis=-1)
            lut_diff = float(np.mean(np.abs(lut[:, :, :, :3].astype(np.float32) - ident)))
        vents = parse_vents(m)
        out[m] = {"tonemap": tm, "bloom": bl, "lut32_path": lut_path, "lut32_mae_from_identity": round(lut_diff, 2), "vents": vents}
        print(f"  {m:10s}: A={tm['A']:.2f} B={tm['B']:.4f} W={tm['W']:.2f} | bloom={bl['blend_mode']} add={bl['add_strength']:.3f} scr={bl['screen_strength']:.3f} thr={bl['threshold']:.2f} | LUT_diff={lut_diff:.2f} | lights={len(vents['local_lights'])} exp=[{vents['min_exposure']:.2f},{vents['max_exposure']:.2f}]")
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print("Wrote", OUT_JSON)

if __name__ == "__main__":
    main()
