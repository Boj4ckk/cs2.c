#!/usr/bin/env python3
"""Convert /scratch/cs2sim/oracle/map_visual_profiles.json into fixed-size binary CS2MapVisualProfile files
(/scratch/cs2sim/oracle/vpost/<map>_vprof.bin, 2152 bytes each) for zero-dependency C/CUDA loading."""
import json, pathlib, struct

PROFILES_JSON = pathlib.Path("/scratch/cs2sim/oracle/map_visual_profiles.json")
OUT_DIR = pathlib.Path("/scratch/cs2sim/oracle/vpost")
MAGIC = 0x50563243  # 'CVP2'
VERSION = 1

def srgb_to_lin(c: float) -> float:
    c = max(0.0, min(1.0, float(c)))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    profs = json.loads(PROFILES_JSON.read_text())
    for m, p in profs.items():
        tm = p.get("tonemap", {})
        bl = p.get("bloom", {})
        vn = p.get("vents", {})
        fcol = vn.get("fog_color", [0.75, 0.78, 0.82])
        lights = vn.get("local_lights", [])[:64]

        # Header + tonemap + bloom + fog + sun/sky + num_lights
        # 2I + i + 9f + i + 4f + 9f + i = 8 + 4 + 36 + 4 + 16 + 36 + 4 = 108 bytes
        hdr = struct.pack(
            "<IIi9fi4f9fi",
            MAGIC, VERSION,
            1 if tm.get("has_tonemap", False) else 0,
            float(tm.get("A", 0.15)), float(tm.get("B", 0.50)), float(tm.get("C", 0.10)),
            float(tm.get("D", 0.20)), float(tm.get("E", 0.02)), float(tm.get("F", 0.30)),
            float(tm.get("W", 11.2)),
            float(vn.get("min_exposure", 0.90)), float(vn.get("max_exposure", 1.15)),
            1 if bl.get("has_bloom", False) else 0,
            float(bl.get("add_strength", 0.0)), float(bl.get("screen_strength", 0.12)),
            float(bl.get("threshold", 1.1)), float(bl.get("threshold_width", 1.5)),
            float(vn.get("fog_start", 512.0)), float(vn.get("fog_end", 9000.0)),
            float(vn.get("fog_exp", 1.3)), min(float(vn.get("fog_max_opacity", 0.4)), 0.45),
            srgb_to_lin(fcol[0]), srgb_to_lin(fcol[1]), srgb_to_lin(fcol[2]),
            float(vn.get("sun_brightness", 3.2)), float(vn.get("sky_brightness_scale", 1.0)),
            len(lights),
        )
        assert len(hdr) == 108

        lbuf = bytearray()
        for i in range(64):
            if i < len(lights):
                L = lights[i]
                pos = L["pos"]
                col = L["color"]
                br = float(L.get("brightness", 1.0))
                rng = float(L.get("range", 512.0))
                kind_str = L.get("kind", "light_omni2")
                k = 0.0 if "omni" in kind_str else (1.0 if "rect" in kind_str else 2.0)
                lbuf += struct.pack(
                    "<8f",
                    float(pos[0]), float(pos[1]), float(pos[2]), rng,
                    srgb_to_lin(col[0]) * br, srgb_to_lin(col[1]) * br, srgb_to_lin(col[2]) * br, k,
                )
            else:
                lbuf += b"\x00" * 32
        data = hdr + bytes(lbuf)
        assert len(data) == 108 + 64 * 32  # 2156 bytes
        out_p = OUT_DIR / f"{m}_vprof.bin"
        out_p.write_bytes(data)
        print(f"Wrote {out_p} ({len(data)} bytes, tm_W={tm.get('W')}, lights={len(lights)}, bloom_scr={bl.get('screen_strength')})")

if __name__ == "__main__":
    main()
