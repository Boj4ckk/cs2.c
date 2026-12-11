#!/usr/bin/env python3
"""Export /scratch/cs2sim/cache/cs2_skel.npz into a zero-dependency binary GPU skeleton + refit-ready BVH
bundle (/scratch/cs2sim/cache/cs2_skel.bin) for native CUDA continuous skeletal skinning in cs2_render.cu.
Matches exact material IDs in .cs2mdl v7 (CT: 59..63, T: 64..68).
"""
import pathlib, struct
import numpy as np

NPZ_PATH = pathlib.Path("/scratch/cs2sim/cache/cs2_skel.npz")
OUT_PATH = pathlib.Path("/scratch/cs2sim/cache/cs2_skel.bin")
MAGIC = 0x4B533243  # 'C2SK'
VERSION = 1

# Exact .cs2mdl v7 base material IDs (verified from cs2_bake_models log)
# CT materials 59..63: lenses, head_gasmask, bodylegs, body, glove_hardknuckle_black
# T  materials 64..68: bare_arm_133, balaclava, legs, body, glove_fullfinger
MAT_BASE = {"t": 64, "ct": 59}

def build_bvh_levels(pos: np.ndarray, idx3: np.ndarray):
    """Build a fast binary median-split BVH (leaf <= 2 tris) and return:
    - reordered tri indices [T]
    - nodes: list of (bmin[3], left_or_first, bmax[3], right_or_count) in CS2BVHNode format
    - level_nodes: list of lists of internal node indices grouped by depth (0..max_depth-1)
    - leaf_nodes: list of leaf node indices
    """
    T = len(idx3)
    v0 = pos[idx3[:, 0]]
    v1 = pos[idx3[:, 1]]
    v2 = pos[idx3[:, 2]]
    t_min = np.minimum(np.minimum(v0, v1), v2)
    t_max = np.maximum(np.maximum(v0, v1), v2)
    t_cen = (t_min + t_max) * 0.5

    order = np.arange(T, dtype=np.int32)
    nodes = [None]
    depths = [0]
    leaf_nodes = []

    def build(nid: int, start: int, end: int, depth: int):
        sub = order[start:end]
        bmin = t_min[sub].min(axis=0)
        bmax = t_max[sub].max(axis=0)
        cnt = end - start
        if cnt <= 2 or depth >= 22:
            # CS2BVHNode leaf convention: left_first = -(start + 1), count = cnt > 0
            nodes[nid] = (bmin, -(start + 1), bmax, cnt)
            leaf_nodes.append(nid)
            return
        ext = t_cen[sub].max(axis=0) - t_cen[sub].min(axis=0)
        axis = int(np.argmax(ext))
        mid = (start + end) // 2
        keys = t_cen[sub, axis]
        part = np.argpartition(keys, mid - start)
        order[start:end] = sub[part]
        # Allocate L and R adjacently so R == L + 1 (exact CS2BVHNode convention!)
        L = len(nodes)
        R = L + 1
        nodes.append(None); nodes.append(None)
        depths.append(depth + 1); depths.append(depth + 1)
        nodes[nid] = (bmin, L, bmax, 0)
        build(L, start, mid, depth + 1)
        build(R, mid, end, depth + 1)

    build(0, 0, T, 0)
    max_d = max(depths)
    internal_by_depth = [[] for _ in range(max_d + 1)]
    for nid, n in enumerate(nodes):
        if n[3] == 0:
            internal_by_depth[depths[nid]].append(nid)
    # Trim empty deepest levels
    while internal_by_depth and not internal_by_depth[-1]:
        internal_by_depth.pop()
    return order, nodes, internal_by_depth, leaf_nodes

def pack_team(d, prefix: str) -> bytes:
    pos = d[f"{prefix}_pos"].astype(np.float32)       # (V, 3)
    nrm = d[f"{prefix}_nrm"].astype(np.float32)       # (V, 3)
    uv  = d[f"{prefix}_uv"].astype(np.float32)        # (V, 2)
    jnt = d[f"{prefix}_jnt"].astype(np.uint16)        # (V, 4)
    wgt = d[f"{prefix}_wgt"].astype(np.float32)       # (V, 4)
    idx = d[f"{prefix}_idx"].astype(np.uint32).reshape(-1, 3)  # (T, 3)
    mat = (d[f"{prefix}_mat"].astype(np.uint16) + MAT_BASE[prefix])  # (T,)
    parent = d[f"{prefix}_parent"].astype(np.int32)   # (N,)
    topo   = d[f"{prefix}_topo"].astype(np.int32)     # (N,)
    joints = d[f"{prefix}_joints"].astype(np.int32)   # (J,)
    ibm    = d[f"{prefix}_ibm"].astype(np.float32)    # (J, 4, 4)
    rest_s = d[f"{prefix}_rest_s"].astype(np.float32) # (N, 3)
    key_nd = d[f"{prefix}_key_nodes"].astype(np.int32)# (12,)
    clip_q = d[f"{prefix}_clip_q"].astype(np.float32) # (11, 24, N, 4)
    clip_t = d[f"{prefix}_clip_t"].astype(np.float32) # (11, 24, N, 3)

    order, nodes, internal_by_depth, leaf_nodes = build_bvh_levels(pos, idx)
    idx_ord = idx[order]
    mat_ord = mat[order]

    V = len(pos)
    T = len(idx_ord)
    N = len(parent)
    J = len(joints)
    num_nodes = len(nodes)
    num_leaves = len(leaf_nodes)
    num_levels = len(internal_by_depth)
    level_offs = []
    flat_internal = []
    for lv in internal_by_depth:
        level_offs.append(len(flat_internal))
        flat_internal.extend(lv)
    level_offs.append(len(flat_internal))

    # Pack team header (10 uint32 = 40 bytes)
    buf = bytearray(struct.pack(
        "<10I", V, T, N, J, num_nodes, num_leaves, num_levels, len(flat_internal),
        clip_q.shape[0], clip_q.shape[1]
    ))
    buf += pos.tobytes()
    buf += nrm.tobytes()
    buf += uv.tobytes()
    buf += jnt.tobytes()
    buf += wgt.tobytes()
    buf += idx_ord.astype(np.uint32).tobytes()
    buf += mat_ord.astype(np.uint16).tobytes()
    if T & 1:
        buf += b"\x00\x00"  # 4-byte align
    buf += parent.tobytes()
    buf += topo.tobytes()
    buf += joints.tobytes()
    buf += ibm.tobytes()
    buf += rest_s.tobytes()
    buf += key_nd.tobytes()
    buf += clip_q.tobytes()
    buf += clip_t.tobytes()
    # Pack CS2BVHNode array (32 bytes/node: float bmin[3], int32 left_or_first, float bmax[3], int32 right_or_count)
    for bmin, lof, bmax, roc in nodes:
        buf += struct.pack("<3fi3fi", float(bmin[0]), float(bmin[1]), float(bmin[2]), int(lof),
                           float(bmax[0]), float(bmax[1]), float(bmax[2]), int(roc))
    buf += np.array(leaf_nodes, dtype=np.int32).tobytes()
    buf += np.array(level_offs, dtype=np.int32).tobytes()
    buf += np.array(flat_internal, dtype=np.int32).tobytes()
    print(f"  {prefix}: V={V} T={T} N={N} J={J} nodes={num_nodes} leaves={num_leaves} depth={num_levels} bytes={len(buf)}")
    return bytes(buf)

def main():
    d = np.load(NPZ_PATH)
    t_blob = pack_team(d, "t")
    ct_blob = pack_team(d, "ct")
    hdr = struct.pack("<4I", MAGIC, VERSION, len(t_blob), len(ct_blob))
    OUT_PATH.write_bytes(hdr + t_blob + ct_blob)
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.2f} MB)")

if __name__ == "__main__":
    main()
