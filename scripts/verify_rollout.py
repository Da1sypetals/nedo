#!/usr/bin/env python3
"""Verify zero triangle-triangle interpenetrations across sampled frames of a rollout.npz."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import warp as wp


@wp.func
def _seg_tri_intersect(p0: wp.vec3, p1: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3) -> bool:
    """Möller-Trumbore strict open-segment vs triangle intersection test."""
    d = p1 - p0
    e1 = b - a
    e2 = c - a
    h = wp.cross(d, e2)
    det = wp.dot(e1, h)
    if wp.abs(det) < 1.0e-12:
        return False
    inv_det = 1.0 / det
    s = p0 - a
    u = inv_det * wp.dot(s, h)
    if u < 1.0e-6 or u > 1.0 - 1.0e-6:
        return False
    q = wp.cross(s, e1)
    v = inv_det * wp.dot(d, q)
    if v < 1.0e-6 or u + v > 1.0 - 1.0e-6:
        return False
    t = inv_det * wp.dot(e2, q)
    return t > 1.0e-6 and t < 1.0 - 1.0e-6


@wp.kernel(enable_backward=False)
def _count_intersections(
    verts: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    face_comp: wp.array[wp.int32],
    same_comp_check: wp.array[wp.int32],
    nf: int,
    n_comps: int,
    count_mat: wp.array2d[wp.int32],
):
    i = wp.tid()
    a0, a1, a2 = faces[i, 0], faces[i, 1], faces[i, 2]
    pa0, pa1, pa2 = verts[a0], verts[a1], verts[a2]
    lo_a = wp.min(pa0, wp.min(pa1, pa2))
    hi_a = wp.max(pa0, wp.max(pa1, pa2))
    ca = face_comp[i]
    for j in range(i + 1, nf):
        cb = face_comp[j]
        if ca == cb and same_comp_check[ca] == 0:
            continue
        b0, b1, b2 = faces[j, 0], faces[j, 1], faces[j, 2]
        # Skip triangles sharing a vertex
        if (a0 == b0 or a0 == b1 or a0 == b2 or a1 == b0 or a1 == b1 or a1 == b2
                or a2 == b0 or a2 == b1 or a2 == b2):
            continue
        pb0, pb1, pb2 = verts[b0], verts[b1], verts[b2]
        lo_b = wp.min(pb0, wp.min(pb1, pb2))
        hi_b = wp.max(pb0, wp.max(pb1, pb2))
        if (hi_a[0] < lo_b[0] or hi_b[0] < lo_a[0]
                or hi_a[1] < lo_b[1] or hi_b[1] < lo_a[1]
                or hi_a[2] < lo_b[2] or hi_b[2] < lo_a[2]):
            continue
        hit = (
            _seg_tri_intersect(pa0, pa1, pb0, pb1, pb2)
            or _seg_tri_intersect(pa1, pa2, pb0, pb1, pb2)
            or _seg_tri_intersect(pa2, pa0, pb0, pb1, pb2)
            or _seg_tri_intersect(pb0, pb1, pa0, pa1, pa2)
            or _seg_tri_intersect(pb1, pb2, pa0, pa1, pa2)
            or _seg_tri_intersect(pb2, pb0, pa0, pa1, pa2)
        )
        if hit:
            r = wp.min(ca, cb)
            c = wp.max(ca, cb)
            wp.atomic_add(count_mat, r, c, 1)


def verify_rollout(folder: Path, *, num_samples: int = 15, cloth_components: int = 3) -> int:
    wp.init()
    data = np.load(folder / "rollout.npz")
    dyn_pos = data["positions"]          # (T, N_d, 3)
    body_pos = data["body_positions"]    # (T, N_b, 3)
    dyn_faces = data["faces"]            # (F_d, 3)
    body_faces = data["body_faces"]      # (F_b, 3)
    comp = data["component_id"]          # (N_d,)

    n_d = dyn_pos.shape[1]
    n_dyn_comps = int(comp.max()) + 1
    n_comps = n_dyn_comps + 1
    all_faces = np.concatenate((dyn_faces, body_faces + n_d), axis=0).astype(np.int32)
    face_comp = np.concatenate((
        comp[dyn_faces[:, 0]],
        np.full(len(body_faces), n_dyn_comps, dtype=np.int64),
    )).astype(np.int32)
    same_check = np.zeros(n_comps, dtype=np.int32)
    same_check[:cloth_components] = 1

    faces_wp = wp.array(all_faces, dtype=wp.int32, device="cuda")
    fcomp_wp = wp.array(face_comp, dtype=wp.int32, device="cuda")
    scheck_wp = wp.array(same_check, dtype=wp.int32, device="cuda")
    mat_wp = wp.zeros((n_comps, n_comps), dtype=wp.int32, device="cuda")

    T = len(dyn_pos)
    indices = np.linspace(0, T - 1, min(num_samples, T), dtype=int)
    total_mat = np.zeros((n_comps, n_comps), dtype=np.int64)
    max_hits = 0
    for idx in indices:
        verts = np.concatenate((dyn_pos[idx], body_pos[idx]), axis=0).astype(np.float32)
        verts_wp = wp.array(verts, dtype=wp.vec3, device="cuda")
        mat_wp.zero_()
        wp.launch(
            _count_intersections,
            len(all_faces),
            inputs=[verts_wp, faces_wp, fcomp_wp, scheck_wp, len(all_faces), n_comps, mat_wp],
            device="cuda",
        )
        wp.synchronize()
        m = mat_wp.numpy()
        total_mat += m
        max_hits = max(max_hits, int(m.sum()))

    total_hits = int(total_mat.sum())
    breakdown = {
        f"({r},{c})": int(total_mat[r, c])
        for r in range(n_comps) for c in range(r, n_comps) if total_mat[r, c] > 0
    }
    print(f"{folder.name}: checked {len(indices)}/{T} frames -> total_intersections={total_hits}, max_per_frame={max_hits}, by_pair={breakdown}")
    return total_hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--cloth-components", type=int, default=3)
    args = parser.parse_args()
    verify_rollout(args.folder, num_samples=args.samples, cloth_components=args.cloth_components)


if __name__ == "__main__":
    main()
