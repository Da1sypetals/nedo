"""Procedural watertight meshes and exact inertia-aligned 4-node ABD proxy construction."""
from __future__ import annotations

import math

import numpy as np
import trimesh

# Standard regular tetrahedron vertices satisfying:
#   sum_k y_hat_k = 0  and  (1/4) sum_k y_hat_k y_hat_k^T = I_3
_STD_TET = np.array(
    [
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ],
    dtype=np.float64,
)


def compute_mesh_inertia(vertices: np.ndarray, faces: np.ndarray):
    """Compute exact volume, center of mass, and second-moment covariance Sigma for a closed mesh.

    Uses exact tetrahedral decomposition from the origin via the divergence theorem:
        V = sum_t (1/6) v0 . (v1 x v2)
        Sigma = (1 / V) * integral_Omega (x - c)(x - c)^T dV

    Returns:
        volume: float (positive)
        com: (3,) float64 center of mass
        sigma: (3, 3) float64 symmetric positive-definite covariance matrix
        centered_verts: (N, 3) float64 vertices shifted so COM is at the origin
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]

    vol_t = np.einsum("ij,ij->i", v0, np.cross(v1, v2)) / 6.0
    volume = float(vol_t.sum())
    if volume < 0.0:
        # Mesh had inward-facing normals; flip volume sign for moment calculation.
        vol_t = -vol_t
        volume = -volume
    if volume <= 1e-15:
        raise ValueError(f"ABD surface mesh must have positive enclosed volume, got {volume}")

    com = (vol_t[:, None] * (v0 + v1 + v2) / 4.0).sum(axis=0) / volume
    centered = verts - com[None, :]

    a = centered[tris[:, 0]]
    b = centered[tris[:, 1]]
    c = centered[tris[:, 2]]
    s = a + b + c
    # Exact integral over tet (0, a, b, c): (V_t / 20) * (aa^T + bb^T + cc^T + ss^T)
    m_aa = np.einsum("i,ij,ik->jk", vol_t, a, a)
    m_bb = np.einsum("i,ij,ik->jk", vol_t, b, b)
    m_cc = np.einsum("i,ij,ik->jk", vol_t, c, c)
    m_ss = np.einsum("i,ij,ik->jk", vol_t, s, s)
    sigma = (m_aa + m_bb + m_cc + m_ss) / (20.0 * volume)
    sigma = 0.5 * (sigma + sigma.T)
    return volume, com, sigma, centered


def build_inertia_proxy(vertices: np.ndarray, faces: np.ndarray):
    """Build inertia-aligned 4-node proxy tetrahedron and exact affine barycentric weights.

    Guarantees:
      - Exact diagonal isotropic mass matrix M_y = (m / 4) * I_12
      - Exact bijection [A p] = Y D_m^{-1} with A = Y B_mat, p = mean(Y)
      - Exact surface reconstruction x_i = sum_{k=0}^3 w_{i,k} y_k

    Returns:
        dict with keys:
          volume (float), com (3,), sigma (3, 3), centered_verts (N, 3),
          rest_proxy (4, 3), b_matrix (4, 3), weights (N, 4)
    """
    volume, com, sigma, centered = compute_mesh_inertia(vertices, faces)
    eigvals, eigvecs = np.linalg.eigh(sigma)
    if np.any(eigvals <= 1e-15):
        raise ValueError(f"Degenerate inertia covariance eigenvalues: {eigvals}")
    if np.linalg.det(eigvecs) < 0.0:
        eigvecs[:, 0] *= -1.0

    # rest_proxy[k] = R @ Lambda^{1/2} @ y_hat_k  -> shape (4, 3)
    sqrt_lam = np.sqrt(eigvals)
    rest_proxy = (_STD_TET * sqrt_lam[None, :]) @ eigvecs.T  # (4, 3)

    # B_mat = (1/4) * Y_bar^T @ Sigma^{-1} = (1/4) * Y_hat @ Lambda^{-1/2} @ R^T  -> shape (4, 3)
    # Check: rest_proxy.T @ b_matrix = R L^{1/2} (1/4 Y_hat^T Y_hat) L^{-1/2} R^T = I_3
    b_matrix = 0.25 * (_STD_TET / sqrt_lam[None, :]) @ eigvecs.T  # (4, 3)

    # Surface vertex weights: w_i = b_matrix @ x_bar_i + 1/4  -> shape (N, 4)
    weights = centered @ b_matrix.T + 0.25  # (N, 4)

    return {
        "volume": volume,
        "com": com,
        "sigma": sigma,
        "centered_verts": centered,
        "rest_proxy": rest_proxy,
        "b_matrix": b_matrix,
        "weights": weights,
    }


def _regular_dodecahedron_pentagons():
    """Return unit-circumradius regular dodecahedron vertices (20, 3) and 12 oriented pentagon faces."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    inv_phi = 1.0 / phi

    raw_verts = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                raw_verts.append((sx, sy, sz))
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            raw_verts.append((0.0, s1 * inv_phi, s2 * phi))
            raw_verts.append((s1 * inv_phi, s2 * phi, 0.0))
            raw_verts.append((s2 * phi, 0.0, s1 * inv_phi))

    verts = np.array(raw_verts, dtype=np.float64)
    verts /= np.linalg.norm(verts[0])  # unit circumradius

    # 12 face normals are the vertices of the dual icosahedron (cyclic perms of (0, +-phi, +-1))
    normals = []
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            normals.append((0.0, s1 * phi, s2 * 1.0))
            normals.append((s1 * phi, s2 * 1.0, 0.0))
            normals.append((s2 * 1.0, 0.0, s1 * phi))
    normals = np.array(normals, dtype=np.float64)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)

    pentagons = []
    for n in normals:
        # Select the 5 vertices with largest projection along outward normal n.
        dots = verts @ n
        idx = np.argsort(dots)[-5:]
        pts = verts[idx]
        center = pts.mean(axis=0)
        # Orthonormal tangent frame on the pentagonal plane
        e1 = pts[0] - center
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        angles = np.arctan2((pts - center) @ e2, (pts - center) @ e1)
        order = np.argsort(angles)
        pentagons.append(idx[order])
    return verts, pentagons, normals


def _ensure_outward_winding(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    vol = np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0
    if vol < 0.0:
        return faces[:, [0, 2, 1]].copy()
    return faces


def _subdivide_loop_midpoint(vertices: np.ndarray, faces: np.ndarray, iterations: int):
    """Exact topological 1-to-4 midpoint subdivision preserving exact manifold watertightness."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    for _ in range(iterations):
        v_list = list(v)
        edge_mid: dict[tuple[int, int], int] = {}

        def midpoint(i: int, j: int) -> int:
            key = (i, j) if i < j else (j, i)
            idx = edge_mid.get(key)
            if idx is None:
                idx = len(v_list)
                v_list.append(0.5 * (v_list[i] + v_list[j]))
                edge_mid[key] = idx
            return idx

        new_faces = []
        for a, b, c in f:
            a, b, c = int(a), int(b), int(c)
            ab = midpoint(a, b)
            bc = midpoint(b, c)
            ca = midpoint(c, a)
            new_faces.append((a, ab, ca))
            new_faces.append((ab, b, bc))
            new_faces.append((ca, bc, c))
            new_faces.append((ab, bc, ca))
        v = np.asarray(v_list, dtype=np.float64)
        f = np.asarray(new_faces, dtype=np.int64)
    return v, f


def make_regular_dodecahedron(radius: float = 0.14, subdivisions: int = 1):
    """Create a watertight regular dodecahedron mesh with circumradius `radius`.

    Each of the 12 pentagonal faces is symmetrically triangulated around its face center
    (60 base triangles) and optionally midpoint-subdivided for uniform spatial-hash sizing.
    """
    verts, pentagons, _ = _regular_dodecahedron_pentagons()
    verts = verts * radius

    all_verts = list(verts)
    faces = []
    for pent in pentagons:
        center_idx = len(all_verts)
        all_verts.append(verts[pent].mean(axis=0))
        for k in range(5):
            a = int(pent[k])
            b = int(pent[(k + 1) % 5])
            faces.append((center_idx, a, b))

    v_arr = np.asarray(all_verts, dtype=np.float64)
    f_arr = _ensure_outward_winding(v_arr, np.asarray(faces, dtype=np.int64))
    if subdivisions > 0:
        v_arr, f_arr = _subdivide_loop_midpoint(v_arr, f_arr, subdivisions)
    return v_arr, f_arr


def make_stellated_dodecahedron(
    outer_radius: float = 0.16,
    core_ratio: float = 0.50,
    subdivisions: int = 1,
):
    """Create a watertight 12-pointed star (small stellated dodecahedron) mesh.

    Places a sharp pentagonal pyramid spike on each of the 12 pentagonal faces of a
    regular dodecahedron core (`core_radius = outer_radius * core_ratio`), with all 12
    star tips lying on the sphere of radius `outer_radius`.
    """
    verts, pentagons, normals = _regular_dodecahedron_pentagons()
    core_verts = verts * (outer_radius * core_ratio)

    all_verts = list(core_verts)
    faces = []
    for pent, n in zip(pentagons, normals):
        apex_idx = len(all_verts)
        all_verts.append(n * outer_radius)
        for k in range(5):
            a = int(pent[k])
            b = int(pent[(k + 1) % 5])
            faces.append((apex_idx, a, b))

    v_arr = np.asarray(all_verts, dtype=np.float64)
    f_arr = _ensure_outward_winding(v_arr, np.asarray(faces, dtype=np.int64))
    if subdivisions > 0:
        v_arr, f_arr = _subdivide_loop_midpoint(v_arr, f_arr, subdivisions)
    return v_arr, f_arr


def make_subdivided_box(extents, subdivisions: int = 2):
    """Create a watertight box mesh centered at origin with uniform triangle subdivision."""
    mesh = trimesh.creation.box(extents=list(extents))
    v_arr = np.asarray(mesh.vertices, dtype=np.float64)
    f_arr = _ensure_outward_winding(v_arr, np.asarray(mesh.faces, dtype=np.int64))
    if subdivisions > 0:
        v_arr, f_arr = _subdivide_loop_midpoint(v_arr, f_arr, subdivisions)
    return v_arr, f_arr


def make_table_with_hole(
    side: float = 1.2,
    hole_radius: float = 0.24,
    thickness: float = 0.06,
    bevel: float = 0.01,
    n_theta: int = 48,
    n_radial: int = 10,
    n_thick: int = 2,
    top_y: float = 0.0,
):
    """Create a clean, watertight square slab table with a centered circular hole.

    Uses a structured polar-to-square closed profile revolved around Y so that every
    triangle is well-shaped and uniformly sized for spatial-hash collision detection,
    with optional smooth chamfer beveling along the circular hole lip.

    Top surface sits at `y = top_y`, bottom surface at `y = top_y - thickness`.
    """
    half = side * 0.5
    if hole_radius + bevel >= half * 0.9:
        raise ValueError("hole_radius + bevel must be smaller than half table side")
    bevel = min(bevel, thickness * 0.35)

    # Angles aligned so the 4 square corners (pi/4, 3pi/4, ...) hit exact vertices when n_theta % 8 == 0.
    n_theta = max(16, int(round(n_theta / 8)) * 8)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)
    r_outer = half / np.maximum(np.abs(cos_t), np.abs(sin_t))

    # Build a closed cross-section loop of (radial_param, y) profiles around the plate cross-section.
    # Each profile ring specifies (r_func(theta), y_value).
    # Order (counter-clockwise in the (r, y) half-plane so outward normals point away from material):
    #   1) Top face: from r_inner_top = hole_radius + bevel out to r_outer (n_radial segments)
    #   2) Outer vertical wall: from top_y down to top_y - thickness (n_thick segments)
    #   3) Bottom face: from r_outer back in to r_inner_bot = hole_radius + bevel (n_radial segments)
    #   4) Bottom inner bevel -> Inner hole vertical wall -> Top inner bevel
    y_top = top_y
    y_bot = top_y - thickness
    r_flat_in = hole_radius + bevel

    rings = []

    # 1) Top face: j = 0 .. n_radial (includes outer top edge at j = n_radial)
    for j in range(n_radial + 1):
        t = j / n_radial
        r = r_flat_in + t * (r_outer - r_flat_in)
        rings.append((r, y_top))

    # 2) Outer wall: k = 1 .. n_thick (includes outer bottom edge at k = n_thick)
    for k in range(1, n_thick + 1):
        t = k / n_thick
        rings.append((r_outer, y_top - t * thickness))

    # 3) Bottom face: j = 1 .. n_radial (includes bottom bevel start at j = n_radial)
    for j in range(1, n_radial + 1):
        t = j / n_radial
        r = r_outer + t * (r_flat_in - r_outer)
        rings.append((r, y_bot))

    # 4) Inner circular hole wall with optional 45-degree chamfer bevels
    if bevel > 1e-6:
        rings.append((np.full(n_theta, hole_radius), y_bot + bevel))
        if n_thick > 1:
            for k in range(1, n_thick):
                t = k / n_thick
                y_mid = (y_bot + bevel) + t * ((y_top - bevel) - (y_bot + bevel))
                rings.append((np.full(n_theta, hole_radius), y_mid))
        rings.append((np.full(n_theta, hole_radius), y_top - bevel))
    else:
        for k in range(1, n_thick):
            t = k / n_thick
            rings.append((np.full(n_theta, hole_radius), y_bot + t * thickness))

    n_rings = len(rings)
    verts = np.empty((n_rings, n_theta, 3), dtype=np.float64)
    for p, (r_arr, y_val) in enumerate(rings):
        verts[p, :, 0] = r_arr * cos_t
        verts[p, :, 1] = y_val
        verts[p, :, 2] = r_arr * sin_t
    verts = verts.reshape(-1, 3)

    faces = []
    for p in range(n_rings):
        p_next = (p + 1) % n_rings
        row0 = p * n_theta
        row1 = p_next * n_theta
        for i in range(n_theta):
            i_next = (i + 1) % n_theta
            v00 = row0 + i
            v01 = row0 + i_next
            v10 = row1 + i
            v11 = row1 + i_next
            # Alternate diagonal per ring for symmetric triangulation
            if (p + i) % 2 == 0:
                faces.append((v00, v10, v11))
                faces.append((v00, v11, v01))
            else:
                faces.append((v00, v10, v01))
                faces.append((v01, v10, v11))

    f_arr = _ensure_outward_winding(verts, np.asarray(faces, dtype=np.int64))
    return verts, f_arr
