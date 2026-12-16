"""Procedural watertight pure-contact Articulated Ball-Jointed Doll (BJD), 2-layer cloth rings, and kinematic hooks.

Every joint in the BJD is a true mechanically captive ball-and-socket (spherical ball on a slender
neck enclosed inside a >180-degree slotted spherical socket shell whose aperture and slot widths
are strictly smaller than the ball diameter). All articulation is handled purely by Affine Body
Dynamics contact, friction, and Affine-DAT with zero artificial joint energies or constraints.
"""
from __future__ import annotations

import math

import numpy as np
import pyvista as pv
import trimesh

from .geometry import _ensure_outward_winding, compute_mesh_inertia
from .model import ABDBodySpec


# ---------------------------------------------------------------------------
# Smooth analytical Signed Distance Field (SDF) primitives
# ---------------------------------------------------------------------------

def _smin(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    """Polynomial smooth minimum (C1 fillet union)."""
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def _smax(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    """Polynomial smooth maximum (C1 smooth intersection / subtraction)."""
    return -_smin(-a, -b, k)


def _sd_sphere(p: np.ndarray, center, radius: float) -> np.ndarray:
    c = np.asarray(center, dtype=np.float64)
    return np.linalg.norm(p - c, axis=-1) - float(radius)


def _sd_ellipsoid(p: np.ndarray, center, radii) -> np.ndarray:
    c = np.asarray(center, dtype=np.float64)
    r = np.asarray(radii, dtype=np.float64)
    q = p - c
    k0 = np.linalg.norm(q / r, axis=-1)
    k1 = np.linalg.norm(q / (r * r), axis=-1)
    return np.where(k1 > 1e-12, k0 * (k0 - 1.0) / np.maximum(k1, 1e-12), -float(r.min()))


def _sd_tapered_capsule(p: np.ndarray, a, b, ra: float, rb: float) -> np.ndarray:
    """Smooth tapered capsule between points a (radius ra) and b (radius rb)."""
    pa = np.asarray(a, dtype=np.float64)
    pb = np.asarray(b, dtype=np.float64)
    ba = pb - pa
    l2 = float(np.dot(ba, ba))
    if l2 < 1e-12:
        return _sd_sphere(p, pa, max(ra, rb))
    t = np.clip(np.einsum("...i,i->...", p - pa, ba) / l2, 0.0, 1.0)
    closest = pa + t[..., None] * ba
    r = ra + t * (rb - ra)
    return np.linalg.norm(p - closest, axis=-1) - r


def _sd_torus_xy(p: np.ndarray, center, major_r: float, minor_r: float) -> np.ndarray:
    """Torus lying in the XY plane with hole axis along Z."""
    c = np.asarray(center, dtype=np.float64)
    q = p - c
    r_xy = np.hypot(q[..., 0], q[..., 1]) - float(major_r)
    return np.hypot(r_xy, q[..., 2]) - float(minor_r)


def _sd_cylinder_z(p: np.ndarray, center, radius: float) -> np.ndarray:
    c = np.asarray(center, dtype=np.float64)
    q = p - c
    return np.hypot(q[..., 0], q[..., 1]) - float(radius)


def _sd_open_cone(p: np.ndarray, apex, axis_dir, half_angle_rad: float) -> np.ndarray:
    """Infinite cone opening along `axis_dir` from `apex` (negative inside the cone)."""
    a = np.asarray(apex, dtype=np.float64)
    d = np.asarray(axis_dir, dtype=np.float64)
    d = d / np.linalg.norm(d)
    q = p - a
    proj = np.einsum("...i,i->...", q, d)
    perp = np.linalg.norm(q - proj[..., None] * d, axis=-1)
    c_ang = math.cos(half_angle_rad)
    s_ang = math.sin(half_angle_rad)
    dist_side = perp * c_ang - proj * s_ang
    return np.where(proj >= 0.0, dist_side, np.linalg.norm(q, axis=-1))


def _sd_bending_slot(
    p: np.ndarray,
    center,
    open_dir,
    bend_dir,
    max_angle_deg: float,
    slot_half_width: float,
) -> np.ndarray:
    """Exact SDF of a rounded bending slot extending from `open_dir` toward `bend_dir` by `max_angle_deg`.

    The slot width `2 * slot_half_width` is strictly smaller than the ball diameter `2 * r_ball`
    so the ball remains 100% mechanically captive while the slender limb neck glides freely into
    the slot up to `max_angle_deg`.
    """
    c = np.asarray(center, dtype=np.float64)
    e1 = np.asarray(open_dir, dtype=np.float64)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.asarray(bend_dir, dtype=np.float64)
    e2 = e2 - np.dot(e2, e1) * e1
    e2 = e2 / np.linalg.norm(e2)
    e3 = np.cross(e1, e2)

    q = p - c
    u1 = np.einsum("...i,i->...", q, e1)
    u2 = np.einsum("...i,i->...", q, e2)
    u3 = np.einsum("...i,i->...", q, e3)

    ang = math.radians(max_angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)

    # Distance to the 2D planar angular sector {r*(cos(t)*e1 + sin(t)*e2) : r >= 0, t in [0, ang]}
    # Check whether (u1, u2) lies inside the sector using exact signed cross products with both rays.
    in_sector = (u2 >= 0.0) & (u1 * sa - u2 * ca >= 0.0) & ((u1 >= 0.0) | (ang > 0.5 * math.pi))
    if ang > 0.5 * math.pi:
        # For obtuse angles, sector is union of {u2 >= 0, u1 >= 0} and {u1*sa - u2*ca >= 0, u2 >= 0}
        in_sector = (u2 >= 0.0) & (u1 * sa - u2 * ca >= 0.0)

    # Distance to ray 0 (along e1, t >= 0)
    t0 = np.maximum(u1, 0.0)
    d_ray0 = np.sqrt((u1 - t0) ** 2 + u2 ** 2 + u3 ** 2)

    # Distance to ray 1 (along ca*e1 + sa*e2, t >= 0)
    proj1 = np.maximum(u1 * ca + u2 * sa, 0.0)
    d_ray1 = np.sqrt((u1 - proj1 * ca) ** 2 + (u2 - proj1 * sa) ** 2 + u3 ** 2)

    d_sector = np.where(in_sector, np.abs(u3), np.minimum(d_ray0, d_ray1))
    return d_sector - float(slot_half_width)


def _add_captive_socket_shell(
    sdf: np.ndarray,
    p: np.ndarray,
    center,
    r_outer: float,
    blend_k: float = 0.008,
) -> np.ndarray:
    """Smoothly fuse a solid outer spherical housing shell onto the parent body before carving."""
    return _smin(sdf, _sd_sphere(p, center, r_outer), blend_k)


def _carve_captive_socket(
    sdf: np.ndarray,
    p: np.ndarray,
    center,
    r_in: float,
    open_dir,
    aperture_half_angle_deg: float = 43.0,
    slots: list[tuple[tuple[float, float, float], float, float]] | None = None,
    blend_k: float = 0.0028,
) -> np.ndarray:
    """Carve a >180-degree mechanically captive spherical cavity + aperture + optional bending slots.

    Each entry in `slots` is `(bend_dir, max_angle_deg, slot_half_width)`.
    Because `r_in * sin(aperture_half_angle_deg) < r_ball` and `slot_half_width < r_ball`,
    the ball inside the cavity is topologically and geometrically unable to escape.
    """
    cavity = _sd_sphere(p, center, r_in)
    cone = _sd_open_cone(p, center, open_dir, math.radians(aperture_half_angle_deg))
    opening = cone
    if slots:
        for bend_dir, max_ang, half_w in slots:
            slot_sd = _sd_bending_slot(p, center, open_dir, bend_dir, max_ang, half_w)
            opening = _smin(opening, slot_sd, blend_k)
    full_cut = _smin(cavity, opening, blend_k)
    return _smax(sdf, -full_cut, blend_k)


def _extract_sdf_mesh(
    sdf_fn,
    bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    *,
    voxel_size: float = 0.0024,
    target_faces: int = 750,
    smooth_iters: int = 8,
    expected_euler: int | None = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a clean, watertight, outward-oriented triangle mesh from an analytical SDF."""
    (x0, x1), (y0, y1), (z0, z1) = bounds
    nx = max(28, int(math.ceil((x1 - x0) / voxel_size)) + 1)
    ny = max(28, int(math.ceil((y1 - y0) / voxel_size)) + 1)
    nz = max(28, int(math.ceil((z1 - z0) / voxel_size)) + 1)

    xs = np.linspace(x0, x1, nx, dtype=np.float64)
    ys = np.linspace(y0, y1, ny, dtype=np.float64)
    zs = np.linspace(z0, z1, nz, dtype=np.float64)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack((gx, gy, gz), axis=-1)
    vals = sdf_fn(pts)

    grid = pv.ImageData(
        dimensions=(nx, ny, nz),
        spacing=((x1 - x0) / (nx - 1), (y1 - y0) / (ny - 1), (z1 - z0) / (nz - 1)),
        origin=(x0, y0, z0),
    )
    grid.point_data["sdf"] = vals.ravel(order="F")
    surf = grid.contour([0.0], scalars="sdf").triangulate().extract_largest()

    cur_faces = surf.n_cells
    if cur_faces > target_faces:
        reduction = max(0.0, min(0.95, 1.0 - float(target_faces) / float(cur_faces)))
        surf = surf.decimate(reduction, volume_preservation=True)

    if smooth_iters > 0:
        surf = surf.smooth_taubin(n_iter=smooth_iters, pass_band=0.12)

    verts = np.asarray(surf.points, dtype=np.float64)
    faces = np.asarray(surf.faces, dtype=np.int64).reshape(-1, 4)[:, 1:4]
    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    verts = np.asarray(tm.vertices, dtype=np.float64)
    faces = _ensure_outward_winding(verts, np.asarray(tm.faces, dtype=np.int64))
    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    if not tm.is_watertight:
        raise RuntimeError(f"Extracted BJD SDF mesh is not watertight (faces={len(faces)})")
    if expected_euler is not None and tm.euler_number != expected_euler:
        raise RuntimeError(
            f"Unexpected Euler characteristic: got {tm.euler_number}, expected {expected_euler}"
        )
    return verts, faces


# ---------------------------------------------------------------------------
# Pure-Contact Articulated 11-body Ball-Jointed Doll builder
# ---------------------------------------------------------------------------

def build_bjd_doll(
    *,
    scale: float = 1.0,
    base_y_offset: float = 0.0,
    density: float = 260.0,
    part_density_multipliers: dict[str, float] | None = None,
    socket_gap: float = 0.0040,
    ortho_stiffness: float | None = None,
    friction: float | None = None,
):
    """Build an 11-part pure-contact sculpted Ball-Jointed Doll with captive slotted ball joints.

    Body indices (10 mechanically captive ball-and-socket joints, ZERO artificial joint constraints):
      0: head (genus-2 with 2 integral pierced ear loops + captive neck socket)
      1: chest (neck ball + captive shoulder sockets + captive waist socket)
      2: pelvis (waist ball + captive slotted hip sockets)
      3, 4: left upper arm (shoulder ball + captive slotted elbow socket), left forearm+hand (elbow ball)
      5, 6: right upper arm, right forearm+hand
      7, 8: left thigh (hip ball + captive slotted knee socket), left shin+foot (knee ball)
      9, 10: right thigh, right shin+foot

    Returns:
        dict with keys:
          specs: list[ABDBodySpec]
          names: list[str]
          ear_centers: tuple[np.ndarray, np.ndarray]  # (left, right) world centers of ear holes
          ear_major_radius: float
          ear_tube_radius: float
          ear_top_y: float                            # centerline y of top bar of ear loops
    """
    s = float(scale)
    dy = float(base_y_offset)
    gap = float(socket_gap)
    wall = 0.0085 * s
    mults = part_density_multipliers or {}

    def P(x: float, y: float, z: float) -> np.ndarray:
        return np.array([x * s, y * s + dy, z * s], dtype=np.float64)

    # Canonical landmark coordinates (at scale=1.0, ~0.82 m tall mechanical BJD)
    head_c = P(0.0, 0.875, 0.0)
    ear_major_r = 0.038 * s
    ear_tube_r = 0.011 * s
    ear_l = P(-0.088, 0.952, 0.0)
    ear_r = P(+0.088, 0.952, 0.0)
    ear_top_y = float(ear_l[1] + ear_major_r)

    p_neck = P(0.0, 0.775, -0.003)
    p_waist = P(0.0, 0.595, 0.0)
    p_sh_l, p_sh_r = P(-0.088, 0.708, 0.0), P(+0.088, 0.708, 0.0)
    p_elb_l, p_elb_r = P(-0.106, 0.556, 0.0), P(+0.106, 0.556, 0.0)
    p_hip_l, p_hip_r = P(-0.050, 0.502, 0.0), P(+0.050, 0.502, 0.0)
    p_knee_l, p_knee_r = P(-0.052, 0.324, 0.0), P(+0.052, 0.324, 0.0)

    # Joint ball radii (every ball strictly larger than its mating aperture & slot widths!)
    r_neck = 0.023 * s
    r_waist = 0.026 * s
    r_sh = 0.0205 * s
    r_elb = 0.0185 * s
    r_hip = 0.024 * s
    r_knee = 0.0205 * s

    pad = 0.018 * s

    # --- 0. HEAD (genus-2 with 2 integral pierced ear loops + captive neck socket) ---
    def sdf_head(p):
        cranium = _sd_ellipsoid(p, head_c, (0.077 * s, 0.079 * s, 0.073 * s))
        chin = _sd_ellipsoid(p, head_c + np.array([0.0, -0.036 * s, 0.012 * s]), (0.054 * s, 0.044 * s, 0.054 * s))
        head = _smin(cranium, chin, 0.022 * s)
        # Cute sculpted face features on +Z so orientation is clearly visible
        nose = _sd_sphere(p, head_c + np.array([0.0, -0.014 * s, 0.073 * s]), 0.010 * s)
        head = _smin(head, nose, 0.007 * s)
        eye_l = _sd_sphere(p, head_c + np.array([-0.027 * s, 0.006 * s, 0.078 * s]), 0.016 * s)
        eye_r = _sd_sphere(p, head_c + np.array([+0.027 * s, 0.006 * s, 0.078 * s]), 0.016 * s)
        head = _smax(head, -eye_l, 0.006 * s)
        head = _smax(head, -eye_r, 0.006 * s)
        # Captive neck socket housing at base of skull
        head = _add_captive_socket_shell(head, p, p_neck, r_neck + gap + wall, blend_k=0.012 * s)
        # Integral pierced loop ears
        t_l = _sd_torus_xy(p, ear_l, ear_major_r, ear_tube_r)
        t_r = _sd_torus_xy(p, ear_r, ear_major_r, ear_tube_r)
        head = _smin(head, t_l, 0.009 * s)
        head = _smin(head, t_r, 0.009 * s)
        # Guarantee unobstructed clean circular ear holes
        hole_r = ear_major_r - ear_tube_r - 0.0005 * s
        head = _smax(head, -_sd_cylinder_z(p, ear_l, hole_r), 0.003 * s)
        head = _smax(head, -_sd_cylinder_z(p, ear_r, hole_r), 0.003 * s)
        # Pure circular captive neck socket (r_aper = 0.027*sin(38 deg) = 0.0166 << r_neck = 0.023)
        head = _carve_captive_socket(
            head, p, p_neck, r_neck + gap, (0.0, -1.0, 0.0),
            aperture_half_angle_deg=38.0,
            slots=None,
            blend_k=0.0024 * s,
        )
        return head

    head_v, head_f = _extract_sdf_mesh(
        sdf_head,
        bounds=(
            (float(ear_l[0] - ear_major_r - ear_tube_r - pad), float(ear_r[0] + ear_major_r + ear_tube_r + pad)),
            (float(p_neck[1] - (r_neck + gap + wall) - pad), float(ear_top_y + ear_tube_r + pad)),
            (-0.095 * s, 0.100 * s),
        ),
        voxel_size=0.0026 * s,
        target_faces=1400,
        smooth_iters=8,
        expected_euler=-2,  # Genus 2 (two ear holes)
    )

    # --- 1. CHEST / UPPER TORSO (neck ball + captive shoulder & waist sockets) ---
    def sdf_chest(p):
        neck_ball = _sd_sphere(p, p_neck, r_neck)
        neck_stem = _sd_tapered_capsule(p, p_neck, P(0.0, 0.728, -0.002), 0.0076 * s, 0.0090 * s)
        upper = _sd_ellipsoid(p, P(0.0, 0.696, 0.0), (0.056 * s, 0.044 * s, 0.036 * s))
        lower = _sd_ellipsoid(p, P(0.0, 0.638, 0.0), (0.044 * s, 0.046 * s, 0.032 * s))
        chest = _smin(upper, lower, 0.018 * s)
        # Solid outer housings for shoulder & waist captive sockets
        chest = _add_captive_socket_shell(chest, p, p_sh_l, r_sh + gap + wall, blend_k=0.012 * s)
        chest = _add_captive_socket_shell(chest, p, p_sh_r, r_sh + gap + wall, blend_k=0.012 * s)
        chest = _add_captive_socket_shell(chest, p, p_waist, r_waist + gap + wall, blend_k=0.012 * s)
        # Fuse neck stem + neck ball smoothly
        chest = _smin(chest, neck_stem, 0.008 * s)
        chest = _smin(chest, neck_ball, 0.002 * s)
        # Carve captive shoulder sockets (tight circular lip + narrow swing slots << 2*r_sh)
        chest = _carve_captive_socket(
            chest, p, p_sh_l, r_sh + gap, (-0.18, -0.98, 0.0),
            aperture_half_angle_deg=37.0,
            slots=[
                ((0.0, 0.0, +1.0), 75.0, 0.0110 * s),
                ((-1.0, 0.0, 0.0), 65.0, 0.0110 * s),
            ],
            blend_k=0.0022 * s,
        )
        chest = _carve_captive_socket(
            chest, p, p_sh_r, r_sh + gap, (+0.18, -0.98, 0.0),
            aperture_half_angle_deg=37.0,
            slots=[
                ((0.0, 0.0, +1.0), 75.0, 0.0110 * s),
                ((+1.0, 0.0, 0.0), 65.0, 0.0110 * s),
            ],
            blend_k=0.0022 * s,
        )
        # Pure circular captive waist socket (r_aper = 0.030*sin(37 deg) = 0.0180 << r_waist = 0.026!)
        chest = _carve_captive_socket(
            chest, p, p_waist, r_waist + gap, (0.0, -1.0, 0.0),
            aperture_half_angle_deg=37.0,
            slots=None,
            blend_k=0.0024 * s,
        )
        return chest

    chest_v, chest_f = _extract_sdf_mesh(
        sdf_chest,
        bounds=(
            (float(p_sh_l[0] - (r_sh + gap + wall) - pad), float(p_sh_r[0] + (r_sh + gap + wall) + pad)),
            (float(p_waist[1] - (r_waist + gap + wall) - pad), float(p_neck[1] + r_neck + pad)),
            (-0.062 * s, 0.062 * s),
        ),
        voxel_size=0.0025 * s,
        target_faces=1250,
        smooth_iters=8,
        expected_euler=2,
    )

    # --- 2. PELVIS / HIPS (waist ball + captive slotted hip sockets) ---
    def sdf_pelvis(p):
        waist_ball = _sd_sphere(p, p_waist, r_waist)
        waist_stem = _sd_tapered_capsule(p, p_waist, P(0.0, 0.545, 0.0), 0.0086 * s, 0.0108 * s)
        hips = _sd_ellipsoid(p, P(0.0, 0.528, 0.0), (0.056 * s, 0.036 * s, 0.036 * s))
        pelvis = _smin(hips, waist_stem, 0.010 * s)
        pelvis = _add_captive_socket_shell(pelvis, p, p_hip_l, r_hip + gap + wall, blend_k=0.012 * s)
        pelvis = _add_captive_socket_shell(pelvis, p, p_hip_r, r_hip + gap + wall, blend_k=0.012 * s)
        pelvis = _smin(pelvis, waist_ball, 0.002 * s)
        # Captive hip sockets: tight circular lip + narrow sagittal forward/back swing slots (24mm << 48mm ball!)
        pelvis = _carve_captive_socket(
            pelvis, p, p_hip_l, r_hip + gap, (-0.05, -1.0, 0.0),
            aperture_half_angle_deg=36.0,
            slots=[
                ((0.0, 0.0, +1.0), 75.0, 0.0120 * s),
                ((0.0, 0.0, -1.0), 58.0, 0.0120 * s),
            ],
            blend_k=0.0022 * s,
        )
        pelvis = _carve_captive_socket(
            pelvis, p, p_hip_r, r_hip + gap, (+0.05, -1.0, 0.0),
            aperture_half_angle_deg=36.0,
            slots=[
                ((0.0, 0.0, +1.0), 75.0, 0.0120 * s),
                ((0.0, 0.0, -1.0), 58.0, 0.0120 * s),
            ],
            blend_k=0.0022 * s,
        )
        return pelvis

    pelvis_v, pelvis_f = _extract_sdf_mesh(
        sdf_pelvis,
        bounds=(
            (float(p_hip_l[0] - (r_hip + gap + wall) - pad), float(p_hip_r[0] + (r_hip + gap + wall) + pad)),
            (float(p_hip_l[1] - (r_hip + gap + wall) - pad), float(p_waist[1] + r_waist + pad)),
            (-0.062 * s, 0.062 * s),
        ),
        voxel_size=0.0024 * s,
        target_faces=1050,
        smooth_iters=8,
        expected_euler=2,
    )

    def _mirror_x(v: np.ndarray, f: np.ndarray):
        vm = v.copy()
        vm[:, 0] *= -1.0
        fm = f[:, [0, 2, 1]].copy()
        return vm, fm

    # --- 3 & 5. UPPER ARMS (shoulder ball + captive forward-slotted elbow socket) ---
    def sdf_upper_arm_l(p):
        ball = _sd_sphere(p, p_sh_l, r_sh)
        neck_end = P(-0.095, 0.664, 0.0)
        stem = _sd_tapered_capsule(p, p_sh_l, neck_end, 0.0072 * s, 0.0076 * s)
        shaft = _sd_tapered_capsule(p, P(-0.097, 0.652, 0.0), P(-0.104, 0.586, 0.0), 0.0175 * s, 0.0165 * s)
        arm = _smin(shaft, stem, 0.006 * s)
        arm = _add_captive_socket_shell(arm, p, p_elb_l, r_elb + gap + wall, blend_k=0.012 * s)
        arm = _smin(arm, ball, 0.002 * s)
        # Captive elbow socket with forward (+Z) 90-degree bending slot
        arm = _carve_captive_socket(
            arm, p, p_elb_l, r_elb + gap, (0.0, -1.0, 0.0),
            aperture_half_angle_deg=37.0,
            slots=[((0.0, 0.0, +1.0), 92.0, 0.0104 * s)],
            blend_k=0.0022 * s,
        )
        return arm

    ua_l_v, ua_l_f = _extract_sdf_mesh(
        sdf_upper_arm_l,
        bounds=(
            (float(p_elb_l[0] - (r_elb + gap + wall) - pad), float(p_sh_l[0] + r_sh + pad)),
            (float(p_elb_l[1] - (r_elb + gap + wall) - pad), float(p_sh_l[1] + r_sh + pad)),
            (-0.048 * s, 0.048 * s),
        ),
        voxel_size=0.0022 * s,
        target_faces=760,
        smooth_iters=8,
        expected_euler=2,
    )
    ua_r_v, ua_r_f = _mirror_x(ua_l_v, ua_l_f)

    # --- 4 & 6. FOREARMS + HANDS (elbow ball + graceful tapered forearm + sculpted doll hand) ---
    def sdf_forearm_l(p):
        ball = _sd_sphere(p, p_elb_l, r_elb)
        neck_end = P(-0.106, 0.516, 0.0)
        stem = _sd_tapered_capsule(p, p_elb_l, neck_end, 0.0068 * s, 0.0072 * s)
        shaft = _sd_tapered_capsule(p, P(-0.106, 0.504, 0.0), P(-0.109, 0.422, 0.006), 0.0155 * s, 0.0110 * s)
        hand = _sd_ellipsoid(p, P(-0.110, 0.394, 0.010), (0.0105 * s, 0.026 * s, 0.016 * s))
        thumb = _sd_tapered_capsule(p, P(-0.106, 0.406, 0.014), P(-0.100, 0.396, 0.026), 0.0055 * s, 0.0048 * s)
        fa = _smin(shaft, stem, 0.005 * s)
        fa = _smin(fa, hand, 0.007 * s)
        fa = _smin(fa, thumb, 0.004 * s)
        fa = _smin(fa, ball, 0.002 * s)
        return fa

    fa_l_v, fa_l_f = _extract_sdf_mesh(
        sdf_forearm_l,
        bounds=(
            (float(p_elb_l[0] - 0.036 * s), float(p_elb_l[0] + 0.036 * s)),
            (float(0.358 * s + dy), float(p_elb_l[1] + r_elb + pad)),
            (-0.036 * s, 0.048 * s),
        ),
        voxel_size=0.0022 * s,
        target_faces=580,
        smooth_iters=8,
        expected_euler=2,
    )
    fa_r_v, fa_r_f = _mirror_x(fa_l_v, fa_l_f)

    # --- 7 & 9. THIGHS (hip ball + captive backward-slotted knee socket) ---
    def sdf_thigh_l(p):
        ball = _sd_sphere(p, p_hip_l, r_hip)
        neck_end = P(-0.051, 0.454, 0.0)
        stem = _sd_tapered_capsule(p, p_hip_l, neck_end, 0.0080 * s, 0.0085 * s)
        shaft = _sd_tapered_capsule(p, P(-0.051, 0.438, 0.0), P(-0.052, 0.358, 0.0), 0.0250 * s, 0.0210 * s)
        thigh = _smin(shaft, stem, 0.007 * s)
        thigh = _add_captive_socket_shell(thigh, p, p_knee_l, r_knee + gap + wall, blend_k=0.012 * s)
        thigh = _smin(thigh, ball, 0.002 * s)
        # Captive knee socket with backward (-Z) 95-degree bending slot
        thigh = _carve_captive_socket(
            thigh, p, p_knee_l, r_knee + gap, (0.0, -1.0, 0.0),
            aperture_half_angle_deg=37.0,
            slots=[((0.0, 0.0, -1.0), 95.0, 0.0112 * s)],
            blend_k=0.0022 * s,
        )
        return thigh

    th_l_v, th_l_f = _extract_sdf_mesh(
        sdf_thigh_l,
        bounds=(
            (float(p_knee_l[0] - (r_knee + gap + wall) - pad), float(p_hip_l[0] + (r_knee + gap + wall) + pad)),
            (float(p_knee_l[1] - (r_knee + gap + wall) - pad), float(p_hip_l[1] + r_hip + pad)),
            (-0.052 * s, 0.052 * s),
        ),
        voxel_size=0.0024 * s,
        target_faces=800,
        smooth_iters=8,
        expected_euler=2,
    )
    th_r_v, th_r_f = _mirror_x(th_l_v, th_l_f)

    # --- 8 & 10. SHINS + FEET (knee ball + sculpted calf + cute BJD foot) ---
    def sdf_shin_l(p):
        ball = _sd_sphere(p, p_knee_l, r_knee)
        neck_end = P(-0.052, 0.280, 0.0)
        stem = _sd_tapered_capsule(p, p_knee_l, neck_end, 0.0074 * s, 0.0078 * s)
        calf_top = _sd_tapered_capsule(p, P(-0.052, 0.268, 0.0), P(-0.052, 0.232, -0.003), 0.0195 * s, 0.0210 * s)
        calf_bot = _sd_tapered_capsule(p, P(-0.052, 0.232, -0.003), P(-0.052, 0.162, 0.0), 0.0205 * s, 0.0135 * s)
        foot = _sd_tapered_capsule(p, P(-0.052, 0.148, -0.006), P(-0.052, 0.145, 0.042), 0.0140 * s, 0.0155 * s)
        shin = _smin(calf_top, calf_bot, 0.008 * s)
        shin = _smin(shin, stem, 0.006 * s)
        shin = _smin(shin, foot, 0.008 * s)
        shin = _smax(shin, -(p[..., 1] - (0.132 * s + dy)), 0.004 * s)
        shin = _smin(shin, ball, 0.002 * s)
        return shin

    sh_l_v, sh_l_f = _extract_sdf_mesh(
        sdf_shin_l,
        bounds=(
            (float(p_knee_l[0] - 0.038 * s), float(p_knee_l[0] + 0.038 * s)),
            (float(0.120 * s + dy), float(p_knee_l[1] + r_knee + pad)),
            (-0.038 * s, 0.072 * s),
        ),
        voxel_size=0.0022 * s,
        target_faces=640,
        smooth_iters=8,
        expected_euler=2,
    )
    sh_r_v, sh_r_f = _mirror_x(sh_l_v, sh_l_f)

    parts = [
        ("head", head_v, head_f),
        ("chest", chest_v, chest_f),
        ("pelvis", pelvis_v, pelvis_f),
        ("upper_arm_l", ua_l_v, ua_l_f),
        ("forearm_l", fa_l_v, fa_l_f),
        ("upper_arm_r", ua_r_v, ua_r_f),
        ("forearm_r", fa_r_v, fa_r_f),
        ("thigh_l", th_l_v, th_l_f),
        ("shin_l", sh_l_v, sh_l_f),
        ("thigh_r", th_r_v, th_r_f),
        ("shin_r", sh_r_v, sh_r_f),
    ]

    specs: list[ABDBodySpec] = []
    names: list[str] = []
    for name, verts, faces in parts:
        _, com, _, centered = compute_mesh_inertia(verts, faces)
        part_rho = float(density) * float(mults.get(name, 1.0))
        specs.append(
            ABDBodySpec(
                vertices=centered,
                faces=faces,
                density=part_rho,
                position=tuple(float(c) for c in com),
                rotation_degrees=(0.0, 0.0, 0.0),
                ortho_stiffness=ortho_stiffness,
                friction=friction,
            )
        )
        names.append(name)

    return {
        "specs": specs,
        "names": names,
        "ear_centers": (ear_l, ear_r),
        "ear_major_radius": ear_major_r,
        "ear_tube_radius": ear_tube_r,
        "ear_top_y": ear_top_y,
    }


# ---------------------------------------------------------------------------
# Watertight U-shaped kinematic green hanging hook
# ---------------------------------------------------------------------------

def make_u_hook(
    *,
    u_radius: float = 0.044,
    arm_height: float = 0.095,
    tube_radius: float = 0.011,
    n_arc: int = 24,
    n_arm: int = 8,
    n_tube: int = 12,
    n_cap: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a watertight U-shaped hanging bracket in the XY plane with hemispherical end caps.

    Local frame origin (0, 0, 0) is at the bottom saddle centerline of the U-curve, so the
    bottom semicircle center sits at (0, +u_radius, 0) and the two vertical arms extend up
    to y = u_radius + arm_height.
    """
    R = float(u_radius)
    H = float(arm_height)
    r = float(tube_radius)
    n_arc = max(10, int(n_arc))
    n_arm = max(2, int(n_arm))
    n_tube = max(6, int(n_tube))
    n_cap = max(3, int(n_cap))

    pts = []
    tans = []
    for i in range(n_arm):
        frac = i / n_arm
        pts.append((-R, R + H * (1.0 - frac), 0.0))
        tans.append((0.0, -1.0, 0.0))
    for i in range(n_arc + 1):
        th = math.pi + math.pi * (i / n_arc)
        pts.append((R * math.cos(th), R + R * math.sin(th), 0.0))
        tans.append((-math.sin(th), math.cos(th), 0.0))
    for i in range(1, n_arm + 1):
        frac = i / n_arm
        pts.append((+R, R + H * frac, 0.0))
        tans.append((0.0, 1.0, 0.0))

    pts_arr = np.asarray(pts, dtype=np.float64)
    tans_arr = np.asarray(tans, dtype=np.float64)
    tans_arr /= np.linalg.norm(tans_arr, axis=1, keepdims=True)
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    phi = np.linspace(0.0, 2.0 * math.pi, n_tube, endpoint=False)
    c_phi, s_phi = np.cos(phi), np.sin(phi)

    rings = []
    start_p, start_t = pts_arr[0], tans_arr[0]
    start_n = np.cross(start_t, z_axis)
    start_n /= np.linalg.norm(start_n)
    start_pole = start_p - r * start_t
    for k in range(1, n_cap):
        lat = 0.5 * math.pi * (k / n_cap)
        rad = r * math.sin(lat)
        ax = -r * math.cos(lat)
        rings.append(start_p + ax * start_t + rad * (c_phi[:, None] * start_n + s_phi[:, None] * z_axis))

    for p, t in zip(pts_arr, tans_arr):
        n_vec = np.cross(t, z_axis)
        n_vec /= np.linalg.norm(n_vec)
        rings.append(p + r * (c_phi[:, None] * n_vec + s_phi[:, None] * z_axis))

    end_p, end_t = pts_arr[-1], tans_arr[-1]
    end_n = np.cross(end_t, z_axis)
    end_n /= np.linalg.norm(end_n)
    end_pole = end_p + r * end_t
    for k in range(1, n_cap):
        lat = 0.5 * math.pi * (1.0 - k / n_cap)
        rad = r * math.sin(lat)
        ax = r * math.cos(lat)
        rings.append(end_p + ax * end_t + rad * (c_phi[:, None] * end_n + s_phi[:, None] * z_axis))

    verts = [start_pole]
    ring_offsets = []
    for ring in rings:
        ring_offsets.append(len(verts))
        verts.extend(ring)
    end_pole_idx = len(verts)
    verts.append(end_pole)
    v_arr = np.asarray(verts, dtype=np.float64)

    faces = []
    r0 = ring_offsets[0]
    for j in range(n_tube):
        j2 = (j + 1) % n_tube
        faces.append((0, r0 + j2, r0 + j))
    for idx in range(len(ring_offsets) - 1):
        a0 = ring_offsets[idx]
        b0 = ring_offsets[idx + 1]
        for j in range(n_tube):
            j2 = (j + 1) % n_tube
            faces.append((a0 + j, a0 + j2, b0 + j2))
            faces.append((a0 + j, b0 + j2, b0 + j))
    rl = ring_offsets[-1]
    for j in range(n_tube):
        j2 = (j + 1) % n_tube
        faces.append((end_pole_idx, rl + j, rl + j2))

    f_arr = _ensure_outward_winding(v_arr, np.asarray(faces, dtype=np.int64))
    return v_arr, f_arr


# ---------------------------------------------------------------------------
# 2-layer enclosed cloth rings (closed seamless ribbon loops in YZ plane)
# ---------------------------------------------------------------------------

def make_cloth_ring_ribbon(
    *,
    x_center: float,
    y_bottom_bar: float,
    y_top_bar: float,
    loop_radius: float,
    width: float,
    n_u: int = 84,
    n_w: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a seamless enclosed cloth ribbon loop in the YZ plane (width along X).

    The centerline is a vertical stadium (capsule loop) whose top semicircle wraps around
    (x_center, y_top_bar, 0) and bottom semicircle wraps around (x_center, y_bottom_bar, 0)
    with radius `loop_radius`.
    """
    R = float(loop_radius)
    W = float(width)
    span = float(y_top_bar - y_bottom_bar)
    if span <= 0.0:
        raise ValueError("y_top_bar must be above y_bottom_bar")
    n_u = max(24, int(n_u))
    n_w = max(2, int(n_w))

    arc = math.pi * R
    perim = 2.0 * span + 2.0 * arc
    yz = np.empty((n_u, 2), dtype=np.float64)
    for i in range(n_u):
        s = (i / n_u) * perim
        if s < span:
            yz[i] = (y_bottom_bar + s, +R)
        elif s < span + arc:
            th = (s - span) / R
            yz[i] = (y_top_bar + R * math.sin(th), R * math.cos(th))
        elif s < 2.0 * span + arc:
            u_s = s - span - arc
            yz[i] = (y_top_bar - u_s, -R)
        else:
            th = math.pi + (s - 2.0 * span - arc) / R
            yz[i] = (y_bottom_bar + R * math.sin(th), R * math.cos(th))

    xs = np.linspace(x_center - 0.5 * W, x_center + 0.5 * W, n_w, dtype=np.float64)
    verts = np.empty((n_u, n_w, 3), dtype=np.float64)
    verts[:, :, 0] = xs[None, :]
    verts[:, :, 1] = yz[:, None, 0]
    verts[:, :, 2] = yz[:, None, 1]
    v_arr = verts.reshape(-1, 3)

    faces = []
    for i in range(n_u):
        i2 = (i + 1) % n_u
        for j in range(n_w - 1):
            a = i * n_w + j
            b = i * n_w + (j + 1)
            c = i2 * n_w + (j + 1)
            d = i2 * n_w + j
            if (i + j) % 2 == 0:
                faces.append((a, b, c))
                faces.append((a, c, d))
            else:
                faces.append((a, b, d))
                faces.append((b, c, d))
    return v_arr, np.asarray(faces, dtype=np.int64)
