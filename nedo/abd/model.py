"""Data structures and builder for multi-body Affine Body Dynamics (ABD) in NeDO."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

from ..collision.topology import mesh_topology
from .geometry import build_inertia_proxy


@dataclass(frozen=True)
class ABDConfig:
    """Physics and contact parameters for coupled Cloth + ABD + Static simulation."""

    ortho_stiffness: float = 5.0e6  # Pa; orthogonality potential kappa in V_perp = kappa * V * ||AA^T - I||_F^2
    damping_rate: float = 0.0       # Exponential velocity damping rate (1/s) for ABD bodies
    # Contact parameters by pair type (None falls back to PhysicsConfig / Material defaults)
    abd_contact_radius: float = 0.003
    abd_contact_stiffness: float = 4.0e4
    abd_friction: float = 0.5
    abd_cloth_contact_radius: float = 0.003
    abd_cloth_contact_stiffness: float = 3.0e3
    abd_cloth_friction: float = 0.4


@dataclass
class ABDBodySpec:
    """Initial geometry, material, and kinematics for a single ABD rigid body."""

    vertices: np.ndarray            # (N_i, 3) closed surface vertices
    faces: np.ndarray               # (F_i, 3) triangle indices
    density: float = 1000.0         # kg/m^3
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_degrees: tuple[float, float, float] = (0.0, 0.0, 0.0)
    linear_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    angular_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ortho_stiffness: float | None = None
    inertia_eigen_floor: float | None = None
    friction: float | None = None
    pinned: bool = False


@dataclass
class ABDModel:
    """GPU-packed multi-body ABD representation using inertia-aligned 4-node proxy tetrahedra."""

    num_bodies: int
    rest_proxy: torch.Tensor          # (B, 4, 3) float32
    init_proxy: torch.Tensor          # (B, 4, 3) float32
    init_proxy_vel: torch.Tensor      # (B, 4, 3) float32
    b_matrix: torch.Tensor            # (B, 4, 3) float32: A_b = Y_b @ B_b = y_b.T @ b_matrix[b]
    volume: torch.Tensor              # (B,) float32
    mass: torch.Tensor                # (B,) float32
    node_mass: torch.Tensor           # (B,) float32 (= mass / 4)
    ortho_stiffness: torch.Tensor     # (B,) float32
    group_friction: torch.Tensor      # (B + 1,) float32; last entry is the static group floor
    pinned: torch.Tensor              # (B,) bool
    surface_rest: torch.Tensor        # (N_a, 3) float32 initial world surface positions
    surface_faces: torch.Tensor       # (F_a, 3) int64
    surface_edges: torch.Tensor       # (E_a, 2) int64
    vert_body: torch.Tensor           # (N_a,) int32
    vert_weights: torch.Tensor        # (N_a, 4) float32
    face_body: torch.Tensor           # (F_a,) int32
    edge_body: torch.Tensor           # (E_a,) int32
    surface_components: np.ndarray    # (N_a,) int64 (0..B-1)
    config: ABDConfig

    @property
    def num_surface_verts(self) -> int:
        return int(self.vert_body.shape[0])

    @property
    def num_surface_faces(self) -> int:
        return int(self.surface_faces.shape[0])

    @property
    def num_surface_edges(self) -> int:
        return int(self.surface_edges.shape[0])


def _euler_xyz_matrix(deg: tuple[float, float, float]) -> np.ndarray:
    rx, ry, rz = (math.radians(a) for a in deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return mz @ my @ mx


def build_abd_model(
    specs: list[ABDBodySpec],
    config: ABDConfig | None = None,
    device: str | torch.device = "cuda",
) -> ABDModel:
    """Build a GPU-packed ABDModel from a list of ABDBodySpec definitions."""
    config = config or ABDConfig()
    if not specs:
        raise ValueError("build_abd_model requires at least one ABDBodySpec")

    num_bodies = len(specs)
    rest_proxies = []
    init_proxies = []
    init_vels = []
    b_matrices = []
    volumes = []
    masses = []
    kappas = []
    frictions = []
    pinned_flags = []

    surf_rest_list = []
    surf_faces_list = []
    surf_edges_list = []
    vert_body_list = []
    vert_weights_list = []
    face_body_list = []
    edge_body_list = []
    comp_list = []

    v_offset = 0
    for b, spec in enumerate(specs):
        proxy = build_inertia_proxy(spec.vertices, spec.faces, eigen_floor=spec.inertia_eigen_floor)
        vol = proxy["volume"]
        mass = float(spec.density) * vol
        rot = _euler_xyz_matrix(spec.rotation_degrees)
        pos = np.asarray(spec.position, dtype=np.float64)
        lin_v = np.asarray(spec.linear_velocity, dtype=np.float64)
        ang_v = np.asarray(spec.angular_velocity, dtype=np.float64)

        rest_p = proxy["rest_proxy"]                 # (4, 3)
        rotated_p = rest_p @ rot.T                   # (4, 3)
        init_p = rotated_p + pos[None, :]            # (4, 3)
        vel_p = lin_v[None, :] + np.cross(ang_v[None, :], rotated_p)

        weights = proxy["weights"]                   # (N_i, 4)
        world_surf = weights @ init_p                # (N_i, 3)

        faces_t = torch.as_tensor(np.ascontiguousarray(spec.faces), dtype=torch.long)
        edges_t, _, _ = mesh_topology(faces_t)
        edges_np = edges_t.cpu().numpy()
        faces_np = np.asarray(spec.faces, dtype=np.int64)

        n_v = len(world_surf)
        n_f = len(faces_np)
        n_e = len(edges_np)

        rest_proxies.append(rest_p)
        init_proxies.append(init_p)
        init_vels.append(vel_p)
        b_matrices.append(proxy["b_matrix"])
        volumes.append(vol)
        masses.append(mass)
        kappas.append(config.ortho_stiffness if spec.ortho_stiffness is None else float(spec.ortho_stiffness))
        frictions.append(config.abd_friction if spec.friction is None else float(spec.friction))
        pinned_flags.append(bool(spec.pinned))

        surf_rest_list.append(world_surf)
        surf_faces_list.append(faces_np + v_offset)
        surf_edges_list.append(edges_np + v_offset)
        vert_body_list.append(np.full(n_v, b, dtype=np.int32))
        vert_weights_list.append(weights)
        face_body_list.append(np.full(n_f, b, dtype=np.int32))
        edge_body_list.append(np.full(n_e, b, dtype=np.int32))
        comp_list.append(np.full(n_v, b, dtype=np.int64))
        v_offset += n_v

    def _f32(arr):
        return torch.as_tensor(np.ascontiguousarray(arr, dtype=np.float32), dtype=torch.float32, device=device)

    def _i32(arr):
        return torch.as_tensor(np.ascontiguousarray(arr, dtype=np.int32), dtype=torch.int32, device=device)

    def _i64(arr):
        return torch.as_tensor(np.ascontiguousarray(arr, dtype=np.int64), dtype=torch.long, device=device)

    mass_t = _f32(masses)
    return ABDModel(
        num_bodies=num_bodies,
        rest_proxy=_f32(np.stack(rest_proxies, axis=0)),
        init_proxy=_f32(np.stack(init_proxies, axis=0)),
        init_proxy_vel=_f32(np.stack(init_vels, axis=0)),
        b_matrix=_f32(np.stack(b_matrices, axis=0)),
        volume=_f32(volumes),
        mass=mass_t,
        node_mass=mass_t * 0.25,
        ortho_stiffness=_f32(kappas),
        group_friction=_f32(frictions + [float(config.abd_friction)]),
        pinned=torch.as_tensor(pinned_flags, dtype=torch.bool, device=device),
        surface_rest=_f32(np.concatenate(surf_rest_list, axis=0)),
        surface_faces=_i64(np.concatenate(surf_faces_list, axis=0)),
        surface_edges=_i64(np.concatenate(surf_edges_list, axis=0)),
        vert_body=_i32(np.concatenate(vert_body_list, axis=0)),
        vert_weights=_f32(np.concatenate(vert_weights_list, axis=0)),
        face_body=_i32(np.concatenate(face_body_list, axis=0)),
        edge_body=_i32(np.concatenate(edge_body_list, axis=0)),
        surface_components=np.concatenate(comp_list, axis=0),
        config=config,
    )
