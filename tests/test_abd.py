"""Unit and GPU physics verification tests for Training-Free ABD in NeDO."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh
import warp as wp

from nedo.abd import (
    ABDBodySpec,
    ABDConfig,
    ABDOptimizer,
    ABDSolver,
    build_abd_model,
    make_regular_dodecahedron,
    make_stellated_dodecahedron,
    make_subdivided_box,
    make_table_with_hole,
)
from nedo.abd.geometry import build_inertia_proxy
from nedo.abd.kernels import abd_internal_energy, abd_internal_gradient
from nedo.config import Material, PhysicsConfig, SolverConfig, inference_weights, load_checkpoint
from nedo.model import ModelBuilder
from nedo.nn.network import LearnedOptimizer, MeshGraph
from nedo.state import History
from nedo.warp_utils import from_torch


def test_procedural_meshes_watertight_and_well_formed():
    meshes = {
        "dodecahedron": make_regular_dodecahedron(0.14, subdivisions=1),
        "star": make_stellated_dodecahedron(0.16, core_ratio=0.50, subdivisions=1),
        "box": make_subdivided_box((0.18, 0.14, 0.12), subdivisions=2),
        "table_hole": make_table_with_hole(1.2, 0.24, 0.06, bevel=0.01),
    }
    for name, (v, f) in meshes.items():
        m = trimesh.Trimesh(vertices=v, faces=f, process=False)
        assert m.is_watertight, f"{name} is not watertight"
        assert m.volume > 0.0, f"{name} must have positive outward volume, got {m.volume}"
        assert (m.area_faces > 1e-10).all(), f"{name} has degenerate faces"


def test_inertia_proxy_exact_kinetic_energy_and_bijection():
    for v, f in (
        make_regular_dodecahedron(0.15, subdivisions=1),
        make_stellated_dodecahedron(0.16, core_ratio=0.48, subdivisions=1),
        make_subdivided_box((0.20, 0.12, 0.08), subdivisions=1),
    ):
        proxy = build_inertia_proxy(v, f)
        rest_y = proxy["rest_proxy"]  # (4, 3)
        b_mat = proxy["b_matrix"]     # (4, 3)
        sigma = proxy["sigma"]        # (3, 3)
        w = proxy["weights"]          # (N, 4)
        centered = proxy["centered_verts"]

        # 1. Zero mean and exact inertia covariance match
        np.testing.assert_allclose(rest_y.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(0.25 * (rest_y.T @ rest_y), sigma, atol=1e-12)
        np.testing.assert_allclose(rest_y.T @ b_mat, np.eye(3), atol=1e-12)

        # 2. Exact arbitrary affine transform bijection
        rng = np.random.default_rng(42)
        A = np.eye(3) + 0.15 * rng.standard_normal((3, 3))
        p = rng.standard_normal(3)
        y = rest_y @ A.T + p[None, :]
        np.testing.assert_allclose(y.T @ b_mat, A, atol=1e-12)
        np.testing.assert_allclose(y.mean(axis=0), p, atol=1e-12)
        np.testing.assert_allclose(w @ y, centered @ A.T + p[None, :], atol=1e-12)

        # 3. Exact kinetic energy equivalence
        A_dot = rng.standard_normal((3, 3))
        p_dot = rng.standard_normal(3)
        y_dot = rest_y @ A_dot.T + p_dot[None, :]
        mass = 3.7
        ke_proxy = 0.5 * (mass / 4.0) * np.sum(y_dot ** 2)
        ke_abd = 0.5 * mass * np.dot(p_dot, p_dot) + 0.5 * mass * np.trace(A_dot @ sigma @ A_dot.T)
        np.testing.assert_allclose(ke_proxy, ke_abd, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_abd_internal_gradient_matches_finite_differences():
    wp.init()
    device = torch.device("cuda")
    v1, f1 = make_regular_dodecahedron(0.14, subdivisions=1)
    v2, f2 = make_stellated_dodecahedron(0.16, core_ratio=0.48, subdivisions=1)
    model = build_abd_model(
        [
            ABDBodySpec(v1, f1, density=800.0, position=(0.0, 0.4, 0.0), rotation_degrees=(15, 25, 35)),
            ABDBodySpec(v2, f2, density=1200.0, position=(0.3, 0.5, -0.1), rotation_degrees=(-20, 40, 10)),
        ],
        ABDConfig(ortho_stiffness=1.0e5),
        device=device,
    )

    torch.manual_seed(0)
    y = model.init_proxy + 0.015 * torch.randn_like(model.init_proxy)
    inert = model.init_proxy + 0.005 * torch.randn_like(model.init_proxy)
    dt = 1.0 / 300.0
    gravity = 9.81
    B = model.num_bodies
    pinned_u8 = model.pinned.to(torch.uint8).contiguous()

    def eval_energy(y_t):
        e_in = torch.empty(B, device=device)
        e_gr = torch.empty(B, device=device)
        e_or = torch.empty(B, device=device)
        o_err = torch.empty(B, device=device)
        det_a = torch.empty(B, device=device)
        wp.launch(
            abd_internal_energy,
            B,
            inputs=[
                from_torch(y_t, dtype=wp.vec3),
                from_torch(inert, dtype=wp.vec3),
                from_torch(model.b_matrix, dtype=wp.vec3),
                from_torch(model.node_mass),
                from_torch(model.volume),
                from_torch(model.ortho_stiffness),
                from_torch(pinned_u8),
                dt,
                gravity,
                from_torch(e_in),
                from_torch(e_gr),
                from_torch(e_or),
                from_torch(o_err),
                from_torch(det_a),
            ],
        )
        torch.cuda.synchronize()
        return float((e_in + e_gr + e_or).sum().item())

    grad = torch.empty_like(y)
    wp.launch(
        abd_internal_gradient,
        B,
        inputs=[
            from_torch(y, dtype=wp.vec3),
            from_torch(inert, dtype=wp.vec3),
            from_torch(model.b_matrix, dtype=wp.vec3),
            from_torch(model.node_mass),
            from_torch(model.volume),
            from_torch(model.ortho_stiffness),
            from_torch(pinned_u8),
            dt,
            gravity,
            from_torch(grad, dtype=wp.vec3),
        ],
    )
    torch.cuda.synchronize()

    eps = 1e-4
    fd_grad = torch.zeros_like(y)
    for b in range(B):
        for k in range(4):
            for c in range(3):
                yp = y.clone()
                ym = y.clone()
                yp[b, k, c] += eps
                ym[b, k, c] -= eps
                fd_grad[b, k, c] = (eval_energy(yp) - eval_energy(ym)) / (2.0 * eps)

    rel_err = (grad - fd_grad).norm() / fd_grad.norm().clamp_min(1e-8)
    assert float(rel_err) < 2e-3, f"ABD internal gradient FD mismatch: rel_err={float(rel_err):.6f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_abd_optimizer_matches_learned_optimizer_on_k4():
    device = torch.device("cuda")
    ckpt_path = Path("checkpoints/2026-12-05.pt")
    weights = inference_weights(load_checkpoint(ckpt_path))
    net = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    net.load_state_dict(weights["network"])

    B = 3
    torch.manual_seed(7)
    grad = torch.randn(B, 4, 3, device=device)
    hist = History(
        torch.randn(B, 4, 3, device=device),
        torch.randn(B, 4, 3, device=device) * 1e-3,
        torch.full((B, 1, 3), math.log(1e-3), device=device),
    )
    pinned_b = torch.zeros(B, dtype=torch.bool, device=device)

    abd_opt = ABDOptimizer(net)
    upd_abd, hist_abd = abd_opt(gradient=grad, history=hist, pinned=pinned_b)

    # Compare against LearnedOptimizer.forward on each K_4 body individually
    k4_edges = torch.tensor(
        [(i, j) for i in range(4) for j in range(4)], dtype=torch.long, device=device
    ).T
    k4_graph = MeshGraph.build(k4_edges, 4)
    pinned_4 = torch.zeros(4, dtype=torch.bool, device=device)
    with torch.no_grad():
        for b in range(B):
            h_b = History(hist.last_gradient[b:b + 1], hist.last_update[b:b + 1], hist.log_scale[b:b + 1])
            upd_ref, hist_ref = net(gradient=grad[b:b + 1], history=h_b, pinned=pinned_4, graph=k4_graph)
            torch.testing.assert_close(upd_abd[b:b + 1], upd_ref, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(hist_abd.log_scale[b:b + 1], hist_ref.log_scale, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_abd_free_fall_and_floor_contact_and_cloth_coupling():
    device = torch.device("cuda")
    ckpt_path = Path("checkpoints/2026-12-05.pt")
    weights = inference_weights(load_checkpoint(ckpt_path))
    net = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    net.load_state_dict(weights["network"])

    # 1. Free-falling spinning dodecahedron
    v, f = make_regular_dodecahedron(0.12, subdivisions=1)
    abd = build_abd_model(
        [ABDBodySpec(v, f, density=800.0, position=(0.0, 0.5, 0.0), angular_velocity=(2.0, 3.0, -1.5))],
        ABDConfig(ortho_stiffness=5.0e6),
        device=device,
    )
    physics = PhysicsConfig(dt=1.0 / 300.0, gravity=9.81)
    solver = ABDSolver(
        abd, net, physics_config=physics,
        solver_config=SolverConfig(iterations=20, dat=True, query_radius=0.02, reuse_contacts=True),
    )
    state = solver.initial_state()
    for step_idx in range(60):  # 0.2 seconds
        terms, metrics = solver.step(state, compute_energy=(step_idx == 59))
    t = 60 * physics.dt
    expected_y = 0.5 - 0.5 * physics.gravity * t * t
    actual_y = float(state.abd_positions.mean(dim=1)[0, 1].item())
    assert abs(actual_y - expected_y) < 0.005, f"Free-fall COM mismatch: actual={actual_y:.4f}, expected={expected_y:.4f}"
    assert metrics["abd_ortho_max"] < 0.01, f"Orthogonality drift too large: {metrics['abd_ortho_max']}"
    assert 0.99 < metrics["abd_det_min"] <= metrics["abd_det_max"] < 1.01

    # 2. Coupled cloth + ABD star + floor
    n = 15
    u = np.linspace(-0.25, 0.25, n)
    gx, gz = np.meshgrid(u, u, indexing="ij")
    cloth_rest = torch.as_tensor(np.stack((gx, np.full_like(gx, 0.01), gz), -1).reshape(-1, 3), dtype=torch.float32, device=device)
    a = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    b = a + n
    tri = np.stack((np.stack((a, b + 1, b), 1), np.stack((a, a + 1, b + 1), 1)), 1).reshape(-1, 3)
    cloth_faces = torch.as_tensor(tri, dtype=torch.long, device=device)
    cloth_model = ModelBuilder(cloth_rest, cloth_faces).build(Material(), physics)

    sv, sf = make_stellated_dodecahedron(0.12, core_ratio=0.50, subdivisions=1)
    abd_star = build_abd_model(
        [ABDBodySpec(sv, sf, density=1000.0, position=(0.0, 0.16, 0.0), rotation_degrees=(12, 20, 15))],
        ABDConfig(ortho_stiffness=5.0e6, abd_contact_stiffness=3.0e4, abd_cloth_contact_stiffness=2.5e3),
        device=device,
    )
    fv, ff = make_subdivided_box((1.0, 0.06, 1.0), subdivisions=3)
    fv[:, 1] -= 0.03
    static_v = torch.as_tensor(fv, dtype=torch.float32, device=device)
    static_f = torch.as_tensor(ff, dtype=torch.long, device=device)

    coupled = ABDSolver(
        abd_star, net, cloth_model=cloth_model,
        static_vertices=static_v, static_faces=static_f,
        physics_config=physics,
        solver_config=SolverConfig(iterations=15, dat=True, query_radius=0.02, reuse_contacts=True),
    )
    c_state = coupled.initial_state()
    for step_idx in range(60):
        _, c_metrics = coupled.step(c_state, compute_energy=(step_idx == 59))
    assert c_metrics["abd_ortho_max"] < 0.02, f"Coupled ortho drift too large: {c_metrics['abd_ortho_max']}"
    # Star surface must stay strictly above the floor (y >= -0.001)
    star_min_y = float(c_state.surface[len(cloth_rest):len(cloth_rest) + len(sv), 1].min().item())
    assert star_min_y >= -0.001, f"Star penetrated floor! min_y={star_min_y}"
