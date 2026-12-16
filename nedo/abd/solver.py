"""Coupled Cloth + Affine Body Dynamics (ABD) + Static Collider solver using training-free NeDO."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import torch
import warp as wp

from ..collision.dat import (
    DAT,
    _build_prim_bounds,
    _ee_truncate,
    _init_projection,
    _vt_truncate,
)
from ..collision.hash import Detector, query_bipartite
from ..collision.joint import _JointMesh, _primitive_extents, _remap_keys
from ..collision.topology import mesh_topology
from ..config import PhysicsConfig, SolverConfig
from ..energy import Energy
from ..energy.kernels import build_primitive_spheres
from ..nn.fused import FusedOptimizer
from ..nn.network import LearnedOptimizer, MeshGraph
from ..state import ContactPairs, ContactSnapshot, History, State
from ..warp_utils import KernelLauncher, from_torch, warp_stream
from .kernels import (
    abd_apply_cloth_and_reduce_alpha,
    abd_commit_proxy,
    abd_commit_static,
    abd_eval_surface,
    abd_eval_surface_and_refresh,
    abd_finish_step,
    abd_internal_energy,
    abd_internal_gradient,
    abd_predict_step,
    abd_project_surface_gradient,
    unified_contact_energy,
    unified_ee_gradient,
    unified_vt_gradient,
)
from .model import ABDModel
from .network import ABDOptimizer

_INIT_MODES = {"inertial": 0, "adaptive": 1, "gravity": 2}


@dataclass
class ABDState:
    """Simulation state for coupled Cloth (optional) + ABD proxy bodies."""

    abd_positions: torch.Tensor                  # (B, 4, 3)
    abd_velocity: torch.Tensor                   # (B, 4, 3)
    abd_previous_velocity: torch.Tensor | None = None
    abd_candidate: torch.Tensor | None = None
    abd_inertial: torch.Tensor | None = None
    abd_history: History | None = None
    cloth: State | None = None
    surface: torch.Tensor | None = None          # (N_all, 3) current unified surface positions
    static_positions: torch.Tensor | None = None # (N_s, 3) current collision-free kinematic collider positions
    frame: int = 0


class UnifiedSurfaceCollision:
    """Unified broadphase + narrowphase contact detection and Affine-Preserving DAT.

    Manages the concatenated surface mesh [Cloth | ABD_0..ABD_{B-1} | Static]:
      - Cloth-Cloth: active (filtered by cloth k-ring topology)
      - Cloth-ABD, Cloth-Static: active (VT + EE)
      - ABD_i-ABD_j (i != j), ABD-Static: active (VT + EE)
      - ABD_i-ABD_i (intra-body) and Static-Static: excluded
    Large static collider triangles (e.g. a ground plane) are automatically separated via
    `query_bipartite` so spatial-hash cell sizing remains optimal.
    """

    def __init__(
        self,
        cloth_model,
        abd_model: ABDModel,
        static_vertices: torch.Tensor,
        static_faces: torch.Tensor,
        solver_config: SolverConfig,
        physics_config: PhysicsConfig,
    ):
        device = abd_model.init_proxy.device
        self.device = device
        self.solver_config = replace(solver_config, vt_buffer_size=None, ee_buffer_size=None)
        self.n_cloth = len(cloth_model.rest) if cloth_model is not None else 0
        self.f_cloth = len(cloth_model.faces) if cloth_model is not None else 0
        self.e_cloth = len(cloth_model.edges) if cloth_model is not None else 0

        self.n_abd = abd_model.num_surface_verts
        self.f_abd = abd_model.num_surface_faces
        self.e_abd = abd_model.num_surface_edges
        self.n_abd_end = self.n_cloth + self.n_abd
        self.num_bodies = abd_model.num_bodies

        self.n_static = len(static_vertices)
        self.f_static = len(static_faces)
        self.static_group = abd_model.num_bodies

        if self.f_static > 0:
            static_edges, _, _ = mesh_topology(static_faces)
        else:
            static_edges = torch.empty((0, 2), dtype=torch.long, device=device)
        self.e_static = len(static_edges)

        # Build concatenated rest surface mesh [Cloth | ABD | Static].
        rest_parts = []
        face_parts = []
        edge_parts = []
        v_group_parts = []
        f_group_parts = []
        e_group_parts = []

        if self.n_cloth > 0:
            rest_parts.append(cloth_model.rest)
            face_parts.append(cloth_model.faces)
            edge_parts.append(cloth_model.edges)
            v_group_parts.append(torch.full((self.n_cloth,), -1, dtype=torch.int32, device=device))
            f_group_parts.append(torch.full((self.f_cloth,), -1, dtype=torch.int32, device=device))
            e_group_parts.append(torch.full((self.e_cloth,), -1, dtype=torch.int32, device=device))

        rest_parts.append(abd_model.surface_rest)
        face_parts.append(abd_model.surface_faces + self.n_cloth)
        edge_parts.append(abd_model.surface_edges + self.n_cloth)
        v_group_parts.append(abd_model.vert_body)
        f_group_parts.append(abd_model.face_body)
        e_group_parts.append(abd_model.edge_body)

        if self.n_static > 0:
            rest_parts.append(static_vertices)
            if self.f_static > 0:
                face_parts.append(static_faces + self.n_abd_end)
                edge_parts.append(static_edges + self.n_abd_end)
            v_group_parts.append(torch.full((self.n_static,), self.static_group, dtype=torch.int32, device=device))
            if self.f_static > 0:
                f_group_parts.append(torch.full((self.f_static,), self.static_group, dtype=torch.int32, device=device))
                e_group_parts.append(torch.full((self.e_static,), self.static_group, dtype=torch.int32, device=device))

        rest_all = torch.cat(rest_parts, dim=0).contiguous()
        faces_all = torch.cat(face_parts, dim=0).contiguous()
        edges_all = torch.cat(edge_parts, dim=0).contiguous()

        self.vert_group = torch.cat(v_group_parts, dim=0).contiguous()
        self.face_group = torch.cat(f_group_parts, dim=0).contiguous()
        self.edge_group = torch.cat(e_group_parts, dim=0).contiguous()

        self.n_total = len(rest_all)
        self.faces_i32 = faces_all.int().contiguous()
        self.edges_i32 = edges_all.int().contiguous()

        self.model = _JointMesh(
            rest=rest_all,
            faces=faces_all,
            edges=edges_all,
            config=physics_config,
            faces_i32=self.faces_i32,
            edges_i32=self.edges_i32,
        )

        # Keep oversized static triangles (e.g. a large ground slab) out of the fine spatial hash grid.
        dyn_faces = faces_all[:self.f_cloth + self.f_abd]
        dyn_ext = float(_primitive_extents(rest_all, dyn_faces).max()) if len(dyn_faces) else 0.05
        large_thresh = max(4.0 * dyn_ext, 0.12)
        sf_large = None
        se_large = None
        if self.f_static > 0:
            sf_large = _primitive_extents(static_vertices, static_faces) > large_thresh
            se_large = _primitive_extents(static_vertices, static_edges) > large_thresh
        self.has_large_static = sf_large is not None and bool(sf_large.any() or se_large.any())

        cloth_vt = cloth_model.vertex_triangle_filter if cloth_model is not None else torch.empty(0, dtype=torch.int64, device=device)
        cloth_ee = cloth_model.edge_edge_filter if cloth_model is not None else torch.empty(0, dtype=torch.int64, device=device)

        if self.has_large_static:
            small_sf_ids = (~sf_large).nonzero().flatten()
            large_sf_ids = sf_large.nonzero().flatten()
            small_se_ids = (~se_large).nonzero().flatten()
            large_se_ids = se_large.nonzero().flatten()

            dyn_f_count = self.f_cloth + self.f_abd
            dyn_e_count = self.e_cloth + self.e_abd
            small_faces = torch.cat((faces_all[:dyn_f_count], static_faces[small_sf_ids] + self.n_abd_end))
            small_edges = torch.cat((edges_all[:dyn_e_count], static_edges[small_se_ids] + self.n_abd_end))
            self.small_face_map = torch.cat((
                torch.arange(dyn_f_count, dtype=torch.int32, device=device),
                (small_sf_ids + dyn_f_count).to(torch.int32),
            ))
            self.small_edge_map = torch.cat((
                torch.arange(dyn_e_count, dtype=torch.int32, device=device),
                (small_se_ids + dyn_e_count).to(torch.int32),
            ))
            self.large_faces = (static_faces[large_sf_ids] + self.n_abd_end).int().contiguous()
            self.large_edges = (static_edges[large_se_ids] + self.n_abd_end).int().contiguous()
            self.large_face_map = (large_sf_ids + dyn_f_count).to(torch.int32)
            self.large_edge_map = (large_se_ids + dyn_e_count).to(torch.int32)
            self.dyn_edges_i32 = edges_all[:dyn_e_count].int().contiguous()

            vt = _remap_keys(cloth_vt, self.f_cloth, len(small_faces)).sort().values if self.f_cloth else cloth_vt
            ee = _remap_keys(cloth_ee, self.e_cloth, len(small_edges)).sort().values if self.e_cloth else cloth_ee
            det_model = _JointMesh(
                rest=rest_all,
                faces=small_faces,
                edges=small_edges,
                config=physics_config,
                vertex_triangle_filter=vt,
                edge_edge_filter=ee,
            )
        else:
            vt = _remap_keys(cloth_vt, self.f_cloth, len(faces_all)).sort().values if self.f_cloth else cloth_vt
            ee = _remap_keys(cloth_ee, self.e_cloth, len(edges_all)).sort().values if self.e_cloth else cloth_ee
            det_model = replace(self.model, vertex_triangle_filter=vt, edge_edge_filter=ee)

        self.detector = Detector(det_model, self.solver_config)
        self.dat = DAT(self.model, query_radius=solver_config.query_radius, gamma=solver_config.dat_gamma)
        self.launcher = self.dat.launcher

        # Scratch buffers for affine-preserving DAT (including per-component rigid kinematic colliders).
        if self.n_static > 0 and self.f_static > 0:
            from trimesh.geometry import faces_to_edges
            from trimesh.graph import connected_component_labels

            labels = connected_component_labels(
                faces_to_edges(static_faces.cpu().numpy()),
                node_count=self.n_static,
            )
            _, inverse = torch.unique(
                torch.as_tensor(labels, dtype=torch.int32),
                return_inverse=True,
            )
            self.static_vert_comp = inverse.to(dtype=torch.int32, device=device).contiguous()
            self.num_static_comps = max(1, int(self.static_vert_comp.max().item()) + 1)
        elif self.n_static > 0:
            self.static_vert_comp = torch.zeros(self.n_static, dtype=torch.int32, device=device)
            self.num_static_comps = 1
        else:
            self.static_vert_comp = torch.empty(0, dtype=torch.int32, device=device)
            self.num_static_comps = 1

        self._body_alpha = torch.ones(self.num_bodies, dtype=torch.float32, device=device)
        self._body_budget_hit = torch.zeros(self.num_bodies, dtype=torch.int32, device=device)
        self._static_alpha = torch.ones(self.num_static_comps, dtype=torch.float32, device=device)
        self._static_budget_hit = torch.zeros(self.num_static_comps, dtype=torch.int32, device=device)
        self._refresh = torch.zeros(1, dtype=torch.int32, device=device)
        self._surface_out = torch.empty((self.n_total, 3), dtype=torch.float32, device=device)
        self._abd_proxy_out = torch.empty((self.num_bodies, 4, 3), dtype=torch.float32, device=device)

        # Static Warp views
        self._vert_body_wp = from_torch(abd_model.vert_body)
        self._vert_weights_wp = from_torch(abd_model.vert_weights, dtype=wp.vec4)
        self._static_vert_comp_wp = from_torch(self.static_vert_comp)
        self._body_alpha_wp = from_torch(self._body_alpha)
        self._body_budget_hit_wp = from_torch(self._body_budget_hit)
        self._static_alpha_wp = from_torch(self._static_alpha)
        self._static_budget_hit_wp = from_torch(self._static_budget_hit)
        self._refresh_wp = from_torch(self._refresh)
        self._surface_out_wp = from_torch(self._surface_out, dtype=wp.vec3)
        self._abd_proxy_out_wp = from_torch(self._abd_proxy_out, dtype=wp.vec3)

        self.snapshot: ContactSnapshot | None = None
        self.detections = 0

    @torch.no_grad()
    def detect(self, surface: torch.Tensor) -> ContactSnapshot:
        reference = surface.detach().contiguous().clone()
        pairs = self.detector.detect(reference, self.dat.query_radius, capture=surface.is_cuda)

        vt_v = pairs.vertex_ids
        vt_f = pairs.face_ids
        ee_a = pairs.edge_a
        ee_b = pairs.edge_b

        if self.has_large_static:
            vt_f = self.small_face_map[vt_f]
            ee_a = self.small_edge_map[ee_a]
            ee_b = self.small_edge_map[ee_b]

        # Exclude intra-body ABD pairs and Static-Static pairs.
        vg = self.vert_group[vt_v]
        fg = self.face_group[vt_f]
        keep_vt = (vg < 0) | (fg < 0) | (vg != fg)

        eg_a = self.edge_group[ee_a]
        eg_b = self.edge_group[ee_b]
        keep_ee = (eg_a < 0) | (eg_b < 0) | (eg_a != eg_b)

        vt_v = vt_v[keep_vt]
        vt_f = vt_f[keep_vt]
        ee_a = ee_a[keep_ee]
        ee_b = ee_b[keep_ee]

        if self.has_large_static:
            lv, lf, lea, leb = query_bipartite(
                reference, self.n_abd_end, self.dyn_edges_i32,
                self.large_faces, self.large_edges,
                self.dat.query_radius, self.solver_config.edge_eps,
            )
            if lv.numel():
                vt_v = torch.cat((vt_v, lv))
                vt_f = torch.cat((vt_f, self.large_face_map[lf]))
            if lea.numel():
                ee_a = torch.cat((ee_a, lea))
                ee_b = torch.cat((ee_b, self.large_edge_map[leb]))

        self.snapshot = ContactSnapshot(reference, ContactPairs(vt_v, vt_f, ee_a, ee_b))
        self.detections += 1
        return self.snapshot

    @torch.no_grad()
    def project_affine(
        self,
        current_surface: torch.Tensor,     # (N_all, 3)
        proposed_surface: torch.Tensor,    # (N_all, 3)
        current_proxy: torch.Tensor,       # (B, 4, 3)
        proposed_proxy: torch.Tensor,      # (B, 4, 3)
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Run unified DAT and enforce per-body minimum safe alpha for exact affine kinematics."""
        if self.snapshot is None:
            self.detect(current_surface)

        dat = self.dat
        pairs = self.snapshot.contacts
        vt_n = pairs.vertex_ids.numel()
        ee_n = pairs.edge_a.numel()

        self._body_alpha.fill_(1.0)
        self._body_budget_hit.zero_()
        self._static_alpha.fill_(1.0)
        self._static_budget_hit.zero_()
        self._refresh.zero_()

        origin_arg = (current_surface, wp.vec3)
        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(
                _init_projection,
                self.n_total,
                [
                    (proposed_surface, wp.vec3),
                    origin_arg,
                    dat._disp_wp,
                    dat._vert_bounds_wp,
                    dat._fractions_wp,
                    self._refresh_wp,
                ],
            )
            if vt_n or ee_n:
                nf = len(dat._faces_i32) if vt_n else 0
                ne = len(dat._edges_i32) if ee_n else 0
                fb_wp = dat._face_bounds_wp if vt_n else dat._empty_bounds_wp
                eb_wp = dat._edge_bounds_wp if ee_n else dat._empty_bounds_wp
                self.launcher.launch(
                    _build_prim_bounds,
                    max(nf, ne),
                    inputs=[
                        origin_arg, dat._disp_wp, dat._faces_wp, dat._edges_wp, fb_wp, eb_wp,
                    ],
                )
                max_threads = self.launcher.max_blocks * 256
                if vt_n:
                    stride = min(vt_n, max_threads) if max_threads else vt_n
                    self.launcher.launch(
                        _vt_truncate,
                        stride,
                        inputs=[
                            origin_arg, dat._disp_wp, dat._vert_bounds_wp, fb_wp, dat._faces_wp,
                            pairs.vertex_ids, pairs.face_ids,
                            dat._empty_counts_wp, stride, dat.gamma, dat._fractions_wp,
                        ],
                    )
                if ee_n:
                    stride = min(ee_n, max_threads) if max_threads else ee_n
                    self.launcher.launch(
                        _ee_truncate,
                        stride,
                        inputs=[
                            origin_arg, dat._disp_wp, eb_wp, dat._edges_wp,
                            pairs.edge_a, pairs.edge_b,
                            dat._empty_counts_wp, stride, dat.gamma, dat._fractions_wp,
                        ],
                    )

            refresh_r = dat.radius * (1.0 - 1.0e-6)
            self.launcher.launch(
                abd_apply_cloth_and_reduce_alpha,
                self.n_total,
                inputs=[
                    (self.snapshot.reference, wp.vec3),
                    origin_arg,
                    dat._disp_wp,
                    dat._fractions_wp,
                    self._vert_body_wp,
                    self._static_vert_comp_wp,
                    self.n_cloth,
                    self.n_abd_end,
                    dat.radius,
                    refresh_r,
                    self._surface_out_wp,
                    self._body_alpha_wp,
                    self._body_budget_hit_wp,
                    self._static_alpha_wp,
                    self._static_budget_hit_wp,
                    self._refresh_wp,
                ],
            )
            self.launcher.launch(
                abd_commit_proxy,
                self.num_bodies,
                inputs=[
                    (current_proxy, wp.vec3),
                    (proposed_proxy, wp.vec3),
                    self._body_alpha_wp,
                    self._abd_proxy_out_wp,
                ],
            )
            self.launcher.launch(
                abd_eval_surface_and_refresh,
                self.n_abd,
                inputs=[
                    self._abd_proxy_out_wp,
                    self._vert_body_wp,
                    self._vert_weights_wp,
                    (self.snapshot.reference, wp.vec3),
                    self._body_budget_hit_wp,
                    self.n_cloth,
                    refresh_r,
                    self._surface_out_wp,
                    self._refresh_wp,
                ],
            )
            if self.n_static > 0:
                self.launcher.launch(
                    abd_commit_static,
                    self.n_static,
                    inputs=[
                        (self.snapshot.reference, wp.vec3),
                        origin_arg,
                        dat._disp_wp,
                        self._static_vert_comp_wp,
                        self._static_alpha_wp,
                        self._static_budget_hit_wp,
                        self.n_abd_end,
                        refresh_r,
                        self._surface_out_wp,
                        self._refresh_wp,
                    ],
                )

        needs_refresh = bool(self._refresh[0].item())
        new_surface = self._surface_out.clone()
        new_proxy = self._abd_proxy_out.clone()
        if needs_refresh:
            self.detect(new_surface)
        return new_surface, new_proxy, needs_refresh


class ABDSolver:
    """Training-free NeDO solver for coupled Cloth + Affine Body Dynamics + Static Colliders."""

    def __init__(
        self,
        abd_model: ABDModel,
        network: LearnedOptimizer,
        *,
        cloth_model=None,
        static_vertices: torch.Tensor | None = None,
        static_faces: torch.Tensor | None = None,
        physics_config: PhysicsConfig | None = None,
        solver_config: SolverConfig | None = None,
    ):
        wp.init()
        self.abd_model = abd_model
        self.cloth_model = cloth_model
        self.network = network.eval()
        self.device = abd_model.init_proxy.device
        self.physics = cloth_model.config if cloth_model is not None else (physics_config or PhysicsConfig())
        self.config = solver_config or SolverConfig()
        self.launcher = KernelLauncher()

        if static_vertices is None:
            static_vertices = torch.empty((0, 3), dtype=torch.float32, device=self.device)
        if static_faces is None:
            static_faces = torch.empty((0, 3), dtype=torch.long, device=self.device)
        self.static_vertices = static_vertices.contiguous()
        self.static_faces = static_faces.contiguous()

        # Cloth energy & fused network (when cloth is present)
        if cloth_model is not None:
            self.cloth_energy = Energy(cloth_model, self.config)
            self.pin_indices = cloth_model.pinned.nonzero().flatten()
            self.has_pins = self.pin_indices.numel() > 0
            loops = torch.arange(len(cloth_model.rest), device=self.device).expand(2, -1)
            edges = torch.cat((cloth_model.edges.T, cloth_model.edges.T.flip(0), loops), dim=1)
            self.cloth_graph = MeshGraph.build(edges, len(cloth_model.rest))
            if FusedOptimizer.supports(self.network):
                self.cloth_net = FusedOptimizer(self.network, self.cloth_graph, len(cloth_model.rest))
            else:
                self.cloth_net = self.network
        else:
            self.cloth_energy = None
            self.pin_indices = torch.empty(0, dtype=torch.long, device=self.device)
            self.has_pins = False
            self.cloth_graph = None
            self.cloth_net = None

        self.abd_net = ABDOptimizer(self.network)
        self.collision = UnifiedSurfaceCollision(
            cloth_model, abd_model, self.static_vertices, self.static_faces, self.config, self.physics,
        )

        if self.config.dat:
            self.max_log_scale = math.log(0.5 * self.config.dat_gamma * self.config.query_radius)
        else:
            self.max_log_scale = None

        # Preallocated Warp views & scratch buffers for unified contact gradients
        sm_count = wp.get_device(str(self.device)).sm_count
        self.contact_launch_size = sm_count * 16 * 256 if sm_count > 0 else (1 << 30)

        self._abd_b_wp = from_torch(abd_model.b_matrix, dtype=wp.vec3)
        self._abd_nm_wp = from_torch(abd_model.node_mass)
        self._abd_vol_wp = from_torch(abd_model.volume)
        self._abd_kappa_wp = from_torch(abd_model.ortho_stiffness)
        self._group_friction_wp = from_torch(abd_model.group_friction)
        self._abd_pinned_u8 = abd_model.pinned.to(torch.uint8).contiguous()
        self._abd_pinned_wp = from_torch(self._abd_pinned_u8)
        self._vert_body_wp = from_torch(abd_model.vert_body)
        self._vert_weights_wp = from_torch(abd_model.vert_weights, dtype=wp.vec4)

        self._faces_wp = from_torch(self.collision.faces_i32)
        self._edges_wp = from_torch(self.collision.edges_i32)
        self._vert_group_wp = from_torch(self.collision.vert_group)
        self._face_group_wp = from_torch(self.collision.face_group)
        self._edge_group_wp = from_torch(self.collision.edge_group)

        self._face_spheres = torch.empty((len(self.collision.faces_i32), 4), dtype=torch.float32, device=self.device)
        self._edge_spheres = torch.empty((len(self.collision.edges_i32), 4), dtype=torch.float32, device=self.device)
        self._face_spheres_wp = from_torch(self._face_spheres, dtype=wp.vec4)
        self._edge_spheres_wp = from_torch(self._edge_spheres, dtype=wp.vec4)
        self._empty_spheres_wp = from_torch(torch.empty((0, 4), dtype=torch.float32, device=self.device), dtype=wp.vec4)

        self._abd_grad = torch.empty((abd_model.num_bodies, 4, 3), dtype=torch.float32, device=self.device)
        self._abd_surf_grad = torch.empty((abd_model.num_surface_verts, 3), dtype=torch.float32, device=self.device)
        self._empty_cloth_grad = torch.empty((0, 3), dtype=torch.float32, device=self.device)
        self._empty_counts_wp = from_torch(torch.empty(0, dtype=torch.int32, device=self.device))
        self._proposal_surface = torch.empty((self.collision.n_total, 3), dtype=torch.float32, device=self.device)
        self._start_surface = torch.empty((self.collision.n_total, 3), dtype=torch.float32, device=self.device)
        self.iteration_graph = None

        self._cloth_inertial = (
            torch.empty_like(cloth_model.rest) if cloth_model is not None else None
        )
        self._cloth_target = (
            torch.empty_like(cloth_model.rest) if cloth_model is not None else None
        )
        self._abd_inertial = torch.empty_like(abd_model.init_proxy)
        self._abd_target = torch.empty_like(abd_model.init_proxy)

    def initial_state(self, cloth_positions=None, cloth_velocity=None) -> ABDState:
        abd_pos = self.abd_model.init_proxy.clone()
        abd_vel = self.abd_model.init_proxy_vel.clone()
        cloth_state = None
        if self.cloth_model is not None:
            c_pos = self.cloth_model.rest.clone() if cloth_positions is None else cloth_positions.clone()
            c_vel = torch.zeros_like(c_pos) if cloth_velocity is None else cloth_velocity.clone()
            cloth_state = State(c_pos, c_vel)

        surface = torch.empty((self.collision.n_total, 3), dtype=torch.float32, device=self.device)
        static_pos = self.static_vertices.clone()
        self._pack_surface(cloth_state.positions if cloth_state is not None else None, abd_pos, static_pos, surface)
        return ABDState(
            abd_positions=abd_pos,
            abd_velocity=abd_vel,
            cloth=cloth_state,
            surface=surface,
            static_positions=static_pos,
        )

    def _pack_surface(self, cloth_pos, abd_proxy, static_pos, out: torch.Tensor):
        n_c = self.collision.n_cloth
        n_ae = self.collision.n_abd_end
        if n_c > 0 and cloth_pos is not None:
            out[:n_c].copy_(cloth_pos)
        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(
                abd_eval_surface,
                self.abd_model.num_surface_verts,
                inputs=[
                    (abd_proxy, wp.vec3),
                    self._vert_body_wp,
                    self._vert_weights_wp,
                    n_c,
                    (out, wp.vec3),
                ],
            )
        if self.collision.n_static > 0:
            out[n_ae:].copy_(static_pos)

    def _contact_params(self):
        p = self.physics
        a = self.abd_model.config
        if self.cloth_model is not None:
            m = self.cloth_model.material
            f_cc = m.friction if m.cloth_friction is None else m.cloth_friction
            f_cs = m.friction
        else:
            f_cc = 0.0
            f_cs = 0.0
        return (
            p.cloth_contact_radius, p.cloth_contact_stiffness, f_cc,
            p.body_contact_radius, p.body_contact_stiffness, f_cs,
            a.abd_cloth_contact_radius, a.abd_cloth_contact_stiffness, a.abd_cloth_friction,
            a.abd_contact_radius, a.abd_contact_stiffness,
        )

    def _clamp_log_scale(self, log_scale: torch.Tensor) -> torch.Tensor:
        return log_scale if self.max_log_scale is None else log_scale.clamp_max(self.max_log_scale)

    def _compute_gradients(self, state: ABDState, cloth_cand, abd_cand, surf_cand, surf_start):
        p = self.physics
        epsilon = p.friction_eps * p.dt
        n_c = self.collision.n_cloth

        if self.cloth_model is not None:
            cloth_grad = self.cloth_energy.gradient(
                cloth_cand,
                state.cloth.inertial,
                state.cloth.positions,
                body_contact=None,
                cloth_pairs=None,
                body_stiffness=0.0,
                cloth_stiffness=0.0,
            )
        else:
            cloth_grad = self._empty_cloth_grad

        self._abd_surf_grad.zero_()
        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(
                abd_internal_gradient,
                self.abd_model.num_bodies,
                inputs=[
                    (abd_cand, wp.vec3),
                    (state.abd_inertial, wp.vec3),
                    self._abd_b_wp,
                    self._abd_nm_wp,
                    self._abd_vol_wp,
                    self._abd_kappa_wp,
                    self._abd_pinned_wp,
                    float(p.dt),
                    float(p.gravity),
                    (self._abd_grad, wp.vec3),
                ],
            )

            pairs = self.collision.snapshot.contacts
            vt_n = len(pairs.vertex_ids)
            ee_n = len(pairs.edge_a)
            if vt_n or ee_n:
                fs_wp = self._face_spheres_wp if vt_n else self._empty_spheres_wp
                es_wp = self._edge_spheres_wp if ee_n else self._empty_spheres_wp
                prim_dim = max(
                    len(self.collision.faces_i32) if vt_n else 0,
                    len(self.collision.edges_i32) if ee_n else 0,
                )
                self.launcher.launch(
                    build_primitive_spheres,
                    prim_dim,
                    inputs=[(surf_cand, wp.vec3), self._faces_wp, self._edges_wp, fs_wp, es_wp],
                )
                cparams = self._contact_params()
                if vt_n:
                    stride = min(vt_n, self.contact_launch_size)
                    self.launcher.launch(
                        unified_vt_gradient,
                        stride,
                        inputs=[
                            (surf_cand, wp.vec3),
                            (surf_start, wp.vec3),
                            self._faces_wp,
                            fs_wp,
                            self._vert_group_wp,
                            self._face_group_wp,
                            pairs.vertex_ids,
                            pairs.face_ids,
                            n_c,
                            self.collision.n_abd_end,
                            self.collision.static_group,
                            *cparams,
                            self._group_friction_wp,
                            float(epsilon),
                            self._empty_counts_wp,
                            stride,
                            (cloth_grad, wp.vec3),
                            (self._abd_surf_grad, wp.vec3),
                        ],
                    )
                if ee_n:
                    stride = min(ee_n, self.contact_launch_size)
                    self.launcher.launch(
                        unified_ee_gradient,
                        stride,
                        inputs=[
                            (surf_cand, wp.vec3),
                            (surf_start, wp.vec3),
                            self._edges_wp,
                            es_wp,
                            self._edge_group_wp,
                            pairs.edge_a,
                            pairs.edge_b,
                            n_c,
                            self.collision.n_abd_end,
                            self.collision.static_group,
                            *cparams,
                            self._group_friction_wp,
                            float(epsilon),
                            float(self.config.edge_eps),
                            self._empty_counts_wp,
                            stride,
                            (cloth_grad, wp.vec3),
                            (self._abd_surf_grad, wp.vec3),
                        ],
                    )

            self.launcher.launch(
                abd_project_surface_gradient,
                self.abd_model.num_surface_verts,
                inputs=[
                    (self._abd_surf_grad, wp.vec3),
                    self._vert_body_wp,
                    self._vert_weights_wp,
                    self._abd_pinned_wp,
                    (self._abd_grad, wp.vec3),
                ],
            )
        return cloth_grad, self._abd_grad

    @torch.no_grad()
    def evaluate_energy_and_metrics(self, state: ABDState, surf_cand, surf_start):
        """Evaluate scalar energy breakdown and ABD rigidity diagnostics."""
        p = self.physics
        terms = {}
        if self.cloth_model is not None:
            _, c_terms = self.cloth_energy.evaluate(
                state.cloth.candidate,
                state.cloth.inertial,
                state.cloth.positions,
                body_contact=None,
                cloth_pairs=None,
                body_stiffness=0.0,
                cloth_stiffness=0.0,
            )
            for k in ("inertia", "stretching", "bending", "gravity"):
                terms[f"cloth_{k}"] = float(c_terms[k].item())

        B = self.abd_model.num_bodies
        e_in = torch.empty(B, dtype=torch.float32, device=self.device)
        e_gr = torch.empty(B, dtype=torch.float32, device=self.device)
        e_or = torch.empty(B, dtype=torch.float32, device=self.device)
        o_err = torch.empty(B, dtype=torch.float32, device=self.device)
        det_a = torch.empty(B, dtype=torch.float32, device=self.device)
        out_c = torch.zeros(1, dtype=torch.float32, device=self.device)
        out_f = torch.zeros(1, dtype=torch.float32, device=self.device)

        pairs = self.collision.snapshot.contacts
        n_pairs = len(pairs.vertex_ids) + len(pairs.edge_a)
        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(
                abd_internal_energy,
                B,
                inputs=[
                    (state.abd_candidate, wp.vec3),
                    (state.abd_inertial, wp.vec3),
                    self._abd_b_wp,
                    self._abd_nm_wp,
                    self._abd_vol_wp,
                    self._abd_kappa_wp,
                    self._abd_pinned_wp,
                    float(p.dt),
                    float(p.gravity),
                    e_in, e_gr, e_or, o_err, det_a,
                ],
            )
            if n_pairs > 0:
                stride = min(n_pairs, self.contact_launch_size)
                self.launcher.launch(
                    unified_contact_energy,
                    stride,
                    inputs=[
                        (surf_cand, wp.vec3),
                        (surf_start, wp.vec3),
                        self._faces_wp,
                        self._edges_wp,
                        self._vert_group_wp,
                        self._face_group_wp,
                        self._edge_group_wp,
                        pairs.vertex_ids,
                        pairs.face_ids,
                        pairs.edge_a,
                        pairs.edge_b,
                        self.collision.static_group,
                        *self._contact_params(),
                        self._group_friction_wp,
                        float(p.friction_eps * p.dt),
                        float(self.config.edge_eps),
                        stride,
                        out_c,
                        out_f,
                    ],
                )

        terms["abd_inertia"] = float(e_in.sum().item())
        terms["abd_gravity"] = float(e_gr.sum().item())
        terms["abd_ortho"] = float(e_or.sum().item())
        terms["contact"] = float(out_c[0].item())
        terms["friction"] = float(out_f[0].item())

        abd_metrics = {
            "abd_ortho_max": float(o_err.max().item()),
            "abd_det_min": float(det_a.min().item()),
            "abd_det_max": float(det_a.max().item()),
            "abd_com_min_y": float(state.abd_candidate.mean(dim=1)[:, 1].min().item()),
            "abd_com_max_y": float(state.abd_candidate.mean(dim=1)[:, 1].max().item()),
            "vt_pairs": int(len(pairs.vertex_ids)),
            "ee_pairs": int(len(pairs.edge_a)),
            "detections": int(self.collision.detections),
        }
        return terms, abd_metrics

    @torch.no_grad()
    def step(
        self,
        state: ABDState,
        *,
        pin_targets: torch.Tensor | None = None,
        static_next: torch.Tensor | None = None,
        compute_energy: bool = False,
    ):
        """Advance coupled Cloth + ABD + Static system by one physical time step dt."""
        dt = self.physics.dt
        mode = _INIT_MODES[self.config.initialization]
        gravity_step = self.physics.gravity * (dt * dt)
        static_target = self.static_vertices if static_next is None else static_next
        static_prev = self.static_vertices if state.static_positions is None else state.static_positions

        # 1. Start-of-step surface snapshot & inertial prediction
        self._pack_surface(
            state.cloth.positions if state.cloth is not None else None,
            state.abd_positions,
            static_prev,
            self._start_surface,
        )
        if state.abd_previous_velocity is None:
            state.abd_previous_velocity = state.abd_velocity.clone()
        abd_damp = math.exp(-self.abd_model.config.damping_rate * dt) if self.abd_model.config.damping_rate else 1.0
        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(
                abd_predict_step,
                self.abd_model.num_bodies,
                inputs=[
                    (state.abd_positions, wp.vec3),
                    (state.abd_velocity, wp.vec3),
                    (state.abd_previous_velocity, wp.vec3),
                    self._abd_pinned_wp,
                    float(dt * abd_damp),
                    float(dt),
                    float(gravity_step),
                    int(mode),
                    (self._abd_inertial, wp.vec3),
                    (self._abd_target, wp.vec3),
                ],
            )
        state.abd_inertial = self._abd_inertial

        if self.cloth_model is not None:
            c_state = state.cloth
            if c_state.previous_velocity is None:
                c_state.previous_velocity = c_state.velocity.clone()
            c_damp = math.exp(-self.physics.damping_rate * dt) if self.physics.damping_rate else 1.0
            from ..solver.solver import _predict_step
            with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
                self.launcher.launch(
                    _predict_step,
                    len(c_state.positions),
                    inputs=[
                        (c_state.positions, wp.vec3),
                        (c_state.velocity, wp.vec3),
                        (c_state.previous_velocity, wp.vec3),
                        float(dt * c_damp),
                        float(dt),
                        float(gravity_step),
                        int(mode),
                        (self._cloth_inertial, wp.vec3),
                        (self._cloth_target, wp.vec3),
                    ],
                )
            if self.has_pins and pin_targets is not None:
                self._cloth_inertial[self.pin_indices] = pin_targets
                self._cloth_target[self.pin_indices] = pin_targets
            c_state.inertial = self._cloth_inertial

        # 2. Initial collision detection & DAT projection to initial guess
        if not self.config.reuse_contacts or self.collision.snapshot is None:
            self.collision.detect(self._start_surface)

        self._pack_surface(self._cloth_target, self._abd_target, static_target, self._proposal_surface)
        if self.config.dat:
            surf_cur = self._start_surface.clone()
            proxy_cur = state.abd_positions.clone()
            for _ in range(8):
                surf_cur, proxy_cur, refreshed = self.collision.project_affine(
                    surf_cur, self._proposal_surface, proxy_cur, self._abd_target,
                )
                if not refreshed:
                    break
            state.abd_candidate = proxy_cur
            if state.cloth is not None:
                state.cloth.candidate = surf_cur[:self.collision.n_cloth].clone()
        else:
            surf_cur = self._proposal_surface.clone()
            state.abd_candidate = self._abd_target.clone()
            if state.cloth is not None:
                state.cloth.candidate = self._cloth_target.clone()

        if state.abd_history is None:
            state.abd_history = History.zeros(state.abd_positions, self.network.initial_scale)
        if state.cloth is not None and state.cloth.history is None:
            state.cloth.history = self.network.initial_history(state.cloth.positions[None])

        # 3. NeDO optimization iterations with shared weights and affine-preserving DAT
        if self.config.cuda_graph and self.device.type == "cuda":
            from .graph import ABDIterationGraph

            iteration = 0
            graph = self.iteration_graph
            loaded = False
            while iteration < self.config.iterations:
                if graph is None or not graph.fits(self.collision.snapshot):
                    if loaded:
                        surf_cur = graph.store(state)
                    graph = ABDIterationGraph(
                        self, state, surf_cur, self._start_surface, pin_targets, static_target,
                    )
                    self.iteration_graph = graph
                    loaded = False
                if not loaded:
                    graph.load(state, surf_cur, self._start_surface, pin_targets, static_target, iteration)
                    loaded = True
                else:
                    graph.load_snapshot(self.collision.snapshot)
                iteration, refresh = graph.run()
                surf_cur = graph.surf_cur
                if refresh:
                    self.collision.detect(surf_cur)
            surf_cur = graph.store(state).clone()
        else:
            n_c = self.collision.n_cloth
            for _ in range(self.config.iterations):
                cloth_cur = state.cloth.candidate if state.cloth is not None else None
                abd_cur = state.abd_candidate

                cloth_grad, abd_grad = self._compute_gradients(
                    state, cloth_cur, abd_cur, surf_cur, self._start_surface,
                )

                # Shared NeDO weights: FusedOptimizer for cloth, batched ABDOptimizer for ABD bodies
                if state.cloth is not None:
                    c_upd, c_hist = self.cloth_net(
                        gradient=cloth_grad[None],
                        history=state.cloth.history,
                        pinned=self.cloth_model.pinned,
                        graph=self.cloth_graph,
                    )
                    cloth_prop = cloth_cur + c_upd[0]
                    if self.has_pins and pin_targets is not None:
                        cloth_prop[self.pin_indices] = pin_targets
                else:
                    cloth_prop = None
                    c_hist = None

                abd_upd, a_hist = self.abd_net(
                    gradient=abd_grad,
                    history=state.abd_history,
                    pinned=self.abd_model.pinned,
                )
                abd_prop = abd_cur + abd_upd

                self._pack_surface(cloth_prop, abd_prop, static_target, self._proposal_surface)
                if self.config.dat:
                    surf_next, abd_next, _ = self.collision.project_affine(
                        surf_cur, self._proposal_surface, abd_cur, abd_prop,
                    )
                else:
                    surf_next = self._proposal_surface.clone()
                    abd_next = abd_prop

                # Record actual truncated displacements into histories & clamp log_scale
                state.abd_candidate = abd_next
                state.abd_history = History(
                    a_hist.last_gradient,
                    abd_next - abd_cur,
                    self._clamp_log_scale(a_hist.log_scale),
                )
                if state.cloth is not None:
                    cloth_next = surf_next[:n_c].clone()
                    state.cloth.candidate = cloth_next
                    state.cloth.history = History(
                        c_hist.last_gradient,
                        (cloth_next - cloth_cur)[None],
                        self._clamp_log_scale(c_hist.log_scale),
                    )
                surf_cur = surf_next

        # 4. Optional energy & diagnostics before committing velocities
        terms, abd_metrics = {}, {}
        if compute_energy:
            terms, abd_metrics = self.evaluate_energy_and_metrics(state, surf_cur, self._start_surface)
            if self.collision.n_static > 0 and static_next is not None:
                kin_err = (surf_cur[self.collision.n_abd_end:] - static_target).norm(dim=-1).max()
                abd_metrics["kinematic_err_mm"] = float(kin_err.item() * 1000.0)

        # 5. Finish step: update velocities & positions
        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(
                abd_finish_step,
                self.abd_model.num_bodies,
                inputs=[
                    (state.abd_candidate, wp.vec3),
                    (state.abd_positions, wp.vec3),
                    (state.abd_velocity, wp.vec3),
                    (state.abd_previous_velocity, wp.vec3),
                    float(dt),
                ],
            )
        state.abd_candidate = None
        state.abd_inertial = None
        if state.cloth is not None:
            c_state = state.cloth
            c_state.previous_velocity = c_state.velocity.detach()
            c_state.velocity = ((c_state.candidate - c_state.positions) / dt).detach()
            c_state.positions = c_state.candidate.detach()
            c_state.candidate = None
            c_state.inertial = None
            c_state.frame += 1

        state.surface = surf_cur
        if self.collision.n_static > 0:
            state.static_positions = surf_cur[self.collision.n_abd_end:].detach().clone()
        state.frame += 1
        return terms, abd_metrics
