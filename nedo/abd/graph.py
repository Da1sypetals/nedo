"""CUDA Graph capture for coupled Cloth + ABD + Affine-DAT NeDO solver iterations."""
from __future__ import annotations

from weakref import proxy

import torch
import triton
import warp as wp

from ..collision.dat import _build_prim_bounds, _ee_truncate, _init_projection, _vt_truncate
from ..energy.kernels import build_primitive_spheres
from ..state import ContactPairs, History
from ..warp_utils import from_torch, stream_from_torch
from .kernels import (
    abd_accept_bodies_and_step,
    abd_accept_cloth,
    abd_apply_cloth_and_reduce_alpha,
    abd_apply_pins,
    abd_commit_proxy,
    abd_commit_static,
    abd_eval_surface,
    abd_eval_surface_and_refresh,
    abd_internal_gradient,
    abd_project_surface_gradient,
    abd_reset_dat_buffers,
    unified_ee_gradient,
    unified_vt_gradient,
)

# Status buffer layout: [iter_idx, refresh_flag, iter_limit, vt_count, ee_count]
_ITER = 0
_REFRESH = 1
_LIMIT = 2
_VT_COUNT = 3
_EE_COUNT = 4
_STATUS_SIZE = 5


class ABDIterationGraph:
    """Captured CUDA Graph executing all NeDO optimization iterations for Cloth + ABD on GPU."""

    def __init__(self, solver, state, surf_cur, surf_start, pin_targets, static_pos):
        self.solver = proxy(solver)
        self.device = solver.device
        self.has_cloth = solver.cloth_model is not None
        self.n_cloth = solver.collision.n_cloth
        self.n_abd = solver.collision.n_abd
        self.n_abd_end = solver.collision.n_abd_end
        self.n_static = solver.collision.n_static
        self.num_static_comps = solver.collision.num_static_comps
        self.n_total = solver.collision.n_total
        self.num_bodies = solver.abd_model.num_bodies

        # Static-address GPU state buffers owned by this captured graph
        self.surf_cur = surf_cur.clone()
        self.surf_start = surf_start.clone()
        self.surf_ref = solver.collision.snapshot.reference.clone()
        self.surf_prop = torch.empty_like(self.surf_cur)
        self.surf_out = torch.empty_like(self.surf_cur)
        self.static_pos = static_pos.clone()

        self.abd_cand = state.abd_candidate.clone()
        self.abd_inert = state.abd_inertial.clone()
        self.abd_hist = state.abd_history.clone()
        self.abd_prop = torch.empty_like(self.abd_cand)
        self.abd_out = torch.empty_like(self.abd_cand)
        self.abd_grad = torch.empty_like(self.abd_cand)
        self.abd_surf_grad = torch.empty((self.n_abd, 3), dtype=torch.float32, device=self.device)

        if self.has_cloth:
            self.cloth_pos = state.cloth.positions.clone()
            self.cloth_inert = state.cloth.inertial.clone()
            self.cloth_cand = state.cloth.candidate.clone()
            self.cloth_hist = state.cloth.history.clone()
            self.cloth_prop = torch.empty_like(self.cloth_cand)
            self.cloth_grad = torch.empty_like(self.cloth_cand)
        else:
            self.cloth_pos = None
            self.cloth_inert = None
            self.cloth_cand = None
            self.cloth_hist = None
            self.cloth_prop = None
            self.cloth_grad = torch.empty((0, 3), dtype=torch.float32, device=self.device)

        self.has_pins = solver.has_pins and pin_targets is not None
        if self.has_pins:
            self.pin_indices_i32 = solver.pin_indices.to(torch.int32).contiguous()
            self.pin_targets = pin_targets.clone()
        else:
            self.pin_indices_i32 = None
            self.pin_targets = None

        # Fixed-capacity contact pair buffers
        raw = solver.collision.snapshot.contacts
        vt_cap = max(2 * triton.next_power_of_2(max(len(raw.vertex_ids), 1)), 4096)
        ee_cap = max(2 * triton.next_power_of_2(max(len(raw.edge_a), 1)), 8192)
        self.pairs = ContactPairs(
            torch.empty(vt_cap, dtype=torch.int32, device=self.device),
            torch.empty(vt_cap, dtype=torch.int32, device=self.device),
            torch.empty(ee_cap, dtype=torch.int32, device=self.device),
            torch.empty(ee_cap, dtype=torch.int32, device=self.device),
        )
        self.status = torch.zeros(_STATUS_SIZE, dtype=torch.int32, device=self.device)
        self.pair_counts = self.status[_VT_COUNT:_EE_COUNT + 1]
        self.condition = torch.ones(1, dtype=torch.int32, device=self.device)
        self.refresh = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.body_alpha = torch.ones(self.num_bodies, dtype=torch.float32, device=self.device)
        self.body_budget_hit = torch.zeros(self.num_bodies, dtype=torch.int32, device=self.device)
        self.static_alpha = torch.ones(self.num_static_comps, dtype=torch.float32, device=self.device)
        self.static_budget_hit = torch.zeros(self.num_static_comps, dtype=torch.int32, device=self.device)

        self.status_wp = from_torch(self.status)
        self.pair_counts_wp = from_torch(self.pair_counts)
        self.condition_wp = from_torch(self.condition)
        self.refresh_wp = from_torch(self.refresh)
        self.body_alpha_wp = from_torch(self.body_alpha)
        self.body_budget_hit_wp = from_torch(self.body_budget_hit)
        self.static_alpha_wp = from_torch(self.static_alpha)
        self.static_budget_hit_wp = from_torch(self.static_budget_hit)

        self._capture(state, surf_cur, surf_start, pin_targets, static_pos)

    def fits(self, snapshot) -> bool:
        return all(
            src.numel() <= dst.numel()
            for src, dst in zip(snapshot.contacts.tensors(), self.pairs.tensors())
        )

    def load_snapshot(self, snapshot):
        contacts = snapshot.contacts
        self.surf_ref.copy_(snapshot.reference)
        for dst, src in zip(self.pairs.tensors(), contacts.tensors()):
            if len(src):
                dst[:len(src)].copy_(src)
        self.status[_VT_COUNT].fill_(len(contacts.vertex_ids))
        self.status[_EE_COUNT].fill_(len(contacts.edge_a))

    def load(self, state, surf_cur, surf_start, pin_targets, static_pos, iteration: int):
        targets = [
            self.surf_cur,
            self.surf_start,
            self.abd_cand,
            self.abd_inert,
            self.abd_hist.last_gradient,
            self.abd_hist.last_update,
            self.abd_hist.log_scale,
        ]
        sources = [
            surf_cur,
            surf_start,
            state.abd_candidate,
            state.abd_inertial,
            state.abd_history.last_gradient,
            state.abd_history.last_update,
            state.abd_history.log_scale,
        ]
        if self.has_cloth:
            targets.extend((
                self.cloth_pos,
                self.cloth_inert,
                self.cloth_cand,
                self.cloth_hist.last_gradient,
                self.cloth_hist.last_update,
                self.cloth_hist.log_scale,
            ))
            sources.extend((
                state.cloth.positions,
                state.cloth.inertial,
                state.cloth.candidate,
                state.cloth.history.last_gradient,
                state.cloth.history.last_update,
                state.cloth.history.log_scale,
            ))
        if self.has_pins and pin_targets is not None:
            targets.append(self.pin_targets)
            sources.append(pin_targets)
        if len(self.static_pos):
            targets.append(self.static_pos)
            sources.append(static_pos)
        torch._foreach_copy_(targets, sources)
        self.load_snapshot(self.solver.collision.snapshot)
        self.status[_ITER].fill_(iteration)
        self.status[_REFRESH].zero_()
        self.status[_LIMIT].fill_(self.solver.config.iterations)

    def store(self, state):
        state.abd_candidate.copy_(self.abd_cand)
        state.abd_history.last_gradient.copy_(self.abd_hist.last_gradient)
        state.abd_history.last_update.copy_(self.abd_hist.last_update)
        state.abd_history.log_scale.copy_(self.abd_hist.log_scale)
        if self.has_cloth:
            state.cloth.candidate.copy_(self.cloth_cand)
            state.cloth.history.last_gradient.copy_(self.cloth_hist.last_gradient)
            state.cloth.history.last_update.copy_(self.cloth_hist.last_update)
            state.cloth.history.log_scale.copy_(self.cloth_hist.log_scale)
        return self.surf_cur

    def _capture(self, state, surf_cur, surf_start, pin_targets, static_pos):
        self.load(state, surf_cur, surf_start, pin_targets, static_pos, 0)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        wstream = stream_from_torch(stream)
        with torch.cuda.stream(stream), wp.ScopedStream(wstream, sync_enter=False, sync_exit=False):
            self._iteration()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        self.load(state, surf_cur, surf_start, pin_targets, static_pos, 0)

        self.pool = torch.cuda.MemPool()
        self.graph = torch.cuda.CUDAGraph()
        with (
            torch.cuda.graph(self.graph, stream=stream),
            torch.cuda.use_mem_pool(self.pool),
            wp.ScopedStream(wstream, sync_enter=False, sync_exit=False),
        ):
            wp.capture_begin(stream=wstream, external=True)
            try:
                wp.capture_while(self.condition_wp, self._iteration, stream=wstream)
            finally:
                self.wp_graph = wp.capture_end(stream=wstream)

    def _iteration(self):
        solver = self.solver
        col = solver.collision
        dat = col.dat
        p = solver.physics
        epsilon = float(p.friction_eps * p.dt)
        max_ls = 1.0e30 if solver.max_log_scale is None else float(solver.max_log_scale)

        # 1. Internal + Contact/Friction Gradients
        if self.has_cloth:
            cloth_grad = solver.cloth_energy.gradient(
                self.cloth_cand,
                self.cloth_inert,
                self.cloth_pos,
                body_contact=None,
                cloth_pairs=None,
                body_stiffness=0.0,
                cloth_stiffness=0.0,
            )
            self.cloth_grad.copy_(cloth_grad)

        self.abd_surf_grad.zero_()
        wp.launch(
            abd_internal_gradient,
            self.num_bodies,
            inputs=[
                from_torch(self.abd_cand, dtype=wp.vec3),
                from_torch(self.abd_inert, dtype=wp.vec3),
                solver._abd_b_wp,
                solver._abd_nm_wp,
                solver._abd_vol_wp,
                solver._abd_kappa_wp,
                solver._abd_pinned_wp,
                float(p.dt),
                float(p.gravity),
                from_torch(self.abd_grad, dtype=wp.vec3),
            ],
        )

        prim_dim = max(len(col.faces_i32), len(col.edges_i32))
        wp.launch(
            build_primitive_spheres,
            prim_dim,
            inputs=[
                from_torch(self.surf_cur, dtype=wp.vec3),
                solver._faces_wp,
                solver._edges_wp,
                solver._face_spheres_wp,
                solver._edge_spheres_wp,
            ],
        )
        cparams = solver._contact_params()
        vt_stride = min(len(self.pairs.vertex_ids), solver.contact_launch_size)
        wp.launch(
            unified_vt_gradient,
            vt_stride,
            inputs=[
                from_torch(self.surf_cur, dtype=wp.vec3),
                from_torch(self.surf_start, dtype=wp.vec3),
                solver._faces_wp,
                solver._face_spheres_wp,
                solver._vert_group_wp,
                solver._face_group_wp,
                from_torch(self.pairs.vertex_ids),
                from_torch(self.pairs.face_ids),
                self.n_cloth,
                self.n_abd_end,
                col.static_group,
                *cparams,
                solver._group_friction_wp,
                epsilon,
                self.pair_counts_wp,
                vt_stride,
                from_torch(self.cloth_grad, dtype=wp.vec3),
                from_torch(self.abd_surf_grad, dtype=wp.vec3),
            ],
        )
        ee_stride = min(len(self.pairs.edge_a), solver.contact_launch_size)
        wp.launch(
            unified_ee_gradient,
            ee_stride,
            inputs=[
                from_torch(self.surf_cur, dtype=wp.vec3),
                from_torch(self.surf_start, dtype=wp.vec3),
                solver._edges_wp,
                solver._edge_spheres_wp,
                solver._edge_group_wp,
                from_torch(self.pairs.edge_a),
                from_torch(self.pairs.edge_b),
                self.n_cloth,
                self.n_abd_end,
                col.static_group,
                *cparams,
                solver._group_friction_wp,
                epsilon,
                float(solver.config.edge_eps),
                self.pair_counts_wp,
                ee_stride,
                from_torch(self.cloth_grad, dtype=wp.vec3),
                from_torch(self.abd_surf_grad, dtype=wp.vec3),
            ],
        )
        wp.launch(
            abd_project_surface_gradient,
            self.n_abd,
            inputs=[
                from_torch(self.abd_surf_grad, dtype=wp.vec3),
                solver._vert_body_wp,
                solver._vert_weights_wp,
                solver._abd_pinned_wp,
                from_torch(self.abd_grad, dtype=wp.vec3),
            ],
        )

        # 2. Shared-Weight NeDO Forward Pass
        if self.has_cloth:
            c_upd, c_hist = solver.cloth_net(
                gradient=self.cloth_grad[None],
                history=self.cloth_hist,
                pinned=solver.cloth_model.pinned,
                graph=solver.cloth_graph,
            )
            torch.add(self.cloth_cand, c_upd[0], out=self.cloth_prop)
            if self.has_pins:
                wp.launch(
                    abd_apply_pins,
                    len(self.pin_indices_i32),
                    inputs=[
                        from_torch(self.cloth_prop, dtype=wp.vec3),
                        from_torch(self.pin_indices_i32),
                        from_torch(self.pin_targets, dtype=wp.vec3),
                    ],
                )
            self.surf_prop[:self.n_cloth].copy_(self.cloth_prop)

        abd_upd, a_hist = solver.abd_net(
            gradient=self.abd_grad,
            history=self.abd_hist,
            pinned=solver.abd_model.pinned,
        )
        torch.add(self.abd_cand, abd_upd, out=self.abd_prop)
        wp.launch(
            abd_eval_surface,
            self.n_abd,
            inputs=[
                from_torch(self.abd_prop, dtype=wp.vec3),
                solver._vert_body_wp,
                solver._vert_weights_wp,
                self.n_cloth,
                from_torch(self.surf_prop, dtype=wp.vec3),
            ],
        )
        if len(self.static_pos):
            self.surf_prop[self.n_abd_end:].copy_(self.static_pos)

        # 3. Affine-Preserving DAT Truncation
        if solver.config.dat:
            wp.launch(
                abd_reset_dat_buffers,
                self.num_bodies,
                inputs=[self.body_alpha_wp, self.body_budget_hit_wp],
            )
            wp.launch(
                abd_reset_dat_buffers,
                self.num_static_comps,
                inputs=[self.static_alpha_wp, self.static_budget_hit_wp],
            )
            wp.launch(
                _init_projection,
                self.n_total,
                inputs=[
                    from_torch(self.surf_prop, dtype=wp.vec3),
                    from_torch(self.surf_cur, dtype=wp.vec3),
                    dat._disp_wp,
                    dat._vert_bounds_wp,
                    dat._fractions_wp,
                    self.refresh_wp,
                ],
            )
            wp.launch(
                _build_prim_bounds,
                prim_dim,
                inputs=[
                    from_torch(self.surf_cur, dtype=wp.vec3),
                    dat._disp_wp,
                    dat._faces_wp,
                    dat._edges_wp,
                    dat._face_bounds_wp,
                    dat._edge_bounds_wp,
                ],
            )
            max_threads = col.launcher.max_blocks * 256
            vt_t = min(len(self.pairs.vertex_ids), max_threads) if max_threads else len(self.pairs.vertex_ids)
            wp.launch(
                _vt_truncate,
                vt_t,
                inputs=[
                    from_torch(self.surf_cur, dtype=wp.vec3),
                    dat._disp_wp,
                    dat._vert_bounds_wp,
                    dat._face_bounds_wp,
                    dat._faces_wp,
                    from_torch(self.pairs.vertex_ids),
                    from_torch(self.pairs.face_ids),
                    self.pair_counts_wp,
                    vt_t,
                    dat.gamma,
                    dat._fractions_wp,
                ],
            )
            ee_t = min(len(self.pairs.edge_a), max_threads) if max_threads else len(self.pairs.edge_a)
            wp.launch(
                _ee_truncate,
                ee_t,
                inputs=[
                    from_torch(self.surf_cur, dtype=wp.vec3),
                    dat._disp_wp,
                    dat._edge_bounds_wp,
                    dat._edges_wp,
                    from_torch(self.pairs.edge_a),
                    from_torch(self.pairs.edge_b),
                    self.pair_counts_wp,
                    ee_t,
                    dat.gamma,
                    dat._fractions_wp,
                ],
            )
            refresh_r = dat.radius * (1.0 - 1.0e-6)
            wp.launch(
                abd_apply_cloth_and_reduce_alpha,
                self.n_total,
                inputs=[
                    from_torch(self.surf_ref, dtype=wp.vec3),
                    from_torch(self.surf_cur, dtype=wp.vec3),
                    dat._disp_wp,
                    dat._fractions_wp,
                    solver._vert_body_wp,
                    col._static_vert_comp_wp,
                    self.n_cloth,
                    self.n_abd_end,
                    dat.radius,
                    refresh_r,
                    from_torch(self.surf_out, dtype=wp.vec3),
                    self.body_alpha_wp,
                    self.body_budget_hit_wp,
                    self.static_alpha_wp,
                    self.static_budget_hit_wp,
                    self.refresh_wp,
                ],
            )
            wp.launch(
                abd_commit_proxy,
                self.num_bodies,
                inputs=[
                    from_torch(self.abd_cand, dtype=wp.vec3),
                    from_torch(self.abd_prop, dtype=wp.vec3),
                    self.body_alpha_wp,
                    from_torch(self.abd_out, dtype=wp.vec3),
                ],
            )
            wp.launch(
                abd_eval_surface_and_refresh,
                self.n_abd,
                inputs=[
                    from_torch(self.abd_out, dtype=wp.vec3),
                    solver._vert_body_wp,
                    solver._vert_weights_wp,
                    from_torch(self.surf_ref, dtype=wp.vec3),
                    self.body_budget_hit_wp,
                    self.n_cloth,
                    refresh_r,
                    from_torch(self.surf_out, dtype=wp.vec3),
                    self.refresh_wp,
                ],
            )
            if self.n_static > 0:
                wp.launch(
                    abd_commit_static,
                    self.n_static,
                    inputs=[
                        from_torch(self.surf_ref, dtype=wp.vec3),
                        from_torch(self.surf_cur, dtype=wp.vec3),
                        dat._disp_wp,
                        col._static_vert_comp_wp,
                        self.static_alpha_wp,
                        self.static_budget_hit_wp,
                        self.n_abd_end,
                        refresh_r,
                        from_torch(self.surf_out, dtype=wp.vec3),
                        self.refresh_wp,
                    ],
                )
        else:
            self.surf_out.copy_(self.surf_prop)
            self.abd_out.copy_(self.abd_prop)
            self.refresh.zero_()

        # 4. Accept truncated updates into state & histories, advance loop condition
        if self.has_cloth:
            wp.launch(
                abd_accept_cloth,
                self.n_cloth,
                inputs=[
                    from_torch(self.cloth_cand, dtype=wp.vec3),
                    from_torch(self.surf_out[:self.n_cloth], dtype=wp.vec3),
                    from_torch(c_hist.last_gradient[0], dtype=wp.vec3),
                    from_torch(c_hist.log_scale.reshape(1, 3), dtype=wp.vec3),
                    from_torch(self.cloth_cand, dtype=wp.vec3),
                    from_torch(self.cloth_hist.last_gradient[0], dtype=wp.vec3),
                    from_torch(self.cloth_hist.last_update[0], dtype=wp.vec3),
                    from_torch(self.cloth_hist.log_scale.reshape(1, 3), dtype=wp.vec3),
                    max_ls,
                ],
            )
        wp.launch(
            abd_accept_bodies_and_step,
            self.num_bodies,
            inputs=[
                from_torch(self.abd_cand, dtype=wp.vec3),
                from_torch(self.abd_out, dtype=wp.vec3),
                from_torch(a_hist.last_gradient, dtype=wp.vec3),
                from_torch(a_hist.log_scale.reshape(self.num_bodies, 3), dtype=wp.vec3),
                from_torch(self.abd_cand, dtype=wp.vec3),
                from_torch(self.abd_hist.last_gradient, dtype=wp.vec3),
                from_torch(self.abd_hist.last_update, dtype=wp.vec3),
                from_torch(self.abd_hist.log_scale.reshape(self.num_bodies, 3), dtype=wp.vec3),
                self.status_wp,
                self.condition_wp,
                self.refresh_wp,
                max_ls,
            ],
        )
        self.surf_cur.copy_(self.surf_out)

    def run(self) -> tuple[int, int]:
        self.condition.fill_(1)
        self.graph.replay()
        status = self.status.tolist()
        return status[_ITER], status[_REFRESH]
