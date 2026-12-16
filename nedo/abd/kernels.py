"""GPU Warp kernels for Training-Free Affine Body Dynamics (ABD) coupled with NeDO cloth."""
from __future__ import annotations

import warp as wp

from ..energy.kernels import _cloth_contact_terms, _ee_cull_and_closest, _vt_cull_and_closest

wp.set_module_options({"enable_backward": False})


@wp.kernel(module="unique", module_options={"enable_backward": False})
def abd_predict_step(
    positions: wp.array2d[wp.vec3],          # (B, 4)
    velocity: wp.array2d[wp.vec3],           # (B, 4)
    previous_velocity: wp.array2d[wp.vec3],  # (B, 4)
    pinned: wp.array[wp.uint8],              # (B,)
    vel_scale: float,
    dt: float,
    gravity_step: float,
    mode: int,
    inertial: wp.array2d[wp.vec3],           # (B, 4)
    target: wp.array2d[wp.vec3],             # (B, 4)
):
    b = wp.tid()
    if pinned[b] != wp.uint8(0):
        for k in range(4):
            p = positions[b, k]
            inertial[b, k] = p
            target[b, k] = p
        return

    # Compute COM-consistent gravity shift so spinning bodies receive zero artificial shear.
    dy = float(0.0)
    if mode == 2:
        dy = gravity_step
    elif mode == 1 and gravity_step != 0.0:
        v_com_y = 0.25 * (velocity[b, 0][1] + velocity[b, 1][1] + velocity[b, 2][1] + velocity[b, 3][1])
        pv_com_y = 0.25 * (
            previous_velocity[b, 0][1]
            + previous_velocity[b, 1][1]
            + previous_velocity[b, 2][1]
            + previous_velocity[b, 3][1]
        )
        dy = wp.clamp((pv_com_y - v_com_y) * dt, 0.0, gravity_step)

    for k in range(4):
        inert = positions[b, k] + vel_scale * velocity[b, k]
        inertial[b, k] = inert
        target[b, k] = wp.vec3(inert[0], inert[1] - dy, inert[2])


@wp.kernel(module="unique", module_options={"enable_backward": False})
def abd_eval_surface(
    proxy: wp.array2d[wp.vec3],       # (B, 4)
    vert_body: wp.array[wp.int32],    # (N_a,)
    vert_weights: wp.array[wp.vec4],  # (N_a,)
    offset: int,                      # starting index in surface buffer (N_c)
    surface: wp.array[wp.vec3],       # (N_all,)
):
    i = wp.tid()
    b = int(vert_body[i])
    w = vert_weights[i]
    surface[offset + i] = (
        w[0] * proxy[b, 0]
        + w[1] * proxy[b, 1]
        + w[2] * proxy[b, 2]
        + w[3] * proxy[b, 3]
    )


@wp.kernel(module="unique", module_options={"enable_backward": False})
def abd_internal_gradient(
    y: wp.array2d[wp.vec3],           # (B, 4) candidate proxy positions
    inertial: wp.array2d[wp.vec3],    # (B, 4)
    b_matrix: wp.array2d[wp.vec3],    # (B, 4) rows of B_b = (1/4) Y_bar^T Sigma^{-1}
    node_mass: wp.array[float],       # (B,) m_b / 4
    volume: wp.array[float],          # (B,) V_b
    kappa: wp.array[float],           # (B,) ortho stiffness
    pinned: wp.array[wp.uint8],       # (B,)
    dt: float,
    gravity: float,
    grad: wp.array2d[wp.vec3],        # (B, 4) output
):
    b = wp.tid()
    if pinned[b] != wp.uint8(0):
        for k in range(4):
            grad[b, k] = wp.vec3(0.0)
        return

    y0, y1, y2, y3 = y[b, 0], y[b, 1], y[b, 2], y[b, 3]
    b0, b1, b2, b3 = b_matrix[b, 0], b_matrix[b, 1], b_matrix[b, 2], b_matrix[b, 3]

    # A_b = Y_b B_b = sum_k outer(y_k, B_k)
    A = wp.outer(y0, b0) + wp.outer(y1, b1) + wp.outer(y2, b2) + wp.outer(y3, b3)
    E = A * wp.transpose(A) - wp.identity(n=3, dtype=float)
    P = (4.0 * kappa[b] * volume[b]) * (E * A)

    inv_dt2 = 1.0 / (dt * dt)
    nm = node_mass[b]
    grav_vec = wp.vec3(0.0, nm * gravity, 0.0)

    grad[b, 0] = (nm * inv_dt2) * (y0 - inertial[b, 0]) + grav_vec + P * b0
    grad[b, 1] = (nm * inv_dt2) * (y1 - inertial[b, 1]) + grav_vec + P * b1
    grad[b, 2] = (nm * inv_dt2) * (y2 - inertial[b, 2]) + grav_vec + P * b2
    grad[b, 3] = (nm * inv_dt2) * (y3 - inertial[b, 3]) + grav_vec + P * b3


@wp.kernel(module="unique", module_options={"enable_backward": False})
def abd_internal_energy(
    y: wp.array2d[wp.vec3],           # (B, 4)
    inertial: wp.array2d[wp.vec3],    # (B, 4)
    b_matrix: wp.array2d[wp.vec3],    # (B, 4)
    node_mass: wp.array[float],       # (B,)
    volume: wp.array[float],          # (B,)
    kappa: wp.array[float],           # (B,)
    pinned: wp.array[wp.uint8],       # (B,)
    dt: float,
    gravity: float,
    e_inertia: wp.array[float],       # (B,)
    e_gravity: wp.array[float],       # (B,)
    e_ortho: wp.array[float],         # (B,)
    ortho_err: wp.array[float],       # (B,) ||AA^T - I||_F
    det_a: wp.array[float],           # (B,) det(A)
):
    b = wp.tid()
    y0, y1, y2, y3 = y[b, 0], y[b, 1], y[b, 2], y[b, 3]
    b0, b1, b2, b3 = b_matrix[b, 0], b_matrix[b, 1], b_matrix[b, 2], b_matrix[b, 3]
    A = wp.outer(y0, b0) + wp.outer(y1, b1) + wp.outer(y2, b2) + wp.outer(y3, b3)
    E = A * wp.transpose(A) - wp.identity(n=3, dtype=float)
    frob_sq = wp.ddot(E, E)
    ortho_err[b] = wp.sqrt(wp.max(frob_sq, 0.0))
    det_a[b] = wp.determinant(A)

    if pinned[b] != wp.uint8(0):
        e_inertia[b] = 0.0
        e_gravity[b] = 0.0
        e_ortho[b] = 0.0
        return

    nm = node_mass[b]
    inv_2dt2 = 0.5 / (dt * dt)
    inert_sum = (
        wp.length_sq(y0 - inertial[b, 0])
        + wp.length_sq(y1 - inertial[b, 1])
        + wp.length_sq(y2 - inertial[b, 2])
        + wp.length_sq(y3 - inertial[b, 3])
    )
    e_inertia[b] = nm * inv_2dt2 * inert_sum
    e_gravity[b] = nm * gravity * (y0[1] + y1[1] + y2[1] + y3[1])
    e_ortho[b] = kappa[b] * volume[b] * frob_sq


@wp.kernel(module="unique", module_options={"enable_backward": False})
def abd_project_surface_gradient(
    surf_grad: wp.array[wp.vec3],     # (N_a,)
    vert_body: wp.array[wp.int32],    # (N_a,)
    vert_weights: wp.array[wp.vec4],  # (N_a,)
    pinned: wp.array[wp.uint8],       # (B,)
    proxy_grad: wp.array2d[wp.vec3],  # (B, 4) accumulated in-place
):
    i = wp.tid()
    g = surf_grad[i]
    if wp.length_sq(g) == 0.0:
        return
    b = int(vert_body[i])
    if pinned[b] != wp.uint8(0):
        return
    w = vert_weights[i]
    wp.atomic_add(proxy_grad, b, 0, w[0] * g)
    wp.atomic_add(proxy_grad, b, 1, w[1] * g)
    wp.atomic_add(proxy_grad, b, 2, w[2] * g)
    wp.atomic_add(proxy_grad, b, 3, w[3] * g)


@wp.func
def _select_contact_params(
    g0: int,
    g1: int,
    static_group: int,
    group_friction: wp.array[float],
    r_cc: float, k_cc: float, f_cc: float,
    r_cs: float, k_cs: float, f_cs: float,
    r_ca: float, k_ca: float, f_ca: float,
    r_aa: float, k_aa: float,
):
    if g0 < 0 and g1 < 0:
        return r_cc, k_cc, f_cc
    if g0 < 0 or g1 < 0:
        other = g1 if g0 < 0 else g0
        if other == static_group:
            return r_cs, k_cs, f_cs
        return r_ca, k_ca, f_ca
    friction = wp.max(group_friction[g0], group_friction[g1])
    return r_aa, k_aa, friction


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def unified_vt_gradient(
    x: wp.array[wp.vec3],
    current: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    face_spheres: wp.array[wp.vec4],
    vert_group: wp.array[wp.int32],
    face_group: wp.array[wp.int32],
    vertex_ids: wp.array[wp.int32],
    face_ids: wp.array[wp.int32],
    n_cloth: int,
    n_abd_end: int,
    static_group: int,
    r_cc: float, k_cc: float, f_cc: float,
    r_cs: float, k_cs: float, f_cs: float,
    r_ca: float, k_ca: float, f_ca: float,
    r_aa: float, k_aa: float,
    group_friction: wp.array[float],
    epsilon: float,
    pair_counts: wp.array[wp.int32],
    stride: int,
    cloth_grad: wp.array[wp.vec3],
    abd_surf_grad: wp.array[wp.vec3],
):
    count = vertex_ids.shape[0]
    if pair_counts.shape[0] > 0:
        count = int(pair_counts[0])
    for pair in range(wp.tid(), count, stride):
        v = int(vertex_ids[pair])
        face = int(face_ids[pair])
        radius, stiffness, friction = _select_contact_params(
            int(vert_group[v]), int(face_group[face]), static_group, group_friction,
            r_cc, k_cc, f_cc, r_cs, k_cs, f_cs, r_ca, k_ca, f_ca, r_aa, k_aa,
        )
        if stiffness == 0.0:
            continue
        pv = x[v]
        sphere = face_spheres[face]
        dx = pv[0] - sphere[0]
        dy = pv[1] - sphere[1]
        dz = pv[2] - sphere[2]
        cutoff = sphere[3] + radius
        if dx * dx + dy * dy + dz * dz >= cutoff * cutoff:
            continue
        ids = wp.vec4i(v, int(faces[face, 0]), int(faces[face, 1]), int(faces[face, 2]))
        hit, separation, bary = _vt_cull_and_closest(pv, x[ids[1]], x[ids[2]], x[ids[3]], radius)
        if not hit:
            continue
        weights = wp.vec4(1.0, -bary[0], -bary[1], -bary[2])
        active, _, _, contact_force, slip_gradient = _cloth_contact_terms(
            separation, ids, weights, x, current, radius, stiffness, friction, epsilon,
        )
        if active:
            total = contact_force + slip_gradient
            for corner in range(4):
                u = ids[corner]
                contrib = weights[corner] * total
                if u < n_cloth:
                    wp.atomic_add(cloth_grad, u, contrib)
                elif u < n_abd_end:
                    wp.atomic_add(abd_surf_grad, u - n_cloth, contrib)


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def unified_ee_gradient(
    x: wp.array[wp.vec3],
    current: wp.array[wp.vec3],
    edges: wp.array2d[wp.int32],
    edge_spheres: wp.array[wp.vec4],
    edge_group: wp.array[wp.int32],
    first_edges: wp.array[wp.int32],
    second_edges: wp.array[wp.int32],
    n_cloth: int,
    n_abd_end: int,
    static_group: int,
    r_cc: float, k_cc: float, f_cc: float,
    r_cs: float, k_cs: float, f_cs: float,
    r_ca: float, k_ca: float, f_ca: float,
    r_aa: float, k_aa: float,
    group_friction: wp.array[float],
    epsilon: float,
    edge_epsilon: float,
    pair_counts: wp.array[wp.int32],
    stride: int,
    cloth_grad: wp.array[wp.vec3],
    abd_surf_grad: wp.array[wp.vec3],
):
    count = first_edges.shape[0]
    if pair_counts.shape[0] > 0:
        count = int(pair_counts[1])
    for pair in range(wp.tid(), count, stride):
        first = int(first_edges[pair])
        second = int(second_edges[pair])
        radius, stiffness, friction = _select_contact_params(
            int(edge_group[first]), int(edge_group[second]), static_group, group_friction,
            r_cc, k_cc, f_cc, r_cs, k_cs, f_cs, r_ca, k_ca, f_ca, r_aa, k_aa,
        )
        if stiffness == 0.0:
            continue
        sa = edge_spheres[first]
        sb = edge_spheres[second]
        dx = sa[0] - sb[0]
        dy = sa[1] - sb[1]
        dz = sa[2] - sb[2]
        cutoff = sa[3] + sb[3] + radius
        if dx * dx + dy * dy + dz * dz >= cutoff * cutoff:
            continue
        ids = wp.vec4i(
            int(edges[first, 0]), int(edges[first, 1]),
            int(edges[second, 0]), int(edges[second, 1]),
        )
        hit, separation, st = _ee_cull_and_closest(
            x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius, edge_epsilon,
        )
        if not hit:
            continue
        weights = wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1])
        active, _, _, contact_force, slip_gradient = _cloth_contact_terms(
            separation, ids, weights, x, current, radius, stiffness, friction, epsilon,
        )
        if active:
            total = contact_force + slip_gradient
            for corner in range(4):
                u = ids[corner]
                contrib = weights[corner] * total
                if u < n_cloth:
                    wp.atomic_add(cloth_grad, u, contrib)
                elif u < n_abd_end:
                    wp.atomic_add(abd_surf_grad, u - n_cloth, contrib)


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def unified_contact_energy(
    x: wp.array[wp.vec3],
    current: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    edges: wp.array2d[wp.int32],
    vert_group: wp.array[wp.int32],
    face_group: wp.array[wp.int32],
    edge_group: wp.array[wp.int32],
    vertex_ids: wp.array[wp.int32],
    face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32],
    second_edges: wp.array[wp.int32],
    static_group: int,
    r_cc: float, k_cc: float, f_cc: float,
    r_cs: float, k_cs: float, f_cs: float,
    r_ca: float, k_ca: float, f_ca: float,
    r_aa: float, k_aa: float,
    group_friction: wp.array[float],
    epsilon: float,
    edge_epsilon: float,
    stride: int,
    out_contact: wp.array[float],
    out_friction: wp.array[float],
):
    n_vt = vertex_ids.shape[0]
    total = n_vt + first_edges.shape[0]
    for pair in range(wp.tid(), total, stride):
        if pair < n_vt:
            v = int(vertex_ids[pair])
            face = int(face_ids[pair])
            radius, stiffness, friction = _select_contact_params(
                int(vert_group[v]), int(face_group[face]), static_group, group_friction,
                r_cc, k_cc, f_cc, r_cs, k_cs, f_cs, r_ca, k_ca, f_ca, r_aa, k_aa,
            )
            if stiffness == 0.0:
                continue
            ids = wp.vec4i(v, int(faces[face, 0]), int(faces[face, 1]), int(faces[face, 2]))
            hit, separation, bary = _vt_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius)
            if not hit:
                continue
            weights = wp.vec4(1.0, -bary[0], -bary[1], -bary[2])
        else:
            row = pair - n_vt
            first = int(first_edges[row])
            second = int(second_edges[row])
            radius, stiffness, friction = _select_contact_params(
                int(edge_group[first]), int(edge_group[second]), static_group, group_friction,
                r_cc, k_cc, f_cc, r_cs, k_cs, f_cs, r_ca, k_ca, f_ca, r_aa, k_aa,
            )
            if stiffness == 0.0:
                continue
            ids = wp.vec4i(
                int(edges[first, 0]), int(edges[first, 1]),
                int(edges[second, 0]), int(edges[second, 1]),
            )
            hit, separation, st = _ee_cull_and_closest(
                x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius, edge_epsilon,
            )
            if not hit:
                continue
            weights = wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1])

        active, val, work, _, _ = _cloth_contact_terms(
            separation, ids, weights, x, current, radius, stiffness, friction, epsilon,
        )
        if active:
            wp.atomic_add(out_contact, 0, val)
            wp.atomic_add(out_friction, 0, work)


@wp.func
def _sphere_budget(point: wp.vec3, reference: wp.vec3, direction: wp.vec3, radius: float) -> float:
    offset = point - reference
    a = wp.dot(direction, direction)
    if wp.length(offset + direction) <= radius or a <= 0.0:
        return float(1.0)
    b = 2.0 * wp.dot(offset, direction)
    c = wp.dot(offset, offset) - radius * radius
    disc = wp.sqrt(wp.max(b * b - 4.0 * a * c, 0.0))
    if b >= 0.0:
        root = -2.0 * c / wp.max(b + disc, 1.0e-30)
    else:
        root = (-b + disc) / wp.max(2.0 * a, 1.0e-30)
    return wp.clamp(root, 0.0, 1.0)


@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def abd_apply_cloth_and_reduce_alpha(
    reference: wp.array[wp.vec3],
    current: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    fractions: wp.array[float],
    vert_body: wp.array[wp.int32],         # (N_a,)
    static_vert_comp: wp.array[wp.int32],  # (N_s,)
    n_cloth: int,
    n_abd_end: int,
    radius: float,
    refresh_radius: float,
    positions: wp.array[wp.vec3],          # output unified positions
    body_alpha: wp.array[float],           # (B,) initialized to 1.0
    body_budget_hit: wp.array[wp.int32],   # (B,) initialized to 0
    static_alpha: wp.array[float],         # (S,) initialized to 1.0
    static_budget_hit: wp.array[wp.int32], # (S,) initialized to 0
    refresh: wp.array[wp.int32],           # (1,) initialized to 0
):
    i = wp.tid()
    point = current[i]
    if i < n_cloth:
        direction = displacement[i] * fractions[i]
        budget = _sphere_budget(point, reference[i], direction, radius)
        pos = point + direction * budget
        positions[i] = pos
        if budget < 1.0 or wp.length(pos - reference[i]) >= refresh_radius:
            wp.atomic_max(refresh, 0, 1)
    elif i < n_abd_end:
        f = fractions[i]
        direction = displacement[i] * f
        budget = _sphere_budget(point, reference[i], direction, radius)
        alpha_i = f * budget
        b = int(vert_body[i - n_cloth])
        wp.atomic_min(body_alpha, b, alpha_i)
        if budget < 1.0:
            wp.atomic_max(body_budget_hit, b, 1)
    else:
        f = fractions[i]
        direction = displacement[i] * f
        budget = _sphere_budget(point, reference[i], direction, radius)
        alpha_i = f * budget
        s = int(static_vert_comp[i - n_abd_end])
        wp.atomic_min(static_alpha, s, alpha_i)
        if budget < 1.0:
            wp.atomic_max(static_budget_hit, s, 1)


@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def abd_commit_static(
    reference: wp.array[wp.vec3],
    current: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    static_vert_comp: wp.array[wp.int32],
    static_alpha: wp.array[float],
    static_budget_hit: wp.array[wp.int32],
    n_abd_end: int,
    refresh_radius: float,
    positions: wp.array[wp.vec3],
    refresh: wp.array[wp.int32],
):
    i = wp.tid()
    idx = n_abd_end + i
    s = int(static_vert_comp[i])
    pos = current[idx] + static_alpha[s] * displacement[idx]
    positions[idx] = pos
    if static_budget_hit[s] != 0 or wp.length(pos - reference[idx]) >= refresh_radius:
        wp.atomic_max(refresh, 0, 1)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def abd_commit_proxy(
    current: wp.array2d[wp.vec3],     # (B, 4)
    proposed: wp.array2d[wp.vec3],    # (B, 4)
    body_alpha: wp.array[float],      # (B,)
    out: wp.array2d[wp.vec3],         # (B, 4)
):
    b = wp.tid()
    alpha = body_alpha[b]
    for k in range(4):
        c = current[b, k]
        out[b, k] = c + alpha * (proposed[b, k] - c)


@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def abd_eval_surface_and_refresh(
    proxy: wp.array2d[wp.vec3],           # (B, 4)
    vert_body: wp.array[wp.int32],        # (N_a,)
    vert_weights: wp.array[wp.vec4],      # (N_a,)
    reference: wp.array[wp.vec3],         # (N_all,)
    body_budget_hit: wp.array[wp.int32],  # (B,)
    n_cloth: int,
    refresh_radius: float,
    surface: wp.array[wp.vec3],           # (N_all,)
    refresh: wp.array[wp.int32],          # (1,)
):
    i = wp.tid()
    b = int(vert_body[i])
    w = vert_weights[i]
    pos = (
        w[0] * proxy[b, 0]
        + w[1] * proxy[b, 1]
        + w[2] * proxy[b, 2]
        + w[3] * proxy[b, 3]
    )
    surface[n_cloth + i] = pos
    if body_budget_hit[b] != 0 or wp.length(pos - reference[n_cloth + i]) >= refresh_radius:
        wp.atomic_max(refresh, 0, 1)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def abd_finish_step(
    candidate: wp.array2d[wp.vec3],
    positions: wp.array2d[wp.vec3],
    velocity: wp.array2d[wp.vec3],
    previous_velocity: wp.array2d[wp.vec3],
    dt: float,
):
    b = wp.tid()
    inv_dt = 1.0 / dt
    for k in range(4):
        c = candidate[b, k]
        p = positions[b, k]
        previous_velocity[b, k] = velocity[b, k]
        velocity[b, k] = (c - p) * inv_dt
        positions[b, k] = c


@wp.kernel(module="unique", module_options={"enable_backward": False})
def abd_reset_dat_buffers(
    body_alpha: wp.array[float],
    body_budget_hit: wp.array[wp.int32],
):
    b = wp.tid()
    body_alpha[b] = 1.0
    body_budget_hit[b] = 0


@wp.kernel(module="unique", module_options={"enable_backward": False})
def abd_apply_pins(
    cloth_prop: wp.array[wp.vec3],
    pin_indices: wp.array[wp.int32],
    pin_targets: wp.array[wp.vec3],
):
    i = wp.tid()
    cloth_prop[pin_indices[i]] = pin_targets[i]


@wp.kernel(module="unique", module_options={"enable_backward": False})
def abd_accept_cloth(
    current: wp.array[wp.vec3],
    proposed: wp.array[wp.vec3],
    grad: wp.array[wp.vec3],
    scale_in: wp.array[wp.vec3],
    cand_out: wp.array[wp.vec3],
    last_grad_out: wp.array[wp.vec3],
    last_upd_out: wp.array[wp.vec3],
    log_scale_out: wp.array[wp.vec3],
    max_log_scale: float,
):
    i = wp.tid()
    p = proposed[i]
    last_upd_out[i] = p - current[i]
    last_grad_out[i] = grad[i]
    cand_out[i] = p
    if i == 0:
        s = scale_in[0]
        log_scale_out[0] = wp.vec3(
            wp.min(s[0], max_log_scale),
            wp.min(s[1], max_log_scale),
            wp.min(s[2], max_log_scale),
        )


@wp.kernel(module="unique", module_options={"enable_backward": False})
def abd_accept_bodies_and_step(
    current: wp.array2d[wp.vec3],
    proposed: wp.array2d[wp.vec3],
    grad: wp.array2d[wp.vec3],
    scale_in: wp.array[wp.vec3],
    cand_out: wp.array2d[wp.vec3],
    last_grad_out: wp.array2d[wp.vec3],
    last_upd_out: wp.array2d[wp.vec3],
    log_scale_out: wp.array[wp.vec3],
    status: wp.array[wp.int32],
    condition: wp.array[wp.int32],
    refresh: wp.array[wp.int32],
    max_log_scale: float,
):
    b = wp.tid()
    for k in range(4):
        p = proposed[b, k]
        last_upd_out[b, k] = p - current[b, k]
        last_grad_out[b, k] = grad[b, k]
        cand_out[b, k] = p
    s = scale_in[b]
    log_scale_out[b] = wp.vec3(
        wp.min(s[0], max_log_scale),
        wp.min(s[1], max_log_scale),
        wp.min(s[2], max_log_scale),
    )
    if b == 0:
        status[0] += 1
        status[1] = refresh[0]
        condition[0] = wp.int32(status[0] < status[2] and refresh[0] == 0)
