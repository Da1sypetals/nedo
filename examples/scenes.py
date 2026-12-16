import math

import numpy as np
import torch
import trimesh

from nedo.abd import (
    ABDBodySpec,
    build_bjd_doll,
    make_chain_link,
    make_chain_net_lattice,
    make_cloth_ring_ribbon,
    make_regular_dodecahedron,
    make_regular_icosahedron,
    make_stellated_dodecahedron,
    make_subdivided_box,
    make_table_with_hole,
    make_torus,
    make_u_hook,
)
from nedo.scene import Scene


def _to_tensor(values, device, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(values), dtype=dtype, device=device)


def _cloth_sphere_scene(scene: dict, device) -> Scene:
    n = scene["resolution"]
    side = scene["side"]
    radius = scene["sphere_radius"]
    u = np.linspace(-side / 2, side / 2, n)
    x, z = np.meshgrid(u, u, indexing="ij")
    base = np.stack((x, np.full_like(x, 2 * radius + scene["height"]), z), axis=-1).reshape(-1, 3)

    layers = []
    for i in range(scene["layers"]):
        angle = math.radians(i * scene.get("layer_rotation_step_degrees", 0.0))
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        layers.append(base @ rotation.T + [0, i * scene["layer_gap"], 0])
    rest = _to_tensor(np.concatenate(layers), device)

    a = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    b = a + n
    tri = np.stack((np.stack((a, b + 1, b), 1), np.stack((a, a + 1, b + 1), 1)), 1).reshape(-1, 3)
    faces = _to_tensor(np.concatenate([tri + i * n * n for i in range(scene["layers"])]), device, torch.long)

    sphere = trimesh.creation.icosphere(subdivisions=scene["sphere_subdivisions"], radius=radius)
    ground = trimesh.creation.box(extents=[scene["ground_side"], scene["ground_thickness"], scene["ground_side"]])
    for _ in range(3):
        ground = ground.subdivide()
    ground.apply_translation([0, -scene["ground_thickness"] / 2, 0])
    sphere_vertices = _to_tensor(sphere.vertices, device)
    ground_vertices = _to_tensor(ground.vertices, device)
    body_faces = _to_tensor(np.concatenate((sphere.faces, ground.faces + len(sphere.vertices))), device, torch.long)
    sphere_offset = rest.new_tensor([0, radius, 0])

    def body_at(t: float) -> torch.Tensor:
        fraction = np.clip((t - scene["settle_seconds"]) / scene["rotation_seconds"], 0.0, 1.0)
        angle = 2 * math.pi * (6 * fraction**5 - 15 * fraction**4 + 10 * fraction**3)
        c, s = math.cos(angle), math.sin(angle)
        rotation = _to_tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], device)
        return torch.cat((sphere_vertices @ rotation.T + sphere_offset, ground_vertices))

    duration = scene["settle_seconds"] + scene["rotation_seconds"] + scene["hold_seconds"]
    return Scene.procedural(
        rest=rest,
        faces=faces,
        positions=rest.clone(),
        velocity=torch.zeros_like(rest),
        components=np.repeat(np.arange(scene["layers"]), n * n),
        body_faces=body_faces,
        times=np.array([0.0, duration]),
        body_at=body_at,
        device=device,
    )


def _twist_scene(plan: dict, directory, dt: float, device) -> Scene:
    scene = plan["scene"]
    cloth = Scene.from_dir(directory / plan["sequence"], device)
    rest = cloth.rest
    mask = torch.isclose(rest[:, 1], rest[:, 1].min()) | torch.isclose(rest[:, 1], rest[:, 1].max())
    initial = rest[mask].clone()
    twist_steps = round(2 * math.pi * scene["turns_per_side"] / scene["angular_velocity"] / dt) + 1

    def pins_at(t: float) -> torch.Tensor:
        elapsed = min(max(0.0, t - dt), (twist_steps - 1) * dt)
        angle = initial[:, 1].sign() * elapsed * scene["angular_velocity"]
        target = initial.clone()
        target[:, 0] = initial[:, 0] * angle.cos() + initial[:, 2] * angle.sin()
        target[:, 2] = -initial[:, 0] * angle.sin() + initial[:, 2] * angle.cos()
        return target

    cloth.times = np.array([0.0, twist_steps * dt])
    cloth.pin_mask = mask
    cloth.pins_fn = pins_at
    cloth.prescribe_before_step = True
    return cloth


def _squishy_ball_scene(plan: dict, directory, device) -> Scene:
    scene = plan["scene"]
    with np.load((directory / plan["sequence"]).resolve()) as mesh:
        vertices = mesh["vertices"].astype(np.float64)
        tets = mesh["tets"].astype(np.int64)
    center = (vertices.min(0) + vertices.max(0)) / 2
    vertices = (vertices - center) * (scene["diameter"] / np.ptp(vertices, axis=0).max())
    for axis, degrees in enumerate(scene.get("tilt_degrees", [0.0, 0.0, 0.0])):
        rot = trimesh.transformations.rotation_matrix(math.radians(degrees), np.eye(3)[axis])[:3, :3]
        vertices = vertices @ rot.T
    vertices[:, 1] += scene["drop_height"] - vertices[:, 1].min()
    rest = _to_tensor(vertices, device)

    ground = trimesh.creation.box(extents=[scene["ground_side"], scene["ground_thickness"], scene["ground_side"]])
    ground.apply_translation([0, -scene["ground_thickness"] / 2, 0])
    ground_vertices = _to_tensor(ground.vertices, device)
    ground_faces = _to_tensor(ground.faces, device, torch.long)

    return Scene.procedural(
        rest=rest,
        positions=rest.clone(),
        velocity=torch.zeros_like(rest),
        components=np.zeros(len(rest), dtype=np.int64),
        body_faces=ground_faces,
        times=np.array([0.0, scene["duration"]]),
        body_at=lambda _t: ground_vertices,
        device=device,
        tets=_to_tensor(tets, device, torch.long),
    )


def _teapot_scene(plan: dict, directory, device) -> Scene:
    scene = plan["scene"]
    with np.load((directory / plan["sequence"]).resolve()) as mesh:
        rest_np = mesh["rest"].astype(np.float64)
        tets = mesh["tets"].astype(np.int64)
        has_skin = "skin_tets" in mesh
        skin_tets = _to_tensor(mesh["skin_tets"], device, torch.long) if has_skin else None
        skin_weights = _to_tensor(mesh["skin_weights"], device) if has_skin else None
        skin_faces = _to_tensor(mesh["faces"], device, torch.long) if has_skin else None
    init = scene["initialization"]
    if init == "flat":
        start_np = rest_np.copy()
        start_np[:, 1] = 0.0
    elif init == "random":
        rng = np.random.default_rng(scene["seed"])
        start_np = rng.uniform(rest_np.min(0), rest_np.max(0), rest_np.shape)
    else:
        raise ValueError(f"unknown teapot initialization: {init}")

    rest = _to_tensor(rest_np, device)
    return Scene.procedural(
        rest=rest,
        positions=_to_tensor(start_np, device),
        velocity=torch.zeros_like(rest),
        components=np.zeros(len(rest), dtype=np.int64),
        times=np.array([0.0, scene["duration"]]),
        device=device,
        tets=_to_tensor(tets, device, torch.long),
        skin_tets=skin_tets,
        skin_weights=skin_weights,
        skin_faces=skin_faces,
    )


def _cuboid_tets(nx: int, ny: int, nz: int, cell_size: float):
    """Build a Kuhn-split tetrahedral cuboid (6 tetrahedra per cell) with positive volumes."""
    ids = np.arange((nx + 1) * (ny + 1) * (nz + 1)).reshape(nx + 1, ny + 1, nz + 1)
    gx, gy, gz = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), np.arange(nz + 1), indexing="ij")
    rest = np.stack((gx, gy, gz), axis=-1).reshape(-1, 3).astype(np.float64) * cell_size
    cx, cy, cz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    cells = np.stack((cx, cy, cz), axis=-1).reshape(-1, 3)
    tets = []
    for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        corner = cells.copy()
        corners = [cells]
        for axis in order:
            corner = corner.copy()
            corner[:, axis] += 1
            corners.append(corner)
        tets.append(np.stack([ids[c[:, 0], c[:, 1], c[:, 2]] for c in corners], axis=1))
    tets = np.concatenate(tets, axis=0)
    edges = rest[tets[:, 1:]] - rest[tets[:, :1]]
    flip = np.linalg.det(edges) < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    return rest, tets


def _layered_beam_scene(plan: dict, device) -> Scene:
    scene = plan["scene"]
    nx, ny, nz = scene["cells"]
    cell_size = scene["cell_size"]
    rest_np, tets_np = _cuboid_tets(nx, ny, nz, cell_size)
    dist = rest_np[:, 0].copy()
    pin_np = dist < 1e-8
    band_len = nx * cell_size / scene["bands"]
    tet_band = np.floor(dist[tets_np].mean(1) / band_len).astype(np.int64) % 2

    if scene.get("vertical", False):
        rest_np = rest_np[:, [1, 0, 2]].copy()
        rest_np[:, 1] *= -1.0

    tet_density = None
    if "band_densities" in scene:
        densities = np.asarray(scene["band_densities"], dtype=np.float32)
        tet_density = _to_tensor(densities[tet_band], device)

    tet_stiffness_scale = None
    if "band_young" in scene:
        youngs = np.asarray(scene["band_young"], dtype=np.float64)
        base_young = float((plan.get("material") or {}).get("young_modulus", youngs[0]))
        tet_stiffness_scale = _to_tensor((youngs[tet_band] / base_young).astype(np.float32), device)

    rest = _to_tensor(rest_np, device)
    pin_mask = _to_tensor(pin_np, device, torch.bool)
    pin_targets = rest[pin_mask].clone()

    return Scene.procedural(
        rest=rest,
        positions=rest.clone(),
        velocity=torch.zeros_like(rest),
        components=np.zeros(len(rest), dtype=np.int64),
        times=np.array([0.0, scene["duration"]]),
        device=device,
        pin_mask=pin_mask,
        pins_at=lambda _t: pin_targets,
        tets=_to_tensor(tets_np, device, torch.long),
        tet_density=tet_density,
        tet_stiffness_scale=tet_stiffness_scale,
        tet_components=tet_band,
    )


def _make_cloth_grid(side: float, n: int, y: float, angle_deg: float = 0.0):
    u = np.linspace(-side / 2, side / 2, n)
    x, z = np.meshgrid(u, u, indexing="ij")
    pts = np.stack((x, np.full_like(x, y), z), axis=-1).reshape(-1, 3)
    if angle_deg != 0.0:
        rad = math.radians(angle_deg)
        c, s = math.cos(rad), math.sin(rad)
        rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        pts = pts @ rot.T
    a = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    b = a + n
    tri = np.stack((np.stack((a, b + 1, b), 1), np.stack((a, a + 1, b + 1), 1)), 1).reshape(-1, 3)
    return pts, tri


def _make_abd_shape(spec_cfg: dict):
    shape = spec_cfg["shape"]
    subdiv = int(spec_cfg.get("subdivisions", 1))
    if shape == "dodecahedron":
        return make_regular_dodecahedron(radius=float(spec_cfg["radius"]), subdivisions=subdiv)
    if shape == "icosahedron":
        return make_regular_icosahedron(radius=float(spec_cfg["radius"]), subdivisions=subdiv)
    if shape == "star":
        return make_stellated_dodecahedron(
            outer_radius=float(spec_cfg["radius"]),
            core_ratio=float(spec_cfg.get("core_ratio", 0.50)),
            subdivisions=subdiv,
        )
    if shape == "box":
        return make_subdivided_box(spec_cfg["extents"], subdivisions=subdiv)
    raise ValueError(f"unknown ABD shape: {shape}")


def _table_hole_abd_scene(plan: dict, device) -> Scene:
    """Three stacked cloth sheets over a fixed holed table with a falling ABD polyhedron."""
    scene = plan["scene"]
    n = int(scene["cloth_resolution"])
    sides = scene.get("cloth_sides")
    if sides is None:
        sides = [float(scene["cloth_side"])] * int(scene["layers"])
    angles = scene.get("layer_angles_degrees", [0.0, 14.0, -24.0])
    start_y = float(scene.get("layer_start_y", 0.008))
    gap = float(scene.get("layer_gap", 0.008))

    layers = []
    face_list = []
    comp_list = []
    for i in range(int(scene["layers"])):
        pts, tri = _make_cloth_grid(float(sides[i]), n, start_y + i * gap, float(angles[i]))
        layers.append(pts)
        face_list.append(tri + i * n * n)
        comp_list.append(np.full(n * n, i, dtype=np.int64))

    rest = _to_tensor(np.concatenate(layers, axis=0), device)
    faces = _to_tensor(np.concatenate(face_list, axis=0), device, torch.long)
    components = np.concatenate(comp_list, axis=0)

    table_v, table_f = make_table_with_hole(
        side=float(scene["table_side"]),
        hole_radius=float(scene["hole_radius"]),
        thickness=float(scene["table_thickness"]),
        bevel=float(scene.get("table_bevel", 0.01)),
        n_theta=int(scene.get("table_n_theta", 48)),
        n_radial=int(scene.get("table_n_radial", 10)),
        n_thick=int(scene.get("table_n_thick", 2)),
        top_y=0.0,
    )
    if scene.get("catch_floor_y") is not None:
        floor_y = float(scene["catch_floor_y"])
        floor_side = float(scene.get("catch_floor_side", 2.2))
        floor_thick = float(scene.get("catch_floor_thickness", 0.06))
        fv, ff = make_subdivided_box((floor_side, floor_thick, floor_side), subdivisions=3)
        fv[:, 1] += floor_y - floor_thick * 0.5
        table_f = np.concatenate((table_f, ff + len(table_v)), axis=0)
        table_v = np.concatenate((table_v, fv), axis=0)
    table_verts = _to_tensor(table_v, device)
    table_faces = _to_tensor(table_f, device, torch.long)

    body_cfg = scene["rigid_body"]
    rb_v, rb_f = _make_abd_shape(body_cfg)
    spec = ABDBodySpec(
        vertices=rb_v,
        faces=rb_f,
        density=float(body_cfg.get("density", 1000.0)),
        position=tuple(float(v) for v in body_cfg.get("position", [0.0, 0.36, 0.0])),
        rotation_degrees=tuple(float(v) for v in body_cfg.get("rotation_degrees", [18.0, 12.0, 22.0])),
        linear_velocity=tuple(float(v) for v in body_cfg.get("linear_velocity", [0.0, 0.0, 0.0])),
        angular_velocity=tuple(float(v) for v in body_cfg.get("angular_velocity", [0.0, 0.0, 0.0])),
        ortho_stiffness=body_cfg.get("ortho_stiffness"),
    )

    return Scene.procedural(
        rest=rest,
        faces=faces,
        positions=rest.clone(),
        velocity=torch.zeros_like(rest),
        components=components,
        body_faces=table_faces,
        times=np.array([0.0, float(scene["duration"])]),
        body_at=lambda _t: table_verts,
        device=device,
        abd_specs=[spec],
    )


def _hammock_cascade_abd_scene(plan: dict, device) -> Scene:
    """Suspended four-corner-pinned cloth hammock catching a cascade of tumbling ABD bodies."""
    scene = plan["scene"]
    n = int(scene["cloth_resolution"])
    side = float(scene["cloth_side"])
    cloth_y = float(scene["cloth_height"])
    pts, tri = _make_cloth_grid(side, n, cloth_y, 0.0)

    # Pin small corner patches (corner_patch x corner_patch vertices at each of the 4 corners)
    patch = int(scene.get("corner_patch", 2))
    idx_grid = np.arange(n * n).reshape(n, n)
    pin_np = np.zeros(n * n, dtype=bool)
    for rows in (slice(0, patch), slice(n - patch, n)):
        for cols in (slice(0, patch), slice(n - patch, n)):
            pin_np[idx_grid[rows, cols]] = True

    rest = _to_tensor(pts, device)
    faces = _to_tensor(tri, device, torch.long)
    pin_mask = _to_tensor(pin_np, device, torch.bool)
    pin_targets = rest[pin_mask].clone()

    ground_side = float(scene.get("ground_side", 2.4))
    ground_thick = float(scene.get("ground_thickness", 0.08))
    gv, gf = make_subdivided_box((ground_side, ground_thick, ground_side), subdivisions=3)
    gv[:, 1] -= ground_thick * 0.5
    ground_verts = _to_tensor(gv, device)
    ground_faces = _to_tensor(gf, device, torch.long)

    abd_specs = []
    for body_cfg in scene["rigid_bodies"]:
        rb_v, rb_f = _make_abd_shape(body_cfg)
        abd_specs.append(
            ABDBodySpec(
                vertices=rb_v,
                faces=rb_f,
                density=float(body_cfg.get("density", 800.0)),
                position=tuple(float(v) for v in body_cfg["position"]),
                rotation_degrees=tuple(float(v) for v in body_cfg.get("rotation_degrees", [0.0, 0.0, 0.0])),
                linear_velocity=tuple(float(v) for v in body_cfg.get("linear_velocity", [0.0, 0.0, 0.0])),
                angular_velocity=tuple(float(v) for v in body_cfg.get("angular_velocity", [0.0, 0.0, 0.0])),
                ortho_stiffness=body_cfg.get("ortho_stiffness"),
            )
        )

    return Scene.procedural(
        rest=rest,
        faces=faces,
        positions=rest.clone(),
        velocity=torch.zeros_like(rest),
        components=np.zeros(n * n, dtype=np.int64),
        body_faces=ground_faces,
        times=np.array([0.0, float(scene["duration"])]),
        body_at=lambda _t: ground_verts,
        pin_mask=pin_mask,
        pins_at=lambda _t: pin_targets,
        device=device,
        abd_specs=abd_specs,
    )


def _rotation_degrees_from_matrix(rot: np.ndarray):
    """Euler XYZ (degrees) matching model._euler_xyz_matrix for a right-handed rotation."""
    rot = np.asarray(rot, dtype=np.float64)
    beta = math.asin(max(-1.0, min(1.0, -rot[2, 0])))
    if abs(math.cos(beta)) > 1e-8:
        alpha = math.atan2(rot[2, 1], rot[2, 2])
        gamma = math.atan2(rot[1, 0], rot[0, 0])
    else:
        alpha = 0.0
        gamma = math.atan2(-rot[0, 1], rot[1, 1])
    return tuple(math.degrees(v) for v in (alpha, beta, gamma))


def _chain_net_abd_scene(plan: dict, device) -> Scene:
    """Square chain-link net of interlocked ABD stadium links with a pinned border loop."""
    scene = plan["scene"]
    n = int(scene["grid_size"])
    border = int(scene.get("border_width", 2))
    ring_radius = float(scene.get("ring_radius", 0.04))
    fill_ratio = float(scene.get("ring_wire_fill_ratio", 0.5))
    straight_ratio = float(scene.get("ring_straight_ratio", 4.0))
    lattice = make_chain_net_lattice(ring_radius, fill_ratio, straight_ratio)
    wire_radius = float(scene.get("ring_minor_radius", lattice["wire_radius"]))
    density = float(scene.get("ring_density", 800.0))

    def _link_rotation(prefix: str):
        rot = np.column_stack((lattice[f"width_axis_{prefix}"], lattice[f"normal_{prefix}"], lattice[f"long_axis_{prefix}"]))
        return _rotation_degrees_from_matrix(rot)

    rot_a = _link_rotation("a")
    rot_b = _link_rotation("b")
    spacing_x = float(lattice["spacing_x"])
    spacing_z = float(lattice["spacing_z"])

    ring_v, ring_f = make_chain_link(
        ring_radius=ring_radius,
        wire_radius=wire_radius,
        n_major=int(scene.get("ring_major_segments", 56)),
        n_minor=int(scene.get("ring_minor_segments", 8)),
        straight_length_ratio=straight_ratio,
    )

    total = n + 2 * border
    x_center = 0.5 * (total - 0.5) * spacing_x
    z_center = 0.5 * (total - 1.0) * spacing_z
    dynamic_specs = []
    pinned_specs = []
    mat_a = np.column_stack((lattice["width_axis_a"], lattice["normal_a"], lattice["long_axis_a"]))
    mat_b = np.column_stack((lattice["width_axis_b"], lattice["normal_b"], lattice["long_axis_b"]))
    local_a = ring_v @ mat_a.T
    local_b = ring_v @ mat_b.T
    left_inner_x = -math.inf
    right_inner_x = math.inf
    back_inner_z = -math.inf
    front_inner_z = math.inf
    for j in range(total):
        odd_row = j % 2 == 1
        row_x_offset = 0.5 * spacing_x if odd_row else 0.0
        local = local_b if odd_row else local_a
        for i in range(total):
            pinned = not (border <= i < border + n and border <= j < border + n)
            if not pinned:
                continue
            ring_world = local + np.array(
                (i * spacing_x + row_x_offset - x_center, 0.0, j * spacing_z - z_center),
                dtype=np.float64,
            )
            if i < border:
                left_inner_x = max(left_inner_x, float(ring_world[:, 0].max()))
            if i >= border + n:
                right_inner_x = min(right_inner_x, float(ring_world[:, 0].min()))
            if j < border:
                back_inner_z = max(back_inner_z, float(ring_world[:, 2].max()))
            if j >= border + n:
                front_inner_z = min(front_inner_z, float(ring_world[:, 2].min()))
    for j in range(total):
        odd_row = j % 2 == 1
        row_x_offset = 0.5 * spacing_x if odd_row else 0.0
        rotation = rot_a if not odd_row else rot_b
        for i in range(total):
            pinned = not (border <= i < border + n and border <= j < border + n)
            position = (i * spacing_x + row_x_offset - x_center, 0.0, j * spacing_z - z_center)
            spec = ABDBodySpec(
                vertices=ring_v,
                faces=ring_f,
                density=density,
                position=position,
                rotation_degrees=rotation,
                ortho_stiffness=scene.get("ring_ortho_stiffness"),
                inertia_eigen_floor=scene.get("ring_inertia_eigen_floor"),
                friction=None if scene.get("ring_friction") is None else float(scene["ring_friction"]),
                pinned=pinned,
            )
            if pinned:
                pinned_specs.append(spec)
            else:
                dynamic_specs.append(spec)

    drop_entries = []
    corner_cfgs = scene.get("corner_drops") or []
    for drop in corner_cfgs:
        sx, sz = (float(v) for v in drop["corner"])
        if abs(sx) != 1.0 or abs(sz) != 1.0:
            raise ValueError("corner_drops entries must use corner signs [-1, 1]")
        drop_entries.append(dict(drop))
    if scene.get("corner_drop_edge_midpoints", False):
        corners_by_key = {}
        for drop in corner_cfgs:
            sx, sz = (int(round(float(v))) for v in drop["corner"])
            corners_by_key[(sx, sz)] = drop
        edge_pairs = [((-1, -1), (1, -1)), ((-1, 1), (1, 1)), ((-1, -1), (-1, 1)), ((1, -1), (1, 1))]
        for (a, b) in edge_pairs:
            if a not in corners_by_key or b not in corners_by_key:
                continue
            da, db = corners_by_key[a], corners_by_key[b]
            drop_entries.append(
                {
                    "corner": [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])],
                    "radius_ratio": 0.5 * (float(da["radius_ratio"]) + float(db["radius_ratio"])),
                    "rotation_degrees": scene.get("corner_drop_edge_midpoint_rotation_degrees", [0.0, 0.0, 0.0]),
                }
            )
    if drop_entries:
        unit = float(scene["corner_drop_radius_unit"])
        clearance = float(scene["corner_drop_clearance"])
        drop_density = float(scene["corner_drop_density"])
        drop_subdiv = int(scene.get("corner_drop_subdivisions", 1))
        drop_round = bool(scene.get("corner_drop_round_sphere", True))
        downward_speed = float(scene.get("corner_drop_downward_speed", 0.0))
        border_gap = float(scene.get("corner_drop_border_gap", 0.02))
        drop_friction = scene.get("corner_drop_friction")

        def _boundary_coord(scale: float, lo: float, hi: float, radius: float) -> float:
            if scale < 0.0:
                return lo + radius + border_gap
            if scale > 0.0:
                return hi - radius - border_gap
            return 0.5 * (lo + hi)

        mesh_cache = {}
        for drop in drop_entries:
            radius = unit * float(drop["radius_ratio"])
            if radius not in mesh_cache:
                mesh_cache[radius] = make_regular_icosahedron(
                    radius=radius, subdivisions=drop_subdiv, project_to_sphere=drop_round
                )
            verts, faces = mesh_cache[radius]
            ux, uz = (float(v) for v in drop["corner"])
            x = _boundary_coord(ux, left_inner_x, right_inner_x, radius)
            z = _boundary_coord(uz, back_inner_z, front_inner_z, radius)
            if "linear_velocity" in drop:
                velocity = tuple(float(v) for v in drop["linear_velocity"])
            else:
                velocity = (0.0, -downward_speed, 0.0)
            dynamic_specs.append(
                ABDBodySpec(
                    vertices=verts,
                    faces=faces,
                    density=float(drop.get("density", drop_density)),
                    position=(x, clearance + radius, z),
                    rotation_degrees=tuple(float(v) for v in drop.get("rotation_degrees", (0.0, 0.0, 0.0))),
                    linear_velocity=velocity,
                    angular_velocity=tuple(float(v) for v in drop.get("angular_velocity", (0.0, 0.0, 0.0))),
                    ortho_stiffness=scene.get("ring_ortho_stiffness"),
                    friction=float(drop["friction"]) if "friction" in drop else (
                        None if drop_friction is None else float(drop_friction)
                    ),
                )
            )
    center_cfgs = scene.get("center_drops") or []
    if center_cfgs:
        unit = float(scene["corner_drop_radius_unit"])
        clearance = float(scene["corner_drop_clearance"])
        drop_density = float(scene["corner_drop_density"])
        drop_subdiv = int(scene.get("corner_drop_subdivisions", 1))
        drop_round = bool(scene.get("corner_drop_round_sphere", True))
        center_friction = scene.get("corner_drop_friction")
        center_x = 0.5 * (left_inner_x + right_inner_x)
        center_z = 0.5 * (back_inner_z + front_inner_z)
        center_mesh_cache = {}
        for drop in center_cfgs:
            radius = unit * float(drop["radius_ratio"])
            if radius not in center_mesh_cache:
                center_mesh_cache[radius] = make_regular_icosahedron(
                    radius=radius, subdivisions=drop_subdiv, project_to_sphere=drop_round
                )
            verts, faces = center_mesh_cache[radius]
            ox, oz = (float(v) for v in drop["offset"])
            drop_clearance = float(drop.get("clearance", clearance))
            velocity = tuple(float(v) for v in drop.get("linear_velocity", (0.0, 0.0, 0.0)))
            dynamic_specs.append(
                ABDBodySpec(
                    vertices=verts,
                    faces=faces,
                    density=float(drop.get("density", drop_density)),
                    position=(center_x + ox, drop_clearance + radius, center_z + oz),
                    rotation_degrees=tuple(float(v) for v in drop.get("rotation_degrees", (0.0, 0.0, 0.0))),
                    linear_velocity=velocity,
                    angular_velocity=tuple(float(v) for v in drop.get("angular_velocity", (0.0, 0.0, 0.0))),
                    ortho_stiffness=scene.get("ring_ortho_stiffness"),
                    friction=float(drop["friction"]) if "friction" in drop else (
                        None if center_friction is None else float(center_friction)
                    ),
                )
            )
    abd_specs = dynamic_specs + pinned_specs

    empty = torch.empty((0, 3), dtype=torch.float32, device=device)
    return Scene.procedural(
        rest=empty,
        faces=torch.empty((0, 3), dtype=torch.long, device=device),
        positions=empty.clone(),
        velocity=empty.clone(),
        components=np.empty(0, dtype=np.int64),
        body_faces=torch.empty((0, 3), dtype=torch.long, device=device),
        times=np.array([0.0, float(scene["duration"])]),
        device=device,
        abd_specs=abd_specs,
    )


def _swinging_bjd_scene(plan: dict, device) -> Scene:
    """Pure-contact articulated BJD hung by two 2-layer cloth rings on two XZ-moving kinematic hooks."""
    scene = plan["scene"]
    scale = float(scene.get("doll_scale", 1.0))
    base_y = float(scene.get("doll_base_y", 0.0))
    density = float(scene.get("doll_density", 260.0))
    part_mults = scene.get("part_density_multipliers") or {}
    socket_gap = float(scene.get("socket_gap", 0.0040))

    doll = build_bjd_doll(
        scale=scale,
        base_y_offset=base_y,
        density=density,
        part_density_multipliers=part_mults,
        socket_gap=socket_gap * scale,
        ortho_stiffness=scene.get("doll_ortho_stiffness"),
        friction=None if scene.get("doll_friction") is None else float(scene["doll_friction"]),
    )
    ear_l, ear_r = doll["ear_centers"]
    ear_top_y = float(doll["ear_top_y"])
    ear_x_l, ear_x_r = float(ear_l[0]), float(ear_r[0])

    # Build two 2-layer enclosed cloth rings (4 seamless closed ribbon loops total).
    ring_span = float(scene.get("cloth_ring_span", 0.190)) * scale
    hook_bar_y = ear_top_y + ring_span
    n_u = int(scene.get("cloth_ring_segments", 84))
    n_w = int(scene.get("cloth_ring_width_verts", 7))
    inner_r = float(scene.get("cloth_inner_radius", 0.0185)) * scale
    layer_gap = float(scene.get("cloth_layer_gap", 0.0050)) * scale
    widths = scene.get("cloth_layer_widths") or [0.032, 0.036]
    n_layers = int(scene.get("cloth_layers", 2))

    cloth_verts_list = []
    cloth_faces_list = []
    cloth_comps_list = []
    v_off = 0
    comp_id = 0
    for x_ear in (ear_x_l, ear_x_r):
        for layer_idx in range(n_layers):
            rad = inner_r + layer_idx * layer_gap
            w = float(widths[layer_idx % len(widths)]) * scale
            cv, cf = make_cloth_ring_ribbon(
                x_center=x_ear,
                y_bottom_bar=ear_top_y,
                y_top_bar=hook_bar_y,
                loop_radius=rad,
                width=w,
                n_u=n_u,
                n_w=n_w,
            )
            cloth_verts_list.append(cv)
            cloth_faces_list.append(cf + v_off)
            cloth_comps_list.append(np.full(len(cv), comp_id, dtype=np.int64))
            v_off += len(cv)
            comp_id += 1

    rest = _to_tensor(np.concatenate(cloth_verts_list, axis=0), device)
    faces = _to_tensor(np.concatenate(cloth_faces_list, axis=0), device, torch.long)
    components = np.concatenate(cloth_comps_list, axis=0)

    # Build two watertight kinematic U-hooks (local origin at bottom saddle centerline).
    hook_local_v, hook_local_f = make_u_hook(
        u_radius=float(scene.get("hook_u_radius", 0.044)) * scale,
        arm_height=float(scene.get("hook_arm_height", 0.095)) * scale,
        tube_radius=float(scene.get("hook_tube_radius", 0.011)) * scale,
        n_arc=int(scene.get("hook_n_arc", 24)),
        n_arm=int(scene.get("hook_n_arm", 8)),
        n_tube=int(scene.get("hook_n_tube", 12)),
    )
    n_hv = len(hook_local_v)
    hook_local_t = _to_tensor(hook_local_v, device)
    body_faces = _to_tensor(
        np.concatenate((hook_local_f, hook_local_f + n_hv), axis=0),
        device,
        torch.long,
    )

    # Choreographed continuous XZ-plane motion for both green kinematic hanging hooks.
    motion = scene.get("hook_motion") or {}
    ramp_s = float(motion.get("ramp_seconds", 1.2))
    amp_x = float(motion.get("amp_x", 0.17)) * scale
    amp_z = float(motion.get("amp_z", 0.13)) * scale
    amp_x2 = float(motion.get("amp_x2", 0.055)) * scale
    amp_z2 = float(motion.get("amp_z2", 0.048)) * scale
    freq_x = float(motion.get("freq_x", 0.31))
    freq_z = float(motion.get("freq_z", 0.21))
    freq_x2 = float(motion.get("freq_x2", 0.57))
    freq_z2 = float(motion.get("freq_z2", 0.44))
    yaw_deg = float(motion.get("yaw_degrees", 48.0))
    freq_yaw = float(motion.get("freq_yaw", 0.11))
    yaw_deg2 = float(motion.get("yaw_degrees2", 18.0))
    freq_yaw2 = float(motion.get("freq_yaw2", 0.27))
    diff_z = float(motion.get("diff_z", 0.026)) * scale
    freq_diff = float(motion.get("freq_diff", 0.39))
    half_sep = 0.5 * (ear_x_r - ear_x_l)

    def _smoothstep(u: float) -> float:
        u = max(0.0, min(1.0, u))
        return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))

    def body_at(t: float) -> torch.Tensor:
        env = _smoothstep(t / ramp_s) if ramp_s > 0.0 else 1.0
        # Slowly varying phase-modulation envelope so the 30s XZ path evolves continuously
        # through lateral swings, circular orbits, diagonal figure-8s, and yaw sweeps.
        mod_x = 0.78 + 0.22 * math.sin(2.0 * math.pi * 0.055 * t)
        mod_z = 0.72 + 0.28 * math.sin(2.0 * math.pi * 0.045 * t - 0.6)
        cx = env * (
            mod_x * amp_x * math.sin(2.0 * math.pi * freq_x * t)
            + amp_x2 * math.sin(2.0 * math.pi * freq_x2 * t + 0.7)
        )
        cz = env * (
            mod_z * amp_z * math.sin(2.0 * math.pi * freq_z * t + 0.35)
            + amp_z2 * (math.cos(2.0 * math.pi * freq_z2 * t + 0.2) - math.cos(0.2))
        )
        # Continuous yaw rotation of the hook pair in the XZ plane
        yaw = env * (
            math.radians(yaw_deg) * math.sin(2.0 * math.pi * freq_yaw * t)
            + math.radians(yaw_deg2) * math.sin(2.0 * math.pi * freq_yaw2 * t + 0.5)
        )
        cy, sy = math.cos(yaw), math.sin(yaw)
        rot_y = hook_local_t.new_tensor([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        rotated = hook_local_t @ rot_y.T

        # Subtle alternating front-back pumping in XZ so left/right hooks drive expressive twists
        dz_pump = env * diff_z * math.sin(2.0 * math.pi * freq_diff * t)
        lx = cx + (-half_sep) * cy + (+dz_pump) * sy
        lz = cz + (+half_sep) * sy + (+dz_pump) * cy
        rx = cx + (+half_sep) * cy + (-dz_pump) * sy
        rz = cz + (-half_sep) * sy + (-dz_pump) * cy

        left_hook = rotated + hook_local_t.new_tensor([lx, hook_bar_y, lz])
        right_hook = rotated + hook_local_t.new_tensor([rx, hook_bar_y, rz])
        return torch.cat((left_hook, right_hook), dim=0)

    return Scene.procedural(
        rest=rest,
        faces=faces,
        positions=rest.clone(),
        velocity=torch.zeros_like(rest),
        components=components,
        body_faces=body_faces,
        times=np.array([0.0, float(scene["duration"])]),
        body_at=body_at,
        device=device,
        abd_specs=doll["specs"],
    )


def generated_scene(plan: dict, directory, dt: float, device) -> Scene:
    kind = plan["scene"]["type"]
    if kind == "cloth_sphere":
        return _cloth_sphere_scene(plan["scene"], device)
    if kind == "twist":
        return _twist_scene(plan, directory, dt, device)
    if kind == "squishy_ball":
        return _squishy_ball_scene(plan, directory, device)
    if kind == "teapot":
        return _teapot_scene(plan, directory, device)
    if kind == "layered_beam":
        return _layered_beam_scene(plan, device)
    if kind == "table_hole_abd":
        return _table_hole_abd_scene(plan, device)
    if kind == "hammock_cascade_abd":
        return _hammock_cascade_abd_scene(plan, device)
    if kind in ("chain_net_abd", "chain_net_drop_abd"):
        return _chain_net_abd_scene(plan, device)
    if kind == "swinging_bjd_abd":
        return _swinging_bjd_scene(plan, device)
    raise ValueError(f"unknown scene type: {kind}")
