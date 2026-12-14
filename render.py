"""Render a saved rollout to an MP4 video from a single fixed view (requires PyVista)."""
import argparse
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
import pyvista as pv
import yaml

_PALETTE = [
    "#dda849", "#277da8", "#a061a8", "#409c7d", "#da715e", "#758abd", "#bfad78",
    "#c58d68", "#639cad", "#b98095", "#8da36a", "#be8752", "#8c83a4", "#b5b0a0",
]


def _frame_center(render: dict, framing: np.ndarray, index: int) -> np.ndarray:
    if "center" in render:
        return np.asarray(render["center"])
    return (framing[index].min(0) + framing[index].max(0)) / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Rollout output directory containing rollout.npz")
    parser.add_argument("--output", type=Path, default=None, help="Output MP4 path (default: <folder>/rollout.mp4)")
    parser.add_argument("--keyframes", type=int, default=0, help="Save N evenly spaced keyframes and a contact sheet PNG")
    args = parser.parse_args()

    data = np.load(args.folder / "rollout.npz")
    plan = yaml.safe_load((args.folder / "plan.yaml").read_text()) or {}
    render = plan.get("render") or {}

    cloth = data["positions"]
    body = data["body_positions"]
    faces = data["faces"]
    body_faces = data["body_faces"]
    components = data["component_id"]

    direction = np.array(render.get("direction", [0.0, 0.0, 3.0]))
    width, height = render.get("resolution", [1080, 1080])
    plot = pv.Plotter(window_size=(width, height), off_screen=True)
    plot.set_background(render.get("background", "#ffffff"))
    framing = body if body.shape[1] else cloth

    body_color = render.get("body_color", "#b8bfc7")
    body_colors = render.get("body_colors")
    palette = render.get("colors", _PALETTE)
    flat_components = set(int(c) for c in render.get("flat_components", []))
    body_flat = bool(render.get("body_flat", False))

    surfaces = []
    if len(body_faces):
        if body_colors:
            from trimesh.geometry import faces_to_edges
            from trimesh.graph import connected_component_labels
            v_labels = connected_component_labels(faces_to_edges(body_faces), node_count=body.shape[1])
            f_labels = v_labels[body_faces[:, 0]]
            # Preserve order of first appearance so table (comp 0) gets body_colors[0], floor gets body_colors[1].
            seen = []
            for lbl in f_labels:
                lbl_i = int(lbl)
                if lbl_i not in seen:
                    seen.append(lbl_i)
            for idx_c, lbl_i in enumerate(seen):
                c_faces = body_faces[f_labels == lbl_i]
                surfaces.append((body, c_faces, body_colors[idx_c % len(body_colors)], body_flat))
        else:
            surfaces.append((body, body_faces, body_color, body_flat))
    face_components = data["face_component_id"] if "face_component_id" in data else components[faces[:, 0]]
    for comp in np.unique(face_components):
        comp_faces = faces[face_components == comp]
        surfaces.append((cloth, comp_faces, palette[int(comp) % len(palette)], int(comp) in flat_components))

    items = []
    for verts, triangles, color, is_flat in surfaces:
        ids, local = np.unique(triangles, return_inverse=True)
        cells = np.column_stack([np.full(len(triangles), 3), local.reshape(-1, 3)]).ravel()
        mesh = pv.PolyData(verts[0, ids], cells)
        if not is_flat:
            mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
        actor = plot.add_mesh(
            mesh,
            color=color,
            smooth_shading=not is_flat,
            ambient=0.32,
            diffuse=0.72,
            specular=0.18 if is_flat else 0.1,
            specular_power=25.0 if is_flat else 15.0,
        )
        if not is_flat:
            actor.prop.interpolation = "phong"
        else:
            actor.prop.interpolation = "flat"
        items.append((mesh, verts, ids, is_flat))

    center = _frame_center(render, framing, 0)
    plot.camera_position = [center + direction, center, (0, 1, 0)]
    plot.enable_parallel_projection()
    default_scale = max(float(np.ptp(framing[0, :, 1])) * 0.65, 0.1)
    plot.camera.parallel_scale = render.get("parallel_scale", default_scale)
    plot.enable_anti_aliasing("ssaa")

    output_path = args.output or (args.folder / "rollout.mp4")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fps = 1.0 / float(data["dt"])
    process = subprocess.Popen(
        [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps),
            "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-pix_fmt", "yuv420p", str(output_path),
        ],
        stdin=subprocess.PIPE,
    )
    keyframe_indices = set()
    saved_keyframes = []
    if args.keyframes > 0 and len(cloth) > 0:
        kf_idx = np.linspace(0, len(cloth) - 1, min(args.keyframes, len(cloth)), dtype=int)
        keyframe_indices = set(int(i) for i in kf_idx)

    failed = False
    try:
        for index in range(len(cloth)):
            for mesh, verts, ids, is_flat in items:
                mesh.points = verts[index, ids]
                if not is_flat:
                    mesh.clear_point_data()
                    mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
            center = _frame_center(render, framing, index)
            plot.camera_position = [center + direction, center, (0, 1, 0)]
            plot.reset_camera_clipping_range()
            plot.render()
            frame = np.ascontiguousarray(plot.screenshot(return_img=True)[:, :, :3])
            process.stdin.write(frame.tobytes())
            if index in keyframe_indices:
                saved_keyframes.append((index, frame.copy()))
    except BaseException:
        failed = True
        raise
    finally:
        process.stdin.close()
        returncode = process.wait()
        plot.close()
        if not failed and returncode != 0:
            raise RuntimeError("video encoder failed")
    print(f"Saved {output_path} ({len(cloth)} frames, {width}x{height} @ {fps:.1f} fps)", flush=True)

    if saved_keyframes:
        from PIL import Image
        kf_dir = args.folder / "keyframes"
        kf_dir.mkdir(parents=True, exist_ok=True)
        thumbs = []
        for idx, img_arr in saved_keyframes:
            img = Image.fromarray(img_arr)
            img.save(kf_dir / f"frame_{idx:04d}.png")
            thumbs.append(img.resize((420, int(420 * height / width))))
        cols = min(3, len(thumbs))
        rows = (len(thumbs) + cols - 1) // cols
        tw, th = thumbs[0].size
        grid = Image.new("RGB", (cols * tw, rows * th), (255, 255, 255))
        for k, thumb in enumerate(thumbs):
            grid.paste(thumb, ((k % cols) * tw, (k // cols) * th))
        grid_path = args.folder / "keyframes.png"
        grid.save(grid_path)
        print(f"Saved {len(saved_keyframes)} keyframes and contact sheet {grid_path}", flush=True)


if __name__ == "__main__":
    main()
