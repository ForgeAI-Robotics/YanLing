"""Render saved human and object meshes. This visualization does not simulate dynamics."""

import ctypes
import ctypes.util
import os
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
visible_gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
if visible_gpu.isdecimal():
    os.environ.setdefault("EGL_DEVICE_ID", visible_gpu)
import imageio.v2 as imageio
import numpy as np

# Some deployed hosts expose versioned EGL through LD_LIBRARY_PATH but omit
# the development symlink/ldconfig entry used by PyOpenGL 3.1.0.
if ctypes.util.find_library("EGL") is None:
    ctypes.CDLL("libEGL.so.1")
    _find_library = ctypes.util.find_library
    ctypes.util.find_library = lambda name: "libEGL.so.1" if name == "EGL" else _find_library(name)
import pyrender
import trimesh


def look_at(eye, target):
    z = eye - target
    z /= np.linalg.norm(z)
    x = np.cross(np.array([0.0, 0.0, 1.0]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([x, y, z], axis=1)
    pose[:3, 3] = eye
    return pose


def render(path, output, *, detail=False):
    data = np.load(path)
    human, obj = data["human_vertices"], data["object_vertices"]
    if not np.isfinite(human).all() or not np.isfinite(obj).all():
        raise ValueError("Non-finite mesh trajectory")
    lo = np.minimum(human.min((0, 1)), obj.min((0, 1)))
    hi = np.maximum(human.max((0, 1)), obj.max((0, 1)))
    center = (lo + hi) / 2
    span = max(float((hi - lo).max()), 1.5)
    scene = pyrender.Scene(bg_color=[0.94, 0.95, 0.97, 1], ambient_light=[0.4, 0.4, 0.4])
    floor = trimesh.creation.box(extents=[max(span * 3, 6), max(span * 3, 6), 0.02])
    floor_z = float(data["floor_height"]) if "floor_height" in data.files else min(0, lo[2]) - 0.01
    floor.apply_translation([center[0], center[1], floor_z - 0.01])
    scene.add(
        pyrender.Mesh.from_trimesh(
            floor,
            material=pyrender.MetallicRoughnessMaterial(
                baseColorFactor=[0.72, 0.74, 0.77, 1],
                metallicFactor=0,
                roughnessFactor=0.9,
            ),
        )
    )
    direction = (
        data["camera_direction"]
        if "camera_direction" in data.files
        else np.array([1.35, -1.75, 0.8])
    )
    target = data["camera_target"] if "camera_target" in data.files else center
    view_span = float(data["camera_span"]) if "camera_span" in data.files else span
    if detail:
        from scipy.ndimage import gaussian_filter1d

        targets = gaussian_filter1d(data["object_translation"], 3, axis=0)
        size = np.ptp(obj, axis=1).max()
        view_span = max(.68, float(size) * 1.35)
    pose = look_at(target + view_span * direction, target)
    camera_node = scene.add(pyrender.PerspectiveCamera(yfov=np.pi / 4), pose=pose)
    scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=2.5), pose=pose)
    material = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=[0.25, 0.48, 0.85, 1], metallicFactor=0, roughnessFactor=0.8
    )
    object_material = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=[0.9, 0.55, 0.18, 1], metallicFactor=0, roughnessFactor=0.8
    )
    renderer = pyrender.OffscreenRenderer(960, 720)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    previous = []
    try:
        with imageio.get_writer(
            output,
            fps=float(data["fps"]),
            codec="libx264",
            quality=8,
            macro_block_size=1,
        ) as writer:
            for i in range(len(human)):
                if detail or "camera_targets" in data.files:
                    target = targets[i] if detail else data["camera_targets"][i]
                    scene.set_pose(camera_node, look_at(target + view_span * direction, target))
                for node in previous:
                    scene.remove_node(node)
                previous = []
                for verts, faces, mat, is_object in [
                    (human[i], data["human_faces"], material, False),
                    (obj[i], data["object_faces"], object_material, True),
                ]:
                    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
                    if is_object and "object_face_colors" in data.files:
                        mesh.visual.face_colors = data["object_face_colors"]
                        mat = None
                    previous.append(
                        scene.add(pyrender.Mesh.from_trimesh(mesh, material=mat, smooth=False))
                    )
                color, _ = renderer.render(scene)
                if "mode_label" in data.files:
                    from PIL import Image, ImageDraw

                    frame = Image.fromarray(color)
                    draw = ImageDraw.Draw(frame)
                    draw.rectangle((0, 0, 960, 28), fill=(30, 30, 30))
                    draw.text((12, 7), str(data["mode_label"]), fill=(255, 255, 255))
                    color = np.asarray(frame)
                writer.append_data(color)
    finally:
        renderer.delete()
    print(output)
