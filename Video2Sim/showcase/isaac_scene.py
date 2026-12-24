"""YanLing gallery stage. Imported only after SimulationApp has started."""

import json
import time
from pathlib import Path

import carb
import numpy as np
import omni.replicator.core as rep
import omni.usd
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt


def material(stage, key, color, rough=0.32, metal=0.15, emit=None):
    mat = UsdShade.Material.Define(stage, "/Looks/" + key)
    sh = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Surface"))
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    if emit:
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emit))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def bind(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(mat)


def box(stage, name, pos, scale, mat):
    obj = UsdGeom.Cube.Define(stage, "/Studio/" + name)
    obj.CreateSizeAttr(1.0)
    obj.AddTranslateOp().Set(tuple(map(float, pos)))
    obj.AddScaleOp().Set(tuple(map(float, scale)))
    bind(obj, mat)


def studio(stage, final):
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    slate = material(stage, "Slate", (0.155, 0.184, 0.235), 0.36, 0.21)
    seam = material(stage, "Trim", (0.078, 0.096, 0.13), 0.38, 0.3)
    panel = material(stage, "Panels", (0.36, 0.404, 0.493), 0.27, 0.34)
    strip = material(stage, "Light", (0.72, 0.79, 0.95), emit=(2.0, 2.4, 3.0))
    box(stage, "Deck", (0.0, 0.0, -0.12), (780.0, 780.0, 0.24), slate)
    for i in range(-10, 11):
        box(stage, f"X{i + 10}", (i * 3.7 + 1.85, 0, 0.0005), (0.011, 80.0, 0.001), seam)
        box(stage, f"Y{i + 10}", (0, i * 3.65 + 1.825, 0.0005), (80.0, 0.011, 0.001), seam)
    for i in range(-14, 15) if not final else ():
        for k, s in enumerate((-1, 1)):
            box(stage, f"P{i + 14}_{k}", (i * 3.7, s * 37.0, 4.0), (3.65, 0.2, 8.0), panel)
            box(stage, f"Q{i + 14}_{k}", (s * 49.0, i * 3.65, 4.0), (0.2, 3.6, 8.0), panel)
            box(stage, f"B{i + 14}_{k}", (i * 3.7, s * 36.85, 2.0), (3.6, 0.1, 0.09), strip)
            box(stage, f"D{i + 14}_{k}", (s * 48.85, i * 3.65, 2.0), (0.1, 3.6, 0.09), strip)
    dome = UsdLux.DomeLight.Define(stage, "/Sky")
    dome.CreateIntensityAttr(520.0)
    dome.CreateColorAttr((0.81, 0.89, 1.0))
    sun = UsdLux.DistantLight.Define(stage, "/Sun")
    sun.CreateIntensityAttr(1940.0)
    sun.CreateAngleAttr(8.0)
    sun.CreateColorAttr((1.0, 0.94, 0.87))
    sun.AddRotateXYZOp().Set((35.0, -31.0, 24.0))
    for i, xyz in enumerate([(-3.0, -4.0, 6.0), (5.0, 1.6, 5.0)]):
        light = UsdLux.RectLight.Define(stage, f"/Key{i}")
        light.CreateWidthAttr(3.0)
        light.CreateHeightAttr(2.0)
        light.CreateIntensityAttr(1550.0)
        light.AddTranslateOp().Set(xyz)
        light.AddRotateXYZOp().Set((-24.0, -18.0, 0.0) if i == 0 else (18.0, 29.0, 0.0))
    cam = UsdGeom.Camera.Define(stage, "/Camera")
    cam.CreateHorizontalApertureAttr(36.0)
    cam.CreateVerticalApertureAttr(20.25)
    cam.CreateFocalLengthAttr(26.28)
    cam.CreateClippingRangeAttr((0.04, 600.0))
    return cam.AddTransformOp()


def mesh(stage, path, v, f):
    obj = UsdGeom.Mesh.Define(stage, path)
    obj.CreateSubdivisionSchemeAttr("none")
    obj.CreateDoubleSidedAttr(True)
    obj.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, np.int32)))
    obj.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.ravel().astype("i")))
    obj.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v, dtype="f")))
    return obj


SHELL = (0.70, 0.75, 0.82)
JOINT = (0.027, 0.041, 0.065)
HAND = (0.38, 0.43, 0.51)


def rig(stage, label):
    base = "/" + label
    ops = {}
    with np.load("g1.npz" if Path("g1.npz").exists() else "door.npz") as src:
        shell = material(stage, label + "Shell", SHELL, 0.25, 0.22)
        joint = material(stage, label + "Joint", JOINT, 0.32, 0.35)
        hand = material(stage, label + "Hand", HAND, 0.34, 0.5)
        for i in range(1, 68):
            if f"v{i}" not in src:
                continue
            if i == 19:
                with np.load("visor.npz") as visor:
                    m = mesh(stage, base + f"/Body{i}", visor["v"], visor["f"])
            else:
                m = mesh(stage, base + f"/Body{i}", src[f"v{i}"], src[f"f{i}"])
            col = src[f"c{i}"]
            mat = hand if (33 <= i <= 44 or i >= 56) else shell if col[0] > 0.4 else joint
            if i == 19:
                mat = material(stage, label + "Visor", (0.012, 0.018, 0.028), 0.19, 0.46)
            bind(m, mat)
            ops[i] = m.AddTransformOp()
    return ops


def station(stage, label, record):
    base = "/" + label
    poses = np.load(label + ".npy")
    ops = rig(stage, label)
    usd = UsdGeom.Xform.Define(stage, base + "/Fridge")
    usd.GetPrim().GetReferences().AddReference("/old/assets/fq/haier_bcd402/refrigerator.usda")
    for name, i in record["fridge"].items():
        part = "cabinet" if name == "base" else name
        prim = stage.GetPrimAtPath(base + "/Fridge/" + part)
        if not prim:
            raise RuntimeError("Missing refrigerator part " + part)
        xf = UsdGeom.Xformable(prim)
        xf.ClearXformOpOrder()
        xf.SetResetXformStack(True)
        ops[i] = xf.AddTransformOp()
    if label == "cans":
        for i in (72, 73):
            xf = UsdGeom.Xform.Define(stage, base + f"/Coke{i}")
            mdl = UsdGeom.Xform.Define(stage, base + f"/Coke{i}/Model")
            mdl.GetPrim().GetReferences().AddReference("/assets/assets/fq/tabletop/isaac/coke.usd")
            ops[i] = xf.AddTransformOp()
    for prim in list(stage.Traverse()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        if prim.IsA(UsdPhysics.Joint):
            UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)

    def update(j):
        for i, op in ops.items():
            if not op:
                raise RuntimeError(f"Detached {label} {i} at {j}")
            op.Set(Gf.Matrix4d(poses[j, i].tolist()))

    return update


def crowd(stage, shot, camera):
    cast = json.loads(Path(f"take{shot}.json").read_text())
    assets = {}
    motions = {}
    updates = []
    hero = []
    with np.load(f"take{shot}.npz") as source:
        for i, a in enumerate(cast):
            name = a["track"]
            if name not in motions:
                motions[name] = source[name]
            track = motions[name]
            rot = np.array(a["rot"], "f")
            off = np.array(a["off"], "f")
            dist = np.min(np.linalg.norm(off - camera[:, 3, :], axis=1))
            lod = 0 if a["hero"] else 1 if dist < 6 else 2
            for k, key in enumerate([f"robot{lod}", a["name"]]):
                if not k and a["hero"]:
                    for bone, op in rig(stage, "Hero").items():
                        # The archive adds a wrist camera before the right shoulder.
                        local = track[:, bone + int(bone >= 47)]
                        mats = np.tile(np.eye(4), (len(local), 1, 1))
                        mats[:, :3] = rot @ local
                        mats[:, :3, 3] += off
                        hero.append((op, mats.transpose(0, 2, 1)))
                    continue
                if key not in assets:
                    with np.load(key + ".npz") as z:
                        data = z["v"]
                        ids = data[:, 9].astype("i")
                        # Downsample off-axis props when a distant crowd fills the frame.
                        assets[key] = (data[:, :3].copy(), z["f"], data[:, 6:9].copy(), ids)
                v, f, c, b = assets[key]
                col = np.array(a["color"]) if k else np.ones(3)
                colors = np.maximum(0.005, (c * col) ** 2).astype("f")
                if k and a.get("rigid_prop"):
                    # A deforming vertex buffer can be a render update behind
                    # the rigid wrist transforms. Use the same USD transform
                    # path for the free object and the fixed support.
                    for body in np.unique(b):
                        mask = b == body
                        ids = np.cumsum(mask) - 1
                        faces = f[mask[f].all(axis=1)]
                        part = mesh(stage, f"/Cast/G{i}_prop{body}", v[mask], ids[faces])
                        attr = part.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)
                        attr.Set(Vt.Vec3fArray.FromNumpy(colors[mask]))
                        matrices = np.tile(np.eye(4), (len(track), 1, 1))
                        matrices[:, :3] = rot @ track[:, body]
                        matrices[:, :3, 3] += off
                        hero.append((part.AddTransformOp(), matrices.transpose(0, 2, 1)))
                    continue
                obj = mesh(stage, f"/Cast/G{i}_{k}", v, f)
                if not k:
                    colors[:] = SHELL
                    colors[c[:, 0] < 0.4] = JOINT
                    colors[((b >= 33) & (b <= 44)) | ((b >= 57) & (b <= 68))] = HAND
                attr = obj.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)
                attr.Set(Vt.Vec3fArray.FromNumpy(colors))
                tr = obj.AddTransformOp()
                t = np.eye(4)
                t[:3, :3] = rot
                t[:3, 3] = off
                tr.Set(Gf.Matrix4d(t.T.tolist()))
                updates.append((obj.GetPointsAttr(), v, b, track, a["delay"]))
    last = {}

    def update(j):
        for op, mats in hero:
            op.Set(Gf.Matrix4d(mats[j].tolist()))
        for i, (out, v, b, track, delay) in enumerate(updates):
            t = min(len(track) - 1, max(0, j - delay))
            if last.get(i) == t:
                continue
            last[i] = t
            mats = track[t, b]
            p = np.einsum("ijk,ik->ij", mats[:, :, :3], v) + mats[:, :, 3]
            out.Set(Vt.Vec3fArray.FromNumpy(p))

    return update


def render(app, shot, frames=None, start=0, end=None, width=1920, tag="full", subframes=2):
    cfg = carb.settings.get_settings()
    cfg.set("/rtx/post/motionblur/enabled", False)
    cfg.set("/rtx/post/aa/op", 2)
    cfg.set("/rtx/post/dlss/execMode", 2)
    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()
    cam = studio(stage, shot == 6)
    with np.load(f"take{shot}.npz") as z:
        camera = z["camera"]
    output = Path(tag + str(shot))
    output.mkdir(exist_ok=True)
    if shot == 7:
        info = json.loads(Path("stations.json").read_text())
        door = station(stage, "door", info["door"])
        cans = station(stage, "cans", info["cans"])
    if shot == 6:
        with np.load("word.npz") as z:
            word = mesh(stage, "/Word", z["v"], z["f"])
        bind(word, material(stage, "Purple", (0.081, 0.009, 0.4), 0.3, 0.05, (0.115, 0.008, 0.70)))
        word_motion = word.AddTranslateOp()
        surface = UsdShade.Shader.Get(stage, "/Looks/Purple/Surface")
        ink = surface.GetInput("diffuseColor")
        emission = surface.GetInput("emissiveColor")
    actors = crowd(stage, shot, camera)
    print("Loaded", shot, flush=True)
    product = rep.create.render_product("/Camera", (width, width * 9 // 16))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([product])
    try:
        begin = time.monotonic()
        for k, j in enumerate(frames or range(start, end or len(camera))):
            t = np.eye(4)
            t[:, :3] = camera[j]
            cam.Set(Gf.Matrix4d(t.tolist()))
            if shot == 7:
                door(min(info["door"]["frames"] - 1, info["door_start_frame"] + 2 * j))
                cans(max(0, j - info["cans_begin"]))
            if shot == 6:
                word_motion.Set((0.0, 0.0, -0.06 if j < 115 else 0.0))
                u = float(np.clip((j - 115) / 37, 0, 1))
                alpha = u * u * (3 - 2 * u)
                ink.Set(
                    Gf.Vec3f(
                        *(
                            (1 - alpha) * np.array([0.155, 0.184, 0.235])
                            + alpha * np.array([0.081, 0.009, 0.4])
                        )
                    )
                )
                emission.Set(Gf.Vec3f(0.115 * alpha, 0.008 * alpha, 0.70 * alpha))
            actors(j)
            for _ in range(18 if not k else 2 if frames else 1):
                app.update()
            rep.orchestrator.step(
                rt_subframes=8 if frames or k == 0 else subframes,
                delta_time=0.0,
                pause_timeline=True,
            )
            frame = np.asarray(rgb.get_data())
            if frame.shape[:2] != (width * 9 // 16, width):
                raise RuntimeError(str(frame.shape))
            Image.fromarray(frame[:, :, :3]).save(
                output / f"{j:04d}.jpg", quality=96, subsampling=0
            )
            if k % 30 == 0:
                print("Saved", shot, j, round(time.monotonic() - begin, 2), flush=True)
    finally:
        rgb.detach()
        product.destroy()
