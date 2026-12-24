"""Inspect InterAct source clips before fitting G1. Only cameras follow the motion."""

import argparse
import json
import subprocess
from pathlib import Path

import moderngl as gl
import numpy as np
import smplx
import torch
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .pickup_sources import SOURCES

WIDTH, HEIGHT = 1920, 1080
SPLIT = 1040
FPS = 30
UP = np.array([0.0, 1.0, 0.0])
LIGHT = np.array([0.46, 1.0, 0.34])


@torch.no_grad()
def body_mesh(model, h, ix):
    x = torch.as_tensor(h["poses"][ix], dtype=torch.float32)
    n = len(x)
    zeros = torch.zeros(n, 3)
    result = model(
        global_orient=x[:, :3],
        body_pose=x[:, 3:66],
        left_hand_pose=x[:, 66:111],
        right_hand_pose=x[:, 111:],
        transl=torch.Tensor(h["trans"][ix]),
        betas=torch.Tensor(h["betas"]).expand(n, -1),
        expression=torch.zeros(n, 10),
        jaw_pose=zeros,
        leye_pose=zeros,
        reye_pose=zeros,
    )
    return result.vertices.numpy(), result.joints[:, np.r_[:22, 25:55]].numpy()


def read_clip(root, model, name, event):
    obj, subject = SOURCES[name]
    base = root / "omomo_correct_v2"
    seq = base / "sequences_canonical" / subject
    start, stop = event["start"], event["stop"]
    if Path(event["path"]).parent.name != subject:
        raise ValueError("Mismatched source ID in replay manifest")
    with (
        np.load(seq / "human.npz") as h,
        np.load(seq / "object.npz") as o,
        np.load(event["path"]) as z,
    ):
        if str(h["gender"]) != model.gender or h["poses"].shape[1] != 156:
            raise ValueError("Unexpected InterAct model or pose layout")
        batches = [body_mesh(model, h, slice(i, min(i + 32, stop))) for i in range(start, stop, 32)]
        vertices, joints = [np.concatenate(items) for items in zip(*batches)]
        prop = o["trans"][start:stop]
        rot = Rotation.from_rotvec(o["angles"][start:stop]).as_matrix()
        truth = z["motion"][start:stop]
        np.testing.assert_allclose(prop, truth[:, -3:], atol=1e-5)
        if len(vertices) != stop - start or len(prop) != len(vertices):
            raise ValueError("Incomplete source sequence")
        err = np.linalg.norm(joints[:, 22:] - truth[:, 66:156].reshape(-1, 30, 3), axis=-1)
        print(
            subject,
            len(vertices),
            "mean finger joint discrepancy (mm)",
            round(err.mean() * 1000, 2),
            flush=True,
        )
    mesh = trimesh.load(base / "objects" / obj / (obj + ".obj"), force="mesh", process=False)
    return vertices, joints, prop, rot, mesh


def unit(x):
    return x / np.linalg.norm(x)


def view(eye, target):
    z = unit(eye - target)
    x = unit(np.cross(UP, z))
    v = np.eye(4)
    v[:3, :3] = [x, np.cross(z, x), z]
    v[:3, 3] = -v[:3, :3] @ eye
    return v


def camera(target, yaw, pitch, width, height, distance):
    yaw, pitch = np.radians([yaw, pitch])
    eye = target + distance * np.array(
        [np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)]
    )
    f = 2 * distance / height
    proj = np.array(
        [[f * HEIGHT / width, 0, 0, 0], [0, f, 0, 0], [0, 0, -1.001, -0.10005], [0, 0, -1, 0]]
    )
    return eye, proj @ view(eye, target)


def cameras(name, v, joints, prop):
    mid = (v.min(axis=(0, 1)) + v.max(axis=(0, 1))) * 0.5
    mid[1] = v[:, :, 1].max() * 0.5 + 0.035
    mid[[0, 2]] = mid[[0, 2]] * 0.8 + prop.mean(axis=0)[[0, 2]] * 0.2
    yaw = {"monitor": -54, "parcel": 51, "luggage": 87}[name]
    # Fit the entire body over the clip with space for the header and footer.
    # Keep the camera stationary so that a step or a turn remains visible.
    _, proj = camera(mid, yaw, 12, SPLIT, 1.0, 4.8)
    xy = v @ proj[:2, :3].T + proj[:2, 3]
    depth = v @ proj[3, :3] + proj[3, 3]
    height = np.max(np.abs(xy / depth[..., None]) / [0.91, 0.79])
    wide = camera(mid, yaw, 12, SPLIT, max(2.3, height), 4.8)
    follow = gaussian_filter1d(prop * 0.78 + 0.22 * joints[:, 20:22].mean(axis=1), 1.5, axis=0)
    diff = prop - joints[:, 0]
    bearing = np.degrees(np.unwrap(np.arctan2(diff[:, 0], diff[:, 2])))
    close_yaw = gaussian_filter1d(bearing, 6) + {"monitor": 26, "parcel": 35, "luggage": 5}[name]
    detail = [
        camera(
            t,
            y,
            30 if name == "monitor" else 37,
            WIDTH - SPLIT,
            1.16 if name != "parcel" else 1.08,
            2.45,
        )
        for t, y in zip(follow, close_yaw)
    ]
    return mid, wide, detail


VERT = """#version 330
uniform mat4 proj, model, light;
in vec3 pos,normal;
out vec3 P,N;
out vec3 shadow;
void main(){
 vec4 world=model*vec4(pos,1.);
 gl_Position=proj*world;
 P=world.xyz;
 N=mat3(model)*normal;
 shadow=(light*world).xyz*.5+.5;
}
"""
FRAG = """#version 330
uniform vec3 eye,albedo;
uniform int ground;
uniform sampler2DShadow depthMap;
in vec3 P,N,shadow;
out vec4 color;
void main(){
 vec3 v=normalize(eye-P), n=normalize(N);
 if(dot(n,v)<0.) n=-n;
 vec3 l=normalize(vec3(.46,1.,.34));
 float a=0.;
 if(all(lessThan(abs(shadow-.5),vec3(.5)))){
  float bias=max(.00016,.0007*(1.-dot(n,l)));
  for(int i=-2;i<=2;i++) for(int j=-2;j<=2;j++)
    a+=1.-texture(depthMap,shadow+vec3(vec2(i,j)/2048.,-bias));
 }
 a*=.04;
 vec3 c=albedo;
 if(ground!=0){
  vec2 q=P.xz*2.;
  vec2 g=abs(fract(q+.5)-.5)/max(fwidth(q),vec2(.0001));
  float grid=(1.-smoothstep(.0,1.1,min(g.x,g.y)))*(1.-smoothstep(.01,.2,length(fwidth(q))));
  c-=.047*grid;
  c*=1.-.19*a;
  c=mix(c,vec3(.846,.881,.912),smoothstep(1.9,6.,length(P.xz)));
 }else{
  float diffuse=max(dot(n,l),0.)*(1.-.84*a);
  float spec=pow(max(dot(n,normalize(l+v)),0.),32.);
  float rim=pow(1.-max(dot(n,v),0.),3.);
  c=c*(.61+.15*n.y+.42*diffuse+.08*max(0.,dot(v,n))-.09*a)
    +.23*spec*(1.-a)+.12*rim+.13*max(0.,dot(n,normalize(vec3(-.8,.4,-.6))));
 }
 color=vec4(c,1.);
}
"""
DEPTH = """#version 330
uniform mat4 light,model;
in vec3 pos;
void main(){gl_Position=light*model*vec4(pos,1.);}
"""


def matrix(program, name, value):
    program[name].write(np.ascontiguousarray(value.T, dtype="f4"))


def normals(v, f):
    a, b, c = v[f.T]
    tri = np.cross(b - a, c - a)
    return np.stack(
        [np.bincount(f.ravel(), weights=np.repeat(col, 3), minlength=len(v)) for col in tri.T],
        axis=1,
    )


class Viewer:
    def __init__(self, center, model, mesh, device):
        ctx = self.ctx = gl.create_standalone_context(backend="egl", device_index=device)
        ctx.enable(gl.DEPTH_TEST)
        self.fb = ctx.simple_framebuffer((WIDTH, HEIGHT), components=3, samples=4)
        self.frame = ctx.simple_framebuffer((WIDTH, HEIGHT), components=3)
        self.main = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
        self.depth = ctx.program(vertex_shader=DEPTH, fragment_shader="#version 330\nvoid main(){}")
        tex = ctx.depth_texture((2048, 2048))
        tex.compare_func = "<="
        tex.repeat_x = tex.repeat_y = False
        self.map = ctx.framebuffer(depth_attachment=tex)
        self.tex = tex
        self.main["depthMap"] = 0
        light = np.diag([0.44, 0.44, -0.2, 1.0]) @ view(center + 4 * unit(LIGHT), center)
        light[2, 3] = -0.8
        for p in [self.depth, self.main]:
            matrix(p, "light", light)
        self.faces = model.faces.astype("i4")
        self.parts = []
        self.human = self.part(
            np.zeros((model.v_template.shape[0], 6), "f"), self.faces, (0.325, 0.478, 0.595)
        )
        self.part(np.c_[mesh.vertices, mesh.vertex_normals], mesh.faces, (0.961, 0.555, 0.218))
        plane = np.array([[-40, 0, -40], [-40, 0, 40], [40, 0, 40], [40, 0, -40]])
        self.part(
            np.c_[plane, np.tile(UP, (4, 1))], np.array([0, 1, 2, 0, 2, 3]), (0.882, 0.9, 0.917)
        )
        self.transform = np.eye(4)

    def part(self, data, f, color):
        ctx = self.ctx
        buf = ctx.buffer(np.ascontiguousarray(data, dtype="f4"))
        idx = ctx.buffer(np.ascontiguousarray(f, dtype="i4"))
        mesh = ctx.vertex_array(self.main, [(buf, "3f 3f", "pos", "normal")], idx)
        cast = ctx.vertex_array(self.depth, [(buf, "3f 12x", "pos")], idx)
        self.parts.append((mesh, cast, color))
        return buf

    def draw(self, v, rot, t, wide, detail):
        self.human.write(np.ascontiguousarray(np.c_[v, normals(v, self.faces)], dtype="f4"))
        self.transform[:3, :3] = rot
        self.transform[:3, 3] = t
        transforms = [np.eye(4), self.transform, np.eye(4)]
        self.map.use()
        self.map.clear()
        for (_, cast, _), mat in zip(self.parts[:2], transforms):
            matrix(self.depth, "model", mat)
            cast.render()
        self.fb.use()
        self.tex.use(0)
        self.fb.clear(0.846, 0.881, 0.912, 1.0)
        for (eye, proj), left, w in [(wide, 0, SPLIT), (detail, SPLIT, WIDTH - SPLIT)]:
            self.ctx.viewport = (left, 0, w, HEIGHT)
            matrix(self.main, "proj", proj)
            self.main["eye"] = tuple(eye)
            for i, ((mesh, _, color), mat) in enumerate(zip(self.parts, transforms)):
                matrix(self.main, "model", mat)
                self.main["ground"] = int(i == 2)
                self.main["albedo"] = color
                mesh.render()
        self.ctx.copy_framebuffer(self.frame, self.fb)
        return Image.frombytes(
            "RGB", (WIDTH, HEIGHT), self.frame.read(components=3, alignment=1), "raw", "RGB", 0, -1
        )


def render(args, model, name, event):
    v, j, prop, r, mesh = read_clip(args.root, model, name, event)
    mid, wide, detail = cameras(name, v, j, prop)
    viewer = Viewer(mid, model, mesh, args.device)
    obj, subject = SOURCES[name]
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 25)
    mono = ImageFont.truetype("DejaVuSansMono.ttf", 22)
    file = args.out / (subject + ".mp4")
    frames = range(len(v))
    if args.preview:
        frames = [0, event["both"], len(v) // 2, event["release"] - 10, len(v) - 1]
    else:
        enc = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{WIDTH}x{HEIGHT}",
                "-r",
                str(FPS),
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-preset",
                "fast",
                "-threads",
                "8",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(file),
            ],
            stdin=subprocess.PIPE,
        )
    try:
        for i in frames:
            im = viewer.draw(v[i], r[i], prop[i], wide, detail[i])
            d = ImageDraw.Draw(im)
            ink = (26, 49, 64)
            d.rectangle((0, 0, WIDTH, 70), fill=(241, 244, 247))
            d.line((SPLIT, 0, SPLIT, HEIGHT), fill=(255, 255, 255), width=4)
            d.text(
                (32, 26),
                {"monitor": "Monitor", "smallbox": "Small box", "suitcase": "Suitcase"}[obj],
                font=font,
                fill=ink,
            )
            d.text((SPLIT - 30, 27), subject, font=mono, fill=ink, anchor="ra")
            d.text((SPLIT + 32, 26), "Hand detail", font=font, fill=ink)
            d.text(
                (WIDTH - 32, 27),
                f"{i / FPS:05.2f} s    {i + 1:03d} / {len(v):03d}",
                font=mono,
                fill=ink,
                anchor="ra",
            )
            if name in ("monitor", "parcel"):
                d.rounded_rectangle(
                    (SPLIT + 24, HEIGHT - 65, SPLIT + 462, HEIGHT - 15),
                    radius=10,
                    fill=(241, 244, 247),
                )
                d.text(
                    (SPLIT + 40, HEIGHT - 52), "Support surface not recorded", font=mono, fill=ink
                )
            d.text(
                (32, HEIGHT - 52),
                "InterAct   /   OMOMO     •     Motion replay",
                font=mono,
                fill=ink,
            )
            if args.preview:
                im.resize((640, 360)).save(args.out / f"{name}_{i:03d}.jpg", quality=95)
            else:
                enc.stdin.write(im.tobytes())
    finally:
        viewer.ctx.release()
        if not args.preview:
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError(f"Encoding failed for {subject}")
    return file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    body_path = json.loads(Path("config/video2sim.json").read_text())["models"]["smplx"]
    model = smplx.SMPLX(
        body_path, gender="male", ext="npz", flat_hand_mean=True, use_pca=False, num_betas=16
    )
    events = json.loads(args.manifest.read_text())["sources"]
    files = [render(args, model, name, events[name]) for name in SOURCES]
    if not args.preview:
        playlist = "".join(
            f"file 'file:{file.name}'\nduration {(events[name]['stop'] - events[name]['start']) / FPS:.8f}\n"
            for name, file in zip(SOURCES, files)
        )
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-protocol_whitelist",
                "file,pipe",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                "pipe:0",
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                "InterAct_HOI_source.mp4",
            ],
            cwd=args.out,
            input=playlist.encode(),
            check=True,
        )


if __name__ == "__main__":
    main()
