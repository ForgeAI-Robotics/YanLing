"""EGL renderer for the BEHAVE interaction ensemble."""

import argparse
import os
import subprocess
from pathlib import Path

import moderngl as gl
import numpy as np
from PIL import Image

from .stage import CUTS, Stage

VERT = """#version 330
uniform sampler2D poses;
uniform mat4 camera;
uniform int mode;
in vec3 pos,normal,albedo;
in float bone;
in float row;
in vec3 paint;
out vec3 N,C,P;
out vec2 uv;
void main(){
 int k=3*int(bone),i=int(row);
 vec4 a=texelFetch(poses,ivec2(k,i),0),b=texelFetch(poses,ivec2(k+1,i),0),c=texelFetch(poses,ivec2(k+2,i),0);
 mat3 r=transpose(mat3(a.xyz,b.xyz,c.xyz));
 P=r*pos+vec3(a.w,b.w,c.w);
 N=r*normal;C=paint*albedo;uv=pos.xy;
 if(mode==1){P.xy+=vec2(.54,.36)*P.z;P.z=.001;}
 if(mode==2)P=pos;
 if(mode==3)P=vec3(paint.xy+pos.xy*4.2,.0001);
 if(mode==4)P=vec3(paint.xy+pos.xy*.95,.002);
 gl_Position=camera*vec4(P,1.);
}
"""
FRAG = """#version 330
in vec3 P,C,N;
in vec2 uv;
out vec4 color;
uniform int mode;
uniform float glow;
uniform float wordScale;
uniform sampler2D word;
uniform int calibrated;
uniform vec3 eye;
float grid(vec2 p){
 vec2 d=fwidth(p);
 vec2 edge=abs(fract(p+.5)-.5)/max(d,vec2(.000001));
 return (1.-smoothstep(.0,1.1,min(edge.x,edge.y)))*(1.-smoothstep(.08,.45,max(d.x,d.y)));
}
void main(){
 vec3 V=eye-P;
 float fog=(1.-glow)*smoothstep(3.,47.,length(V)/(1.+.105*max(eye.z-2.,0.)));
 V=normalize(V);
 vec3 light=normalize(vec3(-.54,-.36,1.));
 vec3 sky=vec3(.66,.745,.83);
 vec3 base=vec3(.176,.212,.258);
 vec3 value; float alpha=1.;
 if(mode==2){
   float lines=.11*grid(P.xy/.8)+.085*grid(P.xy/4.);
   value=mix(base+lines+.048*exp(-length(P.xy-eye.xy)*.09),vec3(.033,.065,.121),glow);
   if(calibrated==1 && glow>0.){
    vec2 st=P.xy/(wordScale*vec2(184.,184.*391./1706.))+.5;
    float letter=texture(word,st).r;
    value+=glow*letter*vec3(.56,.16,.93);
   }
 }else if(mode==1){value=mix(base*.57,vec3(.024,.07,.11),glow);}
 else if(mode==3){
   float d=length(uv);
   value=mix(vec3(.27,.035,.63),vec3(.82,.47,1.),1.-smoothstep(.15,.59,d));
   alpha=(calibrated==1?.47:1.)*glow*(.4*exp(-d*d*3.)+.60*(1.-smoothstep(.42,.49,d)));
 }else if(mode==4){
   value=vec3(.015,.03,.05);alpha=.74*exp(-5.*dot(uv,uv))*(1.-glow);
 }else{
   vec3 n=N/max(length(N),.001);
   float l=max(dot(n,light),0.);
   float spec=pow(max(0.,dot(n,normalize(light+V))),38.);
   float rim=pow(1.-abs(dot(n,V)),3.);
   value=C*(vec3(.46,.5,.57)+.21*n.z+vec3(.58,.56,.52)*l)
     +.31*spec+.24*max(0.,dot(n,vec3(.35,.81,.45)))*vec3(.65,.88,1.)
     +.11*rim;
   value*=.77+.23*smoothstep(0.,.29,P.z);
 }
 color=vec4(mix(value,sky,fog),alpha);
}
"""


class Renderer:
    def __init__(self, width, device):
        self.work = Path(os.environ["W"])
        self.size = (width, width * 9 // 16)
        ctx = self.ctx = gl.create_standalone_context(backend="egl", device_index=device)
        self.fb = ctx.simple_framebuffer(self.size, components=3)
        self.fb.use()
        self.prog = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
        self.tex = ctx.texture((282, 512), 4, dtype="f4")
        self.tex.filter = (gl.NEAREST, gl.NEAREST)
        self.tex.use()
        from .formation import mask

        raster = mask()
        self.word = ctx.texture(raster.shape[::-1], 1, raster.tobytes())
        self.word.repeat_x = self.word.repeat_y = False
        self.word.build_mipmaps()
        self.word.use(location=1)
        self.prog["word"] = 1
        self.prog["calibrated"] = int(os.environ.get("CALIBRATED", "0"))
        self.buf = ctx.buffer(reserve=1024 * 16, dynamic=True)
        self.vaos = {}
        ctx.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA

    def draw(self, key, mode, rows, paint):
        if not len(rows):
            return
        ctx = self.ctx
        if key not in self.vaos:
            if key in ["quad", "plane"]:
                v = np.zeros((4, 10), "f")
                v[:, :2] = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * (
                    350 if key == "plane" else 1
                )
                f = np.array([0, 1, 2, 0, 2, 3], "i")
            else:
                g = np.load(self.work / (key + ".npz"))
                v, f = g["v"], g["f"]
            self.vaos[key] = ctx.vertex_array(
                self.prog,
                [
                    (ctx.buffer(v), "3f 3f 3f 1f", "pos", "normal", "albedo", "bone"),
                    (self.buf, "1f 3f /i", "row", "paint"),
                ],
                ctx.buffer(f),
            )
        self.buf.write(np.column_stack([rows, paint]).astype("f"))
        self.prog["mode"] = mode
        self.vaos[key].render(instances=len(rows))

    def render(self, stage, t):
        pose, eye, vp, glow = stage.frame(t)
        self.tex.write(pose, viewport=(0, 0, pose.shape[1] * 3, len(pose)))
        self.prog["camera"].write(vp.T.astype("f").tobytes())
        self.prog["eye"] = tuple(eye)
        self.prog["wordScale"] = 1.24 if hasattr(stage, "final") else 1.0
        self.prog["glow"] = float(glow)
        self.fb.clear(0.66, 0.745, 0.83, 1)
        ctx = self.ctx
        ctx.enable_only(0)
        self.draw("plane", 2, [0], [[1, 1, 1]])
        ctx.enable(gl.BLEND)
        if glow > 0:
            self.draw("quad", 3, np.arange(len(pose)), np.c_[stage.pads, np.zeros(len(pose))])
        root = pose[:, 1, :, 3]
        z = (root - eye) @ vp[3, :3]
        xy = abs(root @ vp[:2, :3].T + vp[:2, 3])
        visible = (z > 0) & (xy[:, 0] < z + 3.0) & (xy[:, 1] < z + 3.0)
        ids = np.flatnonzero(visible)
        ctx.disable(gl.BLEND)
        lod = np.searchsorted([6, 15], z)
        batches = []
        for k in range(3):
            idx = ids[lod[ids] == k]
            batches.append((f"robot{k}", idx, np.ones((len(idx), 3))))
        for name in np.unique(stage.categories[ids]):
            idx = ids[stage.categories[ids] == name]
            batches.append((name, idx, stage.color[idx]))
        for key, idx, col in batches:
            self.draw(key, 1, idx, col)
        ctx.enable(gl.BLEND)
        self.draw("quad", 4, ids, root[ids])
        ctx.enable_only(gl.DEPTH_TEST)
        for key, idx, col in batches:
            self.draw(key, 0, idx, col)
        return self.fb.read(components=3, alignment=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("shot", type=int)
    p.add_argument("--grip", action="store_true")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--width", type=int, default=3840)
    p.add_argument("--preview", type=int, nargs="+")
    args = p.parse_args()
    ren = Renderer(args.width, args.device)
    if args.grip:
        from .archive import GripView

        stage = GripView(ren.work)
        count = stage.duration
    elif os.environ.get("ENSEMBLE"):
        from .ensemble import Ensemble

        stage = Ensemble(args.shot)
        count = stage.duration
    else:
        stage = Stage(args.shot, physical=os.environ.get("CALIBRATED") == "1")
        count = CUTS[args.shot + 1] - CUTS[args.shot]
    print(len(stage.actors), flush=True)
    if args.preview:
        for t in args.preview:
            frame = Image.frombytes("RGB", ren.size, ren.render(stage, t))
            frame.transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(
                ren.work / f"{args.shot}_{t}.jpg", quality=94
            )
        return
    w, h = ren.size
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        "30",
        "-i",
        "-",
        "-filter_threads",
        "3",
        "-vf",
        "vflip,scale=1920:1080:flags=lanczos",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-threads",
        "6",
        "-crf",
        "16",
        "-preset",
        "fast",
        str(ren.work / ("grip.mp4" if args.grip else f"shot{args.shot}.mp4")),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for t in range(count):
            proc.stdin.write(ren.render(stage, t))
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Encoding failed")


if __name__ == "__main__":
    main()
