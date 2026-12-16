"""Training-only reference intent. Object frames are fixed so every world shares one XML."""

import json

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .bank import verify


def canonical(q, v, heading, origin, new_origin):
    rot = Rotation.from_euler("z", -heading, degrees=True)
    q[:, :3] = rot.apply(q[:, :3] - origin) + new_origin
    v[:, :3] = rot.apply(v[:, :3])
    q[:, 3:7] = np.roll(
        (rot * Rotation.from_quat(np.roll(q[:, 3:7], -1, axis=-1))).as_quat(),
        1,
        axis=-1,
    )
    q[:, 60:63] = rot.apply(q[:, 60:63] - origin) + new_origin
    q[:, 63:67] = np.roll(
        (rot * Rotation.from_quat(np.roll(q[:, 63:67], -1, axis=-1))).as_quat(),
        1,
        axis=-1,
    )
    v[:, 59:62] = rot.apply(v[:, 59:62])


class Bank:
    def __init__(self, s, folder, device):
        task = s.task

        meta, _, _, self.digest = verify(folder, task)
        self.jug = task == "jug"
        self.pedal = task == "pedal"
        index = json.loads((folder / "staging/index.json").read_text())
        episodes = []
        for item in sorted(index["cases"], key=lambda a: a["case"]):
            for fault, r in enumerate(item["records"]):
                with (
                    np.load(folder / "staging" / r["motor_path"]) as z,
                    np.load(folder / "staging" / r["file"]) as rec,
                ):
                    q, v = z["qpos"], z["qvel"]
                    x = rec["physical"]
                    if self.pedal:
                        canonical(
                            q,
                            v,
                            item["offset"][2],
                            x[0, 115:118],
                            s.p.model.body("bin").pos,
                        )
                    else:
                        q[:, :7] = x[:, :7]
                        v[:, :6] = x[:, 36:42]
                        q[:, 58:65] = x[:, 115:122]
                        v[:, 57:63] = x[:, 122:128]
                    g = z["command"]
                    g = np.concatenate([g, np.repeat(g[-1:], 100, axis=0)])
                    u = rec["native_action"] * meta["action_scale"] + meta["action_offset"]
                    hand = g[:-1, meta["joint_addresses"][29:]]
                    np.testing.assert_allclose(hand, u[:, 29:], atol=1e-6)
                    rate = min(0.245, abs(np.diff(u[:, :29], axis=0)).max())
                    episodes.append((q, v, hand, u, z["held"], rate))
        for name, values in zip(
            ("q", "v", "hand", "u", "held", "rate"),
            zip(*episodes, strict=True),
            strict=True,
        ):
            setattr(
                self,
                name,
                torch.as_tensor(np.stack(values), device=device, dtype=torch.float32),
            )
        self.length = self.u.shape[1]
        self.x = s.encode(self.q, self.v)
        self.train_ids = torch.tensor([i for i in range(13) if i not in (3, 8, 12)], device=device)
        self.scale = torch.tensor(meta["action_scale"], device=device, dtype=torch.float)
        self.off = torch.tensor(meta["action_offset"], device=device, dtype=torch.float)
        self.lo, self.hi = torch.tensor(meta["limits"].T, device=device, dtype=torch.float)
        self.desk = torch.tensor(meta["desk"], device=device, dtype=torch.float)
        self.fingers = torch.tensor(
            [71 + list(meta["finger_addresses"]).index(q) for q in meta["joint_addresses"][29:]],
            device=device,
        )
        self.cap, self.kp, self.kd = [
            torch.tensor(s.p.bank[n][:29], device=device, dtype=torch.float)
            for n in ("limit", "kp", "kd")
        ]
        self.speed = self.rate[::2, None]
        self.threshold = 0.08 if self.pedal else 0.012
        self.decision = 192 if self.jug else (92 if self.pedal else 145)
        assert torch.isfinite(self.x).all() and self.x.shape[-1] == s.read().shape[-1]
