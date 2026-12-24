"""BONES-SEED collection, world-model fitting and BPTT with passive bin state."""

from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import torch
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.torch import configure_torch_backends
from supermimic.data import recorder
from supermimic.data.motion_convert import G1_JOINT_NAMES
from supermimic.envs.mdp.commands import (
    MultiClipMotionCommand,
    MultiClipMotionCommandCfg,
)
from supermimic.envs.state_io import StateIO
from supermimic.envs.tracking_env_cfg import make_env_cfg
from supermimic.kinematics.rotations import heading_quat, quat_apply_inverse, quat_mul
from supermimic.training import loop
from supermimic.world_model.dynamics import DynamicsMLP
from supermimic.world_model.state_spec import StateSpec, quat_apply_inverse_quat
from supermimic.world_model.world_model import WorldModel

STATE_DIM, FEATURES, DELTAS = 82, 80, 74


class BinStateIO(StateIO):
    def __init__(self, env):
        self.sim = env.sim
        self.origins = env.scene.env_origins.clone()
        model = env.sim.mj_model
        self.bin = env.scene["bin"].data.indexing.mocap_id
        joints = [model.joint(f"bin/{name}") for name in ("pedal_hinge", "lid_hinge")]
        ranges = np.stack([j.range for j in joints])
        if not np.allclose(ranges, ((0.0, 0.19), (0.0, 1.5))):
            raise ValueError(f"Radian bin limits changed on import: {ranges}")
        self.q = [int(j.qposadr[0]) for j in joints]
        self.v = [int(j.dofadr[0]) for j in joints]
        root = next(
            model.joint(i)
            for i in range(model.njnt)
            if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE
        )
        robot_joints = [model.joint(f"robot/{name}") for name in G1_JOINT_NAMES]
        self.robot_q = list(range(int(root.qposadr[0]), int(root.qposadr[0]) + 7))
        self.robot_q += [int(j.qposadr[0]) for j in robot_joints]
        self.robot_v = list(range(int(root.dofadr[0]), int(root.dofadr[0]) + 6))
        self.robot_v += [int(j.dofadr[0]) for j in robot_joints]
        if model.nq != 38 or model.nv != 37 or self.bin is None:
            raise ValueError(
                f"Unexpected simulator layout: nq={model.nq}, nv={model.nv}, mocap={self.bin}"
            )

    def read(self):
        data = self.sim.data
        q = data.qpos[:][:, self.robot_q].clone()
        q[:, :3] -= self.origins
        return torch.cat(
            (
                q,
                data.qvel[:][:, self.robot_v],
                data.mocap_pos[:][:, self.bin] - self.origins,
                data.mocap_quat[:][:, self.bin],
                data.qpos[:][:, self.q],
                data.qvel[:][:, self.v],
            ),
            -1,
        )


class BinCommand(MultiClipMotionCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.bin = env.scene["bin"]
        poses, hinges = {}, {}
        for filename in cfg.npz_files:
            with np.load(filename) as clip:
                poses[Path(filename).stem] = clip["bin_pose"]
                hinges[Path(filename).stem] = clip["hinges"]
        names = [clip.name for clip in self.library.clips]
        self.poses = torch.as_tensor(
            np.stack([poses[n] for n in names]), device=self.device, dtype=torch.float32
        )
        self.hinges = torch.as_tensor(
            np.concatenate([hinges[n] for n in names]),
            device=self.device,
            dtype=torch.float32,
        )

    def _write_reference_state_to_sim(self, env_ids, *state):
        super()._write_reference_state_to_sim(env_ids, *state)
        frames = self.frame[env_ids]
        pose = self.bin_pose_for_reset(frames)
        pose[:, :3] += self._env.scene.env_origins[env_ids]
        self.bin.write_mocap_pose_to_sim(pose, env_ids)
        hinges = self.hinges[frames]
        self.bin.write_joint_state_to_sim(hinges[:, :2], hinges[:, 2:], env_ids=env_ids)

    def bin_pose_for_reset(self, frames):
        return self.poses[self.library.frame_clip[frames]].clone()


@dataclass
class BinCommandCfg(MultiClipMotionCommandCfg):
    def build(self, env):
        return BinCommand(self, env)


def make_bin_env(args, device, *, command_cfg=BinCommandCfg, rewards=None):
    configure_torch_backends()
    cfg = make_env_cfg(args)
    cfg.commands["motion"] = command_cfg(**vars(cfg.commands["motion"]))
    if rewards:
        cfg.rewards.update(rewards)
    asset = Path(args.npz_files[0]).parent / "bin.xml"
    cfg.scene.entities["bin"] = EntityCfg(spec_fn=lambda: mujoco.MjSpec.from_file(str(asset)))
    # Extra solver storage for foot/pedal and robot/bin contacts.
    cfg.sim.nconmax = 80
    cfg.sim.njmax = 512
    with (
        patch.object(recorder, "STATE_DIM", STATE_DIM),
        patch.object(recorder, "StateIO", BinStateIO),
    ):
        return ManagerBasedRlEnv(cfg, device=device)


def bin_features(state):
    heading = heading_quat(state[..., 3:7])
    relative = quat_apply_inverse(heading, state[..., 71:74] - state[..., :3])
    rotation = quat_mul(quat_apply_inverse_quat(heading), state[..., 74:78])
    w, x, y, z = rotation.unbind(-1)
    yaw = torch.stack((1 - 2 * (y * y + z * z), 2 * (w * z + x * y)), -1)
    return torch.cat((relative, yaw, state[..., 78:80], state[..., 80:82] / 5), -1)


class BinStateSpec(StateSpec):
    def canonical(self, state, *, mask_objects=False):
        obj = bin_features(state)
        if mask_objects:
            obj = torch.zeros_like(obj)
        return torch.cat((super().canonical(state), obj), -1)

    def integrate(self, state, delta):
        speed = state[..., 80:82] + 2 * delta[..., 70:72]
        angle = state[..., 78:80] + self.dt * speed + 0.02 * delta[..., 72:74]
        return torch.cat(
            (
                super().integrate(state, delta[..., :70]),
                state[..., 71:78],
                angle,
                speed,
            ),
            -1,
        )

    def error_vector(self, prediction, actual):
        error = prediction[..., 78:82] - actual[..., 78:82]
        return torch.cat(
            (
                super().error_vector(prediction, actual),
                error / error.new_tensor((0.1, 0.1, 2.0, 2.0)),
            ),
            -1,
        )


class BinWorldModel(WorldModel):
    mask_dynamics = False

    def step(self, s, action, xi):
        # The critic also calls spec.canonical. Restrict this ablation to the predictor.
        if not self.mask_dynamics:
            return super().step(s, action, xi)
        features = self.spec.canonical(s, mask_objects=True)
        delta = self.dynamics(features, action, self.spec.normalize_xi(xi))
        return self.spec.integrate(s, delta)

    def __init__(self, cfg, heads, device):
        super().__init__(cfg, heads, device)
        self.spec = BinStateSpec(cfg.state_spec, device)
        self.dynamics = DynamicsMLP(feat_dim=FEATURES, out_dim=DELTAS, hidden=cfg.hidden).to(device)


class PedalTrainer(loop.Trainer):
    def save(self, name="ckpt_latest.pt"):
        if not self.is_main:
            return
        pending = f".{name}.pending"
        super().save(pending)
        (self.log_dir / pending).replace(self.log_dir / name)
        for old in sorted(self.log_dir.glob("ckpt_[0-9]*.pt"))[:-2]:
            old.unlink()


def migrate_native_dynamics(trainer, saved, feature_dim=FEATURES, action_dim=29, delta_dim=DELTAS):
    """Insert task features/actions into the native dynamics and critic layers."""
    for module, key in ((trainer.wm, "wm"), (trainer.critic, "critic")):
        target = module.state_dict()
        for name, source in saved[key].items():
            dest = target[name]
            if source.shape == dest.shape:
                dest.copy_(source)
            elif key == "critic" and name == "mlp.net.0.weight":
                dest.zero_()
                dest[:, :71] = source[:, :71]
                dest[:, feature_dim:] = source[:, 71:]
            elif key == "wm" and name == "dynamics.mlp.net.0.weight":
                dest.zero_()
                dest[:, :71] = source[:, :71]
                dest[:, feature_dim : feature_dim + 29] = source[:, 71:100]
                dest[:, feature_dim + action_dim :] = source[:, 100:]
            elif key == "wm" and dest.shape[0] == delta_dim and source.shape[0] == 70:
                dest.zero_()
                dest[: source.shape[0]] = source
            else:
                raise ValueError(f"Incompatible checkpoint tensor {name}")
        module.load_state_dict(target)
