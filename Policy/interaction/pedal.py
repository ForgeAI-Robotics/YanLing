"""Fine-tune the SuperMimic pedal policy with pelvis-relative actor observations."""

import hashlib
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal
from unittest.mock import patch

import numpy as np
import torch
import tyro
from mjlab.managers.reward_manager import RewardTermCfg
from supermimic.config import TrainConfig
from supermimic.kinematics.rotations import heading_quat, quat_apply_inverse, quat_mul
from supermimic.policy.nets import Critic, Policy, PolicyCfg
from supermimic.training import loop
from torch import nn

from . import comparison
from .bin_dynamics import (
    FEATURES,
    BinCommand,
    BinCommandCfg,
    BinStateIO,
    BinWorldModel,
    PedalTrainer,
    bin_features,
    make_bin_env,
    migrate_native_dynamics,
)
from .plant import audit

BIN_ACTOR_DIM = 12
COMPACT_BIN_FIELDS = (0, 1, 2, 3, 4, 5, 6, 9, 10, 11)
COMPACT_BIN_DIM = len(COMPACT_BIN_FIELDS)
OPEN_LID_RAD = 0.65
FIRST_LAYER = "decoder.mlp.net.0.weight"
NATIVE_ACTOR_WIDTH = 962


def pedal_geometry(xml):
    pedal = ET.parse(xml).find("./worldbody/body[@name='bin']/body[@name='pedal']")
    axis = np.fromstring(pedal.find("joint").attrib["axis"], sep=" ")
    if not np.array_equal(axis, (1, 0, 0)):
        raise ValueError("The pedal pose transform requires a positive-x hinge")
    top = pedal.find("geom[@name='pedal_geom']")
    offset = np.fromstring(top.attrib["pos"], sep=" ")
    offset[2] += np.fromstring(top.attrib["size"], sep=" ")[2]
    return list(np.fromstring(pedal.attrib["pos"], sep=" ")), list(offset)


class BinAwarePolicy(Policy):
    def __init__(self, cfg, geometry, observation_dim=BIN_ACTOR_DIM):
        super().__init__(cfg)
        if observation_dim not in (BIN_ACTOR_DIM, COMPACT_BIN_DIM):
            raise ValueError("Unknown bin actor observation schema")
        self.bin_observation_dim = observation_dim
        first = self.decoder.mlp.net[0]
        self.decoder.mlp.net[0] = nn.Linear(first.in_features + observation_dim, first.out_features)
        self.register_buffer(
            "pedal_hinge", torch.tensor(geometry[0], dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "pedal_top", torch.tensor(geometry[1], dtype=torch.float32), persistent=False
        )

    def object_observation(self, state):
        angle = state[..., 78]
        x, y, z = self.pedal_top.unbind()
        c, s = angle.cos(), angle.sin()
        top = self.pedal_hinge + torch.stack((x.expand_as(angle), y * c - z * s, y * s + z * c), -1)
        bin_orientation = state[..., 74:78]
        conjugate = torch.cat((bin_orientation[..., :1], -bin_orientation[..., 1:]), -1)
        world_top = state[..., 71:74] + quat_apply_inverse(conjugate, top)
        relative_top = quat_apply_inverse(heading_quat(state[..., 3:7]), world_top - state[..., :3])
        features = bin_features(state)
        if self.bin_observation_dim == COMPACT_BIN_DIM:
            features = features[..., :7]
        return comparison.actor_input(
            torch.cat((features, relative_top), -1), getattr(self, "mask_actor", False)
        )

    def forward(self, obs_hist, goal, object_observation):
        latent = self.encoders["motion"](goal)
        return self.decoder.mlp(
            torch.cat((latent, obs_hist * self.decoder.scale, object_observation), -1)
        )

    def act_from_state(self, obs_hist, goal, state):
        return self(obs_hist, goal, self.object_observation(state))


def opening_reward(lid, reference_lid):
    phase = (reference_lid / 0.15).clamp(0, 1)
    return phase * (lid / OPEN_LID_RAD).clamp(0, 1)


def simulated_opening_reward(env):
    command = env.command_manager.get_term("motion")
    return opening_reward(
        env.sim.data.qpos[:, command.lid_address], command.hinges[command.frame, 1]
    )


class BinAwareCommand(BinCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.lid_address = int(env.sim.mj_model.joint("bin/lid_hinge").qposadr[0])

    def bin_pose_for_reset(self, frames):
        pose = super().bin_pose_for_reset(frames)
        if self.cfg.fixed_offset is not None:
            offsets = pose.new_tensor(self.cfg.fixed_offset).expand(len(frames), 3)
        elif self.cfg.xy_jitter or self.cfg.yaw_jitter:
            # Avoid displacing the mechanism underneath a foot in a contact reset.
            eligible = (self.library.last_frame_of(frames) - frames >= 20) & (
                self.hinges[frames, 1].abs() < 0.03
            )
            selected = eligible & (torch.rand_like(pose[:, 0]) < 0.75)
            limits = pose.new_tensor((self.cfg.xy_jitter, self.cfg.xy_jitter, self.cfg.yaw_jitter))
            offsets = (2 * torch.rand_like(pose[:, :3]) - 1) * limits * selected[:, None]
        else:
            return pose
        pose[:, :2] += offsets[:, :2]
        half_angle = 0.5 * offsets[:, 2]
        zero = torch.zeros_like(half_angle)
        rotation = torch.stack((half_angle.cos(), zero, zero, half_angle.sin()), -1)
        pose[:, 3:7] = quat_mul(rotation, pose[:, 3:7])
        return pose


@dataclass
class BinAwareCommandCfg(BinCommandCfg):
    xy_jitter: float = 0.0
    yaw_jitter: float = 0.0
    fixed_offset: tuple[float, float, float] | None = None

    def build(self, env):
        return BinAwareCommand(self, env)


def build_env(args, device, *, xy_jitter=0.0, yaw_jitter=0.0, fixed_offset=None, reward_weight=0.0):
    command = partial(
        BinAwareCommandCfg, xy_jitter=xy_jitter, yaw_jitter=yaw_jitter, fixed_offset=fixed_offset
    )
    rewards = (
        {"pedal_opening": RewardTermCfg(func=simulated_opening_reward, weight=reward_weight)}
        if reward_weight
        else None
    )
    return make_bin_env(args, device, command_cfg=command, rewards=rewards)


class BinAwareWorldModel(BinWorldModel):
    def extra_imagination_reward(self, state, frame):
        return (
            self.spec.dt
            * self.opening_reward_weight
            * opening_reward(state[..., 79], self.reference_lid[frame])
        )


class BinAwareTrainer(PedalTrainer):
    @torch.no_grad()
    def act(self, obs):
        return self.policy.act_from_state(obs["policy"], obs["goal"], self.bin_state.read())


@dataclass
class BinAwareTrainConfig(TrainConfig):
    algorithm: Literal["world", "ppo"] = "world"
    mask_actor: bool = False
    mask_dynamics: bool = False
    source_checkpoint: Path | None = None
    bin_actor_observation_dim: int = BIN_ACTOR_DIM
    xy_jitter: float = 0.025
    yaw_jitter: float = 0.0872664626
    opening_reward_weight: float = 1.0


def migrate_actor(policy, weights):
    old = weights[FIRST_LAYER]
    expanded = policy.state_dict()[FIRST_LAYER]
    if policy.bin_observation_dim == COMPACT_BIN_DIM:
        base_width = expanded.shape[1] - COMPACT_BIN_DIM
        if old.shape == (expanded.shape[0], base_width):
            expanded.zero_()
            expanded[:, :base_width].copy_(old)
            policy.load_state_dict({**weights, FIRST_LAYER: expanded})
            return
        if old.shape != (expanded.shape[0], base_width + BIN_ACTOR_DIM):
            raise ValueError("Compact bin initialization requires a full 12-field bin-aware actor")
        columns = [*range(base_width), *(base_width + j for j in COMPACT_BIN_FIELDS)]
        policy.load_state_dict({**weights, FIRST_LAYER: old[:, columns]})
        return
    if expanded.shape != (old.shape[0], old.shape[1] + BIN_ACTOR_DIM):
        raise ValueError("Unexpected policy decoder shape for weight migration")
    expanded.zero_()
    expanded[:, : old.shape[1]].copy_(old)
    policy.load_state_dict({**weights, FIRST_LAYER: expanded})


def load_actor(saved, data, device):
    cfg = PolicyCfg(**saved["config"]["policy"])
    dim = saved["config"].get("bin_actor_observation_dim")
    policy = (
        BinAwarePolicy(cfg, pedal_geometry(data / "bin.xml"), observation_dim=dim)
        if dim is not None
        else Policy(cfg)
    ).to(device)
    policy.load_state_dict(saved["policy"])
    policy.mask_actor = saved["config"].get("mask_actor", False)
    return policy.eval()


def main():
    cfg = tyro.cli(BinAwareTrainConfig)
    if cfg.bin_actor_observation_dim not in (BIN_ACTOR_DIM, COMPACT_BIN_DIM) or (
        cfg.resume is None
    ) == (cfg.source_checkpoint is None):
        raise ValueError(
            "Specify one source checkpoint or exact resume and a supported actor schema"
        )
    create_env = partial(
        build_env,
        xy_jitter=cfg.xy_jitter,
        yaw_jitter=cfg.yaw_jitter,
        reward_weight=cfg.opening_reward_weight,
    )
    create_actor = partial(
        BinAwarePolicy,
        geometry=pedal_geometry(cfg.data.npz_dir / "bin.xml"),
        observation_dim=cfg.bin_actor_observation_dim,
    )
    with (
        patch.object(loop, "make_env", create_env),
        patch.object(loop, "WorldModel", BinAwareWorldModel),
        patch.object(loop, "Policy", create_actor),
        patch.object(
            loop, "Critic", lambda config, pcfg: Critic(config, feat_dim=FEATURES, pcfg=pcfg)
        ),
    ):
        trainer = BinAwareTrainer(cfg)
    trainer.policy.mask_actor = cfg.mask_actor
    trainer.wm.mask_dynamics = cfg.mask_dynamics
    audit(trainer.env, trainer.log_dir / "plant.json")
    trainer.bin_state = BinStateIO(trainer.env)
    trainer.wm.reference_lid = trainer.command.hinges[:, 1]
    trainer.wm.opening_reward_weight = cfg.opening_reward_weight
    if cfg.source_checkpoint is not None:
        source = cfg.source_checkpoint.resolve(strict=True)
        saved = torch.load(source, map_location="cpu", weights_only=False)
        migrate_actor(trainer.policy, saved["policy"])
        if saved["policy"][FIRST_LAYER].shape[1] == NATIVE_ACTOR_WIDTH:
            migrate_native_dynamics(trainer, saved)
        else:
            trainer.wm.load_state_dict(saved["wm"])
            trainer.critic.load_state_dict(saved["critic"])
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        provenance = {
            "source": str(source),
            "source_iteration": saved["iteration"],
            "source_sha256": digest,
        }
        (trainer.log_dir / "initialization.json").write_text(
            json.dumps(provenance, indent=2) + "\n"
        )
        del saved
        trainer.save("initial.pt")
        print(
            f"Initialized {cfg.bin_actor_observation_dim} bin actor inputs from source iteration "
            f"{provenance['source_iteration']}",
            flush=True,
        )
    comparison.run(trainer)


if __name__ == "__main__":
    main()
