"""Task interfaces for the shared 41-action interaction trainer."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from supermimic.envs.mdp.commands import MultiClipMotionCommand, MultiClipMotionCommandCfg
from supermimic.kinematics.rotations import (
    heading_quat,
    quat_apply,
    quat_apply_inverse,
    quat_from_yaw,
    quat_mul,
)

from .environment import BODY, CORE, HAND_END, HAND_SCALE, build_env
from .inputs import load
from .paper_dynamics import PaperPolicy, PaperStateSpec


class TaskState:
    """139 fields shared with the interaction world model.

    Robot (71), fixture frame (7), two mechanism slots with rates (4),
    O6 positions and velocities (44), free-object pose and twist (13).
    Unused mechanism slots are zero. A fixed fixture uses an identity pose
    for the unused free-body channel.
    """

    def __init__(self, env):
        self.sim = env.sim
        self.origins = env.scene.env_origins.clone()
        self.cmd = env.command_manager.get_term("motion")
        m = self.sim.mj_model

        def ids(names, field):
            return [int(getattr(m.joint("robot/" + n), field)[0]) for n in names]

        self.rq = list(range(7)) + ids(BODY, "qposadr")
        self.rv = list(range(6)) + ids(BODY, "dofadr")
        self.hq = ids(self.cmd.cfg.hand_names, "qposadr")
        self.hv = ids(self.cmd.cfg.hand_names, "dofadr")
        self.panel = self.cmd.cfg.task == "panel"
        target = m.joint(
            "target/"
            + {"bag": "object_bag_joint", "panel": "object_button5_travel", "jug": "task_jug_free"}[
                self.cmd.cfg.task
            ]
        )
        if (
            int(m.joint("robot/floating_base_joint").qposadr[0]) != 0
            or (target.qposadr[0], target.dofadr[0]) != (58, 57)
            or m.nu != 41
        ):
            raise ValueError("Unexpected task topology")

    def read(self):
        q, v = self.sim.data.qpos[:], self.sim.data.qvel[:]
        robot = q[:, self.rq]
        robot[:, :3] -= self.origins
        hinge = q.new_zeros((len(q), 4))
        if self.panel:
            hinge[:, 0], hinge[:, 2] = q[:, 58], v[:, 57]
            obj = q.new_zeros((len(q), 13))
            obj[:, 3] = 1
        else:
            obj = torch.cat((q[:, 58:65], v[:, 57:63]), -1)
            obj[:, :3] -= self.origins
        return torch.cat(
            (robot, v[:, self.rv], self.cmd.anchor, hinge, q[:, self.hq], v[:, self.hv], obj), -1
        )


class TaskCommand(MultiClipMotionCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.target = env.scene["target"]
        # Preserve the motion library's clip order and never roll a target across a clip boundary.
        clips = {}
        for path in cfg.npz_files:
            with np.load(path) as data:
                clips[Path(path).stem] = {
                    k: data[k]
                    for k in (
                        "hand",
                        "hand_targets",
                        "joint_pos",
                        "target",
                        "contact",
                        "object_pose",
                    )
                }
        ordered = [clips[clip.name] for clip in self.library.clips]

        def get(key):
            values = [clip[key] for clip in ordered]
            a = np.stack(values) if key == "object_pose" else np.concatenate(values)
            return torch.as_tensor(a, device=self.device, dtype=torch.float32)

        self.hand = get("hand")
        self.hand_targets = get("hand_targets")
        self.joints = get("joint_pos")
        self.traj = get("target")
        self.contact = get("contact").bool()
        self.origins = get("object_pose")
        self.origin = self.origins[0]
        if len(self.hand) != self.library.num_frames:
            raise ValueError("Reference clock mismatch")
        self.anchor = self.origin.expand(env.num_envs, 7).clone()
        self.offset = self.anchor.new_zeros((env.num_envs, 3))
        self.start_xy = self.offset[:, :2].clone()
        self.elbow = self.offset[:, 0].clone()
        frames = torch.arange(len(self.hand), device=self.device)
        self.next_frame = torch.minimum(frames + 1, self.library.last_frame_of(frames))
        self.local_frame = frames - self.library.clip_start[self.library.frame_clip]
        self.body_ids = [self.robot.joint_names.index(n) for n in BODY]
        self.hand_ids = [self.robot.joint_names.index(n) for n in cfg.hand_names]
        self.onset = torch.full_like(self.library.clip_start, len(frames))
        self.onset.scatter_reduce_(
            0,
            self.library.frame_clip,
            torch.where(self.contact, frames, len(frames)),
            reduce="amin",
        )
        if torch.any(self.onset == len(frames)):
            raise ValueError("Missing contact in a reference")
        self.first = int(self.onset[0])
        lead = self.onset[self.library.frame_clip] - frames
        self.approach = (lead > 0) & (lead <= 40)
        self.state_io = None

    def _sample_frames(self, n):
        frames = super()._sample_frames(n)
        if self.cfg.task == "jug" and self.cfg.augment:
            # Keep complete approach and pickup transitions in the replay buffer.
            u = torch.rand(n, device=self.device)
            ids = self.library.frame_clip[frames]
            start = self.library.clip_start[ids]
            approach = self.onset[ids] - torch.randint(21, 66, (n,), device=self.device)
            frames = torch.where(
                u < 0.2, start, torch.where(u < 0.5, torch.maximum(start, approach), frames)
            )
        return frames

    @property
    def robot_joint_pos(self):
        return self.robot.data.joint_pos[:, self.body_ids]

    @property
    def robot_joint_vel(self):
        return self.robot.data.joint_vel[:, self.body_ids]

    def _write_reference_state_to_sim(
        self, env_ids, root_pos, root_ori, root_lin_vel, root_ang_vel, joint_pos, joint_vel
    ):
        frames = self.frame[env_ids]
        pose = self.origins[self.library.frame_clip[frames]].clone()
        delta = self.offset[env_ids]
        if self.cfg.augment:
            if self.cfg.task == "jug":
                # A reset within an existing grasp must preserve hand-object registration.
                held = self.contact[frames, None]
                ref = self.library.ref(frames)
                origin = self._env.scene.env_origins[env_ids]
                root_pos = torch.where(held, ref.root_pos_w + origin, root_pos)
                root_ori = torch.where(held, ref.root_quat_w, root_ori)
                root_lin_vel = torch.where(held, ref.root_lin_vel_w, root_lin_vel)
                root_ang_vel = torch.where(held, ref.root_ang_vel_w, root_ang_vel)
                joint_pos = torch.where(held, ref.joint_pos, joint_pos)
            # Do not shift an object in a closed grasp.
            active = (frames < self.onset[self.library.frame_clip[frames]] - 15) & (
                torch.rand_like(frames, dtype=torch.float32) < 0.75
            )
            delta = (
                (2 * torch.rand_like(delta) - 1)
                * delta.new_tensor([0.008, 0.006, 0.035])
                * active[:, None]
            )
        pose[:, :2] += delta[:, :2]
        pose[:, 3:] = quat_mul(quat_from_yaw(delta[:, 2]), pose[:, 3:])
        self.anchor[env_ids] = pose
        root_pos[:, :2] += self.start_xy[env_ids]
        q = self.robot.data.default_joint_pos[env_ids].clone()
        v = torch.zeros_like(q)
        q[:, self.body_ids], v[:, self.body_ids] = joint_pos, joint_vel
        q[:, self.body_ids[BODY.index("left_elbow_joint")]] += self.elbow[env_ids]
        q[:, self.hand_ids] = self.hand[frames, :22]
        v[:, self.hand_ids] = self.hand[frames, 22:]
        super()._write_reference_state_to_sim(
            env_ids, root_pos, root_ori, root_lin_vel, root_ang_vel, q, v
        )
        origins = self._env.scene.env_origins[env_ids]
        obj = self.traj[frames].clone()
        if self.cfg.task == "panel":
            pose[:, :3] += origins
            self.target.write_mocap_pose_to_sim(pose, env_ids)
            self.target.write_joint_state_to_sim(obj[:, :1], obj[:, 1:], env_ids=env_ids)
        else:
            obj[:, :2] += delta[:, :2]
            obj[:, :3] += origins
            obj[:, 3:7] = quat_mul(quat_from_yaw(delta[:, 2]), obj[:, 3:7])
            obj[:, 10:] = quat_apply(obj[:, 3:7], obj[:, 10:])
            self.target.write_root_state_to_sim(obj, env_ids)


@dataclass(kw_only=True)
class TaskCommandCfg(MultiClipMotionCommandCfg):
    hand_names: tuple[str, ...]
    task: str
    augment: bool

    def build(self, env):
        return TaskCommand(self, env)


class Adapter:
    state_io = TaskState
    stable_task = False

    def __init__(self, path):
        self.meta = load(path / "manifest.json")
        self.task = self.meta["task"]
        self.env = None

    def configure(self, cfg, args, evaluation):
        cfg.sim.mujoco.timestep = self.meta["timestep"]
        cfg.decimation = round(0.02 / cfg.sim.mujoco.timestep)
        if abs(cfg.decimation * cfg.sim.mujoco.timestep - 0.02) > 1e-9:
            raise ValueError("Expected integer substeps at 50 Hz")
        params = vars(cfg.commands["motion"])
        cfg.commands["motion"] = TaskCommandCfg(
            **{k: params[k] for k in MultiClipMotionCommandCfg.__dataclass_fields__ if k in params},
            hand_names=tuple(self.meta["hand_names"]),
            task=self.task,
            augment=not evaluation,
        )
        if not evaluation:
            cmd = cfg.commands["motion"]
            cmd.pose_range = {"x": (-0.004, 0.004), "y": (-0.004, 0.004), "yaw": (-0.015, 0.015)}
            cmd.joint_position_range = (-0.01, 0.01)
        if self.meta["pairs"]:

            def pairs(spec):
                for pair in self.meta["pairs"]:
                    spec.add_pair(**pair)

            cfg.scene.spec_fn = pairs

    def __call__(self, args, device, evaluation=False):
        self.env = build_env(args, device, adapter=self, evaluation=evaluation)
        return self.env


class ManipulationActor(PaperPolicy):
    def __init__(self, cfg, task):
        super().__init__(cfg, ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]), compact_objects=True)
        self.task = task

    def act_for_frame(self, obs, goal, state, frame, *, wrist_pose=None):
        cmd = self.motion
        heading = heading_quat(state[..., 3:7])

        def relative(x):
            return quat_apply_inverse(heading, x - state[..., :3])

        anchor = relative(state[..., 71:74])
        pose = state[..., 71:78] if self.task == "panel" else state[..., HAND_END : HAND_END + 7]
        axis = quat_apply(pose[..., 3:7], pose.new_tensor([0.0, 0.0, 1.0]).expand_as(anchor))
        forward = quat_apply(pose[..., 3:7], pose.new_tensor([1.0, 0.0, 0.0]).expand_as(anchor))
        objects = torch.cat(
            (
                anchor,
                relative(pose[..., :3]),
                quat_apply_inverse(heading, axis),
                quat_apply_inverse(heading, forward),
                state[..., 78:79] * 100,
            ),
            -1,
        )
        if getattr(self, "extra_dim", 0):
            objects = torch.cat((objects, self.relative_pose(state, frame, wrist_pose)), -1)
        if getattr(self, "mask_actor", False):
            objects = torch.zeros_like(objects)
        target = cmd.hand_targets[frame]
        raw = self.raw_task_action(
            obs,
            goal,
            objects,
            state[..., CORE : CORE + 12],
            state[..., CORE + 22 : CORE + 34],
            target,
            cmd.contact[frame, None],
            cmd.approach[frame, None],
        )
        # Preserve the commanded grip while fingers are loaded.
        correction = 0.10 * raw[..., 29:].tanh()
        hand = torch.where(cmd.contact[frame, None], target, target + correction)
        return torch.cat((raw[..., :29], (hand - self.hand_default) / HAND_SCALE), -1)


class ButtonStateSpec(PaperStateSpec):
    """The button has only one translational DoF. Limit imagined travel to its XML stops."""

    def integrate(self, state, delta):
        predicted = super().integrate(state, delta)
        travel = predicted[..., 78:79].clamp(0.0, 0.0075)
        rate = predicted[..., 80:81].clamp(-0.75, 0.75)
        return torch.cat(
            (
                predicted[..., :78],
                travel,
                state[..., 79:80],
                rate,
                state[..., 81:82],
                predicted[..., CORE:HAND_END],
                state[..., HAND_END:],
            ),
            -1,
        )

    def error_vector(self, prediction, actual):
        base = super().error_vector(prediction, actual)
        # A 2 mm travel error matters even when the body is tracking well.
        return torch.cat((base, (prediction[..., 78:79] - actual[..., 78:79]) / 0.002), -1)
