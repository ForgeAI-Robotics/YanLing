"""G1+O6, passive pedal linkage, and a freely simulated paper ball."""

import json
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import torch
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.events import push_by_setting_velocity
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.torch import configure_torch_backends
from supermimic.data.motion_convert import G1_JOINT_NAMES
from supermimic.envs.actions import NoisyJointPositionAction, NoisyJointPositionActionCfg
from supermimic.envs.sim_context import SimContext
from supermimic.envs.tracking_env_cfg import make_env_cfg
from supermimic.kinematics.rotations import quat_apply, quat_inv, quat_mul

from .bin_dynamics import BinCommand, BinCommandCfg, BinStateIO

DIGITS = (
    "thumb_cmc_yaw",
    "thumb_cmc_pitch",
    "index_mcp_pitch",
    "middle_mcp_pitch",
    "ring_mcp_pitch",
    "pinky_mcp_pitch",
)
MOTORS = tuple(f"{side}_o6_{digit}" for side in ("left", "right") for digit in DIGITS)

BODY = tuple(G1_JOINT_NAMES)
ACTION_NAMES = BODY + MOTORS
CORE = 82
HAND_JOINTS = 22
HAND_END = CORE + 2 * HAND_JOINTS
STATE_DIM = HAND_END + 13
HAND_SCALE = 0.5


class PaperStateIO(BinStateIO):
    def __init__(self, env):
        self.sim = env.sim
        self.origins = env.scene.env_origins.clone()
        model = self.sim.mj_model
        self.bin = env.scene["bin"].data.indexing.mocap_id
        root = model.joint("robot/floating_base_joint")
        paper = model.joint("paper/reference_paper_free")

        def addresses(entity, names, field):
            return [int(getattr(model.joint(f"{entity}/{name}"), field)[0]) for name in names]

        def free_addresses(joint, field, width):
            index = int(getattr(joint, field)[0])
            return list(range(index, index + width))

        self.q = addresses("bin", ("pedal_hinge", "lid_hinge"), "qposadr")
        self.v = addresses("bin", ("pedal_hinge", "lid_hinge"), "dofadr")
        self.robot_q = free_addresses(root, "qposadr", 7) + addresses("robot", BODY, "qposadr")
        self.robot_v = free_addresses(root, "dofadr", 6) + addresses("robot", BODY, "dofadr")
        hand_names = env.command_manager.get_term("motion").cfg.hand_names
        self.hand_q = addresses("robot", hand_names, "qposadr")
        self.hand_v = addresses("robot", hand_names, "dofadr")
        self.paper_q = free_addresses(paper, "qposadr", 7)
        self.paper_v = free_addresses(paper, "dofadr", 6)
        if (model.nq, model.nv, model.nu, model.neq) != (67, 65, 41, 11):
            raise ValueError(
                f"Unexpected physical model: {(model.nq, model.nv, model.nu, model.neq)}"
            )

    def read(self):
        data = self.sim.data
        paper = data.qpos[:, self.paper_q].clone()
        paper[:, :3] -= self.origins
        return torch.cat(
            (
                super().read(),
                data.qpos[:, self.hand_q],
                data.qvel[:, self.hand_v],
                paper,
                data.qvel[:, self.paper_v],
            ),
            -1,
        )


class BodySimContext(SimContext):
    def __init__(self, env, foot_geom_regex, com_body_name):
        super().__init__(env, foot_geom_regex, com_body_name)
        self.body_joint_ids = self.robot.find_joints(BODY, preserve_order=True)[0]


class OrderedAction(NoisyJointPositionAction):
    def process_actions(self, actions):
        super().process_actions(actions)
        if self.cfg.body_only_noise and self.noise_std > 0:
            self._executed_raw[:, len(BODY) :] = self._raw_actions[:, len(BODY) :]
            hand = (
                self._executed_raw[:, len(BODY) :] * self._scale[:, len(BODY) :]
                + self._offset[:, len(BODY) :]
            )
            if self.cfg.clip is not None:
                limits = self._clip[:, len(BODY) :]
                hand = hand.clamp(min=limits[..., 0], max=limits[..., 1])
            self._processed_actions[:, len(BODY) :] = hand

    def _find_targets(self, cfg):
        ids, names = self._entity.find_joints_by_actuator_names(cfg.actuator_names)
        by_name = dict(zip(names, ids, strict=True))
        return [by_name[name] for name in ACTION_NAMES], list(ACTION_NAMES)


@dataclass(kw_only=True)
class OrderedActionCfg(NoisyJointPositionActionCfg):
    body_only_noise: bool = False

    def build(self, env):
        return OrderedAction(self, env)


class PaperCommand(BinCommand):
    def __init__(self, cfg, env):
        self.curriculum_reset_frames = None
        super().__init__(cfg, env)
        self.paper_entity = env.scene["paper"]
        self.hand = self._load("hand")
        self.paper = self._load("paper")
        self.grasp = self._load("grasp").bool()
        self.press = self._load("press").bool()
        frames = torch.arange(self.library.num_frames, device=self.device)
        self.next_frame = torch.minimum(frames + 1, self.library.last_frame_of(frames))
        self.first_press = frames.new_full((self.library.num_clips,), self.library.num_frames)
        self.first_press.scatter_reduce_(
            0,
            self.library.frame_clip,
            torch.where(self.press, frames, self.library.num_frames),
            reduce="amin",
        )
        if cfg.pedal_reset_fraction:
            lead = self.first_press[self.library.frame_clip] - frames
            closed = self.hinges[:, :2].abs().amax(-1) <= 0.015
            self.curriculum_reset_frames = frames[(lead >= 10) & (lead <= 40) & closed]
            if not self.curriculum_reset_frames.numel():
                raise ValueError("No closed-pedal frames are available before contact")
        last_grasp = frames.new_full((self.library.num_clips,), -1)
        last_grasp.scatter_reduce_(
            0, self.library.frame_clip, torch.where(self.grasp, frames, -1), reduce="amax"
        )
        self.release_age = frames - last_grasp[self.library.frame_clip]
        self.before_release = self.release_age <= 0
        if cfg.release_reset_fraction:
            lead = -self.release_age
            self.curriculum_reset_frames = frames[
                (lead >= 10) & (lead <= 40) & (self.hinges[:, 1] >= 0.65)
            ]
            if not self.curriculum_reset_frames.numel():
                raise ValueError("No open-bin frames are available before hand release")
        last_press = frames.new_full(last_grasp.shape, -1)
        last_press.scatter_reduce_(
            0, self.library.frame_clip, torch.where(self.press, frames, -1), reduce="amax"
        )
        self.recovery_age = frames - torch.maximum(last_press, last_grasp)[self.library.frame_clip]
        fields = self.robot.joint_names
        self.body_ids = [fields.index(name) for name in BODY]
        self.grasp_chain = [
            i
            for i, name in enumerate(BODY)
            if name.startswith(("waist_", "right_shoulder_", "right_elbow_", "right_wrist_"))
        ]
        self.hand_ids = [fields.index(name) for name in cfg.hand_names]
        self.state_io = None

    def _sample_frames(self, n):
        frames = super()._sample_frames(n)
        pool = self.curriculum_reset_frames
        if pool is None:
            return frames
        curriculum_starts = pool[torch.randint(len(pool), (n,), device=self.device)]
        fraction = self.cfg.pedal_reset_fraction + self.cfg.release_reset_fraction
        return torch.where(torch.rand(n, device=self.device) < fraction, curriculum_starts, frames)

    @property
    def robot_joint_pos(self):
        return self.robot.data.joint_pos[:, self.body_ids]

    @property
    def robot_joint_vel(self):
        return self.robot.data.joint_vel[:, self.body_ids]

    def _load(self, key):
        values = {}
        for path in self.cfg.npz_files:
            with np.load(path) as data:
                values[Path(path).stem] = data[key]
        array = np.concatenate([values[clip.name] for clip in self.library.clips])
        return torch.as_tensor(array, device=self.device, dtype=torch.float32)

    def _write_reference_state_to_sim(
        self, env_ids, root_pos, root_ori, root_lin_vel, root_ang_vel, joint_pos, joint_vel
    ):
        frames = self.frame[env_ids]
        # Preserve measured palm-paper alignment when initializing during the grasp.
        holding = self.grasp[frames, None]
        grasp = holding & (not self.cfg.perturb_while_holding)
        reference = self.library.ref(frames)
        root_pos = torch.where(
            grasp, reference.root_pos_w + self._env.scene.env_origins[env_ids], root_pos
        )
        root_ori = torch.where(grasp, reference.root_quat_w, root_ori)
        root_lin_vel = torch.where(grasp, reference.root_lin_vel_w, root_lin_vel)
        root_ang_vel = torch.where(grasp, reference.root_ang_vel_w, root_ang_vel)
        shift = getattr(self, "training_xy", None)
        if shift is not None:
            root_pos = root_pos.clone()
            root_pos[:, :2] += shift[env_ids]
        position = self.robot.data.default_joint_pos[env_ids].clone()
        velocity = torch.zeros_like(position)
        if self.cfg.carry_reset_with_palm:
            chain = self.grasp_chain
            joint_pos[:, chain] = torch.where(
                holding, reference.joint_pos[:, chain], joint_pos[:, chain]
            )
        position[:, self.body_ids] = torch.where(grasp, reference.joint_pos, joint_pos)
        velocity[:, self.body_ids] = joint_vel
        position[:, self.hand_ids] = self.hand[frames, :HAND_JOINTS]
        velocity[:, self.hand_ids] = self.hand[frames, HAND_JOINTS:]
        super()._write_reference_state_to_sim(
            env_ids,
            root_pos,
            root_ori,
            root_lin_vel,
            root_ang_vel,
            position,
            velocity,
        )
        paper = self.paper[frames].clone()
        origins = self._env.scene.env_origins[env_ids]
        paper[:, :3] += origins
        if self.cfg.carry_reset_with_palm:
            change = quat_mul(root_ori, quat_inv(reference.root_quat_w))
            offset = quat_apply(change, paper[:, :3] - origins - reference.root_pos_w)
            spin = root_ang_vel - quat_apply(change, reference.root_ang_vel_w)
            shifted_velocity = root_lin_vel + quat_apply(
                change, paper[:, 7:10] - reference.root_lin_vel_w
            )
            shifted_velocity += torch.cross(spin, offset, dim=-1)
            paper[:, :3] = torch.where(holding, root_pos + offset, paper[:, :3])
            paper[:, 3:7] = torch.where(holding, quat_mul(change, paper[:, 3:7]), paper[:, 3:7])
            paper[:, 7:10] = torch.where(holding, shifted_velocity, paper[:, 7:10])
        elif shift is not None:
            paper[:, :2] += shift[env_ids] * holding
        # MuJoCo stores angular velocity in the paper frame; mjlab accepts world velocity.
        paper[:, 10:13] = quat_apply(paper[:, 3:7], paper[:, 10:13])
        if self.cfg.carry_reset_with_palm:
            paper[:, 10:13] += torch.where(holding, spin, 0.0)
        self.paper_entity.write_root_state_to_sim(paper, env_ids)


@dataclass(kw_only=True)
class PaperCommandCfg(BinCommandCfg):
    hand_names: tuple[str, ...]
    perturb_while_holding: bool = False
    carry_reset_with_palm: bool = False
    pedal_reset_fraction: float = 0.0
    release_reset_fraction: float = 0.0

    def build(self, env):
        return PaperCommand(self, env)


def body_action_observation(env):
    return env.action_manager.action[:, : len(BODY)]


def task_reward(env):
    motion = env.command_manager.get_term("motion")
    return motion.objective.in_simulation()


def build_env(
    args,
    device,
    *,
    reward_weight=1.0,
    evaluation=False,
    blocked=False,
    body_perturbations=False,
    action_rate_weight=-0.1,
    carry_reset_with_palm=False,
    pedal_reset_fraction=0.0,
    release_reset_fraction=0.0,
    adapter=None,
):
    from supermimic.data import recorder

    configure_torch_backends()
    cfg = make_env_cfg(args)
    cfg.rewards["action_rate_l2"].weight = action_rate_weight
    path = Path(args.npz_files[0]).parent
    hand_names = tuple(json.loads((path / "manifest.json").read_text())["hand_names"])
    cfg.commands["motion"] = PaperCommandCfg(
        **{**vars(cfg.commands["motion"]), "reference_joint_names": BODY, "library_fp16": False},
        hand_names=hand_names,
        perturb_while_holding=body_perturbations,
        carry_reset_with_palm=carry_reset_with_palm,
        pedal_reset_fraction=0.0 if evaluation else pedal_reset_fraction,
        release_reset_fraction=0.0 if evaluation else release_reset_fraction,
    )
    if body_perturbations:
        motion = cfg.commands["motion"]
        motion.pose_range = {
            key: (lo * 0.4, hi * 0.4) for key, (lo, hi) in motion.pose_range.items()
        }
        motion.velocity_range = {
            key: (lo * 0.4, hi * 0.4) for key, (lo, hi) in motion.velocity_range.items()
        }
        motion.joint_position_range = (-0.035, 0.035) if args.reset_noise else (0.0, 0.0)
        cfg.events["body_push"] = EventTermCfg(
            mode="interval",
            interval_range_s=(2.5, 5.0),
            func=push_by_setting_velocity,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "velocity_range": {"x": (-0.20, 0.20), "y": (-0.20, 0.20), "yaw": (-0.16, 0.16)},
            },
        )
    robot = cfg.scene.entities["robot"]
    robot.spec_fn = lambda: mujoco.MjSpec.from_file(str(path / "robot.xml"))
    # mjlab's stock G1 collision editor disables unnamed geoms by default.
    # O6 fingertip collision geoms in the source asset are unnamed.
    robot.collisions = tuple(replace(term, disable_other_geoms=False) for term in robot.collisions)
    servo = (
        adapter.meta["servo"]
        if adapter is not None
        else {"kp": 4.0, "kd": 0.10, "effort_limit_nm": 0.76}
    )
    hand_actuator = BuiltinPositionActuatorCfg(
        target_names_expr=MOTORS,
        stiffness=servo["kp"],
        damping=servo["kd"],
        effort_limit=servo["effort_limit_nm"],
        armature=0.01,
    )
    robot.articulation = replace(
        robot.articulation,
        actuators=(*robot.articulation.actuators, hand_actuator),
    )

    def component(kind):
        spec = mujoco.MjSpec.from_file(str(path / f"{kind}.xml"))
        if blocked and kind == "bin":
            if not evaluation:
                raise ValueError("The lid stop is only for the independent challenge")
            spec.joint("lid_hinge").range[1] = 0.03
        return spec

    for kind in ("bin", "paper") if adapter is None else ("target",):
        cfg.scene.entities[kind] = EntityCfg(spec_fn=lambda kind=kind: component(kind))
    if adapter is not None:
        adapter.configure(cfg, args, evaluation)
    action = cfg.actions["joint_pos"]
    cfg.actions["joint_pos"] = OrderedActionCfg(
        **{
            **vars(action),
            "actuator_names": ACTION_NAMES,
            "scale": {**action.scale, **dict.fromkeys(MOTORS, HAND_SCALE)},
            "body_only_noise": body_perturbations,
        }
    )
    selection = SceneEntityCfg("robot", joint_names=BODY, preserve_order=True)
    terms = cfg.observations["policy"].terms
    for name in ("joint_pos", "joint_vel"):
        terms[name].params["asset_cfg"] = selection
    terms["actions"] = ObservationTermCfg(func=body_action_observation)
    cfg.rewards["joint_limit"].params["asset_cfg"] = selection
    if "encoder_bias" in cfg.events:
        cfg.events["encoder_bias"].params["asset_cfg"] = selection
    if reward_weight and not evaluation:
        reward_name = "reference_joint_tracking" if body_perturbations else "paper_bin_interaction"
        cfg.rewards[reward_name] = RewardTermCfg(func=task_reward, weight=reward_weight)
    cfg.sim.nconmax = 256
    cfg.sim.njmax = 1024
    with (
        patch.object(recorder, "STATE_DIM", STATE_DIM),
        patch.object(recorder, "StateIO", PaperStateIO if adapter is None else adapter.state_io),
        patch.object(recorder, "SimContext", BodySimContext),
    ):
        env = ManagerBasedRlEnv(cfg, device=device)
    model = env.sim.mj_model
    for side in ("left", "right"):
        digit = model.body(f"robot/{side}_o6_index_distal").id
        physical = (model.geom_bodyid == digit) & (model.geom_contype != 0)
        if not np.any(physical):
            raise ValueError(f"Disabled {side} O6 fingertip collision geometry")
    return env
