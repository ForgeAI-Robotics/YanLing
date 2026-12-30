"""Closed-loop contact residual on top of a frozen, physically evaluated task actor."""

import mujoco_warp as mjw
import torch
import warp as wp
from supermimic.kinematics.rotations import quat_apply_inverse
from torch import nn

from .environment import CORE, HAND_END, HAND_SCALE, MOTORS
from .manipulation import ManipulationActor
from .paper_dynamics import PaperPolicy
from .reference_tracking import RIGHT_WRIST, simulation_wrist
from .relative_pose import RelativePoseInputs

# Right thumb, index, other right digits, and left hand.
CHANNELS = 4
SENSOR_WIDTH = 2 * CHANNELS + 3
FEATURES = 99 + 44 + 29 + 4


class ContactSensor:
    def __init__(self, task, cmd):
        env = cmd._env
        self.sim = env.sim
        self.panel = task == "panel"
        self.wrist = cmd.cfg.body_names.index(RIGHT_WRIST)
        m = self.sim.mj_model
        name = {
            "pedal": "paper/reference_paper",
            "jug": "target/task_water_jug",
            "bag": "target/object_tote",
            "panel": "target/object_button5",
        }[task]
        self.target = m.body(name).id
        self.owners = torch.tensor(m.geom_bodyid.copy(), device=cmd.device)
        names = [m.body(i).name for i in range(m.nbody)]
        self.groups = torch.tensor(
            [
                [
                    n.startswith("robot/right_o6_thumb_"),
                    n.startswith("robot/right_o6_index_"),
                    any(
                        n.startswith("robot/right_o6_" + d + "_")
                        for d in ("middle", "ring", "pinky")
                    ),
                    n.startswith("robot/left_o6_"),
                ]
                for n in names
            ],
            dtype=torch.float32,
            device=cmd.device,
        )

    @torch.no_grad()
    def read(self, cmd, state, wrist):
        data = self.sim.wp_data
        n = min(int(data.nacon.numpy()[0]), data.contact.geom.shape[0])
        hits = state.new_zeros(len(state), CHANNELS * 2)
        if n:
            geoms = wp.to_torch(data.contact.geom)[:n].long()
            world = wp.to_torch(data.contact.worldid)[:n].long()
            depth = wp.to_torch(data.contact.dist)[:n]
            a, b = self.owners[geoms.clamp_min(0)].unbind(-1)
            ok = (
                (world >= 0)
                & (world < len(state))
                & (geoms >= 0).all(-1)
                & (depth <= 0)
                & ((a == self.target) | (b == self.target))
            )
            indices = ok.nonzero().flatten()
            if len(indices):
                other = torch.where(a == self.target, b, a)[indices]
                active = self.groups[other]
                ids = indices.int().contiguous()
                force = state.new_zeros((len(ids), 6))
                with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
                    mjw.contact_force(
                        self.sim.wp_model,
                        data,
                        wp.from_torch(ids, dtype=wp.int32),
                        False,
                        wp.from_torch(force, dtype=wp.spatial_vector),
                    )
                hits.index_add_(
                    0, world[indices], torch.cat((active, active * force[:, :1].clamp_min(0)), -1)
                )
        # A reset has no previous contacts. Never leak the previous episode's force.
        valid = cmd.ep_len[:, None] > 0
        flags, forces = hits.chunk(2, -1)
        origin = state[:, 71:78] if self.panel else state[:, HAND_END : HAND_END + 7]
        if self.panel:
            obj_vel = state.new_zeros(len(state), 3)
            obj_vel[:, 0] = state[:, 80]
        else:
            obj_vel = quat_apply_inverse(origin[:, 3:7], state[:, HAND_END + 7 : HAND_END + 10])
        velocity = cmd.robot_body_lin_vel_w[:, self.wrist] + torch.linalg.cross(
            cmd.robot_body_ang_vel_w[:, self.wrist], origin[:, :3] - wrist[:, :3]
        )
        slip = obj_vel - quat_apply_inverse(origin[:, 3:7], velocity)
        return torch.cat(
            (flags.clamp_max(1) * valid, torch.tanh(forces / 10) * valid, torch.tanh(slip / 0.3)),
            dim=-1,
        )


def make_correction():
    model = nn.Sequential(
        nn.Linear(FEATURES + SENSOR_WIDTH + 41, 256),
        nn.SiLU(),
        nn.Linear(256, 128),
        nn.SiLU(),
        nn.Linear(128, 41),
    )
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


class ContactControl:
    """A small action correction plus an auxiliary model fitted to sensor readings."""

    uses_relative_pose = True
    bind_relative = RelativePoseInputs.bind_relative
    relative_pose = RelativePoseInputs.relative_pose

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            self.contact_head = nn.Sequential(
                nn.Linear(FEATURES, 128),
                nn.SiLU(),
                nn.Linear(128, 128),
                nn.SiLU(),
                nn.Linear(128, SENSOR_WIDTH),
            ).requires_grad_(False)
            self.correction = make_correction()
        self.sample = None
        self.audit_samples = []

    def prepare_buffers(self, state):
        """Restore only the feedback channels present in this checkpoint."""
        for key, enable in (
            ("residual_bounds", self.enable_schedule),
            ("phase_gains", self.enable_gains),
            ("grip_parameters", self.enable_grip),
            ("servo_parameters", self.enable_servo),
            ("approach_parameters", self.enable_approach),
            ("closure_parameters", self.enable_closure),
        ):
            if key in state:
                enable()

    def enable_schedule(self):
        self.register_buffer("residual_bounds", self.correction[-1].weight.new_tensor([0.05, 0.02]))

    def enable_gains(self):
        self.register_buffer("phase_gains", self.correction[-1].weight.new_ones((2, 41)))

    def enable_approach(self):
        w = self.correction[-1].weight
        self.register_buffer("approach_parameters", w.new_zeros(12))
        self.register_buffer("palm_path", w.new_zeros((261, 3)))
        if hasattr(self, "active"):
            self.bind_approach(self.motion)

    def bind_approach(self, cmd):
        from .wrist_servo import ApproachServo

        self.approach_controller = ApproachServo(cmd, self.active)

    def enable_servo(self):
        self.register_buffer("servo_parameters", self.correction[-1].weight.new_zeros(9))
        if hasattr(self, "active"):
            self.bind_servo(self.motion)

    def bind_servo(self, cmd):
        from .wrist_servo import WristServo

        self.servo = WristServo(cmd, self.active)

    def enable_closure(self):
        self.register_buffer("closure_parameters", self.correction[-1].weight.new_zeros(12))

    def closure(self, feedback, frame):
        # Per-drive approach bias and load-dependent compliance. The reference
        # clock controls the blend. Contact forces come from the current state.
        phase = self.approach_controller
        age = phase.age[frame, None]
        early = ((-age - 4) / 24).clamp(0, 1)
        inputs = feedback[:, [4, 4, 5, 6, 6, 6]]
        k = self.closure_parameters
        return phase.weight[frame, None] * (
            early * k[..., :6] * 0.045 + (1 - early) * k[..., 6:] * (1 - 2 * inputs) * 0.060
        )

    def enable_grip(self):
        # Six O6 drive offsets, a load feedback coefficient and a command lag.
        self.register_buffer("grip_parameters", self.correction[-1].weight.new_zeros(8))
        if hasattr(self, "active"):
            self.bind_grip(self.motion)

    def bind_grip(self, cmd):
        frames = torch.arange(len(self.active), device=self.active.device)
        last = cmd.library.last_frame_of(frames)
        future = torch.minimum(
            frames[:, None] + torch.arange(11, device=frames.device), last[:, None]
        )
        window = 1 - torch.arange(11, device=frames.device) / 11
        self.load_weight = (self.active[future] * window).amax(-1)
        # Compare adjacent commands within each clip, without reading the simulated future.
        previous = torch.maximum(frames - 1, cmd.library.clip_start[cmd.library.frame_clip])
        target = cmd.hand_targets if hasattr(cmd, "hand_targets") else cmd.hand[cmd.next_frame, :12]
        self.command_lag = (target[previous] - target).clamp(-0.08, 0.08)

    def bind_feedback(self, cmd):
        self.sensor = ContactSensor(getattr(self, "task", "pedal"), cmd)
        model = cmd._env.sim.mj_model
        self.limits = cmd.hand.new_tensor(
            [model.joint("robot/" + name).range.tolist() for name in MOTORS]
        )
        self.active = cmd.grasp if hasattr(cmd, "grasp") else cmd.contact
        if hasattr(self, "grip_parameters"):
            self.bind_grip(cmd)
        if hasattr(self, "servo_parameters"):
            self.bind_servo(cmd)
        if hasattr(self, "approach_parameters"):
            self.bind_approach(cmd)

    def features(self, state, frame, wrist):
        relative = self.relative_pose(state, frame, wrist)
        if getattr(self, "mask_actor", False):
            relative = torch.zeros_like(relative)
        mech = state[:, 78:82]
        if self.button:
            mech = mech * mech.new_tensor([100.0, 1.0, 10.0, 1.0])
        return torch.cat(
            (
                relative.clamp(-5, 5),
                state[:, CORE : CORE + 22],
                state[:, CORE + 22 : HAND_END] / 5,
                state[:, 7:36],
                mech,
            ),
            -1,
        )

    def predict(self, features):
        raw = self.contact_head(features)
        return torch.cat((raw[:, :8].sigmoid(), raw[:, 8:].tanh()), -1)

    def act_for_frame(self, obs, goal, state, frame, *, wrist_pose=None):
        # Keep exactly the original observation width on the frozen decoder.
        base = super().act_for_frame(obs, goal, state, frame, wrist_pose=wrist_pose)
        simulated = wrist_pose is None
        if simulated:
            wrist_pose = simulation_wrist(self.motion, self.motion._env.scene.env_origins)
        features = self.features(state, frame, wrist_pose)
        if simulated:
            feedback = self.sensor.read(self.motion, state, wrist_pose)
            if self.training:
                self.sample = (features.detach(), feedback.detach())
        else:
            feedback = self.predict(features)
        if getattr(self, "mask_actor", False):
            feedback = torch.zeros_like(feedback)
        delta = self.correction(torch.cat((features, feedback, base), -1)).tanh()
        if hasattr(self, "phase_gains"):
            free, loaded = self.phase_gains.unbind(0)
            delta = delta * torch.where(self.active[frame, None], loaded, free)
        if not simulated:
            self.deviation = delta.square().mean(-1)
        # Limit body changes in normalized motor units and fingers in radians.
        body_cap, hand_cap = getattr(self, "residual_bounds", (0.12, 0.04))
        body_delta = body_cap * delta[:, :29]
        if hasattr(self, "servo_parameters") and not getattr(self, "mask_actor", False):
            servo = self.servo(self.servo_parameters, state, frame, wrist_pose)
            body_delta = (body_delta + servo).clamp(-body_cap, body_cap)
        if hasattr(self, "approach_parameters") and not getattr(self, "mask_actor", False):
            correction = self.approach_controller.adjust(
                self.approach_parameters, self.palm_path, state, frame, wrist_pose
            )
            body_delta = (body_delta + correction).clamp(-body_cap, body_cap)
        body = base[:, :29] + body_delta
        q = self.hand_default + HAND_SCALE * base[:, 29:]
        cap = torch.where(self.active[frame, None], hand_cap, 0.5 * hand_cap)
        shift = cap * delta[:, 29:]
        if hasattr(self, "grip_parameters"):
            # Apply a shared learned hand correction. Feedback closes the loop on
            # measured loads, with the same actuator and joint limit clamps.
            params = self.grip_parameters
            force = feedback[:, 4:7].mean(-1, keepdim=True)
            feedback_gain = 1 + params[..., 6:7] * (0.5 - force)
            offset = params[..., :6] * self.load_weight[frame, None] * feedback_gain
            delay = params[..., 7:8] * self.command_lag[frame, 6:]
            right = shift[:, 6:] + offset + delay
            if hasattr(self, "closure_parameters") and not getattr(self, "mask_actor", False):
                right = right + self.closure(feedback, frame)
            shift = torch.cat((shift[:, :6], right.clamp(-hand_cap, hand_cap)), dim=-1)
        shift = shift.clamp(
            min=(self.limits[:, 0] - q).clamp_max(0), max=(self.limits[:, 1] - q).clamp_min(0)
        )
        if simulated and not self.training:
            self.audit_sample = (features, feedback, body - base[:, :29], shift)
        return torch.cat((body, base[:, 29:] + shift / HAND_SCALE), -1)

    def record_feedback(self, active):
        self.audit_samples.append((*self.audit_sample, active.clone()))

    @torch.no_grad()
    def feedback_metrics(self):
        """Measure prediction errors on the states the frozen controller actually visited."""
        x, measured, body, hand, active = (
            torch.cat(rows) for rows in zip(*self.audit_samples, strict=True)
        )
        self.audit_samples.clear()
        y = measured[active]
        predicted = self.predict(x[active])
        flags, guess = y[:, :4].bool(), predicted[:, :4] >= 0.5

        def rms(values):
            return float(values.square().mean().sqrt())

        return {
            "active_steps": len(y),
            "body_action_rms": rms(body[active]),
            "hand_radians_rms": rms(hand[active]),
            "measured_contacts": flags.sum(0).tolist(),
            "predicted_contacts": guess.sum(0).tolist(),
            "true_positive": (guess & flags).sum(0).tolist(),
            "scaled_force_rmse": rms(predicted[:, 4:8] - y[:, 4:8]),
            "scaled_slip_rmse": rms(predicted[:, 8:] - y[:, 8:]),
        }


class ContactManipulationActor(ContactControl, ManipulationActor):
    pass


class ContactPaperActor(ContactControl, PaperPolicy):
    pass
