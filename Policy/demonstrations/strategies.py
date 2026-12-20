"""Bounded search spaces tied to contact events on the measured 50 Hz clock."""

from dataclasses import dataclass

import numpy as np

from DataAugment.contact_steps import approach_pair
from Policy.native.metrics import chair_heading

from .braking import AnkleBrake
from .clearance import Approach
from .contact_path import WristPrior
from .reference import ease
from .rollout import UnstableTrial


@dataclass(frozen=True)
class Backrest:
    """Fit a two-handed push along the backrest normal, or a one-handed turn."""

    prior: WristPrior
    pivot: bool = False
    brake: bool = False
    fit_approach: bool = False
    brake_onset: float = 1.4

    def distribution(self):
        if self.fit_approach:
            if self.pivot or self.brake:
                raise ValueError("Early approach is for two-handed pushing")
            center, scale = Backrest(self.prior).distribution()
            return np.r_[center, 1.0, 0.0, 0.0, 0.0, 0.0], np.r_[
                scale * 0.78, 0.095, 0.072, 0.045, 0.035, 0.044
            ]
        if not self.pivot:
            if self.brake:
                raise ValueError("Ankle compensation here is specific to the turn")
            return (
                np.array([0, 0, 0, 0, 0, 0, 0, 0, 340, 0.12, 0.65, 0.7, 0, 0]),
                np.array(
                    [
                        0.024,
                        0.019,
                        0.017,
                        0.019,
                        0.016,
                        0.014,
                        0.021,
                        0.017,
                        80,
                        0.18,
                        0.16,
                        0.22,
                        0.037,
                        0.037,
                    ]
                ),
            )
        if self.brake:
            return (
                np.array(
                    [
                        -0.004,
                        -0.006,
                        -0.006,
                        -0.045,
                        0.007,
                        0.004,
                        325,
                        0.21,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0.33,
                    ]
                ),
                np.array(
                    [
                        0.014,
                        0.013,
                        0.013,
                        0.019,
                        0.014,
                        0.013,
                        69,
                        0.16,
                        0.05,
                        0.032,
                        0.032,
                        0.05,
                        0.046,
                        0.041,
                        0.049,
                        0.044,
                        0.12,
                    ]
                ),
            )
        return (
            np.array([0, -0.006, 0, -0.037, 0.001, 0, 295, 0.25, 0, 0, 0, 0]),
            np.array([0.010, 0.009, 0.011, 0.021, 0.015, 0.018, 61, 0.22, 0.06, 0.036, 0.05, 0.05]),
        )

    def propose(self, model, policy, command, profile, layout, origin, x):
        events = profile["events"]
        if profile["task"] != ("pivot" if self.pivot else "chair"):
            raise ValueError("Backrest strategy and event task disagree")
        if not np.allclose(self.prior.motors[0][0, 58:61], origin, rtol=0, atol=1e-9):
            raise ValueError("Wrist prior belongs to a different scene")
        if self.pivot:
            if (
                len(events) != 1
                or events[0]["start_frame"] < 35
                or events[0]["start_frame"] + 112 >= len(command)
            ):
                raise ValueError("A turn needs room for approach and recovery")
            return self._turn(model, policy, command, events[0], layout, x)
        theta = chair_heading(command[-1]) - np.deg2rad(layout.yaw_deg)
        normal = np.array([np.cos(theta), np.sin(theta), 0])
        lateral = np.cross([0, 0, 1], normal)
        ticks = np.arange(len(self.prior.motors[0]))
        windows, offsets = {}, {}
        for event in events:
            side = event["effector"].removesuffix("_hand")
            sign = 1 if side == "left" else -1
            a, b = event["start_frame"], event["end_frame"]
            phase = ease((ticks - a) / (b - a))
            windows[side] = (a - 48, a - 13, b - 14, b + 16)
            offsets[side] = (
                np.outer(x[0] + x[1] * phase + sign * x[2], normal)
                + np.outer(x[3] + sign * x[4] + sign * x[5] * phase, lateral)
                + np.outer(np.full(len(ticks), x[6] + sign * x[7]), [0, 0, 1])
            )
        tracker = self.prior.controller(
            model,
            policy,
            layout,
            windows,
            offsets,
            stiffness=np.clip(x[8], 95, 540),
            blend=np.clip(x[9], 0, 1),
            tracking_gain=np.clip(x[10], 0, 0.96),
            frame_turn=np.clip(x[11], 0, 1),
        )
        cmd = command.copy()
        first = min(e["start_frame"] for e in events)
        if self.fit_approach:
            t = np.arange(len(cmd))
            turn = ease((t - 4) / 105) * ease((len(cmd) - t - 1) / 68)
            for name, delta in zip(("waist_yaw", "waist_pitch"), x[15:17], strict=True):
                cmd[:, model.joint(name + "_joint").qposadr[0]] += turn * delta
            cmd[:, :2] += ease((t - first + 10) / 69)[:, None] * x[17:19]
        cmd[:, :2] += ease(np.arange(len(cmd)) / (first * 0.8))[:, None] * x[12:14]
        return tracker, cmd

    def rank(self, audit, base, reference):
        """Prioritize load at both anchors and the measured object terminal pose."""
        points = audit["contact_points"]
        if self.pivot:
            result = audit["pivot"]
            turn = chair_heading(reference[-1]) - chair_heading(reference[0])
            expected = np.degrees(np.arctan2(np.sin(turn), np.cos(turn)))
            return (
                65 * audit["contact_milestone"]
                + 60 * min(0.3, points[0]["loaded_contact_fraction"])
                - 1000 * max(0.04, result["position_error"])
                - 2.3 * max(9, abs(result["angle_deg"] - expected))
                - 27 * max(0, audit["peak_velocity"] - 7.82)
                - 17 * len(audit["veto"])
                + 41 * audit["goal"]
                - 20 * max(0, audit["peak_torso"] - 34)
            )
        for point in points:
            distance = point["minimum_observed_error_m"]
            base += 100 * min(0.24, point["loaded_contact_fraction"]) - 240 * min(
                0.2, distance if distance is not None else 0.2
            )
        base += 24 * audit["goal"] - 24 * max(0, audit["peak_velocity"] - 7.8)
        if self.fit_approach:
            base += (
                40 * audit["stable"]
                - 20 * len(audit["veto"])
                - min(600, 12000 * max(0, audit["penetration_m"] - 0.01))
            )
            base += 100 * min([0.20] + [c["loaded_contact_fraction"] for c in points])
        return base

    def _turn(self, model, policy, command, event, layout, x):
        a = event["start_frame"]
        t = np.arange(len(self.prior.motors[0])) - a
        f = ease((t + 5) / 27)
        stop = ease((t - 25) / 25)
        push = np.c_[
            x[0] + f * x[3], x[1] + f * x[4] - stop * 0.024, x[2] + f * x[5] + stop * 0.027
        ]
        tracker = self.prior.controller(
            model,
            policy,
            layout,
            {"right": (a - 34, a - 9, a + 60, a + 86)},
            {"right": push},
            stiffness=np.clip(x[6], 90, 570),
            blend=np.clip(x[7], 0, 1),
        )
        cmd = command.copy()
        t = np.arange(len(cmd))
        mask = ease((t - a - 46) / 38) * ease((a + 170 - t) / 48)
        for j, name in enumerate(
            ("waist_yaw", "waist_roll", "waist_pitch", "right_shoulder_pitch")
        ):
            cmd[:, model.joint(name + "_joint").qposadr[0]] += mask * x[j + 8]
        if self.brake:
            cmd[:, :2] += ease((t - 3) / (a - 25))[:, None] * x[12:14]
            cmd[:, :2] += ease((t - a - 35) / 61)[:, None] * x[14:16]
            tracker = AnkleBrake(
                tracker,
                model,
                "left",
                (a + 63, a + 83, a + 101, a + 112),
                margin=np.clip(x[16], 0.12, 0.69),
                onset=self.brake_onset,
            )
        return tracker, cmd


@dataclass(frozen=True)
class Pickup:
    """Clear the support edge, optionally fitting two steps before contact."""

    approach: Approach
    paths: dict
    step: bool = False
    fit_stance: bool = False

    def distribution(self):
        baseline = np.array([0.158, 34, 0.325, 0, 0, 0])
        scales = np.array([0.04, 4, 0.07, 0.012, 0.004, 0.004])
        if not self.step:
            if self.fit_stance:
                raise ValueError("Stance offsets require a step approach")
            return baseline, scales
        if self.fit_stance:
            return (
                np.r_[
                    1.1,
                    0.45,
                    0.055,
                    0.034,
                    0.132,
                    33,
                    0.37,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.012,
                    0.0,
                    -0.052,
                    0.028,
                ],
                np.array(
                    [
                        0.23,
                        0.39,
                        0.016,
                        0.011,
                        0.046,
                        4,
                        0.10,
                        0.012,
                        0.004,
                        0.005,
                        0.19,
                        0.065,
                        0.024,
                        0.014,
                        0.057,
                        0.089,
                        0.047,
                        0.046,
                    ]
                ),
            )
        return np.r_[1.07, 0.36, 0.05, 0.032, baseline, 0, 0, 0, 0], np.r_[
            0.13, 0.25, 0.009, 0.005, scales, 0.09, 0.045, 0.018, 0.014
        ]

    def propose(self, model, policy, command, profile, layout, origin, x):
        if profile["task"] != "carry":
            raise ValueError("Pickup needs a carry profile")
        a = min(e["start_frame"] for e in profile["events"])
        if a <= self.approach.finish_tick:
            raise ValueError("Approach must precede the loaded contact")
        tracker, cmd = self.approach.propose(
            model, policy, command, layout, origin, self.paths, x[4:10] if self.step else x
        )
        if self.step:
            if a < 73:
                raise ValueError("Not enough time for a step pair")
            scale, turn, height, drop = np.clip(x[:4], [0, 0, 0.01, 0], [1.6, 1.2, 0.09, 0.06])
            offset = np.zeros(2)
            t = np.arange(len(cmd))
            if self.fit_stance:
                heading = np.deg2rad(self.approach.heading_deg)
                front = np.array([np.cos(heading), np.sin(heading), 0])
                side = np.array([-front[1], front[0], 0])
                offset = (front * x[14] + side * x[15])[:2]
                for xyz, _, _ in tracker.paths.values():
                    xyz += np.outer(
                        ease(t / 26) * ease((71 - t) / 26), x[16] * front + [0.0, 0.0, x[17]]
                    )
            try:
                cmd = approach_pair(
                    model,
                    cmd,
                    layout,
                    heading_deg=self.approach.heading_deg,
                    scale=scale,
                    turn=turn,
                    height=height,
                    drop=drop,
                    stance_offset=offset,
                )
            except ValueError as exc:
                raise UnstableTrial(str(exc)) from exc
            t = np.arange(len(cmd))
            active = ease((t - 22) / 42) * ease((len(t) - 11 - t) / 41)
            for name, delta in zip(("waist_yaw", "waist_pitch"), x[10:12], strict=True):
                cmd[:, model.joint(name + "_joint").qposadr[0]] += delta * active
            for side, (xyz, axes, _) in tracker.paths.items():
                xyz += np.outer(
                    ease((t - a - 88) / 160),
                    axes[:, 2] * x[12] + axes[:, 0] * (1 if side == "left" else -1) * x[13],
                )
        return tracker, cmd
