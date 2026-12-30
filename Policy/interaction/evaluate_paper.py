"""Evaluate a physical pedal press, hand release over the bin, and standing."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch
import warp as wp
from supermimic.envs import SuperMimicEnvCfgArgs
from supermimic.kinematics.rotations import quat_apply, quat_apply_inverse
from supermimic.policy.nets import PolicyCfg

from Text2Video.artifacts import write_json

from .ego_visibility import BODY_NAMES as EGO_BODIES
from .ego_visibility import EgoBinVisibility, read_body_poses
from .environment import HAND_END, PaperStateIO, build_env
from .geometry import inner_bounds, paper_surface
from .palm_release import PalmRelease
from .paper import bind_policy
from .paper_dynamics import PaperPolicy
from .pedal import pedal_geometry
from .plant import audit, training_signature
from .reference_tracking import simulation_wrist
from .support_slip import SupportSlip


class PhysicalChecks:
    def __init__(self, env):
        self.env = env
        model = env.sim.mj_model
        self.pedal = model.geom("bin/pedal_geom").id
        self.ankle = model.body("robot/right_ankle_roll_link").id
        self.paper = model.body("paper/reference_paper").id
        self.owners = torch.as_tensor(model.geom_bodyid.copy(), device=env.device)
        self.right_hand = torch.tensor(
            [model.body(i).name.startswith("robot/right_o6_") for i in range(model.nbody)],
            device=env.device,
        )
        self.hand = self.right_hand | torch.tensor(
            [model.body(i).name.startswith("robot/left_o6_") for i in range(model.nbody)],
            device=env.device,
        )
        self.surface = torch.as_tensor(paper_surface(model), device=env.device)
        low, high = inner_bounds(model)
        self.low = self.surface.new_tensor(low)
        self.high = self.surface.new_tensor(high)

    def contacts(self):
        data = self.env.sim.wp_data
        size = int(data.nacon.numpy()[0])
        contacts = wp.to_torch(data.contact.geom)[:size].long()
        worlds = wp.to_torch(data.contact.worldid)[:size].long()
        depth = wp.to_torch(data.contact.dist)[:size]
        a, b = contacts.clamp_min(0).unbind(-1)
        bodies_a, bodies_b = self.owners[a], self.owners[b]
        valid = (worlds >= 0) & (contacts >= 0).all(-1) & (depth <= 0)

        def has(mask):
            hit = torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.env.device)
            hit[worlds[valid & mask]] = True
            return hit

        def paper_contact(part):
            return has(
                ((bodies_a == self.paper) & part[bodies_b])
                | ((bodies_b == self.paper) & part[bodies_a])
            )

        pedal = has(
            ((a == self.pedal) & (bodies_b == self.ankle))
            | ((b == self.pedal) & (bodies_a == self.ankle))
        )
        return paper_contact(self.right_hand), paper_contact(self.hand), pedal

    def inside(self, state):
        p = state[:, HAND_END:]
        points = quat_apply(
            p[:, None, 3:7].expand(-1, len(self.surface), -1),
            self.surface[None].expand(len(state), -1, -1),
        )
        points += (p[:, :3] - state[:, 71:74])[:, None, :]
        local = quat_apply_inverse(state[:, None, 74:78].expand(-1, len(self.surface), -1), points)
        return (local.amin(1) >= self.low).all(1) & (local.amax(1) <= self.high).all(1)


def load_actor(saved, geometry, mask_objects=False):
    config = PolicyCfg(**saved["config"]["policy"])
    actor = PaperPolicy
    if "correction.0.weight" in saved["policy"]:
        from .contact_control import ContactPaperActor

        actor = ContactPaperActor
    policy = actor(config, geometry, compact_objects=saved["config"].get("compact_objects", False))
    policy.mask_actor = mask_objects or saved["config"].get("mask_actor", False)
    policy.correct_grasp = saved["config"].get("correct_grasp", False)
    policy.stable_task = saved["config"].get("stable_task", False)
    if saved["config"].get("palm_alignment"):
        policy.add_palm_alignment_anchor(
            config,
            geometry,
            saved["config"]["tracking_body_residual"],
            alignment_limit=saved["config"].get("palm_alignment_limit", 0.35),
        )
    elif saved["config"].get("balance_recovery"):
        policy.add_recovery_anchor(config, geometry, saved["config"]["tracking_body_residual"])
    elif saved["config"].get("reference_tracking"):
        policy.add_pedal_baseline(config, geometry, saved["config"]["tracking_body_residual"])
    if saved["config"].get("anchor_checkpoint"):
        policy.add_frozen_anchor(config, geometry)
    if "correction.0.weight" in saved["policy"]:
        policy.prepare_buffers(saved["policy"])
    policy.load_state_dict(saved["policy"])
    policy.use_reference_residual = saved["config"].get("reference_residual", False)
    return policy


@torch.inference_mode()
def evaluate(
    checkpoint,
    data,
    output,
    limit=None,
    report_only=False,
    ego_camera=None,
    perturbed=False,
    measure_support_slip=False,
    blocked=False,
    continuous=False,
    hinge_ages=None,
    mask_objects=False,
    paired_reset=False,
):
    if paired_reset and not perturbed:
        raise ValueError("Paired reset requires physical perturbations")
    delay = None
    if hinge_ages is not None:
        import json

        from .latency import HingeDelay

        delay = HingeDelay(json.loads(hinge_ages.read_text())["hinge_ticks"])
    device = "cuda:0"
    paths = sorted(data.glob("reference_*.npz"))[:limit]
    count = len(paths)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    iteration = saved["iteration"]
    grasp_safe = saved["config"].get("grasp_safe", False)
    stable_task = saved["config"].get("stable_task", False)
    measure_support_slip = measure_support_slip or bool(saved["config"].get("support_slip_weight"))
    policy = load_actor(saved, pedal_geometry(data / "bin.xml"), mask_objects).to(device).eval()
    del saved
    args = SuperMimicEnvCfgArgs(
        npz_files=[str(path) for path in paths],
        num_envs=count,
        sampling_mode="start",
        obs_noise=False,
        action_noise_std=0,
        reset_noise=perturbed,
        domain_randomization=perturbed,
        record_transitions=False,
        episode_length_s=1e5,
        seed=198,
    )
    torch.manual_seed(args.seed)
    env = build_env(
        args,
        device,
        evaluation=True,
        blocked=blocked,
        body_perturbations=perturbed,
        carry_reset_with_palm=stable_task or paired_reset,
    )
    output.mkdir(parents=True, exist_ok=True)
    try:
        audit(env, output / "plant.json", training_signature(checkpoint))
        cmd = env.command_manager.get_term("motion")
        state_io = PaperStateIO(env)
        bind_policy(policy, env, cmd)
        if grasp_safe:
            policy.protect_grasp(cmd)
        starts = cmd.library.clip_start
        ends = cmd.library.last_frame_of(starts)
        cmd.forced_frame[:] = starts
        obs, _ = env.reset()
        from .environment import HAND_SCALE
        from .response import ReleaseMonitor

        closed = (cmd.hand[starts, 6:12] - policy.hand_default[6:12]) / HAND_SCALE
        gate = ReleaseMonitor(closed)
        checks = PhysicalChecks(env)
        palm_release = PalmRelease(cmd, env.sim.mj_model)
        slip = SupportSlip(cmd) if measure_support_slip else None
        ego = EgoBinVisibility(ego_camera, env.sim.mj_model, cmd.paper) if ego_camera else None
        if ego is not None:
            indices = tuple(cmd.cfg.body_names.index(name) for name in EGO_BODIES)
            ego_counts = torch.zeros((count, 4), dtype=torch.long, device=device)
        active = torch.ones(count, dtype=torch.bool, device=device)
        failed = torch.zeros_like(active)
        grip_count = torch.zeros(count, dtype=torch.long, device=device)
        pedal_contact_frames = torch.zeros_like(grip_count)
        pressed = torch.zeros_like(active)
        released = torch.zeros_like(active)
        occupied_during_press = torch.zeros_like(active)
        ground_drop_during_hold = torch.zeros_like(active)
        rest = torch.zeros_like(grip_count)
        stable = torch.zeros_like(grip_count)
        peak = torch.zeros(count, device=device)
        final_paper_inside = torch.zeros_like(active)
        standing = cmd.library.ref(starts).root_pos_w[:, 2]
        max_drop = torch.zeros_like(peak)
        pre_press_drop = torch.zeros_like(peak)
        tilt_max = torch.zeros_like(peak)
        pressed_phase = torch.zeros_like(active)
        action_sum_sq = torch.zeros_like(peak)
        action_samples = torch.zeros_like(grip_count)
        slip_distance = torch.zeros_like(peak)
        slip_samples = torch.zeros_like(peak)
        previous = None
        histories = [] if report_only else [env.sim.data.qpos.clone()]
        valid_frames = [] if report_only else [active.clone()]
        for _ in range(max(clip.length for clip in cmd.library.clips)):
            frame = cmd.frame.clone()
            wrist = simulation_wrist(cmd, state_io.origins) if policy.uses_palm_proxy else None
            measured = state_io.read()
            if delay is not None:
                measured = delay.apply(measured)
            action = policy.act_for_frame(
                obs["policy"], obs["goal"], measured, frame, wrist_pose=wrist
            )
            if hasattr(policy, "record_feedback"):
                policy.record_feedback(active)
            if continuous:
                action = gate.filter(action, measured[:, 79], ~cmd.grasp[cmd.next_frame[frame]])
            obs, _, term, timeout, _ = env.step(action)
            state = state_io.read()
            valid = active & ~term & ~timeout
            failed |= active & term
            if slip is not None:
                foot_speed, support = slip.measure(
                    frame, *slip.simulation_features(state_io.origins)
                )
                support = support * valid[:, None]
                slip_distance += (foot_speed * support).sum(-1)
                slip_samples += support.sum(-1)
            right, hand, pedal = checks.contacts()
            hold = cmd.grasp[frame]
            drop = (standing - state[:, 2]).clamp_min(0)
            max_drop = torch.maximum(max_drop, torch.where(valid, drop, 0.0))
            pressed_phase |= cmd.press[frame]
            pre_press_drop = torch.maximum(
                pre_press_drop, torch.where(valid & ~pressed_phase, drop, 0.0)
            )
            tilt = (1 - 2 * state[:, 4:6].square().sum(-1)).clamp(-1, 1).acos().rad2deg()
            tilt_max = torch.maximum(tilt_max, torch.where(valid, tilt, 0.0))
            if previous is not None:
                action_sum_sq += torch.where(
                    valid, (action[:, :29] - previous).square().mean(-1), 0.0
                )
                action_samples += valid
            previous = action[:, :29]
            if ego is not None:
                _, visible = ego.measure(state, read_body_poses(cmd, indices, state_io.origins))
                pressing = valid & cmd.press[frame]
                ego_counts += torch.stack(
                    (valid & visible, valid, pressing & visible, pressing), dim=-1
                )
            grip_count += valid & right & hold
            ground_drop_during_hold |= valid & hold & ~right & (state[:, HAND_END + 2] < 0.08)
            open_now = state[:, 79] >= 0.65
            opening_by_foot = valid & pedal & open_now
            pedal_contact_frames += valid & pedal
            pressed |= opening_by_foot
            palm_release.observe(state, frame, valid, pressed, state_io.origins)
            occupied_during_press |= opening_by_foot & right & hold
            released |= valid & occupied_during_press & ~hold & ~hand & (grip_count >= 3)
            peak = torch.maximum(peak, torch.where(valid, state[:, 79], 0.0))
            slow = state[:, HAND_END + 7 : HAND_END + 10].norm(dim=-1) < 0.15
            inside = checks.inside(state)
            final_paper_inside = torch.where(valid, inside, final_paper_inside)
            settled = valid & released & ~hand & inside & slow
            rest = torch.where(valid, torch.where(settled, rest + 1, 0), rest)
            up = 1 - 2 * state[:, 4:6].square().sum(-1)
            upright = (
                (state[:, 2] >= 0.60)
                & (up >= 0.94)
                & (state[:, 36:39].norm(dim=-1) < 0.25)
                & (state[:, 39:42].norm(dim=-1) < 0.55)
            )
            stable = torch.where(valid, torch.where(upright, stable + 1, 0), stable)
            active &= ~(term | timeout | (frame >= ends))
            if not report_only:
                histories.append(env.sim.data.qpos.clone())
                valid_frames.append(valid)
            if not active.any():
                break
        aligned = palm_release.aligned()
        opened_and_aligned = aligned & palm_release.preceded_by_pedal
        aligned_and_stable = opened_and_aligned & (stable >= 15) & ~failed
        paper_deposit_success = (
            (grip_count >= 3) & pressed & released & (rest >= 15) & (stable >= 15) & ~failed
        )
        success = paper_deposit_success
        columns = {
            "aligned_and_stable": aligned_and_stable,
            "release_withheld": gate.waited,
            "grasp_frames": grip_count,
            "lid_opened_by_right_foot": pressed,
            "right_foot_pedal_contact_frames": pedal_contact_frames,
            "ground_drop_during_hold": ground_drop_during_hold,
            "expected_grasp_frames": torch.stack(
                [
                    cmd.grasp[int(start) : int(end) + 1].sum()
                    for start, end in zip(starts.tolist(), ends.tolist(), strict=True)
                ]
            ),
            "held_when_opened": occupied_during_press,
            "released_after_opening": released,
            "hand_opening_detected": palm_release.detected,
            "palm_release_aligned": aligned,
            "opened_before_or_at_hand_release": palm_release.detected
            & palm_release.preceded_by_pedal,
            "opened_and_aligned_release": opened_and_aligned,
            "paper_deposit_success": paper_deposit_success,
            "final_settled_frames": rest,
            "final_stable_frames": stable,
            "fell": failed,
            "peak_lid_rad": peak,
            "final_paper_inside": final_paper_inside,
            "success": success,
            "upright_success": success & (max_drop <= 0.065) & (pre_press_drop <= 0.05),
            "upright_motion": (max_drop <= 0.065) & (pre_press_drop <= 0.05) & ~failed,
            "max_pelvis_drop_m": max_drop,
            "pre_press_pelvis_drop_m": pre_press_drop,
            "max_pelvis_tilt_deg": tilt_max,
            "body_action_delta_rms": (action_sum_sq / action_samples.clamp_min(1)).sqrt(),
        }
        if slip is not None:
            columns.update(
                support_slip_mean_m_s=slip_distance / slip_samples.clamp_min(1),
                support_slip_weighted_frames=slip_samples,
            )
        values = {key: value.cpu().tolist() for key, value in columns.items()}
        rows = [
            dict(clip=clip.name, **{key: value[i] for key, value in values.items()})
            for i, clip in enumerate(cmd.library.clips)
        ]
        for row, frame, local, lid in zip(
            rows,
            palm_release.frame.cpu().tolist(),
            palm_release.local.cpu().tolist(),
            palm_release.lid_angle.cpu().tolist(),
            strict=True,
        ):
            has_event = row["hand_opening_detected"]
            row.update(
                hand_opening_frame=frame if has_event else None,
                palm_release_xyz_bin_m=local if has_event else None,
                lid_angle_at_hand_opening_rad=lid if has_event else None,
            )
        report = {
            "hinge_age_frames": len(delay.ticks) if delay else 0,
            "blocked": blocked,
            "continuous": continuous,
            "withheld_count": int(gate.waited.sum()),
            "checkpoint": str(checkpoint),
            "iteration": iteration,
            "references": count,
            "successful": int(success.sum()),
            "perturbed": perturbed,
            "carry_reset_with_palm": stable_task or paired_reset,
            "mask_objects": mask_objects,
            "success_criterion": "grip_pedal_open_release_settled_deposit_and_terminal_stand",
            "hand_opening_count": int(palm_release.detected.sum()),
            "palm_release_aligned_count": int(aligned.sum()),
            "opened_and_aligned_release_count": int(opened_and_aligned.sum()),
            "paper_deposit_success_count": int(paper_deposit_success.sum()),
            "upright_successful": int(columns["upright_success"].sum()),
            "trials": rows,
        }
        if ego is not None:

            def visibility_summary(values):
                visible, total, visible_on_press, press = values
                return {
                    "ego_bin_visible_fraction": visible / total if total else None,
                    "ego_bin_visible_press_fraction": visible_on_press / press if press else None,
                    "ego_valid_frames": total,
                }

            report.update(visibility_summary(ego_counts.sum(0).tolist()))
            for row, counts in zip(rows, ego_counts.tolist(), strict=True):
                row.update(visibility_summary(counts))
        if hasattr(policy, "feedback_metrics"):
            report["feedback"] = policy.feedback_metrics()
        write_json(output / "evaluation.json", report)
        if not report_only:
            sim = env.sim
            states = torch.stack(histories).cpu().numpy()
            np.savez_compressed(
                output / "physical_rollout.npz",
                qpos=states,
                origins=env.scene.env_origins.cpu().numpy(),
                bin_poses=cmd.poses.cpu().numpy(),
                valid=torch.stack(valid_frames).cpu().numpy(),
                fps=50,
            )
            model_path = output / "scene.mjb"
            mujoco.mj_saveModel(sim.mj_model, str(model_path))
        print(
            f"Checkpoint {iteration}: physical deposit and stand {int(success.sum())}/{count}",
            flush=True,
        )
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("checkpoint", "data", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ego-camera", type=Path)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--perturbed", action="store_true")
    parser.add_argument("--measure-support-slip", action="store_true")
    parser.add_argument("--blocked", action="store_true")
    parser.add_argument("--continuous", action="store_true")
    parser.add_argument("--hinge-ages", type=Path)
    parser.add_argument("--paired-reset", action="store_true")
    parser.add_argument("--mask-objects", action="store_true")
    evaluate(**vars(parser.parse_args()))
