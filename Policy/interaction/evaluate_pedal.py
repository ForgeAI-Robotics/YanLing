"""Measure physical pedal-opening success and 8-step model error on all 51 clips."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import torch
import warp as wp
from supermimic.envs import SuperMimicEnvCfgArgs
from supermimic.envs.sim_context import SimContext
from supermimic.envs.tracking_env_cfg import FOOT_GEOM_REGEX
from supermimic.world_model.world_model import WorldModelCfg

from .bin_dynamics import BinStateIO, BinWorldModel, make_bin_env
from .pedal import build_env, load_actor
from .plant import audit as audit_plant
from .plant import training_signature

OPEN_LID_RAD = 0.65


def measure_predictions(
    wm,
    states,
    actions,
    valid,
    context,
    *,
    hinge_ratio,
    horizon=8,
):
    """Score a model on recorded physics states and exact executed actions."""
    if horizon not in (8, 32):
        raise ValueError(f"Unsupported prediction horizon: {horizon}")
    prefix = "eight_step" if horizon == 8 else "thirty_two_step"
    errors, moving_errors, moving_hold_errors, endpoints = [], [], [], []
    for start in range(0, len(actions) - horizon + 1, 8):
        keep = valid[start + horizon]
        if keep.any():
            prediction = states[start][keep]
            for j in range(start, start + horizon):
                prediction = wm.step(prediction, actions[j][keep], context[keep])
            actual = states[start + horizon][keep, 78:82]
            error = (prediction[:, 78:82] - actual).abs()
            errors.append(error)
            true_window = torch.stack([s[keep, 79] for s in states[start : start + horizon + 1]])
            moving = true_window.amax(0) - true_window.amin(0) >= 0.05
            moving_errors.append(error[moving])
            endpoints.append(torch.cat((actual[moving, :2], prediction[moving, 78:80]), dim=1))
            moving_hold_errors.append((states[start][keep, 78:82] - actual).abs()[moving])
    endpoint_metrics = None
    if any(len(batch) for batch in endpoints):
        actual_pedal, actual_lid, predicted_pedal, predicted_lid = torch.cat(endpoints).unbind(1)
        actual_open = actual_lid >= OPEN_LID_RAD
        predicted_open = predicted_lid >= OPEN_LID_RAD
        endpoint_metrics = {
            "actual_open": int(actual_open.sum()),
            "predicted_open_among_actual_open": int((actual_open & predicted_open).sum()),
            "predicted_open_among_actual_closed": int((~actual_open & predicted_open).sum()),
            "opening_threshold_rad": OPEN_LID_RAD,
            "hinge_ratio": hinge_ratio,
            "actual_linkage_mean_absolute_residual_rad": float(
                (actual_lid - hinge_ratio * actual_pedal).abs().mean()
            ),
            "predicted_linkage_mean_absolute_residual_rad": float(
                (predicted_lid - hinge_ratio * predicted_pedal).abs().mean()
            ),
        }
    return {
        f"{prefix}_moving_lid_endpoints": endpoint_metrics,
        f"{prefix}_bin_mae_pedal_lid_angles_then_rates": (
            torch.cat(errors).mean(0).tolist() if errors else None
        ),
        f"{prefix}_moving_lid_windows": sum(len(errors) for errors in moving_errors),
        f"{prefix}_moving_lid_mae": (
            torch.cat(moving_errors).mean(0).tolist()
            if any(len(e) for e in moving_errors)
            else None
        ),
        f"{prefix}_moving_lid_hold_state_baseline_mae": (
            torch.cat(moving_hold_errors).mean(0).tolist()
            if any(len(e) for e in moving_hold_errors)
            else None
        ),
    }


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_rollout(path, data, iteration, states, actions, valid, context):
    pending = path.with_suffix(".pending")
    torch.save(
        {
            "policy_iteration": iteration,
            "data_manifest_sha256": file_sha256(data / "manifest.json"),
            "bin_asset_sha256": file_sha256(data / "bin.xml"),
            "states": torch.stack(states).cpu(),
            "actions": torch.stack(actions).cpu(),
            "valid": torch.stack(valid).cpu(),
            "context": context.cpu(),
        },
        pending,
    )
    pending.replace(path)


def load_rollout(path, data, count, device):
    recorded = torch.load(path, map_location=device, weights_only=True)
    if recorded["data_manifest_sha256"] != file_sha256(data / "manifest.json") or recorded[
        "bin_asset_sha256"
    ] != file_sha256(data / "bin.xml"):
        raise ValueError(f"Rollout data or bin asset mismatch: {path}")
    states, actions, valid, context = (
        recorded[key] for key in ("states", "actions", "valid", "context")
    )
    frames = actions.shape[0] + 1
    if (
        states.shape != (frames, count, 82)
        or actions.shape != (frames - 1, count, 29)
        or valid.shape != (frames, count)
        or valid.dtype != torch.bool
        or context.shape[0] != count
    ):
        raise ValueError(f"Invalid recorded rollout shape: {path}")
    return recorded["policy_iteration"], (states, actions, valid, context)


@torch.no_grad()
def evaluate(
    checkpoint,
    data,
    output,
    comparison_checkpoint=(),
    long_horizon=False,
    rollout_output=None,
    comparison_rollout=None,
    bin_offset=None,
    one_step=False,
):
    device = "cuda:0"
    linkage = ET.parse(data / "bin.xml").find("./equality/joint[@name='pedal_to_lid']")
    if linkage is None:
        raise ValueError("Missing pedal-to-lid mechanical linkage")
    coefficients = [float(value) for value in linkage.attrib["polycoef"].split()]
    if len(coefficients) != 5 or coefficients[0] or any(coefficients[2:]):
        raise ValueError("Expected a zero-offset linear pedal-to-lid linkage")
    hinge_ratio = coefficients[1]
    clips = sorted(data.glob("reference_*.npz"))
    count = len(clips)
    if not count or (not one_step and count != 51):
        raise ValueError("Expected 51 evaluation clips")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    policy = load_actor(saved, data, device)
    act_from_state = getattr(policy, "act_from_state", None)
    # The open-loop diagnostic uses only step(), with no reward or termination heads.
    wm = BinWorldModel(WorldModelCfg(), None, device)
    wm.mask_dynamics = saved["config"].get("mask_dynamics", False)
    wm.load_state_dict(saved["wm"])
    is_ppo = saved.get("algorithm") == "ppo"
    policy_iteration = saved["iteration"]
    del saved
    env_args = SuperMimicEnvCfgArgs(
        npz_files=[str(path) for path in clips],
        num_envs=count,
        action_noise_std=0,
        obs_noise=False,
        reset_noise=False,
        domain_randomization=False,
        sampling_mode="start",
        record_transitions=False,
        episode_length_s=1e5,
    )
    env = (
        make_bin_env(env_args, device)
        if bin_offset is None
        else build_env(env_args, device, fixed_offset=bin_offset)
    )
    try:
        audit_plant(env, output.parent / "plant.json", training_signature(checkpoint))
        cmd = env.command_manager.get_term("motion")
        cmd.forced_frame[:] = cmd.library.clip_start
        obs, _ = env.reset()
        state = BinStateIO(env)
        context = SimContext(env, FOOT_GEOM_REGEX).read()
        model = env.sim.mj_model
        pedal = model.geom("bin/pedal_geom").id
        ankle = model.body("robot/right_ankle_roll_link").id
        ankle_ref = cmd.cfg.body_names.index("right_ankle_roll_link")
        geoms = torch.as_tensor(model.geom_bodyid.copy(), device=device)
        active = torch.ones(count, dtype=torch.bool, device=device)
        failed = torch.zeros_like(active)
        success = torch.zeros_like(active)
        pressed = torch.zeros_like(active)
        contact_frames = torch.zeros(count, dtype=torch.long, device=device)
        contact_streak = torch.zeros_like(contact_frames)
        longest_contact_streak = torch.zeros_like(contact_frames)
        press_phase_frames = torch.zeros_like(contact_frames)
        ankle_error_sum = torch.zeros(count, device=device)
        ankle_height_error_sum = torch.zeros_like(ankle_error_sum)
        peak = torch.zeros(count, device=device)
        pedal_peak = torch.zeros_like(peak)
        pedal_at_lid_peak = torch.zeros_like(peak)
        states, actions, valid = [state.read()], [], [active.clone()]
        action_term = env.action_manager.get_term("joint_pos")
        if one_step:
            from .step_audit import StepAudit

            audit = StepAudit(env, cmd)
            audit.observe(states[0], cmd.frame, torch.zeros_like(active))
            stable_frames = torch.zeros_like(contact_frames)
            clip_ends = cmd.library.last_frame_of(cmd.library.clip_start)
        for _ in range(max(c.length for c in cmd.library.clips) + 2):
            action_frame = cmd.frame.clone() if one_step else None
            action = (
                policy(obs["policy"], obs["goal"])
                if act_from_state is None
                else act_from_state(obs["policy"], obs["goal"], states[-1])
            )
            obs, _, term, tout, _ = env.step(action)
            failed |= active & term
            active &= ~(term | tout)
            current = state.read()
            wp_data = env.sim.wp_data
            size = int(wp_data.nacon.numpy()[0])
            contacts = wp.to_torch(wp_data.contact.geom)[:size].long()
            worlds = wp.to_torch(wp_data.contact.worldid)[:size].long()
            depth = wp.to_torch(wp_data.contact.dist)[:size]
            a, b = contacts.clamp_min(0).unbind(-1)
            touch = ((a == pedal) & (geoms[b] == ankle)) | ((b == pedal) & (geoms[a] == ankle))
            touching = torch.zeros_like(active)
            touching[worlds[touch & (worlds >= 0) & (depth <= 0)]] = True
            if one_step:
                audit.observe(
                    current, torch.where(active, action_frame + 1, cmd.library.clip_start), touching
                )
                measured = active & (action_frame <= clip_ends)
                stable = (
                    (current[:, 2] >= 0.60)
                    & (1 - 2 * current[:, 4:6].square().sum(-1) >= 0.94)
                    & (current[:, 36:39].norm(dim=-1) < 0.25)
                    & (current[:, 39:42].norm(dim=-1) < 0.55)
                )
                stable_frames = torch.where(
                    measured, torch.where(stable, stable_frames + 1, 0), stable_frames
                )
            pressed |= active & touching
            contact_frames += active & touching
            contact_streak = torch.where(active & touching, contact_streak + 1, 0)
            longest_contact_streak = torch.maximum(longest_contact_streak, contact_streak)
            # Compare the tracked right ankle during the reference opening phase.
            press_phase = active & (cmd.hinges[cmd.frame, 1] >= 0.35)
            ankle_error = cmd.robot_body_pos_w[:, ankle_ref] - cmd.body_pos_w[:, ankle_ref]
            press_phase_frames += press_phase
            ankle_error_sum += torch.where(press_phase, ankle_error.norm(dim=-1), 0.0)
            ankle_height_error_sum += torch.where(press_phase, ankle_error[:, 2], 0.0)
            pedal_angle, angle = current[:, 78:80].unbind(-1)
            pedal_peak = torch.where(active, torch.maximum(pedal_peak, pedal_angle), pedal_peak)
            pedal_at_lid_peak = torch.where(active & (angle > peak), pedal_angle, pedal_at_lid_peak)
            peak = torch.where(active, torch.maximum(peak, angle), peak)
            success |= active & pressed & (angle >= OPEN_LID_RAD)
            states.append(current)
            actions.append(action_term.executed_raw.clone())
            valid.append(active.clone())
            if one_step:
                active &= action_frame < clip_ends
            if not active.any():
                break

        rollout = (states, actions, valid, context)
        if rollout_output is not None:
            save_rollout(rollout_output, data, policy_iteration, *rollout)

        def prediction_metrics(recording=rollout):
            metrics = measure_predictions(wm, *recording, hinge_ratio=hinge_ratio)
            if long_horizon:
                metrics.update(
                    measure_predictions(wm, *recording, hinge_ratio=hinge_ratio, horizon=32)
                )
            return metrics

        model_metrics = {} if one_step or is_ppo else prediction_metrics()
        frozen_metrics = None
        if comparison_rollout is not None:
            rollout_iteration, frozen = load_rollout(comparison_rollout, data, count, device)
            frozen_metrics = {
                "recording": str(comparison_rollout),
                "recording_sha256": file_sha256(comparison_rollout),
                "policy_iteration": rollout_iteration,
                **prediction_metrics(frozen),
            }
        paired = {}
        for path in comparison_checkpoint:
            candidate = torch.load(path, map_location="cpu", weights_only=False)
            iteration = candidate["iteration"]
            if iteration == policy_iteration or iteration in paired:
                raise ValueError(f"Repeated comparison checkpoint iteration: {iteration}")
            wm.load_state_dict(candidate["wm"])
            del candidate
            paired[iteration] = {
                "checkpoint": str(path),
                **prediction_metrics(),
            }
        rows = [
            {
                "clip": name.name,
                "pedal_contact": bool(pressed[i]),
                "pedal_contact_frames": int(contact_frames[i]),
                "longest_consecutive_pedal_contact_frames": int(longest_contact_streak[i]),
                "reference_open_phase_frames_seen": int(press_phase_frames[i]),
                "right_ankle_mean_error_during_reference_open_m": (
                    float(ankle_error_sum[i] / press_phase_frames[i])
                    if press_phase_frames[i]
                    else None
                ),
                "right_ankle_mean_height_error_during_reference_open_m": (
                    float(ankle_height_error_sum[i] / press_phase_frames[i])
                    if press_phase_frames[i]
                    else None
                ),
                "lid_peak_rad": float(peak[i]),
                "pedal_peak_rad": float(pedal_peak[i]),
                "pedal_at_lid_peak_rad": float(pedal_at_lid_peak[i]),
                "opened_after_contact": bool(success[i]),
                "tracking_terminated": bool(failed[i]),
            }
            for i, name in enumerate(clips)
        ]
        report = {
            "checkpoint": str(checkpoint),
            "iteration": policy_iteration,
            "references": count,
            "opened_after_contact": int(success.sum()),
            "right_foot_contacted_pedal": int(pressed.sum()),
            "tracking_terminated": int(failed.sum()),
            **model_metrics,
            "training_set_evaluation": True,
            "clips": rows,
        }
        if one_step:
            for row, measures, final in zip(
                rows, audit.measures(), stable_frames.tolist(), strict=True
            ):
                row.update(measures, final_stable_frames=final)
                row["one_step_opened_and_stood"] = bool(
                    row["one_forward_step_to_pedal"]
                    and row["opened_after_contact"]
                    and row["longest_consecutive_pedal_contact_frames"] >= 8
                    and not row["tracking_terminated"]
                    and final >= 15
                )
            report.update(
                one_step_opened_and_stood=sum(row["one_step_opened_and_stood"] for row in rows),
                ended_standing=sum(
                    row["final_stable_frames"] >= 15 and not row["tracking_terminated"]
                    for row in rows
                ),
                extra_forward_placements=sum(
                    row["left_forward_ground_steps"]
                    + row["right_forward_ground_steps"]
                    + row["additional_forward_steps_after_pedal"]
                    for row in rows
                ),
            )
        if bin_offset is not None:
            report["bin_offset_xy_m_yaw_rad"] = bin_offset
        if frozen_metrics is not None:
            report["fixed_physics_rollout"] = frozen_metrics
        if paired:
            report["same_physics_rollout_comparison"] = paired
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k != "clips"}), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("checkpoint", "data", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--comparison-checkpoint", type=Path, action="append", default=[])
    parser.add_argument("--long-horizon", action="store_true")
    parser.add_argument("--rollout-output", type=Path)
    parser.add_argument("--comparison-rollout", type=Path)
    parser.add_argument("--bin-offset", type=float, nargs=3, metavar=("DX", "DY", "YAW"))
    parser.add_argument("--one-step", action="store_true")
    evaluate(**vars(parser.parse_args()))
