"""Combine a task body reference with HOIfHLI grasp optimization and FingerNet.

This deliberately records the body reference's explicit origin; it does not label
this hybrid task animation as end-to-end language generation or physical execution.
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from human_body_prior.body_model.body_model import BodyModel
from pytorch3d import transforms

from .biomechanics import anatomical_wrist_report, refine_reach, wrist_basis
from .grasp import global_rotations
from .motion_constraints import (
    arm_frames,
    comfortable_carry_offset,
    comfortable_release_height,
    minimum_jerk_phase,
    release_wrist_metrics,
    restore_arm_after_release,
)
from .runtime import array, load_author_weights, load_runtime, model_path, prepare
from .scene import sha256 as digest


def align_limb(
    body,
    beta,
    angles,
    roots,
    wrist_rotation,
    parents,
    correction,
    fps,
    chain=(17, 19, 21),
    effector=21,
    phase=None,
    orientation_weight=100,
    exact_orientation=False,
    recovery_window=None,
):
    """Adjust one limb chain while preserving the other local body rotations."""
    original = torch.tensor(angles, device="cuda")
    root = torch.tensor(roots, device="cuda")
    with torch.no_grad():
        rest = body(betas=torch.tensor(beta, device="cuda")).Jtr[0, :22]
    offsets = rest[1:] - rest[torch.tensor(parents[1:], device="cuda")]

    def fk(aa):
        local = transforms.axis_angle_to_matrix(aa)
        rr, pp = [local[:, 0]], [root]
        for j in range(1, 22):
            pp.append(pp[parents[j]] + (rr[parents[j]] @ offsets[j - 1, :, None])[..., 0])
            rr.append(rr[parents[j]] @ local[:, j])
        return torch.stack(pp, dim=1), torch.stack(rr, dim=1)

    with torch.no_grad():
        baseline, baseline_r = fk(original)
    times = np.arange(len(angles)) / fps
    if phase is None:
        phase = minimum_jerk_phase(times, 2.25, 3.75) * (1 - minimum_jerk_phase(times, 4.65, 5.55))
    target = baseline[:, effector] + torch.tensor(
        phase[:, None] * correction, device="cuda", dtype=torch.float32
    )
    target_r = torch.tensor(wrist_rotation, device="cuda", dtype=torch.float32)
    locked = slice(None)
    if recovery_window:
        locked = slice(None, np.searchsorted(times, recovery_window[0], side="right"))
    if exact_orientation:
        from scipy.spatial.transform import Rotation

        shoulder, elbow, wrist = chain
        upper_r, fore_r, _ = arm_frames(
            array(baseline[:, shoulder]), array(target), wrist_rotation,
            array(baseline[:, elbow]), array(baseline_r[:, shoulder]),
            array(offsets[elbow - 1]), array(offsets[wrist - 1]),
        )
        upper_local = array(baseline_r[:, parents[shoulder]]).transpose(0, 2, 1) @ upper_r
        elbow_local = upper_r.transpose(0, 2, 1) @ fore_r
        wrist_local = fore_r.transpose(0, 2, 1) @ wrist_rotation
        solved = angles.copy()
        for joint, matrix in zip(chain, (upper_local, elbow_local, wrist_local), strict=True):
            solved[:, joint] = Rotation.from_matrix(matrix).as_rotvec()
        if recovery_window is not None:
            solved = restore_arm_after_release(solved, angles, list(chain), times, *recovery_window)
        with torch.no_grad():
            pp, rr = fk(torch.as_tensor(solved, device="cuda"))
        return (solved, array(pp), array(rr),
                float((pp[locked, effector] - target[locked]).norm(dim=-1).max()), array(target))
    delta = torch.nn.Parameter(torch.zeros(len(angles), 3, 3, device="cuda"))
    optimizer = torch.optim.Adam([delta], lr=0.025)
    for _ in range(220):
        aa = original.clone()
        aa[:, list(chain)] = aa[:, list(chain)] + delta
        pp, rr = fk(aa)
        loss = (6000 * (pp[:, effector] - target).square().mean()
                + orientation_weight * (rr[:, effector] - target_r).square().mean())
        loss += (
            2 * delta.square().mean()
            + 20 * (delta[2:] - 2 * delta[1:-1] + delta[:-2]).square().mean()
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        aa = original.clone()
        aa[:, list(chain)] += delta
        if recovery_window is not None:
            recovered = restore_arm_after_release(array(aa), angles, list(chain), times, *recovery_window)
            aa = torch.as_tensor(recovered, device="cuda")
        pp, rr = fk(aa)
    return (
        array(aa),
        array(pp),
        array(rr),
        float((pp[locked, effector] - target[locked]).norm(dim=-1).max()),
        array(target),
    )


def animate(source, grasp, output, task_plan=None, render_output=True):
    source, grasp, output = [Path(x).resolve() for x in (source, grasp, output)]
    output.mkdir(parents=True, exist_ok=True)
    if (output / "motion.npz").exists():
        raise FileExistsError(output / "motion.npz")
    runtime = prepare()
    author = load_runtime(runtime)
    params = np.load(source / "smplx_motion.npz")
    mesh_data = dict(np.load(source / "motion.npz"))
    object_data = np.load(source / "object_states.npz")
    g = np.load(grasp / "grasp.npz")
    grasp_report = json.loads((grasp / "grasp_report.json").read_text())
    bottle_band = grasp_report.get("bottle_body_band")
    wrist_p = g["wrist_position_in_object"][0]
    wrist_r = g["wrist_rotation_in_object"][0]
    grip_6d = torch.tensor(g["finger_local_rotation_6d"], device="cuda")
    grip_aa = array(
        transforms.matrix_to_axis_angle(
            transforms.rotation_6d_to_matrix(grip_6d.reshape(-1, 15, 6))
        )
    )[0]
    parents = np.load(runtime / "data/smpl_all_models/smpl_parents_22.npy")
    rotations = global_rotations(params["local_axis_angle"], parents)
    wrist_positions = mesh_data["human_joints"][:, 21]
    paper_rotation = rotations[:, 21] @ wrist_r.T
    paper_position = wrist_positions - np.einsum("tij,j->ti", paper_rotation, wrist_p)
    fps = float(params["fps"])
    opening_start = int(object_data["release_frame"])
    # Open during a short release maneuver, then detach the object after clearance.
    # Starting a ballistic fall with a fully closed fist would pass through the fingers.
    release = min(len(wrist_positions) - 2, opening_start + max(1, round(0.20 * fps)))
    # Keep the same 8-second task body and native articulated mechanism.
    report = json.loads((source / "generation.json").read_text())
    plan = json.loads(Path(task_plan).read_text()) if task_plan else None
    geometry = np.load(
        plan["assets"]["geometry"] if plan else model_path("bin_scene").with_name("geometry.npz")
    )
    pv = geometry["paper_vertices"]
    bin_position = np.asarray(report["bin_position"])
    release_xy = paper_position[release, :2] - bin_position[:2]
    body = BodyModel(
        bm_fname=str(model_path("smplx") / f"SMPLX_{str(params['gender']).upper()}.npz"),
        num_betas=16,
    ).cuda()
    body_angles = params["local_axis_angle"].copy()
    correction = np.zeros(3)
    arm_error = 0.0
    requested_wrist = None
    anatomy_basis = None
    medial_target = None
    wrist_target = rotations[:, 21]
    arm_phase = None
    orientation_weight = 100
    release_height_adjustment = 0.0
    fixed_parallel = grasp_report["enclosure"].get("fixed_finger_articulation", False)
    drop_center = None
    carry_adjustment = None
    anticipated = None
    recovery_window = None
    if plan:
        from .planning import held_object_targets, reachable_deposit_goal, signals

        yaw = plan["bin_yaw_rad"]
        bin_rotation = np.array(
            [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
        )
        desired = bin_position + bin_rotation @ np.asarray(plan["targets"]["paper_release_local_m"])
        correction = desired - paper_position[release]
        times = np.arange(len(body_angles)) / fps
        arm_phase = signals(plan, times)[2]
        if plan.get("deposit_motion"):
            from scipy.spatial.transform import Rotation

            offset = np.asarray(plan["targets"]["arm_target_offset_world_m"])
            initial_center = wrist_positions[0] - paper_rotation[0] @ wrist_p
            if fixed_parallel:
                from .scene import Scene

                native = Scene(plan["assets"]["scene"], plan["assets"]["geometry"])
                local_goal = bin_rotation.T @ (desired + offset - bin_position)
                rest_joints = mesh_data["human_joints"]
                palm_normal = np.asarray(grasp_report["enclosure"]["palm_normal_in_wrist"])
                inward = (rest_joints[:, 1] - rest_joints[:, 2]).mean(axis=0)
                inward[2] = 0.
                inward /= np.linalg.norm(inward)
                dwell = (times >= plan["windows"]["hand_in"][1]) & (times <= times[release])
                before_transport = times <= plan["windows"]["hand_in"][0]
                anticipated = plan["targets"].get("settling_before_detachment_world_m")
                representative = np.linspace(0, release, 21, dtype=int)
                carry_samples = rest_joints[before_transport][::10]
                carry_rotations = rotations[before_transport][::10]
                dwell_samples = rest_joints[dwell][::3]
                dwell_rotations = rotations[dwell][::3]
                upper = rotations[0, 17].T @ (rest_joints[0, 19] - rest_joints[0, 17])
                fore = rotations[0, 19].T @ (rest_joints[0, 21] - rest_joints[0, 19])
                arm_length = np.linalg.norm(upper) + np.linalg.norm(fore)
                transport = minimum_jerk_phase(times, *plan["windows"]["hand_in"])[:, None]

                def carry_attitudes(candidate):
                    palm = (candidate @ wrist_r @ palm_normal)[:2]
                    yaw = np.arctan2(palm[0] * inward[1] - palm[1] * inward[0], palm @ inward[:2])
                    turn = yaw - np.clip(yaw, -np.pi / 6, np.pi / 6)
                    return Rotation.from_euler("z", (1 - transport[:, 0]) * turn).as_matrix() @ candidate

                def carry_path(center, candidate):
                    release_goal = bin_position + bin_rotation @ np.r_[center, local_goal[2]]
                    if anticipated is not None:
                        release_goal[:2] -= np.asarray(anticipated)[:2]
                    wrist_offset, grip_rotation = candidate @ wrist_p, candidate @ wrist_r
                    target = reachable_deposit_goal(
                        release_goal, wrist_offset, dwell_samples[:, 17], arm_length + .09,
                    )
                    target = comfortable_release_height(
                        target, wrist_offset, grip_rotation, dwell_samples, dwell_rotations,
                    )
                    carry = carry_attitudes(candidate)
                    carry_offset = comfortable_carry_offset(
                        carry_samples, carry_rotations, carry[0] @ wrist_r,
                        separation=plan["targets"].get("carry_separation_world_m"),
                    )
                    start_center = wrist_positions + carry_offset - carry @ wrist_p
                    path = start_center + transport * (target - start_center)
                    return path, carry_offset, target[2] - release_goal[2]

                def wrist_cost(center, local_rotation):
                    candidate = bin_rotation @ local_rotation
                    try:
                        path, _, _ = carry_path(center, candidate)
                    except ValueError:
                        return None
                    carry = carry_attitudes(candidate)[representative]
                    target_wrist = path[representative] + carry @ wrist_p
                    target_rotation = carry @ wrist_r
                    points = rest_joints[representative]
                    _, fore_rotation, actual = arm_frames(
                        points[:, 17], target_wrist, target_rotation, points[:, 19],
                        rotations[representative, 17], upper, fore,
                    )
                    wrist_bends = Rotation.from_matrix(
                        fore_rotation.transpose(0, 2, 1) @ target_rotation,
                    ).magnitude()
                    reach_error = np.linalg.norm(actual - target_wrist, axis=-1).max()
                    return (float(max(0., wrist_bends.max() - np.deg2rad(38)) + 8 * reach_error),)

                for yaw_adjustment in (0, 10, -10, 20, -20, 30, -30):
                    medial = Rotation.from_euler("z", yaw_adjustment, degrees=True).apply(inward)
                    try:
                        center, object_local_rotation = native.horizontal_drop(
                            bin_rotation.T @ paper_rotation[0], plan["mechanism"]["open_pedal_rad"],
                            local_goal[:2], palm_axis=wrist_r @ palm_normal,
                            inward=bin_rotation.T @ medial, wrist_cost=wrist_cost,
                        )
                    except ValueError:
                        continue
                    local_goal[:2] = center
                    medial_target = medial if yaw_adjustment else None
                    break
                else:
                    raise ValueError("No horizontal release corridor within the whole-body search envelope")
                orientation = bin_rotation @ object_local_rotation
                drop_center = (bin_position + bin_rotation @ local_goal).tolist()
                centers, carry_adjustment, release_height_adjustment = carry_path(local_goal[:2], orientation)
                orientation = carry_attitudes(orientation)
            else:
                transport = minimum_jerk_phase(times, *plan["windows"]["hand_in"])
                centers, orientation = held_object_targets(
                    plan, times, paper_rotation[0], pv, initial_center, desired + offset
                )
                # During the step, the carried item follows the body's wrist.
                # A fixed world-space target makes the arm counter every torso shift.
                natural_carry = wrist_positions - orientation @ wrist_p
                centers += (1 - transport[:, None]) * (natural_carry - initial_center)
            # Solve the object-relative power grasp as a boundary condition for
            # the entire carry. Return to the relaxed wrist only after release.
            grip_wrist = orientation @ wrist_r
            withdraw_start, withdraw_end = plan["windows"]["hand_out"]
            recovery_window = (withdraw_start, withdraw_end + 0.25)
            retreat = minimum_jerk_phase(times, withdraw_start, withdraw_end)
            if fixed_parallel:
                retreat = minimum_jerk_phase(times, *recovery_window)
            relative = Rotation.from_matrix(wrist_target @ np.swapaxes(grip_wrist, -1, -2))
            toward_relaxed = retreat
            if not fixed_parallel:
                follow = 1 - transport
                before_drop = slice(0, release + 1)
                excursion = np.max(follow[before_drop] * relative.magnitude()[before_drop])
                allowance = 0.85 * np.deg2rad(plan["deposit_motion"]["max_held_rotation_deg"])
                follow *= min(1., allowance / max(excursion, 1e-8))
                toward_relaxed = follow + (1 - follow) * retreat
            wrist_target = Rotation.from_rotvec(
                relative.as_rotvec() * toward_relaxed[:, None],
            ).as_matrix() @ grip_wrist
            wrist_goal = centers + orientation @ wrist_p
            wrist_goal += retreat[:, None] * (wrist_positions - wrist_goal)
            correction = wrist_goal - wrist_positions
            arm_phase = np.ones(len(times))
            orientation_weight = 350
        else:
            correction += np.asarray(plan["targets"]["arm_target_offset_world_m"])
    elif np.any(np.abs(release_xy) > [0.065, 0.045]):
        correction[:2] = np.clip(release_xy, [-0.065, -0.045], [0.065, 0.045]) - release_xy
    if np.linalg.norm(correction) > 1e-7 or (plan and plan.get("deposit_motion")):
        body_angles, updated_joints, rotations, arm_error, requested_wrist = align_limb(
            body,
            params["betas"],
            body_angles,
            mesh_data["human_joints"][:, 0],
            wrist_target,
            parents,
            correction,
            fps,
            phase=arm_phase,
            orientation_weight=orientation_weight,
            exact_orientation=fixed_parallel,
            recovery_window=recovery_window,
        )
        if plan:
            times = np.arange(len(body_angles)) / fps
            approach, _ = plan["windows"]["hand_in"]
            withdraw, retreat_end = plan["windows"]["hand_out"]
            active = minimum_jerk_phase(times, max(0., approach - .4), approach)
            if fixed_parallel:
                active[:] = 1.
            active *= 1 - minimum_jerk_phase(times, withdraw, retreat_end)
            with torch.no_grad():
                rest = body(betas=torch.tensor(params["betas"], device="cuda")).Jtr[0]
            anatomy_basis = wrist_basis(array(rest))
            body_angles, root_shift, updated_joints, rotations = refine_reach(
                rest, parents, body_angles, mesh_data["human_joints"][:, 0],
                requested_wrist, wrist_target, active, medial_target=medial_target,
            )
            params = dict(params)
            params["transl"] = params["transl"] + root_shift
            arm_error = float(np.linalg.norm(updated_joints[:, 21] - requested_wrist, axis=1)[active > .95].max())
        mesh_data["human_joints"] = mesh_data["human_joints"].copy()
        mesh_data["human_joints"][:, :22] = updated_joints
        wrist_positions = updated_joints[:, 21]
        paper_rotation = rotations[:, 21] @ wrist_r.T
        paper_position = wrist_positions - np.einsum("tij,j->ti", paper_rotation, wrist_p)
        release_xy = paper_position[release, :2] - bin_position[:2]
    if not plan and np.any(np.abs(release_xy) > [0.075, 0.055]):
        raise ValueError(f"Arm correction did not clear native opening: {release_xy}")
    # Keep the visible toe surface clear of the bin's front wall during the step.

    times = np.arange(len(body_angles)) / fps
    if plan and plan["targets"].get("support_foot_correction_world_m") is not None:
        support_delta = np.asarray(plan["targets"]["support_foot_correction_world_m"])
        body_angles, updated_joints, rotations, support_error, _ = align_limb(
            body,
            params["betas"],
            body_angles,
            mesh_data["human_joints"][:, 0],
            rotations[:, 7],
            parents,
            support_delta,
            fps,
            chain=(1, 4, 7),
            effector=7,
            phase=np.ones(len(body_angles)),
        )
        mesh_data["human_joints"][:, :22] = updated_joints
    foot_phase = minimum_jerk_phase(times, 1.0, 1.9) * (1 - minimum_jerk_phase(times, 5.8, 6.65))
    foot_correction = np.array([0.0, 0.020, -0.008])
    if plan:
        foot_phase = signals(plan, times)[1]
        foot_correction = bin_rotation @ np.asarray(plan["targets"]["foot_target_offset_bin_m"])
        curve = plan["targets"].get("foot_curve_offset_world_m")
        if curve is not None:
            foot_correction = foot_correction[None] + np.asarray(curve)
    body_angles, updated_joints, rotations, foot_error, _ = align_limb(
        body,
        params["betas"],
        body_angles,
        mesh_data["human_joints"][:, 0],
        rotations[:, 8],
        parents,
        foot_correction,
        fps,
        chain=(2, 5, 8),
        effector=8,
        phase=foot_phase,
    )
    mesh_data["human_joints"][:, :22] = updated_joints
    wrist_positions = updated_joints[:, 21]
    paper_rotation = rotations[:, 21] @ wrist_r.T
    paper_position = wrist_positions - np.einsum("tij,j->ti", paper_rotation, wrist_p)
    release_xy = paper_position[release, :2] - bin_position[:2]
    release_position = paper_position[release].copy()
    paper_rotation[release:] = paper_rotation[release]
    paper_position[release:] = release_position
    dt = np.arange(len(paper_position) - release) / fps
    floor_top = 0.0133
    if plan:
        from .scene import Scene

        scene = Scene(plan["assets"]["scene"], plan["assets"]["geometry"])
        floor_top = float(scene.lower[2]) + 0.0001
    floor_height = floor_top - float((pv @ paper_rotation[release].T)[:, 2].min())
    paper_position[release:, 2] = np.maximum(floor_height, release_position[2] - 4.905 * dt**2)
    paper_vertices = np.einsum("tij,vj->tvi", paper_rotation, pv) + paper_position[:, None]
    old_argv = sys.argv
    sys.argv = ["sample.py", "--add_finger_motion"]
    opt = author.parse_opt()
    sys.argv = old_argv
    torch.manual_seed(1)
    trainer = author.build_finger_trainer(author.build_finger_opt(opt), torch.device("cuda:0"))
    checkpoint = model_path("fingernet")
    weights = torch.load(checkpoint, map_location="cuda", weights_only=False)
    unused = load_author_weights(trainer.model, weights["model"]) + load_author_weights(
        trainer.ema, weights["ema"]
    )
    # Keep the carry grasp closed until the release maneuver. Finish opening before
    # the detached object has fallen through the hand.
    start = opening_start
    stop = min(len(wrist_positions), start + max(3, round((0.30 if fixed_parallel else 0.25) * fps)))
    sample_frames = np.linspace(start, stop - 1, 30).round().astype(int)
    obj = torch.tensor(paper_vertices[sample_frames], device="cuda", dtype=torch.float32)
    joints = torch.tensor(mesh_data["human_joints"][sample_frames], device="cuda")
    global_r = torch.tensor(rotations[sample_frames], device="cuda", dtype=torch.float32)
    sensor = trainer.ds.compute_mirror_proximity_sensor(
        obj, joints[:, 20], joints[:, 21], global_r[:, 20], global_r[:, 21]
    )
    sensor = trainer.ds.normalize_clip_sensor(sensor)[:, 100:]
    rest = (
        pickle.load((runtime / "rest_hand_pose.pkl").open("rb"))["right_hand_pose"]
        .reshape(15, 3)
        .to("cuda")
        * 0.8
    )
    # The source uses one close command during the carry and one open command
    # for release. Intermediate angles arise only from the opening transition.
    if fixed_parallel:
        rest = torch.as_tensor(grip_aa, device="cuda") * 0.12
    elif bottle_band:
        rest = torch.zeros_like(rest)
    rest6 = transforms.matrix_to_rotation_6d(transforms.axis_angle_to_matrix(rest)).reshape(1, 90)
    start6 = author.mirror_rot_6d(grip_6d)
    end6 = author.mirror_rot_6d(rest6)
    prediction = torch.randn(1, 30, 90, device="cuda")
    prediction[:, 0], prediction[:, -1] = start6, end6
    mask = torch.ones_like(prediction)
    mask[:, 0] = 0
    mask[:, -1] = 0
    conditions = torch.cat([torch.zeros(30, 9 + 2048, device="cuda"), sensor], dim=-1)[None]
    with torch.no_grad():
        generated = trainer.ema.ema_model.sample(
            prediction,
            conditions,
            cond_mask=mask,
            padding_mask=torch.ones(1, 1, 31, device="cuda", dtype=torch.bool),
        )
    generated = author.mirror_rot_6d(generated.reshape(-1, 90))
    # Diffusion can propose large frame-to-frame rotation changes. Preserve its raw
    # output above, but repair this simple release using a C2 endpoint transition.
    from scipy.spatial.transform import Rotation, Slerp

    u = np.linspace(0, 1, stop - start)
    phase = minimum_jerk_phase(u, 0, 1)
    release_aa = np.stack(
        [
            Slerp([0, 1], Rotation.from_rotvec(np.stack((grip_aa[j], array(rest)[j]))))(
                phase
            ).as_rotvec()
            for j in range(15)
        ],
        axis=1,
    ).astype(np.float32)
    release_clearance = None
    if fixed_parallel:
        from .release_motion import choose_opening

        with (runtime / "data/smpl_all_models/MANO_SMPLX_vertex_ids.pkl").open("rb") as stream:
            release_hand_ids = pickle.load(stream)["right_hand"]
        release_aa, release, release_clearance = choose_opening(
            body, params, body_angles, grasp, release_hand_ids, paper_rotation, wrist_p,
            grip_aa, array(rest), start, fps, preferred_offset=anticipated,
        )
        stop = start + len(release_aa)
        dt = np.arange(len(paper_position) - release) / fps
    hands = np.zeros((len(wrist_positions), 30, 3), dtype=np.float32)
    hands[:start, 15:] = grip_aa
    hands[start:stop, 15:] = release_aa
    hands[stop:, 15:] = array(rest)
    parallel_error = None
    if grasp_report["enclosure"].get("fixed_finger_articulation"):
        long_fingers = hands[:, 15:27].reshape(len(hands), 4, 3, 3)
        closed = long_fingers[0]
        axis = closed[0, 0] / np.linalg.norm(closed[0, 0])
        angle = long_fingers @ axis
        phase = angle / (closed @ axis)
        off_axis = np.linalg.norm(long_fingers - angle[..., None] * axis, axis=-1)
        parallel_error = float(max(off_axis.max(), np.abs(phase - phase[:, :1]).max()))
        if parallel_error > 1e-6:
            raise ValueError("The generated hand moved its long fingers independently")
    hand_command = np.full(len(hands), "open")
    hand_command[:start] = "hold"
    vertices, joint_list = [], []
    with torch.no_grad():
        for a in range(0, len(hands), 40):
            aa = torch.tensor(body_angles[a : a + 40], device="cuda")
            tr = torch.tensor(params["transl"][a : a + 40], device="cuda")
            out = body(
                root_orient=aa[:, 0],
                pose_body=aa[:, 1:].reshape(-1, 63),
                pose_hand=torch.tensor(hands[a : a + 40].reshape(-1, 90), device="cuda"),
                trans=tr,
                betas=torch.tensor(params["betas"], device="cuda").expand(len(aa), -1),
            )
            vertices.append(array(out.v))
            joint_list.append(array(out.Jtr))
    vertices, joints = np.concatenate(vertices), np.concatenate(joint_list)
    if plan and fixed_parallel:
        # The limb solver uses a skeleton FK approximation. In the exported
        # animation, bind the carried mesh to the wrist measured on the actual
        # SMPL-X output so the skin and carried object stay aligned.
        wrist_positions = joints[:, 21]
        held_centers = wrist_positions - np.einsum("tij,j->ti", paper_rotation, wrist_p)
        paper_position[:release] = held_centers[:release]
        paper_position[release:] = held_centers[release]
        paper_position[release:, 2] = np.maximum(
            floor_height, held_centers[release, 2] - 4.905 * dt**2,
        )
        from .grasp_quality import fit_carried_mesh

        with (runtime / "data/smpl_all_models/MANO_SMPLX_vertex_ids.pkl").open("rb") as stream:
            hand_ids = pickle.load(stream)["right_hand"]
        with np.load(grasp / "collision_proxy.npz") as collision:
            local = (vertices[:start, hand_ids] - paper_position[:start, None]) @ paper_rotation[:start]
            shift = fit_carried_mesh(local, collision["vertices"], collision["faces"])
        if release > start:
            fade = np.linspace(1, 0, release - start + 1, dtype=shift.dtype)[1:]
            shift = np.concatenate((shift, shift[-1:] * fade[:, None]))
        paper_position[:release] += np.einsum("tij,tj->ti", paper_rotation[:release], shift)
        if release_clearance:
            from .release_motion import opening_settle

            paper_position += opening_settle(times, times[start], times[release],
                                             release_clearance["settling_offset_world_m"])
            # The floor contact height is unaffected by a temporary offset
            # during release. Keep gravity and the floor stop in world Z.
            start_z = held_centers[release, 2] + release_clearance["settling_offset_world_m"][2]
            paper_position[release:, 2] = np.maximum(floor_height, start_z - 4.905 * dt**2)
        paper_vertices = np.einsum("tij,vj->tvi", paper_rotation, pv) + paper_position[:, None]
    objects = mesh_data["object_vertices"].copy()
    objects[:, -len(pv) :] = paper_vertices
    mesh_data.update(
        human_vertices=vertices,
        human_joints=joints,
        object_vertices=objects,
        mode_label="Task body reference + enclosed grasp + smooth release repair | Kinematic animation",
    )
    if requested_wrist is not None:
        mesh_data["requested_right_wrist_world"] = requested_wrist
    np.savez_compressed(output / "motion.npz", **mesh_data)
    np.savez_compressed(
        output / "smplx_motion.npz",
        local_axis_angle=body_angles,
        transl=params["transl"],
        hand_axis_angle=hands,
        betas=params["betas"],
        gender=params["gender"],
        fps=fps,
    )
    np.savez_compressed(
        output / "object_states.npz",
        paper_position=paper_position,
        paper_rotation=paper_rotation,
        native_pedal_lid_states=object_data["states"][:, :2],
        release_frame=opening_start,
        detachment_frame=release,
        release_frame_semantics="hand opening command; detachment_frame starts ballistic motion",
        **({"right_hand_command": hand_command} if bottle_band else {}),
        fps=fps,
    )
    np.savez_compressed(
        output / "finger_release_raw.npz",
        prediction=array(generated),
        proximity=array(sensor),
    )
    # Measure actual hand vertices against the original paper's triangle surface.
    from torchsdf import compute_sdf, index_vertices_by_faces

    indices = pickle.load((runtime / "data/smpl_all_models/MANO_SMPLX_vertex_ids.pkl").open("rb"))[
        "right_hand"
    ]
    sampled = np.linspace(0, start - 1, 12, dtype=int)
    local = (vertices[sampled][:, indices] - paper_position[sampled, None]) @ paper_rotation[
        sampled
    ]
    v = torch.tensor(pv, dtype=torch.float32, device="cuda")
    proxy = (
        np.load(grasp / "collision_proxy.npz") if (grasp / "collision_proxy.npz").exists() else None
    )
    if proxy is None:
        raise ValueError("A closed collision proxy is required for signed penetration assessment")
    v = torch.tensor(proxy["vertices"], dtype=torch.float32, device="cuda")
    faces = torch.tensor(proxy["faces"].astype(np.int64), device="cuda")
    distance, sign, *_ = compute_sdf(
        torch.tensor(local.reshape(-1, 3), device="cuda", dtype=torch.float32).contiguous(),
        index_vertices_by_faces(v, faces).contiguous(),
    )
    distance = distance.sqrt()
    # Audit the rendered animation itself, not just the optimizer's proposal.
    from smplx.vertex_ids import vertex_ids

    from .grasp_quality import (
        accepts_palm_wrap,
        body_contact_metrics,
        enclosure_metrics,
        palm_wrap_metrics,
    )

    names = ("thumb", "index", "middle", "ring", "pinky")
    tips = [indices[vertex_ids["mano"][name]] for name in names]
    joint_ids = [[52, 53, 54], [40, 41, 42], [43, 44, 45], [49, 50, 51], [46, 47, 48]]
    chains = np.concatenate(
        (joints[sampled][:, joint_ids], vertices[sampled][:, tips, None]), axis=2
    )
    distances = array(distance).reshape(len(sampled), len(indices))
    signed = array(sign).reshape(len(sampled), len(indices))
    checks = []
    contact_patches = []
    digit_patches = grasp_report.get("enclosure", {}).get("digit_surface_indices")
    palm_patch = grasp_report.get("enclosure", {}).get("palm_surface_indices")
    for i, frame in enumerate(sampled):
        # Small distal surface patches; every digit must be evaluated separately.
        hand_vertices = vertices[frame, indices]
        patch = [
            np.argsort(np.linalg.norm(hand_vertices - vertices[frame, tip], axis=-1))[:24]
            for tip in tips
        ]
        if digit_patches is not None:
            patch = digit_patches
        contact_patches.append(patch if palm_patch is None else [palm_patch, *patch])
        gaps = np.array([np.partition(distances[i, ids], 2)[:3].mean() for ids in patch])
        metric = enclosure_metrics(chains[i], gaps, np.where(signed[i] < 0, distances[i], 0).max())
        if bottle_band:
            sidewall = body_contact_metrics(
                [local[i, ids] for ids in patch],
                [(distances[i, ids] * signed[i, ids]) for ids in patch],
                (np.asarray(bottle_band["axis"]), *bottle_band["limits_m"]),
            )
            metric["bottle_body_contact"] = sidewall
            metric["accepted"] = metric["accepted"] and sidewall["accepted"]
            if palm_patch is not None:
                wrap_patches = [palm_patch, *patch[1:]]
                wrap = palm_wrap_metrics(
                    [local[i, ids] for ids in wrap_patches],
                    [(distances[i, ids] * signed[i, ids]) for ids in wrap_patches],
                    (np.asarray(bottle_band["axis"]), *bottle_band["limits_m"]),
                )
                metric["palm_wrap"] = wrap
                metric["accepted"] = accepts_palm_wrap(metric, wrap)
        metric["frame"] = int(frame)
        checks.append(metric)
    animation_enclosure = {"accepted": all(c["accepted"] for c in checks), "sampled_frames": checks}
    grasp_load = None
    if plan:
        import mujoco
        from scipy.spatial.transform import Rotation

        from .grasp_load import load_audit

        model = mujoco.MjModel.from_xml_path(plan["assets"]["scene"])
        free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if len(free) != 1:
            raise ValueError("Deposit load screening requires one carried rigid body")
        object_id = model.jnt_bodyid[free[0]]
        colliders = (model.geom_bodyid == object_id) & (model.geom_contype != 0)
        local_inertia = Rotation.from_quat(model.body_iquat[object_id], scalar_first=True).as_matrix()
        inertia = (local_inertia * model.body_inertia[object_id]) @ local_inertia.T
        grasp_load = load_audit(
            proxy["vertices"], local, contact_patches, paper_position[:start], paper_rotation[:start],
            sampled, fps, float(model.body_mass[object_id]), inertia,
            float(model.geom_friction[colliders, 0].min()), model.body_ipos[object_id],
        )
    wrist_audit = None
    if fixed_parallel:
        from .release_motion import convex_planes, penetration_depths

        with torch.no_grad():
            rest_body = body(betas=torch.tensor(params["betas"], device="cuda")).Jtr[0]
        wrist_audit = release_wrist_metrics(
            body_angles[:, 21], array(rest_body[21] - rest_body[19]), paper_rotation,
            np.asarray(bottle_band["axis"]), start, release, fps,
        )
        if plan:
            medial = joints[:start, 1] - joints[:start, 2]
            medial[:, 2] = 0.
            medial /= np.linalg.norm(medial, axis=1, keepdims=True)
            palm_directions = rotations[:start, 21] @ palm_normal
            cosine = np.sum(palm_directions * medial, axis=1)
            carrying = times[:start] <= plan["windows"]["hand_in"][0]
            wrist_audit["min_carry_palm_medial_cosine"] = float(cosine[carrying].min())
            wrist_audit["min_palm_inward_cosine"] = float(cosine.min())
        end = min(len(hands), start + round(.54 * fps) + 1)
        opening_points = (vertices[start:end, indices] - paper_position[start:end, None]) @ paper_rotation[start:end]
        planes = torch.as_tensor(convex_planes(grasp), device="cuda", dtype=torch.float32)
        penetration = penetration_depths(torch.as_tensor(opening_points, device="cuda", dtype=torch.float32), planes)
        release_clearance["screened_penetration_m"] = release_clearance["peak_hand_bottle_penetration_m"]
        release_clearance["peak_hand_bottle_penetration_m"] = float(penetration.max())
    report = {
        "mode": "kinematic human-object reference",
        "grasp_solver": grasp_report["method"],
        "arm_solver": "two-bone wrist pose solve" if fixed_parallel else "temporally regularized limb optimization",
        "body_source": str(source),
        "body_generated_from_text": False,
        "task_plan": str(Path(task_plan).resolve()) if task_plan else None,
        "text_conditioned_constraint_generation": plan is not None,
        "grasp_source": str(grasp),
        "animated_grasp_enclosure": animation_enclosure,
        "grasp_load": grasp_load,
        "grasp_enclosure": grasp_report.get("enclosure", {}),
        "bottle_body_band": bottle_band,
        "hand_command_model": "binary_hold_open" if bottle_band else "continuous_reference",
        "parallel_long_finger_axis_and_phase_error": parallel_error,
        "finger_release_start_seconds": start / fps,
        "finger_release_end_seconds": (stop - 1) / fps,
        "release_clearance_delay_seconds": (release - start) / fps,
        "finger_checkpoint_sha256": digest(checkpoint),
        "finger_unused_retired_keys": unused,
        "finger_active_weights_strictly_loaded": True,
        "finger_diffusion_steps": 1000,
        "finger_diffusion_role": "diagnostic proposal retained separately from the executed motion",
        "executed_release": "collision-screened parallel finger opening" if fixed_parallel
        else "minimum-jerk SO3 endpoint repair; raw FingerNet proposal retained",
        "release_seconds": opening_start / fps,
        "detachment_seconds": release / fps,
        "arm_target_peak_correction_m": float(np.linalg.norm(correction, axis=-1).max()),
        "arm_target_max_error_m": arm_error,
        "release_height_adjustment_for_reach_m": release_height_adjustment,
        "horizontal_drop_center_world_m": drop_center,
        "ergonomic_carry_offset_world_m": carry_adjustment.tolist() if carry_adjustment is not None else None,
        "medial_target_world": medial_target.tolist() if medial_target is not None else None,
        "wrist_ergonomics": wrist_audit,
        "anatomical_wrist": anatomical_wrist_report(
            body_angles[:, 21], anatomy_basis,
            np.arange(int(np.ceil(plan["windows"]["hand_in"][0] * fps)), release + 1),
        ) if anatomy_basis is not None else None,
        "release_clearance": release_clearance,
        "foot_target_correction_m": foot_correction.tolist(),
        "foot_target_max_error_m": foot_error,
        "support_target_max_error_m": support_error
        if plan and plan["targets"].get("support_foot_correction_world_m") is not None
        else 0.0,
        "release_xy_relative_bin_m": release_xy.tolist(),
        "hand_surface_within_2mm_fraction": float((distance < 0.002).float().mean()),
        "max_hand_paper_proxy_penetration_m": float(torch.where(sign < 0, distance, 0).max()),
        "penetration_geometry": "closed convex envelope; visual paper mesh is open",
        "physics_simulation": False,
        "paper_motion": "held at optimized relative grasp; then ballistic fall with floor stop",
    }
    (output / "generation.json").write_text(json.dumps(report, indent=2) + "\n")
    from .render import render

    if render_output:
        render(output / "motion.npz", output / "animation.mp4")
    # A close view makes grasp and release visible without hiding the body task.
    detail = dict(mesh_data)
    detail["camera_span"] = 0.36
    detail["camera_direction"] = np.array([-1.2, -0.7, 0.7])

    hand_centers = vertices[:, indices].mean(1)
    detail["camera_targets"] = (hand_centers + paper_position) / 2
    # Ease off the last framing offset while staying with the withdrawing hand.
    camera_offset = detail["camera_targets"][release] - hand_centers[release]
    return_phase = minimum_jerk_phase(times[release:], times[release], times[release] + 0.28)
    detail["camera_targets"][release:] = hand_centers[release:] + (1 - return_phase[:, None]) * camera_offset
    detail["mode_label"] = "Hand detail | Enclosed grasp and smooth release repair"
    np.savez_compressed(output / "hand_detail.npz", **detail)
    if render_output:
        render(output / "hand_detail.npz", output / "hand_detail.mp4")
    print(json.dumps(report), flush=True)
