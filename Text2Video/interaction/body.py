"""Generate an explicit SMPL-X task animation, not learned or balanced control."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import torch
import trimesh
from human_body_prior.body_model.body_model import BodyModel
from scipy.interpolate import CubicSpline

from .assets import geometry_mesh
from .language import CYLINDRICAL_OBJECTS
from .motion_constraints import (
    BODY_JERK_JOINTS,
    BODY_JERK_WEIGHT,
    minimum_jerk_phase,
    trajectory_jerk,
)
from .runtime import model_path


def generate(source, output, iterations=260, task_plan=None, render_output=True):
    source, output = Path(source).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    z = np.load(source if source.is_file() else source / "smplx_motion.npz")
    plan = json.loads(Path(task_plan).read_text()) if task_plan else None
    device = "cuda"
    gender = str(z["gender"])
    bm = BodyModel(
        bm_fname=str(model_path("smplx") / f"SMPLX_{gender.upper()}.npz"),
        num_betas=16,
    ).to(device)
    for p in bm.parameters():
        p.requires_grad_(False)
    beta = torch.as_tensor(z["betas"].reshape(1, -1), device=device)
    initial = torch.as_tensor(z["local_axis_angle"][0], device=device)
    translation = torch.as_tensor(z["transl"][0], device=device)

    def body(aa, tr, hand=None):
        return bm(
            root_orient=aa[:, 0],
            pose_body=aa[:, 1:].reshape(-1, 63),
            pose_hand=torch.zeros(len(aa), 90, device=device) if hand is None else hand,
            trans=tr,
            betas=beta.expand(len(aa), -1),
        )

    with torch.no_grad():
        start = body(initial[None], translation[None])
    # Lift the entire starting body onto the visible world floor.
    translation = translation.clone()
    translation[2] -= start.v[0, :, 2].min()
    with torch.no_grad():
        start = body(initial[None], translation[None])
    j0 = start.Jtr[0].detach()
    v0 = start.v[0].detach()
    if plan:
        from .assets import foot_marker_indices

        support_skin = foot_marker_indices(v0.cpu().numpy(), j0.cpu().numpy(), 7, 10)
    # Native pedal faces the human, aligned with their right foot.
    bin_position = np.array([float(j0[11, 0]), float(j0[11, 1]) - 0.34, 0.0])
    if plan:
        bin_position = np.asarray(plan["bin_position"])
    tree = ET.parse(plan["assets"]["scene"] if plan else model_path("bin_scene"))
    native = tree.getroot().find('worldbody/body[@name="bin"]')
    native.set("pos", " ".join(map(str, bin_position)))
    yaw = plan["bin_yaw_rad"] if plan else np.pi
    native.set("quat", f"{np.cos(yaw / 2)} 0 0 {np.sin(yaw / 2)}")
    tree.write(output / "scene.xml", encoding="unicode")
    m = mujoco.MjModel.from_xml_path(str(output / "scene.xml"))
    d = mujoco.MjData(m)
    pq = int(m.jnt_qposadr[m.joint("pedal_hinge").id])
    lq = int(m.jnt_qposadr[m.joint("lid_hinge").id])
    pedal_geom = m.geom("pedal_geom").id
    pedal_angle = plan["mechanism"]["open_pedal_rad"] if plan else 0.16
    lid_angle = plan["mechanism"]["open_lid_rad"] if plan else 1.0
    d.qpos[pq] = pedal_angle
    d.qpos[lq] = lid_angle
    mujoco.mj_forward(m, d)
    pedal_top = d.geom_xpos[pedal_geom] + d.geom_xmat[pedal_geom].reshape(3, 3) @ np.array(
        [0, 0, m.geom_size[pedal_geom, 2]]
    )
    # The foot target uses its visible skin-to-toe height, not an arbitrary sphere.
    foot_mask = (torch.linalg.vector_norm(v0 - j0[11], dim=-1) < 0.14) & (v0[:, 2] < j0[8, 2])
    sole_height = float(v0[foot_mask, 2].min())
    foot_target = pedal_top + np.array([0, 0.014, float(j0[11, 2]) - sole_height + 0.003])
    if plan:
        # Start at the measured pedal surface; subsequent residual repairs belong
        # to the immutable-base refinement stage, not to this initial solve.
        foot_target = pedal_top + [0, 0, float(j0[11, 2]) - sole_height + 0.003]
    duration = plan["duration_seconds"] if plan else 8
    times = np.linspace(0, duration, max(49, round(duration * 6) + 1))
    n = len(times)
    sample_period = times[1] - times[0]
    jerk_joints = list(BODY_JERK_JOINTS.values())
    press = minimum_jerk_phase(times, 1.85, 2.4) * (1 - minimum_jerk_phase(times, 5.55, 6.0))
    foot_progress = minimum_jerk_phase(times, 1.0, 1.9) * (1 - minimum_jerk_phase(times, 5.8, 6.65))
    toe_goal = np.repeat(j0[11].cpu().numpy()[None], n, axis=0)
    toe_goal += foot_progress[:, None] * (foot_target - toe_goal)
    # Vertical clearance before horizontal movement and during withdrawal.
    toe_goal[:, 2] += 0.105 * (minimum_jerk_phase(times, 0.85, 1.25) - minimum_jerk_phase(times, 1.7, 2.4))
    toe_goal[:, 2] += 0.095 * (minimum_jerk_phase(times, 5.5, 5.9) - minimum_jerk_phase(times, 6.25, 6.8))
    # Depress by following the articulated surface rather than sliding on the floor.
    toe_goal[:, 2] += 0.006 * foot_progress * (1 - press)
    hand_progress = minimum_jerk_phase(times, 2.25, 3.75) * (1 - minimum_jerk_phase(times, 4.65, 5.55))
    hand_target = np.array([bin_position[0], bin_position[1] + 0.042, 0.84])
    if plan:
        from .planning import signals

        press, foot_progress, hand_progress, lift = signals(plan, times)
        # Track the actual hinged pedal surface throughout depression/withdrawal.
        dynamic_target = []
        pedal_tops = []
        for value in press:
            d.qpos[pq], d.qpos[lq] = pedal_angle * value, lid_angle * value
            mujoco.mj_forward(m, d)
            top = d.geom_xpos[pedal_geom] + d.geom_xmat[pedal_geom].reshape(3, 3) @ np.array(
                [0, 0, m.geom_size[pedal_geom, 2]]
            )
            if "video_condition" in plan:
                corners = np.array([
                    [x, y, m.geom_size[pedal_geom, 2]]
                    for x in (-m.geom_size[pedal_geom, 0], m.geom_size[pedal_geom, 0])
                    for y in (-m.geom_size[pedal_geom, 1], m.geom_size[pedal_geom, 1])
                ])
                pedal_tops.append(corners @ d.geom_xmat[pedal_geom].reshape(3, 3).T + d.geom_xpos[pedal_geom])
            dynamic_target.append(top + [0, 0, float(j0[11, 2]) - sole_height + 0.003])
        toe_goal = j0[11].cpu().numpy()[None] + foot_progress[:, None] * (
            np.asarray(dynamic_target) - j0[11].cpu().numpy()[None]
        )
        toe_goal[:, 2] += lift
        bin_rotation = np.array(
            [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
        )
        hand_target = bin_position + bin_rotation @ np.asarray(
            plan["targets"]["paper_release_local_m"]
        )
    relaxed_hand = j0[43].cpu().numpy().copy()
    if plan and plan["intent"]["object"] in CYLINDRICAL_OBJECTS:
        lateral = (j0[2] - j0[1]).cpu().numpy()
        lateral[2] = 0.0
        relaxed_hand += 0.045 * lateral / np.linalg.norm(lateral)
    hand_goal = relaxed_hand + hand_progress[:, None] * (hand_target - relaxed_hand)
    root_goal = translation.repeat(n, 1)
    root_goal[:, 0] += torch.as_tensor(0.025 * foot_progress, device=device)
    root_goal[:, 1] -= torch.as_tensor(0.045 * hand_progress, device=device)
    angles = torch.nn.Parameter(initial.repeat(n, 1, 1))
    tr = torch.nn.Parameter(root_goal.clone())
    toe_goal = torch.tensor(toe_goal, device=device, dtype=torch.float32)
    hand_goal = torch.tensor(hand_goal, device=device, dtype=torch.float32)
    opt = torch.optim.Adam([angles, tr], lr=0.025)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iterations, eta_min=0.0004)
    if plan and "video_condition" in plan:
        from .video_condition import JOINTS, registered_targets

        target_np, weight_np = registered_targets(plan["video_condition"],
                                                  plan["video_registration_joints"], times)
        video_targets = torch.as_tensor(target_np, device=device)
        visibility = torch.as_tensor(weight_np, device=device)
        from .support import mass_center_proxy, support_planes

        # A single-view body estimate can move the pelvis even when no foot
        # observation supports that translation. Keep the relative pose evidence.
        hips = [JOINTS.index(1), JOINTS.index(2)]
        ankles = [JOINTS.index(7), JOINTS.index(8)]
        ungrounded = visibility[:, hips].amin(1) * (1 - visibility[:, ankles].amax(1))
        observed_pelvis = video_targets[:, hips].mean(1)
        hip_displacement = observed_pelvis - j0[[1, 2]].mean(0)
        video_targets = video_targets.clone()
        video_targets[:, :, :2] -= ungrounded[:, None, None] * hip_displacement[:, None, :2]
        right_skin = foot_marker_indices(v0.cpu().numpy(), j0.cpu().numpy(), 8, 11)
        toe_offsets = (toe_goal - j0[11]).cpu().numpy()
        planes = torch.as_tensor(support_planes(
            v0[support_skin].cpu().numpy(), v0[right_skin].cpu().numpy(),
            toe_offsets, lift < 0.003, pedal_tops=np.asarray(pedal_tops),
            on_pedal=(foot_progress > .99),
        ), device=device)
        shoulder_ids = [JOINTS.index(16), JOINTS.index(17)]
        observed_axis = video_targets[:, shoulder_ids].mean(1) - video_targets[:, hips].mean(1)
        axis_weight = ungrounded * visibility[:, shoulder_ids].amin(1)
        # During carry the native hand target follows the observed wrist. As the
        # hand reaches the object's contact target, let the task take precedence.
        wrist = JOINTS.index(21)
        observed_hand = video_targets[:, wrist] + (j0[43] - j0[21])
        carry_weight = visibility[:, wrist] * torch.as_tensor(
            1 - hand_progress, device=device, dtype=visibility.dtype
        )
        hand_goal = torch.lerp(hand_goal, observed_hand, carry_weight[:, None])
    for step in range(iterations):
        pred = body(angles, tr)
        j, v = pred.Jtr, pred.v
        toe_offset = j0[8] - j0[11]
        feet = (j[:, 11] - toe_goal).square().mean() + (
            j[:, 8] - toe_goal - toe_offset
        ).square().mean()
        support = (j[:, [7, 10]] - j0[[7, 10]]).square().mean()
        hand = (j[:, 43] - hand_goal).square().mean()
        relaxed_left = (j[:, [18, 20]] - j0[[18, 20]] - (tr - translation)[:, None]).square().mean()
        torso = (j[:, 12] - j[:, 0]) - (j0[12] - j0[0])
        floor = torch.relu(-v[:, :, 2]).amax(-1).square().mean()
        smooth = (angles[2:] - 2 * angles[1:-1] + angles[:-2]).square().mean()
        loss = (
            6000 * (feet + support)
            + 3000 * hand
            + 800 * relaxed_left
            + 1500 * torso.square().mean()
        )
        loss += (
            50 * (angles - initial).square().mean()
            + 300 * (tr - root_goal).square().mean()
            + 100 * smooth
            + 20000 * floor
        )
        if plan:
            # Joint targets alone can leave a straight support leg's skin above
            # the floor. Solve the visible support surface jointly with the root
            # rather than trying to extend an already straight leg afterwards.
            loss += 300000 * v[:, support_skin, 2].amin(-1).square().mean()
            jerk = trajectory_jerk(j[:, jerk_joints], sample_period)
            loss += BODY_JERK_WEIGHT * jerk.square().sum(-1).mean()
        if plan and "video_condition" in plan:
            fitted = j[:, JOINTS].clone()
            pelvis_delta = j[:, [1, 2]].mean(1) - j0[[1, 2]].mean(0)
            fitted[:, :, :2] -= ungrounded[:, None, None] * pelvis_delta[:, None, :2]
            distance = (fitted - video_targets).square().sum(-1)
            axis = j[:, [16, 17]].mean(1) - j[:, [1, 2]].mean(1)
            loss += 4000 * (axis_weight * (axis - observed_axis).square().sum(1)).mean()
            center = mass_center_proxy(j)[:, :2]
            outside = (planes[:, :, :2] * center[:, None]).sum(-1) + planes[:, :, 2]
            loss += 20000 * (ungrounded * outside.amax(1).relu().square()).mean()
            loss += 1800 * (visibility * distance).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        scheduler.step()
        if step % 50 == 0 or step == iterations - 1:
            print(
                json.dumps(
                    {
                        "iteration": step,
                        "loss": float(loss),
                        "foot_rms_m": float(feet.sqrt()),
                        "hand_rms_m": float(hand.sqrt()),
                    }
                ),
                flush=True,
            )
    fps = 30
    t = np.arange(round(duration * fps) + 1) / fps
    aa = torch.as_tensor(
        CubicSpline(times, angles.detach().cpu().numpy(), axis=0)(t),
        device=device,
        dtype=torch.float32,
    )
    trans = torch.as_tensor(
        CubicSpline(times, tr.detach().cpu().numpy(), axis=0)(t),
        device=device,
        dtype=torch.float32,
    )
    # Explicit hand animation: grasp before release, open fingers at release.
    hand_pose = np.zeros((len(t), 30, 3), dtype=np.float32)
    grasp = 1 - minimum_jerk_phase(t, 4.0, 4.2)
    for finger in range(4):
        hand_pose[:, 15 + finger * 3 : 18 + finger * 3, 2] = -0.65 * grasp[:, None]
    hand_pose[:, 27:30, 1] = 0.3 * grasp[:, None]
    vertices, joints = [], []
    with torch.no_grad():
        for a in range(0, len(t), 48):
            out = body(
                aa[a : a + 48],
                trans[a : a + 48],
                torch.tensor(hand_pose[a : a + 48].reshape(-1, 90), device=device),
            )
            vertices.append(out.v.cpu().numpy())
            joints.append(out.Jtr.cpu().numpy())
    vertices, joints = np.concatenate(vertices), np.concatenate(joints)
    # Correct tiny numerical ground drift without hiding it in camera placement.
    floor_shift = np.maximum(0, -vertices[:, :, 2].min(1))
    vertices[:, :, 2] += floor_shift[:, None]
    joints[:, :, 2] += floor_shift[:, None]
    trans[:, 2] += torch.as_tensor(floor_shift, device=device)
    geom = np.load(
        plan["assets"]["geometry"] if plan else model_path("bin_scene").with_name("geometry.npz")
    )
    paper_v, paper_f = geom["paper_vertices"], geom["paper_faces"]
    paper_r = np.linalg.norm(paper_v, axis=1).max()
    release_seconds = plan["release_seconds"] if plan else 4.15
    release = int(np.searchsorted(t, release_seconds))
    carried = joints[:, 43].copy() + [0, -0.005, -0.025]
    release_pos = carried[release].copy()
    objects, states = [], []
    colors = []
    faces = None
    # Articulated prop motion is explicitly planned; the falling paper is ballistic.
    for frame, seconds in enumerate(t):
        p = float(minimum_jerk_phase(seconds, 1.85, 2.4) * (1 - minimum_jerk_phase(seconds, 5.55, 6.0)))
        if plan:
            p = float(signals(plan, seconds)[0])
        d.qpos[pq], d.qpos[lq] = pedal_angle * p, lid_angle * p
        mujoco.mj_forward(m, d)
        pieces = []
        current_colors = []
        for name, rgba in [
            ("bin", [61, 133, 91, 255]),
            ("lid", [206, 212, 190, 255]),
            ("pedal", [70, 74, 76, 255]),
        ]:
            body_id = m.body(name).id
            for g in np.flatnonzero(m.geom_bodyid == body_id):
                if m.geom_rgba[g, 3] <= 0:
                    continue
                mesh = geometry_mesh(m, d, g)
                pieces.append(mesh)
                current_colors.extend([rgba] * len(mesh.faces))
        center = carried[frame].copy()
        if frame >= release:
            dt = seconds - t[release]
            center = release_pos.copy()
            center[2] = max(0.0133 + paper_r, release_pos[2] - 4.905 * dt * dt)
        paper = trimesh.Trimesh(paper_v + center, paper_f, process=False)
        pieces.append(paper)
        object_kind = plan["intent"]["object"] if plan else "paper"
        if object_kind == "can":
            sidewall = (np.abs(paper.face_normals[:, 2]) < 0.55) & (np.abs(paper_v[paper_f].mean(1)[:, 2]) < .052)
            current_colors.extend(
                [207, 28, 36, 255] if is_wall else [190, 194, 198, 255] for is_wall in sidewall
            )
        elif object_kind == "bottle":
            height = paper_v[paper_f].mean(1)[:, 2]
            current_colors.extend([
                [210, 26, 33, 255] if -.03 <= z <= .017
                else [235, 37, 38, 255] if z >= .060
                else [99, 52, 29, 255]
                for z in height
            ])
        else:
            current_colors.extend([[247, 245, 234, 255]] * len(paper_f))
        combined = trimesh.util.concatenate(pieces)
        objects.append(np.asarray(combined.vertices))
        states.append([d.qpos[pq], d.qpos[lq], *center])
        if faces is None:
            faces, colors = combined.faces, current_colors
    np.savez_compressed(
        output / "motion.npz",
        human_vertices=vertices,
        human_joints=joints,
        human_faces=bm.f.cpu().numpy(),
        object_vertices=np.asarray(objects),
        object_faces=faces,
        object_face_colors=np.asarray(colors, dtype=np.uint8),
        fps=fps,
        floor_height=0.0,
        camera_direction=np.array([-1.25, 0.6, 0.45]),
        mode_label="SMPL-X reference animation | Foot pedal -> lid opens -> deposit item -> lid closes",
    )
    np.savez_compressed(
        output / "smplx_motion.npz",
        local_axis_angle=aa.cpu().numpy(),
        transl=trans.cpu().numpy(),
        hand_axis_angle=hand_pose,
        betas=beta.cpu().numpy(),
        gender=gender,
        fps=fps,
    )
    np.savez_compressed(
        output / "object_states.npz",
        states=np.array(states),
        release_frame=release,
        fps=fps,
    )
    report = {
        "method": "explicit SMPL-X pose optimization and articulated asset reference animation",
        "duration_seconds": duration,
        "release_frame": release,
        "dynamic_human_policy": False,
        "paper_motion": "planned ballistic fall with bin-floor stop; not a collision simulation",
        "finger_motion": "procedural grasp and release",
        "source_initial_pose": str(source),
        "max_ground_correction_m": float(floor_shift.max()),
        "bin_position": bin_position.tolist(),
        "bin_yaw_rad": yaw,
        "task_plan": str(Path(task_plan).resolve()) if task_plan else None,
        "cartesian_jerk_weight": BODY_JERK_WEIGHT if plan else 0.0,
    }
    (output / "generation.json").write_text(json.dumps(report, indent=2) + "\n")
    from .render import render

    if render_output:
        render(output / "motion.npz", output / "animation.mp4")
    print(json.dumps(report), flush=True)
