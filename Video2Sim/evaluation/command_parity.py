"""Replay a registered WholeBody command bundle using YanLing's motor controllers."""

import argparse
import json
from pathlib import Path

import numpy as np

from Text2Video.artifacts import index_run, task_run

from ..artifacts import sha256
from ..contracts import write_json
from ..replay import render
from ..runtime import prepare_graphics
from ..simulation.contact_audit import ContactAudit
from ..simulation.g1 import CONTROL_HZ, JOINT_NAMES, MotorReplay, Sonic
from ..simulation.o6 import PositionControl


def replay_commands(
    model, policy, servo, initial, times, fingers, events, *, human=None, clearance=None, g1=None
):
    import mujoco

    reference = g1 if g1 is not None else np.broadcast_to(initial, (len(times), model.nq))
    controller = MotorReplay(
        model, policy, reference, times, servo, human=human, clearance=clearance
    )
    audit = ContactAudit(model, events, len(times))
    data = mujoco.MjData(model)
    data.qpos[:] = initial
    mujoco.mj_forward(model, data)
    model.opt.timestep = 1 / (10 * CONTROL_HZ)
    speed = np.array(
        [
            1.36 if n.endswith("cmc_yaw") else 0.66 if n.endswith("cmc_pitch") else 1.3
            for n in servo.names
        ]
    )
    finger = initial[servo.addresses].copy()
    target = initial.copy()
    poses = [initial.copy()]
    fall = None
    pelvis = model.body("pelvis").id
    audit.sample(data, 0)
    for frame in range(len(times) - 1):
        finger += np.clip(fingers[frame] - finger, -speed / CONTROL_HZ, speed / CONTROL_HZ)
        target[servo.addresses] = finger
        for _ in range(10):
            controller.apply(data)
            servo.apply(data, target)
            mujoco.mj_step(model, data)
            audit.sample(data, frame + 1)
        if not np.isfinite(data.qpos).all():
            raise FloatingPointError("Nonfinite G1 simulation state")
        poses.append(data.qpos.copy())
        if data.xpos[pelvis, 2] < 0.52 or data.xmat[pelvis, 8] < 0.75:
            fall = frame + 1
            break
    poses = np.asarray(poses)
    mechanisms = {}
    for joint in range(model.njnt):
        if (
            model.body_rootid[model.jnt_bodyid[joint]] != pelvis
            and model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE
        ):
            address = model.jnt_qposadr[joint]
            mechanisms[model.joint(joint).name] = float(
                abs(poses[:, address] - initial[address]).max()
            )
    return poses, {
        "fall_frame": fall,
        "contacts": audit.report(),
        "mechanism_excursions_rad": mechanisms,
    }


def evaluate(video, bundle, results, config):
    prepare_graphics()
    import mujoco

    bundle = Path(bundle)
    provenance = json.loads((bundle / "inputs.json").read_text())
    if sha256(video) != provenance["video_sha256"]:
        raise ValueError("Source video does not match the registered command bundle")
    summary = json.loads((bundle / "report.json").read_text())
    selected = summary["selected_attempt"]
    attempt = (bundle / selected).resolve()
    if attempt.parent != bundle.resolve():
        raise ValueError("Invalid selected attempt")
    events = json.loads((attempt / "interaction_plan.json").read_text())["point_constraints"]
    scene = bundle / "scene.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    settings = json.loads(Path(config).read_text())["replay"]["actuation"]
    root = Path(__file__).resolve().parents[2]
    policy = Sonic(root / settings["sonic_dir"])
    servo = PositionControl(model, settings["o6"])
    trajectory = bundle / "motor_rollout.npz"
    with np.load(trajectory, allow_pickle=False) as obs:
        if float(obs["fps"]) != CONTROL_HZ:
            raise ValueError("The registered commands must use the SONIC control frequency")
        initial = obs["qpos"][0].copy()
        human = {key: obs["smpl_" + key] for key in ("joints", "orientation", "wrists")}
        names = [n for n in obs["motor_names"].tolist() if "_o6_" in n]
        fingers = obs["o6_reference"][:, [names.index(n) for n in servo.names]]
        frames = np.arange(len(fingers))
        times = frames / CONTROL_HZ
        clearance = np.zeros((len(times), len(JOINT_NAMES)))
        strength = float(obs["swing_strength"])
        if strength:
            side = str(obs["swing_side"])
            landing = int(obs["swing_landing_frame"])
            ramp = np.sin(np.clip((frames - landing + 20) / 20, 0, 1) * np.pi / 2) ** 2
            tail = np.clip((landing + 11 - frames) / 11, 0, 1)
            ids = [
                JOINT_NAMES.index(f"{side}_{j}_joint") for j in ("hip_pitch", "knee", "ankle_pitch")
            ]
            clearance[:, ids] = (
                (ramp * tail**2 * (3 - 2 * tail))[:, None]
                * strength
                * np.array([-0.36, 0.68, -0.32])
            )
    if any(len(stream) != len(times) for stream in human.values()):
        raise ValueError("Human commands and O6 commands have different lengths")
    _, work, public = task_run(
        results, Path(video).stem, "video-to-sim", "search", "registered-command-parity"
    )
    synthesis, first = replay_commands(
        model, policy, servo, initial, times, fingers, events, human=human, clearance=clearance
    )
    reports = {"synthesis": first}
    traces = {"synthesis": synthesis}
    if first["fall_frame"] is None:
        independent, second = replay_commands(
            model,
            policy,
            servo,
            initial,
            times,
            synthesis[:, servo.addresses],
            events,
            g1=synthesis,
        )
        traces["independent"] = independent
        reports["independent"] = second
    for role, trace in traces.items():
        np.savez_compressed(work / (role + ".npz"), qpos=trace, time_s=times[: len(trace)])
        render(
            model,
            trace,
            times[: len(trace)],
            public / (role + ".mp4"),
            640,
            480,
            mode=role + " | registered commands",
        )
    record = {
        "status": "diagnostic",
        "method": "registered_scene_and_adjusted_human_commands",
        "source_video": str(Path(video).resolve()),
        "source_sha256": provenance["video_sha256"],
        "scene_sha256": sha256(scene),
        "commands_sha256": sha256(trajectory),
        "passes": reports,
    }
    write_json(public / "result.json", record)
    index_run(work, public, "diagnostic")
    return public


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).resolve().parents[2] / "config/video2sim.json"
    )
    print(evaluate(**vars(parser.parse_args())))
