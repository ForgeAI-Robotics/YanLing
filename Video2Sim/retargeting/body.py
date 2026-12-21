"""Surface correspondence and full-body solve through UMR library primitives.

YanLing owns schemas, resource keys, orchestration and artifacts. No upstream
or WholeBody demo/workflow entry point is invoked.
"""

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from ..contracts import write_json
from .human_prior import human_skeleton, refine


def retarget(motion, resources, robot_xml, settings, output, cache, *, replay=None):
    import mujoco
    import torch
    from wholebody_umr import humanoid_retarget_config as configuration
    from wholebody_umr import humanoid_retarget_pipeline as surface
    from wholebody_umr import retarget_smpl_to_humanoid_surface_vector as solver
    from wholebody_umr import train_correspondence_template_residual_ae as network

    output.mkdir(parents=True, exist_ok=True)
    n = len(motion["time_s"])
    intervals = np.diff(motion["time_s"])
    if not np.allclose(intervals, np.median(intervals), atol=1e-4):
        raise ValueError("UMR requires a uniform motion timeline; resample the input explicitly")
    poses = np.zeros((n, 165), np.float32)
    poses[:, :3] = motion["root_axis_angle"]
    poses[:, 3:66] = motion["body_axis_angle"]
    poses[:, 75:] = motion["hand_axis_angle"].reshape(n, 90)
    source = output / "surface_input.npz"
    np.savez_compressed(
        source,
        poses=poses,
        trans=motion["translation"],
        betas=motion["betas"],
        gender=motion["gender"],
        fps=1 / np.median(intervals),
        output_up=motion["up_axis"],
    )
    backend = Path(surface.__file__).parent
    provenance = json.loads((backend / "source_manifest.json").read_text())
    robot = mujoco.MjModel.from_xml_path(str(robot_xml))
    asset_root = ET.parse(robot_xml).getroot()
    mesh_hashes = {
        node.get("name", node.get("file")): hashlib.sha256(
            (Path(robot_xml).parent / node.get("file")).read_bytes()
        ).hexdigest()
        for node in asset_root.findall("asset/mesh[@file]")
    }
    identity = {
        "mesh_hashes": mesh_hashes,
        "robot": hashlib.sha256(Path(robot_xml).read_bytes()).hexdigest(),
        "betas": motion["betas"].tolist(),
        "gender": str(motion["gender"]),
        "backend": provenance["revision"],
        "settings": settings,
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    model_cache = cache / key
    model_cache.mkdir(parents=True, exist_ok=True)
    write_json(model_cache / "identity.json", identity)
    cfg = json.loads((backend / "humanoid_retarget_defaults.json").read_text())
    cfg["smplx_model_dir"] = str(resources["smplx"])
    cfg["smpl_template"].update(source="motion", use_betas=True, use_gender=True)
    cfg["robot"].update(
        name="yanling_g1_o6",
        xml=str(robot_xml),
        point_cloud_center="body:waist_yaw_link",
        xml_policy={"add_freejoint_root": False},
        tpose_qpos={
            f"{s}_{j}": float(np.pi / 2) if s == "left" or j == "elbow_joint" else float(-np.pi / 2)
            for s in ("left", "right")
            for j in ("shoulder_roll_joint", "elbow_joint")
        },
        joint_limits={
            robot.joint(j).name: [0.0, 0.0]
            for j in range(robot.njnt)
            if "_o6_" in robot.joint(j).name
        },
    )
    cfg["motion"].update(
        data=str(source), seq_key=source.stem, start=0, end=-1, stride=1, max_frames=0
    )
    cfg["correspondence"]["dataset"].update(
        out=str(model_cache / "surface_dataset.npz"),
        smpl_models=[
            {"type": "smplx", "dir": str(resources["smplx"]), "genders": [str(motion["gender"])]}
        ],
    )
    cfg["correspondence"]["train"].update(
        out_dir=str(model_cache / "correspondence"),
        device="cuda",
        epochs=settings["correspondence_epochs"],
    )
    cfg["view"]["enabled"] = False
    cfg["retarget"].update(
        source_ground_align="global_foot_joint", smplx_batch_size=32, smplx_batch_size_max=32
    )
    config_path = output / "surface_config.json"
    frozen = resources.get("frozen_correspondence")
    if frozen:
        cfg["robot"]["name"] = frozen["robot_name"]
        cfg["correspondence"]["slots"] = str(frozen["path"])
    write_json(config_path, cfg)
    cfg = configuration.load_config(config_path)
    slots = surface.slots_out(cfg)
    if frozen and not surface.correspondence_slots_compatible(slots, cfg):
        raise ValueError("Incompatible frozen surface template. Training is disabled.")
    if not frozen:
        dataset = surface.build_correspondence_dataset(cfg)
    if not frozen and (
        not slots.exists() or not surface.correspondence_slots_compatible(slots, cfg)
    ):
        opts = dict(cfg["correspondence"]["train"])
        opts.update(
            data=dataset,
            out_dir=model_cache / "correspondence",
            template_name=surface.smpl_template_config(cfg)["name"],
            num_points=cfg["correspondence"]["dataset"]["num_points"],
        )
        with torch.autocast("cuda", enabled=False):
            network.run(network.parse_args(configuration.list_of_args(opts)))
    raw = output / "surface_output.npz"
    with torch.autocast("cuda", enabled=False):
        solver.run(
            solver.parse_args(["--config", str(config_path), "--slots", str(slots), "--out", str(raw)])
        )
    with np.load(raw, allow_pickle=True) as data:
        result = {k: data[k] for k in data.files if data[k].dtype != object}
    q = np.asarray(result["qpos"])
    if q.shape != (n, robot.nq) or not np.isfinite(q).all():
        raise ValueError("Surface solve produced an invalid robot timeline")
    template = resources["smplx"] / f"SMPLX_{str(motion['gender']).upper()}.npz"
    human = human_skeleton(source, template)
    result["qpos"], prior = refine(robot, q, human, float(result["fps"][0]), replay=replay)
    result["time_s"] = motion["time_s"]
    result["robot_joint_names"] = np.array([robot.joint(i).name for i in range(robot.njnt)])
    write_json(
        output / "provenance.json",
        {
            "backend": provenance,
            "human_prior": prior,
            "cache_key": key,
            "frozen_slots_sha256": hashlib.sha256(slots.read_bytes()).hexdigest()
            if frozen
            else None,
            "robot": str(robot_xml),
            "body_method": "UMR surface correspondence + constrained solve + temporal filter",
        },
    )
    np.savez_compressed(output / "robot_body.npz", **result)
    return result
