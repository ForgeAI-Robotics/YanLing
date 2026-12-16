"""Solve a mesh grasp for the current task using HOIfHLI."""

import json
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation

from ..settings import ROOT
from .language import CYLINDRICAL_OBJECTS
from .runtime import load_runtime, prepare


def global_rotations(angles, parents):
    local = (
        Rotation.from_rotvec(angles.reshape(-1, 3)).as_matrix().reshape(*angles.shape[:-1], 3, 3)
    )
    result = local.copy()
    for j in range(1, len(parents)):
        result[:, j] = result[:, parents[j]] @ local[:, j]
    return result


def optimize(
    source,
    output,
    geometry_path,
    iterations=5000,
    candidates=4,
    seed=1,
    distance_weight=100,
    proposal_file=None,
):
    source, output = Path(source).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    runtime = prepare()
    load_runtime(runtime)
    import grasp_generation.gen_grasp as grasp
    import smplx

    grasp.__file__ = str(runtime / "grasp_generation/gen_grasp.py")

    # Respect this reference person's actual shape. The upstream beta= keyword is
    # ignored by SMPL-X; its accepted name is betas=, with num_betas=16.
    original_hand = grasp.HandModel
    params = np.load(source / "smplx_motion.npz")
    gender = str(params["gender"])
    beta = np.array(params["betas"]).reshape(1, -1)

    class ShapeConsistentHand(original_hand):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.beta = torch.tensor(beta, dtype=torch.float32, device=self.device)
            self.sbj_m = smplx.create(
                model_path=str(runtime / "data/smpl_all_models"),
                model_type="smplx",
                gender=gender,
                batch_size=kwargs["batch_size"],
                flat_hand_mean=True,
                use_pca=False,
                num_betas=16,
            ).to(self.device)
            original_forward = self.sbj_m.forward

            def forward(*a, **kw):
                if "beta" in kw:
                    kw["betas"] = kw.pop("beta")
                return original_forward(*a, **kw)

            self.sbj_m.forward = forward

    grasp.HandModel = ShapeConsistentHand
    geometry = np.load(geometry_path)
    mesh = trimesh.Trimesh(geometry["paper_vertices"], geometry["paper_faces"], process=False)
    mesh.fix_normals()
    proxy = mesh.convex_hull
    # A uniquely named task object leaves the author's demo meshes untouched.
    proxy.export(runtime / "grasp_generation/objects/reference_paper_closed.obj")
    initial = np.load(source / "motion.npz")
    objects = np.load(source / "object_states.npz")
    parents = np.load(runtime / "data/smpl_all_models/smpl_parents_22.npy")
    global_rotation = global_rotations(params["local_axis_angle"], parents)
    wrist = initial["human_joints"][0, 21]
    paper = objects["states"][0, 2:5]
    from .grasp_quality import bottle_body_band, o6_flexion_coupling, refine_enclosure

    hand = ShapeConsistentHand(
        mano_root=str(runtime / "grasp_generation/mano"),
        contact_indices_path=str(runtime / "grasp_generation/mano/contact_indices.json"),
        pose_distrib_path=str(runtime / "grasp_generation/mano/pose_distrib.pt"),
        device="cuda",
        batch_size=1,
        left_hand=False,
    )
    cylindrical = "object_kind" in geometry and str(geometry["object_kind"]) in CYLINDRICAL_OBJECTS
    body_band = bottle_body_band(mesh.vertices) if cylindrical else None
    robot_xml = ROOT / json.loads((ROOT / "config/video2sim.json").read_text())["robot"]
    coupling = o6_flexion_coupling(robot_xml) if cylindrical else None
    if cylindrical:
        from .parallel_grasp import fit_parallel_grasp

        refined, enclosure = fit_parallel_grasp(
            hand, proxy, body_band, coupling, global_rotation[0, 21],
        )
        refinement_reports = [enclosure]
        for flexion, distal, pip, thumb in (
            (.85, 1.90, .72, .78), (.90, 2.20, .71, .78), (.98, 2.35, .59, .78),
            (.72, 3.30, .78, .78), (.82, 3.00, .75, 1.), (.98, 2.35, .59, 1.),
            ((.79, .78, .70, .75), 3.40, .77, .78),
        ):
            if enclosure["accepted"]:
                break
            alternate, candidate = fit_parallel_grasp(
                hand, proxy, body_band, coupling, global_rotation[0, 21],
                axial_search=True, mcp=flexion, distal_scale=distal, pip_fraction=pip, thumb_factor=thumb,
            )
            refinement_reports.append(candidate)
            priority = (not candidate["accepted"], -candidate["palm_wrap"]["opposed_long_finger_count"],
                        candidate["objective"])
            incumbent = (not enclosure["accepted"], -enclosure["palm_wrap"]["opposed_long_finger_count"],
                         enclosure["objective"])
            if priority < incumbent:
                refined, enclosure = alternate, candidate
        best = enclosure["selected_pose_seed"]
        accepted, entries = [], []
    else:
        # Route this experiment's files to a distinct name under the author's grasp workspace.
        workspace = f"reference_paper_seed_{seed:02d}"
        if proposal_file is None:
            grasp.run_grasp(
                lefthand=False,
                seed=seed,
                name=workspace,
                wrist_init_pose={
                    "wrist_pos": torch.tensor(wrist - paper, dtype=torch.float32, device="cuda"),
                    "wrist_rot": torch.tensor(
                        global_rotation[0, 21], dtype=torch.float32, device="cuda"
                    ),
                },
                object_code_list=["reference_paper_closed"],
                batch_size=candidates,
                n_iter=iterations,
                w_dis=distance_weight,
                no_fc=False,
            )
            # The author returns candidate zero when none pass, even if another candidate
            # has lower error. Preserve all candidates and make fallback selection explicit.
            data_path = (
                runtime / f"grasp_generation/experiments/{workspace}/results/reference_paper_closed.npy"
            )
            entries = np.load(data_path, allow_pickle=True)
        else:
            entries = np.load(proposal_file, allow_pickle=True)
        accepted = [
            i
            for i, e in enumerate(entries)
            if e["E_fc"] < 0.3 and e["E_dis"] < 0.005 and e["E_pen"] < 0.001
        ]
        geometric_proposals = [
            i for i, e in enumerate(entries) if e["E_fc"] < 0.3 and e["E_pen"] < 0.001
        ]
        if accepted:
            best = min(accepted, key=lambda i: entries[i]["energy"])
        elif geometric_proposals:
            best = min(geometric_proposals, key=lambda i: entries[i]["E_dis"])
        else:
            best = min(range(len(entries)), key=lambda i: entries[i]["energy"])
        pose = entries[best]["qpos"]
        values = np.r_[pose["trans"], pose["rot"], np.asarray(pose["thetas"]).reshape(-1)]
        refined, enclosure = refine_enclosure(hand, values, proxy)
        refinement_reports = [{"candidate": best, "accepted": enclosure["accepted"],
                               "objective": enclosure["objective"]}]
    chosen = {"trans": refined[:3], "rot": refined[3:6], "thetas": refined[6:]}
    wp = np.asarray(chosen["trans"], dtype=np.float32)[None]
    wr = Rotation.from_rotvec(chosen["rot"]).as_matrix().astype(np.float32)[None]
    from pytorch3d import transforms

    aa = torch.tensor(chosen["thetas"], dtype=torch.float32).reshape(1, 15, 3)
    fr = (
        transforms.matrix_to_rotation_6d(transforms.axis_angle_to_matrix(aa)).reshape(1, 90).numpy()
    )
    np.savez_compressed(output / "collision_proxy.npz", vertices=proxy.vertices, faces=proxy.faces)
    np.savez_compressed(
        output / "grasp.npz",
        wrist_position_in_object=wp,
        wrist_rotation_in_object=wr,
        finger_local_rotation_6d=fr,
        betas=beta,
        gender=gender,
    )
    report = {
        "method": enclosure["method"],
        "body_source": str(source),
        "iterations": enclosure.get("iterations"),
        "seed": seed,
        "distance_weight": distance_weight,
        "candidates": candidates,
        "body_generated_by_this_model": False,
        "shape_keyword_fix": "beta -> betas; 16 coefficients",
        "paper_vertices": len(mesh.vertices),
        "paper_watertight": bool(mesh.is_watertight),
        "grasp_proxy": "closed convex envelope of the original visual mesh",
        "grasp_proxy_watertight": bool(proxy.is_watertight),
        "selected_candidate": best,
        "enclosure": enclosure,
        "bottle_body_band": {"axis": body_band[0].tolist(), "limits_m": list(body_band[1:])}
        if body_band else None,
        "o6_closure_prior": {"robot_xml": str(robot_xml), "distal_to_mcp": coupling}
        if cylindrical else None,
        "refinement_candidates": refinement_reports,
        "proposal_file": str(proposal_file) if proposal_file else None,
        "author_grasp_thresholds_passed": None if cylindrical else bool(accepted),
        "candidates_metrics": [
            {k: e[k] for k in ["energy", "E_fc", "E_dis", "E_pen", "E_prior", "E_spen"]}
            for e in entries
        ],
        "grasp_results": None if cylindrical else (
            str(Path(proposal_file).parent) if proposal_file
            else str(runtime / f"grasp_generation/experiments/{workspace}/results")
        ),
        "author_metrics_apply_to": "Unrefined proposal only; refined grasp assessed geometrically",
    }
    (output / "grasp_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
