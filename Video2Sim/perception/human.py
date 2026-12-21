"""Normalize network or structured motion without re-estimating known fingers."""

import numpy as np

from ..adapters.interaction import InteractionAnimation
from ..contracts import validate_motion


def reconstruct(bundle, times, config, resources, output, chord_inputs=None):
    if bundle.route == "interaction":
        result = InteractionAnimation.human_motion(bundle.motion)
        if abs(result["time_s"][-1] - times[-1]) > 0.1:
            raise ValueError("Structured motion and published video duration disagree")
    else:
        from .body import observe as body
        from .chord_runtime import execute
        from .hands import BACKEND
        from .hands import observe as hands

        pose, joints, _ = body(
            bundle.video, resources["body"], output / "body", config["perception"]["static_camera"]
        )
        files, runtime = chord_inputs
        if files is None:
            files = execute(runtime, bundle.video, output / "chord")
        hand, valid, hand_betas = hands(
            files,
            joints,
            resources["mano"] / "MANO_RIGHT.pkl",
            output / "hands",
        )
        from .hand_recovery import recover

        recovered = recover(bundle.video, runtime, output / "hands", hand, valid, hand_betas)
        beta = pose["betas"]
        if beta.ndim == 2:
            if not np.allclose(beta, beta[0], atol=1e-4):
                raise ValueError(
                    "Per-frame identity is incompatible with one robot shape correspondence"
                )
            beta = beta[0]
        result = {
            "time_s": times,
            "translation": pose["transl"],
            "root_axis_angle": pose["global_orient"],
            "body_axis_angle": pose["body_pose"],
            "hand_axis_angle": hand,
            "hand_betas": hand_betas,
            "hand_shape_provenance": "dynhamr_or_local_hamer_shape"
            if recovered
            else "dynhamr_mano_shape",
            "hand_model": "chord_mano",
            "hand_observed": valid,
            "betas": beta,
            "gender": "neutral",
            "up_axis": "y",
            "hand_provenance": BACKEND + ("+local_hamer" if recovered else ""),
        }
    from .timeline import uniform_motion

    if bundle.route != "interaction":
        from .stabilize import stabilize

        np.savez_compressed(output / "human_motion_raw.npz", **result)
        result = uniform_motion(result)
        settings = config["perception"].get("smoothing", {})
        if settings.get("enabled", True):
            result = stabilize(result, settings)
    validate_motion(result)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "human_motion.npz", **result)
    return result


def joints_z_up(motion, smplx_dir):
    import smplx
    import torch

    model = smplx.SMPLX(
        str(smplx_dir),
        gender=str(motion["gender"]),
        ext="npz",
        use_pca=False,
        flat_hand_mean=True,
        num_betas=len(motion["betas"]),
    )
    result = []
    for lo in range(0, len(motion["time_s"]), 64):
        hi = min(lo + 64, len(motion["time_s"]))
        zeros = torch.zeros((hi - lo, 3), dtype=torch.float32)

        def tensor(key, lo=lo, hi=hi):
            return torch.as_tensor(motion[key][lo:hi], dtype=torch.float32)

        with torch.inference_mode():
            out = model(
                global_orient=tensor("root_axis_angle"),
                body_pose=tensor("body_axis_angle"),
                jaw_pose=zeros,
                leye_pose=zeros,
                reye_pose=zeros,
                expression=torch.zeros((hi - lo, 10)),
                transl=tensor("translation"),
                betas=torch.as_tensor(motion["betas"][None], dtype=torch.float32),
                left_hand_pose=tensor("hand_axis_angle")[:, 0],
                right_hand_pose=tensor("hand_axis_angle")[:, 1],
            )
        result.append(out.joints[:, :55].numpy())
    points = np.concatenate(result)
    if str(motion["up_axis"]) == "y":
        # UMR's SMPL-X frame conversion: +X remains +X, +Y becomes +Z.
        from wholebody_umr.smpl_surface_retarget_common import source_points_to_retarget_frame

        points = source_points_to_retarget_frame(points, "smplx", "y")
    return points
