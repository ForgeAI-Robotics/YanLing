"""Owned preprocessing/inference schedule around the installed GVHMR network."""

import numpy as np


def image_tracks(video, output):
    """Extract image observations independently of 3D camera estimation."""
    import torch
    from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
    from hmr4d.utils.preproc import Tracker, VitPoseExtractor

    output.mkdir(parents=True, exist_ok=True)
    detector = Tracker()
    boxes = get_bbx_xys_from_xyxy(detector.get_one_track(str(video)).float(), base_enlarge=1.2)
    del detector
    torch.save(boxes.cpu(), output / "person_boxes.pt")
    detector = VitPoseExtractor()
    keypoints = detector.extract(str(video), boxes)
    del detector
    torch.save(keypoints.cpu(), output / "image_joints.pt")
    return boxes, keypoints


def observe(video, checkpoint, output, static_camera=False):
    import torch
    from hmr4d.model.gvhmr.pipeline.gvhmr_pipeline import Pipeline
    from hmr4d.utils.geo.hmr_cam import estimate_K, normalize_kp2d
    from hmr4d.utils.geo_transform import compute_cam_angvel
    from hmr4d.utils.preproc import Extractor, SimpleVO
    from hmr4d.utils.video_io_utils import get_video_lwh
    from omegaconf import OmegaConf

    n, width, height = get_video_lwh(str(video))
    boxes, keypoints = image_tracks(video, output)
    encoder = Extractor()
    features = encoder.extract_video_features(str(video), boxes)
    del encoder
    torch.save(features.cpu(), output / "image_features.pt")
    camera = torch.eye(3).repeat(n, 1, 1)
    if not static_camera:
        camera = torch.as_tensor(
            SimpleVO(str(video), scale=0.5, step=8, method="sift", f_mm=None).compute()[:, :3, :3]
        )
    intrinsics = estimate_K(width, height).repeat(n, 1, 1)
    settings = OmegaConf.create(
        {
            "normalize_cam_angvel": True,
            "weights": None,
            "static_conf": None,
            "endecoder_opt": {
                "_target_": "hmr4d.model.gvhmr.utils.endecoder.EnDecoder",
                "stats_name": "MM_V1_AMASS_LOCAL_BEDLAM_CAM",
            },
        }
    )
    network = Pipeline(
        settings, {"_target_": "hmr4d.network.gvhmr.relative_transformer.NetworkEncoderRoPE"}
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    network.load_state_dict(
        {k.removeprefix("pipeline."): v for k, v in state.items() if k.startswith("pipeline.")},
        strict=True,
    )
    network.eval().cuda()
    inputs = {
        "length": torch.tensor([n]),
        "obs": normalize_kp2d(keypoints, boxes)[None],
        "bbx_xys": boxes[None],
        "K_fullimg": intrinsics[None],
        "cam_angvel": compute_cam_angvel(camera)[None],
        "f_imgseq": features[None],
    }
    with torch.inference_mode():
        prediction = network.forward(
            {k: v.cuda() for k, v in inputs.items()},
            train=False,
            postproc=True,
            static_cam=static_camera,
        )
    global_pose = {
        k: v[0].detach().cpu().numpy() for k, v in prediction["pred_smpl_params_global"].items()
    }
    camera_pose = {
        k: v[0].detach().cpu().numpy() for k, v in prediction["pred_smpl_params_incam"].items()
    }
    np.savez_compressed(output / "global_pose.npz", **global_pose)
    np.savez_compressed(
        output / "camera_pose.npz",
        **camera_pose,
        intrinsics=intrinsics.numpy(),
        image_joints=keypoints.cpu().numpy(),
    )
    del network
    torch.cuda.empty_cache()
    return global_pose, keypoints.cpu().numpy(), intrinsics.numpy()
