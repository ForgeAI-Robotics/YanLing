"""Read CHORD's ViPE and Dyn-HaMR evidence on the source-video timeline."""

import json
import re
from pathlib import Path

import numpy as np

from ..artifacts import sha256
from ..contracts import write_json

BACKEND = "chord_vipe_dynhamr"


def native_files(run, video):
    run, video = Path(run), Path(video)
    source = run / video.name
    if not source.is_file() or sha256(source) != sha256(video):
        raise ValueError("CHORD results must belong to the identical source video")
    runs = {}
    for path in (run / "logs").rglob("*_world_results.npz"):
        prefix = f"{video.stem}_"
        if path.parent.name != "smooth_fit" or not path.name.startswith(prefix):
            continue
        iteration = path.name.removeprefix(prefix).removesuffix("_world_results.npz")
        if iteration.isdecimal() and int(iteration) > runs.get(path.parent, (0,))[0]:
            runs[path.parent] = (int(iteration), path)
    if len(runs) != 1:
        raise ValueError("Expected one completed Dyn-HaMR smooth-fit sequence for the video")
    world = next(iter(runs.values()))[1]
    files = {
        "world": world,
        "tracks": world.parent.parent / "track_info.json",
        "vipe_pose": run / "pose" / f"{video.stem}.npz",
        "vipe_intrinsics": run / "intrinsics" / f"{video.stem}.npz",
    }
    # The pinned HaMeR writes bbox gap provenance only to its first pass log.
    if (run / "dynhamr.log").is_file():
        files["detector_log"] = run / "dynhamr.log"
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing CHORD artifact {path}")
    return files


def inferred_boxes(log, frame_count):
    """Exclude patience and interpolated crops even if Dyn-HaMR sets vis_mask."""
    mask = np.zeros((frame_count, 2), dtype=bool)
    if log is None:
        return mask
    text = log.read_text(errors="replace")
    pattern = (
        r"(Left|Right): (?:Interpolating frames|Applying static patience for frames) (\d+)-(\d+)"
    )
    for side, start, end in re.findall(pattern, text):
        if not 0 <= int(start) <= int(end) < frame_count:
            raise ValueError("Hand detection gap outside the input clock")
        mask[int(start) : int(end) + 1, int(side == "Right")] = True
    return mask


def _wrists(mano_right, shape):
    import smplx
    import torch

    model = smplx.MANO(str(mano_right), is_rhand=True, use_pca=False, flat_hand_mean=True)
    with torch.inference_mode():
        return (
            model(
                betas=torch.as_tensor(shape, dtype=torch.float32),
                hand_pose=torch.zeros((len(shape), 45)),
                global_orient=torch.zeros((len(shape), 3)),
            )
            .joints[:, 0]
            .numpy()
        )


def observe(files, keypoints, mano_right, output):
    """Associate the MANO tracks with the person tracked by GVHMR."""
    frame_count = len(keypoints)
    info = json.loads(files["tracks"].read_text())
    first, last = info["meta"]["seq_interval"]
    if info["meta"]["data_interval"] != [0, frame_count]:
        raise ValueError("Dyn-HaMR frame range does not match the decoded video")
    for name in ("vipe_pose", "vipe_intrinsics"):
        with np.load(files[name], allow_pickle=False) as camera:
            if not np.array_equal(camera["inds"], np.arange(frame_count)):
                raise ValueError("ViPE camera indices do not match the decoded video")

    pose = np.zeros((frame_count, 2, 45), np.float32)
    shape = np.zeros((frame_count, 2, 10), np.float32)
    valid = np.zeros((frame_count, 2), bool)
    image_wrist = np.zeros((frame_count, 2, 2), np.float32)
    if not info["tracks"] and "world" not in files and first == last == 0:
        _publish(
            files, mano_right, output, pose, shape, valid, image_wrist, [None, None], [None, None]
        )
        return pose, valid, shape
    if not 0 <= first < last <= frame_count:
        raise ValueError("Invalid Dyn-HaMR optimization frame range")

    count, length = len(info["tracks"]), last - first
    shapes = {
        "pose_body": (count, length, 45),
        "betas": (count, 10),
        "is_right": (count, length),
        "trans": (count, length, 3),
        "cam_R": (count, length, 3, 3),
        "cam_t": (count, length, 3),
    }
    with np.load(files["world"], allow_pickle=False) as native:
        data = {name: native[name] for name in (*shapes, "intrins")}
    if data["pose_body"].shape == (count, length, 15, 3):
        data["pose_body"] = data["pose_body"].reshape(count, length, 45)
    if (
        not count
        or any(data[name].shape != shape for name, shape in shapes.items())
        or any(not np.isfinite(value).all() for value in data.values())
    ):
        raise ValueError("Invalid Dyn-HaMR hand arrays")
    intrinsic = np.broadcast_to(data["intrins"], (count, length, 4))
    if np.any(intrinsic[..., :2] <= 0):
        raise ValueError("Invalid Dyn-HaMR focal length")

    # MANO rotates around the wrist. Dyn-HaMR uses right MANO for both sides
    # and reflects the left model in world x before applying world-to-camera.
    wrist = _wrists(mano_right, data["betas"])[:, None] + data["trans"]
    inferred = inferred_boxes(files.get("detector_log"), frame_count)
    best = [None, None]
    candidates = [None, None]
    for track_id, track in info["tracks"].items():
        index = track["index"]
        visible = np.asarray(track["vis_mask"], dtype=bool)
        if visible.shape != (frame_count,) or not 0 <= index < count:
            raise ValueError("Invalid Dyn-HaMR track index or visibility mask")
        seen = visible[first:last]
        side_values = data["is_right"][index, seen]
        if not side_values.size:
            continue
        if side_values[0] not in (0, 1) or np.any(side_values != side_values[0]):
            raise ValueError("Dyn-HaMR track changed handedness")
        side = int(side_values[0])
        seen = seen & ~inferred[first:last, side]
        mirror = np.array([1 if side else -1, 1, 1])
        point = (
            np.einsum("tij,tj->ti", data["cam_R"][index], wrist[index] * mirror)
            + data["cam_t"][index]
        )
        rows = np.flatnonzero(seen & (point[:, 2] > 0))
        if not len(rows):
            continue
        z = point[rows, 2:3]
        camera = intrinsic[index, rows]
        uv = point[rows, :2] / z * camera[:, :2] + camera[:, 2:]
        frames = first + rows
        reference = keypoints[frames, (9, 10)[side]]
        confirmed = (reference[:, 2] >= 0.25) & np.isfinite(reference).all(axis=1)
        distance = np.linalg.norm(uv[confirmed] - reference[confirmed, :2], axis=1)
        score = (float(np.median(distance)) if len(distance) >= 3 else np.inf, -len(rows))
        if best[side] is None or score < best[side]:
            best[side] = score
            candidates[side] = track_id, index, frames, uv
    tracks = [None, None]
    for side, selected in enumerate(candidates):
        if selected is None:
            continue
        track_id, index, frames, uv = selected
        tracks[side] = track_id
        hand = data["pose_body"][index].reshape(length, 15, 3).copy()
        if not side:
            hand[..., 1:] *= -1
        pose[first:last, side] = hand.reshape(length, 45)
        pose[:first, side] = pose[first, side]
        pose[last:, side] = pose[last - 1, side]
        shape[:, side] = data["betas"][index]
        image_wrist[frames, side] = uv
        valid[frames, side] = True

    wrist_error = [
        entry[0] if entry is not None and np.isfinite(entry[0]) else None for entry in best
    ]
    _publish(files, mano_right, output, pose, shape, valid, image_wrist, tracks, wrist_error)
    np.save(output / "inferred_boxes.npy", inferred)
    return pose, valid, shape


def _publish(files, mano_right, output, pose, shape, valid, image_wrist, tracks, wrist_error):
    output.mkdir(parents=True, exist_ok=True)
    write_json(
        output / "provenance.json",
        {
            "backend": BACKEND,
            "source_frames": len(valid),
            "tracks_left_right": tracks,
            "visible_frames_left_right": valid.sum(axis=0).tolist(),
            "body_wrist_median_error_px": wrist_error,
            "inputs": {
                name: {"path": str(path), "sha256": sha256(path)} for name, path in files.items()
            },
            "mano_right_sha256": sha256(mano_right),
        },
    )
    np.savez_compressed(
        output / "hands.npz",
        hand_axis_angle=pose,
        hand_betas=shape,
        observed=valid,
        image_wrist=image_wrist,
    )
