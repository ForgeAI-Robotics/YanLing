"""Second-pass RGB detection around visible body wrists for sparse CHORD tracks."""

from pathlib import Path

import numpy as np


def detect(video, joints, root):
    import cv2
    from scipy.optimize import linear_sum_assignment
    from ultralytics import YOLO

    detector = YOLO(str(root / "third-party/hamer/pretrained_models/detector.pt"))
    cap = cv2.VideoCapture(str(video))
    boxes = np.zeros((len(joints), 2, 5), np.float32)
    try:
        for t, j in enumerate(joints):
            ok, image = cap.read()
            if not ok:
                raise ValueError("Local hand pass lost the source clock")
            wrists = j[9:11]
            candidates = np.flatnonzero(wrists[:, 2] >= 0.25)
            if not len(candidates):
                continue
            size = max(
                32.0,
                float(np.linalg.norm(j[5:7, :2].mean(0) - j[11:13, :2].mean(0))),
                float(np.linalg.norm(j[5, :2] - j[6, :2])),
            )
            centers = wrists[candidates, :2]
            lo = np.maximum(np.floor(centers.min(0) - size * 0.8), 0).astype(int)
            hi = np.minimum(np.ceil(centers.max(0) + size * 0.8), image.shape[1::-1]).astype(int)
            if np.any(hi - lo < 16):
                continue
            crop = image[lo[1] : hi[1], lo[0] : hi[0]]
            # A cropped torso can trigger the hand detector when the wrist
            # lies behind the body. Bound box size before assigning either hand.
            options = []
            for resolution in (640, 960):
                found = (
                    detector(crop, conf=0.32, imgsz=resolution, verbose=False, device=0)[0]
                    .boxes.data.cpu()
                    .numpy()
                )
                lengths = np.max(found[:, 2:4] - found[:, :2], axis=1)
                options.extend(found[(lengths >= 0.10 * size) & (lengths <= 0.54 * size)])
            if not options:
                continue
            unique = []
            for item in sorted(options, key=lambda b: -b[4]):
                midpoint = (item[:2] + item[2:4]) / 2
                if all(
                    np.linalg.norm(midpoint - (b[:2] + b[2:4]) / 2) > 0.14 * size for b in unique
                ):
                    unique.append(item)
            detection = np.array(unique)
            detection[:, :4] += np.tile(lo, 2)
            delta = (
                np.linalg.norm(
                    centers[:, None, :] - (detection[:, :2] + detection[:, 2:4]) / 2, axis=-1
                )
                / size
            )
            for row, k in zip(*linear_sum_assignment(delta), strict=True):
                if delta[row, k] > 0.32 or delta[row, k] > delta[:, k].min() + 0.05:
                    continue
                side = candidates[row]
                elbow = j[7 + side]
                forearm = centers[row] - elbow[:2]
                length = np.linalg.norm(forearm)
                offset = (detection[k, :2] + detection[k, 2:4]) / 2 - centers[row]
                if (
                    elbow[2] >= 0.25
                    and length > 0.25 * size
                    and offset @ forearm < -0.08 * size * length
                ):
                    continue
                boxes[t, side] = detection[k, :5]
    finally:
        cap.release()
    # Require a neighbouring detection. Never mark an interpolated frame visible.
    seen = boxes[..., 4] > 0
    neighbours = np.zeros_like(seen)
    for offset in (1, 2):
        neighbours[offset:] |= seen[:-offset]
        neighbours[:-offset] |= seen[offset:]
    boxes[~neighbours] = 0
    return boxes


def infer(video, boxes, root):
    import cv2
    import torch
    from hamer.datasets.vitdet_dataset import ViTDetDataset
    from hamer.models import load_hamer
    from scipy.spatial.transform import Rotation

    model, cfg = load_hamer(str(root))
    model = model.cuda().eval()
    pose = np.zeros((len(boxes), 2, 45), np.float32)
    shape = np.zeros((len(boxes), 2, 10), np.float32)
    batch = []
    tags = []

    def flush():
        if not batch:
            return
        with torch.inference_mode():
            params = model({"img": torch.stack(batch).float().cuda()})["pred_mano_params"]
        for (i, side), entry in zip(tags, params, strict=True):
            rot = Rotation.from_matrix(entry["hand_pose"].reshape(15, 3, 3)).as_rotvec()
            if side == 0:
                rot[:, 1:] *= -1
            pose[i, side] = rot.ravel()
            shape[i, side] = entry["betas"]
        batch.clear()
        tags.clear()

    cap = cv2.VideoCapture(str(video))
    try:
        for t, pair in enumerate(boxes):
            ok, img = cap.read()
            if not ok:
                raise ValueError("Incomplete video in hand recovery")
            for side in np.flatnonzero(pair[:, 4] > 0):
                data = ViTDetDataset(
                    cfg,
                    img,
                    pair[side : side + 1, :4].copy(),
                    np.array([side]),
                    np.zeros((1, 21, 3)),
                )
                batch.append(torch.as_tensor(data[0]["img"]))
                tags.append((t, side))
                if len(batch) >= 16:
                    flush()
        flush()
    finally:
        cap.release()
    return pose, shape


if __name__ == "__main__":
    import sys

    video, camera, root, out = map(Path, sys.argv[1:])
    with np.load(camera) as observation:
        boxes = detect(video, observation["image_joints"], root)
    print("Detected", (boxes[..., 4] > 0).sum(0), flush=True)
    pose, shape = infer(video, boxes, root)
    np.savez_compressed(out, boxes=boxes, pose=pose, shape=shape)
