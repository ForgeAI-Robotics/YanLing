"""Local open-vocabulary image observations for externally sourced objects."""

import numpy as np

from ..contracts import write_json


def select_identity(outputs, identity):
    """Keep the same instance through missed detections, as in WholeBody."""
    ids = np.asarray(outputs["out_obj_ids"])
    scores = np.asarray(outputs["out_probs"], dtype=float)
    masks = outputs["out_binary_masks"]
    if ids.ndim != 1 or scores.shape != ids.shape or len(masks) != len(ids):
        raise ValueError("Invalid object detector output")
    if not len(ids) or not np.isfinite(scores).all():
        return identity, None, None
    if identity is None:
        index = int(np.argmax(scores))
        identity = int(ids[index])
    else:
        matching = np.flatnonzero(ids == identity)
        if not len(matching):
            return identity, None, None
        index = int(matching[0])
    mask = masks[index]
    if hasattr(mask, "detach"):
        mask = mask.detach().cpu().numpy()
    mask = np.asarray(mask, dtype=bool).squeeze()
    if mask.ndim != 2:
        raise ValueError("Expected a two-dimensional mask")
    return identity, float(scores[index]), mask


def observe(video, frame_times, proposal, checkpoint, output):
    """Record image-space tracks. An occluded object remains unobserved."""
    import torch
    from sam3.model_builder import build_sam3_video_predictor

    from ..scene.specification import identifier

    process = proposal.get("contact_process") or {}
    events = process.get("events", [])
    observations = []
    if len(proposal["objects"]) > 4:
        raise ValueError("Local image audit supports at most four objects per bounded pass")
    predictor = build_sam3_video_predictor(checkpoint_path=str(checkpoint))
    try:
        for obj in proposal["objects"]:
            name = identifier(obj["id"])
            prompt = str(obj.get("label") or name.replace("_", " "))[:100]
            relevant = [event for event in events if event["object"] == name]
            seed_time = min(event["start_s"] for event in relevant) if relevant else frame_times[0]
            seed = int(np.argmin(np.abs(frame_times - seed_time)))
            session = predictor.handle_request(
                request={"type": "start_session", "resource_path": str(video)}
            )["session_id"]
            identity, frames = None, {}
            try:
                initial = predictor.handle_request(
                    request={
                        "type": "add_prompt",
                        "session_id": session,
                        "frame_index": seed,
                        "text": prompt,
                        "obj_id": 1,
                    }
                )
                if "outputs" in initial:
                    identity, _, _ = select_identity(initial["outputs"], identity)
                for response in predictor.handle_stream_request(
                    request={"type": "propagate_in_video", "session_id": session}
                ):
                    frame = int(response["frame_index"])
                    if not 0 <= frame < len(frame_times):
                        raise ValueError("Object-tracking frame does not match video decode")
                    identity, score, mask = select_identity(response["outputs"], identity)
                    points = np.argwhere(mask) if mask is not None else np.empty((0, 2))
                    frame_report = {
                        "frame": frame,
                        "time_s": float(frame_times[frame]),
                        "score": score,
                        "visible": bool(len(points)),
                    }
                    if len(points):
                        ymin, xmin = points.min(0)
                        ymax, xmax = points.max(0)
                        frame_report.update(
                            box_xyxy_px=[int(xmin), int(ymin), int(xmax), int(ymax)],
                            mask_area_px=len(points),
                        )
                    frames[frame] = frame_report
            finally:
                predictor.handle_request(request={"type": "close_session", "session_id": session})
            observations.append(
                {
                    "id": name,
                    "prompt": prompt,
                    "seed_frame": seed,
                    "identity": identity,
                    "visible_fraction": sum(frame["visible"] for frame in frames.values())
                    / len(frame_times),
                    "frames": [frames[frame] for frame in sorted(frames)],
                }
            )
    finally:
        del predictor
        torch.cuda.empty_cache()
    write_json(
        output / "tracks.json",
        {
            "schema": "yanling.image-object-tracks.v1",
            "status": "observed_image_space",
            "metric_3d_pose_verified": False,
            "objects": observations,
        },
    )
