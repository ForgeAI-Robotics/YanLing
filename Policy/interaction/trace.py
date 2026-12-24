"""Audit a local text match and the cached 51-motion paper collection."""

import argparse
import json
from pathlib import Path

import numpy as np

from Text2Video.artifacts import sha256, write_json
from Text2Video.routes.search import rank_candidates
from yanling.pipeline import execute


def read(path):
    return json.loads(path.read_text())


def checked(path, expected):
    value = sha256(path)
    if value != expected:
        raise ValueError(f"Digest mismatch for {path}")
    return value


def rank(folder, prompt):
    hits = rank_candidates(
        prompt, [{"title": p.stem, "file": p.name} for p in sorted(folder.glob("*.mp4"))]
    )
    if (
        not hits
        or hits[0]["match_score"] <= 0
        or (len(hits) > 1 and hits[0]["match_score"] == hits[1]["match_score"])
    ):
        return hits, None
    return hits, folder / hits[0]["file"]


def trace(catalog, data, results, prompt, contrast):
    hits, media = rank(catalog, prompt)
    if not media:
        raise ValueError("No unique positive title match")
    run, state = execute(
        prompt, results=results, input_video=str(media), routes=["search"], stop_after="video"
    )
    if state["stages"]["text-to-video/search"]["status"] != "media_ready":
        raise ValueError("Invalid video stage")
    archive = read(data / "manifest.json")
    bank = Path(archive["source"])
    meta = read(bank / "manifest.json")
    records = read(bank / "references.json")
    upstream = read(Path(meta["source_run"]) / "manifest.json")["stages"]["observations"]
    source = checked(run / "inputs/source.mp4", upstream["signature"]["inputs"]["video"]["sha256"])
    first = read(Path(records[0]["reference"]).parent / "manifest.json")
    if Path(first["source_run"]).resolve() != Path(meta["source_run"]).resolve():
        raise ValueError("Wrong archived reconstruction")
    trajectory = checked(Path(first["source_reference"]), first["source_sha256"])
    digest = checked(bank / meta["motion_bank"], archive["bank_sha256"])
    if (
        digest != meta["motion_bank_sha256"]
        or len(records) != 51
        or meta["reference_sha256"] != records[0]["reference_sha256"]
    ):
        raise ValueError("Inconsistent reference manifest")
    entries = []
    with np.load(bank / meta["motion_bank"]) as motions:
        for row, clip, start, length in zip(
            records, archive["clips"], motions["starts"], motions["lengths"], strict=True
        ):
            stamps = {
                k: checked(Path(row[k]), row[k + "_sha256"]) for k in ("reference", "scene", "plan")
            }
            if (
                length != row["frames"]
                or clip["source_frames"] != length
                or clip["reference"] != len(entries)
            ):
                raise ValueError("Frame count or ordering mismatch")
            with np.load(row["reference"]) as ref:
                error = float(np.max(np.abs(motions["qpos"][start : start + length] - ref["qpos"])))
            if not np.isfinite(error) or error > 1e-5:
                raise ValueError(f"Source motion differs at {row['id']}: {error}")
            name = f"reference_{len(entries):04d}.npz"
            with np.load(data / name) as processed:
                if len(processed["joint_pos"]) != clip["frames"]:
                    raise ValueError("Unexpected resampled length")
            entries.append(
                {
                    "clip": Path(name).stem,
                    "source_frames": int(length),
                    "frames": clip["frames"],
                    "max_qpos_difference": error,
                    "source_hashes": stamps,
                    "training_file": sha256(data / name),
                }
            )
    alternative, selected = rank(catalog, contrast)
    report = {
        "query": prompt,
        "rank": hits,
        "contrast": contrast,
        "contrast_rank": alternative,
        "contrast_selected": selected.name if selected else None,
        "input_video": source,
        "source_trajectory": trajectory,
        "collection": digest,
        "asset": checked(data / "bin.xml", archive["retargeted_asset"]["bin_xml_sha256"]),
        "clips": entries,
        "mode": "local title retrieval with archived reconstruction and training inputs",
    }
    write_json(run / "lineage.json", report)
    print(run / "lineage.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "data", "results"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--prompt", required=True)
    p.add_argument("--contrast", required=True)
    trace(**vars(p.parse_args()))
