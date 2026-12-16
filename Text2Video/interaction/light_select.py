"""Rank proposals by motion consistency and soft textual cues, never reference poses."""

import re

import numpy as np
from scipy.spatial import cKDTree


def rank(prompt, motion, vertices):
    text = prompt.lower()
    joints = motion[:, :156].reshape(-1, 52, 3)
    center = motion[:, 192:]
    a, b = np.split(motion[:, 186:192], 2, axis=1)
    a = a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-6)
    c = np.cross(a, b)
    c /= np.linalg.norm(c, axis=1, keepdims=True).clip(1e-6)
    rotations = np.stack([a, np.cross(c, a), c], axis=1)
    local = (joints[:, 22:] - center[:, None]) @ rotations
    gap = cKDTree(vertices).query(local)[0].reshape(len(motion), 2, 15).min(axis=2)
    contact = np.exp(-((gap / 0.07) ** 2))
    speed = np.linalg.norm(np.gradient(center, axis=0), axis=1)
    hands = contact.max(axis=1)
    if "both hands" in text or "two hands" in text:
        hands = contact.min(axis=1)
    elif "left hand" in text and "right hand" in text:
        first = int(text.index("right hand") < text.index("left hand"))
        sides = contact[:, first] - contact[:, 1 - first]
        hands = hands + (sides[: len(sides) // 3].mean() - sides[-len(sides) // 3 :].mean()) * 0.5
    elif "left hand" in text or "right hand" in text:
        hands = contact[:, int("right hand" in text)]
    bottom = (vertices[:: max(len(vertices) // 512, 1)] @ rotations[:, 1, :, None]).min(
        axis=1
    ).ravel() + center[:, 1]
    terms = {"floor": -float(np.maximum(-bottom, 0).mean() * 5)}
    if re.search(r"\b(stand|stands|standing) up\b", text):
        terms["rise"] = float(np.clip((joints[-1, 0, 1] - joints[0, 0, 1]) / 0.35, -1, 1))
    else:
        terms["proximity"] = float(np.average(hands, weights=speed + 0.002))
    if re.search(r"\b(lift\w*|pick\w* up)\b", text):
        terms["lift"] = float(
            np.clip((np.percentile(bottom, 90) - bottom[:10].mean()) / 0.22, -1, 1)
        )
    if re.search(r"\b(put\w*|set\w*)\b.*\bdown\b", text):
        terms["lower"] = float(
            np.clip((np.percentile(bottom, 90) - bottom[-10:].mean()) / 0.22, -1, 1)
        )
    if "lift" in terms and "lower" in terms:
        terms["support"] = -float(min(1, abs(bottom[:10].mean() - bottom[-10:].mean()) / 0.2))
    if "turn" in text:
        shoulders = joints[:, 16] - joints[:, 17]
        yaw = np.unwrap(np.arctan2(shoulders[:, 2], shoulders[:, 0]))
        terms["turn"] = float(min(1, np.ptp(yaw) / np.pi))
    if "rotate" in text:
        delta = rotations[-1] @ rotations[0].T
        angle = np.arccos(np.clip((np.trace(delta) - 1) / 2, -1, 1))
        terms["rotation"] = float(np.sin(angle) if "90" in text else min(1, angle))
    if "swing" in text:
        lateral = center[:, 0] - joints[:, 0, 0]
        terms["swing"] = float(min(1, np.ptp(lateral) / 0.55))
    if "circle" in text:
        path = joints[:, 0, [0, 2]]
        angle = np.unwrap(np.arctan2(*(path - path.mean(0)).T[::-1]))
        terms["lap"] = float(min(1, abs(angle[-1] - angle[0]) / (2 * np.pi)))
    if "walk" in text:
        terms["travel"] = float(min(1, np.linalg.norm(np.ptp(joints[:, 0, [0, 2]], axis=0))))
    return terms
