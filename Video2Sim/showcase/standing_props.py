"""Visual meshes for the three two-palm carries, bounded by their collision shells."""

import numpy as np
import trimesh

from .geometry import mesh
from .standing import payload

GRAPHITE = (0.12, 0.16, 0.22)
SILVER = (0.6, 0.68, 0.79)
INDIGO = (0.24, 0.3, 0.69)
JADE = (0.10, 0.6, 0.63)


def display():
    # Screen raster as a coloured surface with a continuous two-tone wave.
    y, z = np.meshgrid(np.linspace(-1, 1, 57), np.linspace(-1, 1, 33))
    y, z = y.ravel(), z.ravel()
    ridge = z - 0.36 * np.sin(2.5 * y - 0.4)
    hue = (np.tanh(ridge * 4.5) + 1) * 0.5
    rgb = np.outer(hue, [0.45, 0.23, 0.92]) + np.outer(1 - hue, [0.04, 0.56, 0.89])
    rgb *= (0.53 + 0.38 * np.exp(-3 * ridge**2) + 0.065 * y)[:, None]
    rgb += np.exp(-140 * (ridge + 0.09) ** 2)[:, None] * [0.32, 0.38, 0.16]
    v = np.c_[np.full(len(y), 0.029), 0.194 * y, 0.106 * z + 0.002]
    idx = np.arange(len(y)).reshape(33, 57)[:-1, :-1].ravel()
    f = np.vstack([np.c_[idx, idx + 1, idx + 58], np.c_[idx, idx + 58, idx + 57]])
    a, b = mesh(v, f, GRAPHITE, 74)
    a[:, 6:9] = rgb
    return a, b


def monitor():
    # Leave the front 0.5 mm of the shell to the display surface.
    yield (0.02875, 0.204, 0.116), (-0.00025, 0, 0), GRAPHITE
    for s, p, _ in list(payload("monitor"))[1:]:
        yield s, p, SILVER
    yield (0.00024, 0.012, 0.0016), (0.02875, 0, -0.11), SILVER


def luggage():
    for idx, (size, p, _) in enumerate(payload("luggage")):
        if idx == 0:
            yield size, p, (0.07, 0.42, 0.47)
        elif idx in (1, 2):
            sign = np.sign(p[0])
            yield (0.016, *size[1:]), (sign * 0.059, 0, 0), JADE
            for y in np.linspace(-0.091, 0.091, 7):
                yield (0.003, 0.006, 0.17), (sign * 0.078, y, 0), (0.16, 0.68, 0.69)
            for z in (-0.184, 0.184):
                yield (0.003, 0.112, 0.01), (sign * 0.078, 0, z), GRAPHITE
        else:
            yield size, p, SILVER if p[-1] > 0.21 and p[-1] < 0.25 else GRAPHITE
    for s in (-1, 1):
        yield (0.009, 0.152, 0.0015), (0, 0, s * 0.2045), GRAPHITE


def keyboard():
    yield (0.071, 0.164, 0.011), (0, 0, -0.007), GRAPHITE
    for sign in [-1, 1]:
        yield (0.071, 0.007, 0.007), (0, sign * 0.157, 0.011), GRAPHITE
    for row in range(6):
        widths = [1] * 15
        if row == 5:
            widths = [1, 1, 1, 7, 1, 1, 1, 1, 1]
        elif row in [1, 3]:
            widths = [1] * 13 + [2]
        elif row == 4:
            widths = [2] + [1] * 11 + [2]
        y = 0.15
        for col, w in enumerate(widths):
            color = (0.86, 0.90, 0.94) if row and w == 1 else SILVER
            if row == 0 and not col:
                color = (1, 0.43, 0.19)
            if row == 3 and w == 2:
                color = INDIGO
            yield (
                (0.009, 0.010 * w - 0.0013, 0.007),
                (0.052 - row * 0.021, y - 0.010 * w, 0.011),
                color,
            )
            y -= 0.02 * w


def parcel():
    # Corrugated carton with paper tape and a shipping label.
    yield (0.057, 0.143, 0.095), (0, 0, 0), (0.77, 0.55, 0.34)
    yield (0.058, 0.019, 0.096), (0, 0, 0), (0.56, 0.35, 0.19)
    yield (0.031, 0.041, 0.0005), (0, 0.076, 0.0955), (0.98, 0.965, 0.9)
    for k in range(13):
        yield (
            (0.013, 0.001 if k % 3 else 0.00185, 0.0001),
            (0.008, 0.046 + k * 0.0045, 0.0959),
            GRAPHITE,
        )
    for side in (-1, 1):
        yield (0.0004, 0.033, 0.023), (side * 0.0575, -0.086, 0.038), (0.94, 0.91, 0.83)
        for k in range(9):
            yield (0.00012, 0.0016, 0.01), (side * 0.05788, -0.106 + k * 0.005, 0.038), GRAPHITE


def build(name):
    pieces = [display()] if name == "monitor" else []
    basis = trimesh.creation.box().triangles.reshape(-1, 3)
    for size, pos, color in {
        "monitor": monitor,
        "luggage": luggage,
        "keys": keyboard,
        "parcel": parcel,
    }[name]():
        pieces.append(mesh(2 * basis * size + pos, np.arange(36).reshape(-1, 3), color, 74))
    offsets = np.cumsum([0] + [len(v) for v, _ in pieces[:-1]])
    v = np.vstack([v for v, _ in pieces])
    f = np.vstack([faces + i for i, (_, faces) in zip(offsets, pieces, strict=True)])
    inside = np.zeros(len(v), bool)
    for size, pos, _ in payload(name):
        inside |= (abs(v[:, :3] - pos) <= np.array(size) + 1e-7).all(axis=1)
    if not inside.all():
        raise ValueError(f"Visual geometry extends beyond {name} contact shell")
    return v.astype("f"), f.astype("i")
