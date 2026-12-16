"""Extract contact affordances and joint coupling from the actual MuJoCo asset."""

import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class Scene:
    """Named pedal-bin adapter; arbitrary mechanisms require another adapter."""

    def __init__(self, path, geometry):
        self.path, self.geometry = Path(path).resolve(), Path(geometry).resolve()
        self.model = mujoco.MjModel.from_xml_path(str(self.path))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.pedal = m.joint("pedal_hinge").id
        self.lid = m.joint("lid_hinge").id
        pairs = [
            i
            for i in range(m.neq)
            if m.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT
            and m.eq_obj1id[i] == self.lid
            and m.eq_obj2id[i] == self.pedal
        ]
        if len(pairs) != 1:
            raise ValueError("Need an explicit lid = f(pedal) joint equality")
        self.polynomial = m.eq_data[pairs[0], :5].copy()
        # Interior is bounded by inward wall faces, not the outer visual bbox.
        self.lower = np.array(
            [
                m.geom_pos[m.geom("bin_left").id, 0] + m.geom_size[m.geom("bin_left").id, 0],
                m.geom_pos[m.geom("bin_front").id, 1] + m.geom_size[m.geom("bin_front").id, 1],
                m.geom_pos[m.geom("bin_bottom").id, 2] + m.geom_size[m.geom("bin_bottom").id, 2],
            ]
        )
        self.upper = np.array(
            [
                m.geom_pos[m.geom("bin_right").id, 0] - m.geom_size[m.geom("bin_right").id, 0],
                m.geom_pos[m.geom("bin_back").id, 1] - m.geom_size[m.geom("bin_back").id, 1],
                m.geom_pos[m.geom("bin_front").id, 2] + m.geom_size[m.geom("bin_front").id, 2],
            ]
        )
        with np.load(self.geometry) as g:
            self.paper_vertices = g["paper_vertices"].copy()
            self.object_kind = str(g["object_kind"]) if "object_kind" in g else "paper"
        from .planning import insertion_geometry

        _, self.paper_radius = insertion_geometry(self.paper_vertices)
        # A back-hinged lid occupies the rear part of the vertical opening even
        # when raised. Put the release corridor near the front inward wall,
        # leaving the paper's full bounding radius and a geometric margin.
        self.release_center = np.array(
            [
                (self.lower[0] + self.upper[0]) / 2,
                self.lower[1] + self.paper_radius + 0.014,
            ]
        )

    def set_state(self, pedal=0.0, lid=None):
        m, d = self.model, self.data
        d.qpos[m.jnt_qposadr[self.pedal]] = pedal
        d.qpos[m.jnt_qposadr[self.lid]] = (
            np.polynomial.polynomial.polyval(pedal, self.polynomial) if lid is None else lid
        )
        mujoco.mj_forward(m, d)

    def descriptor(self):
        from .language import OBJECT_LABELS

        m = self.model
        return {
            "assets": {
                "bin": "fixed container",
                self.object_kind: OBJECT_LABELS[self.object_kind],
                "pedal": "foot-operated hinge",
                "lid": "hinged cover",
            },
            "initial_state": "person standing, item already held in right hand; lid closed",
            "supported_effectors": {"hand": ["right"], "foot": ["right"]},
            "mechanism": {
                "driver": "pedal_hinge",
                "driven": "lid_hinge",
                "polynomial_low_to_high": self.polynomial.tolist(),
                "pedal_range_rad": m.jnt_range[self.pedal].tolist(),
                "lid_range_rad": m.jnt_range[self.lid].tolist(),
            },
            "interior_local_bounds_m": [self.lower.tolist(), self.upper.tolist()],
            "paper_radius_m": self.paper_radius,
            "scene_sha256": sha256(self.path),
            "geometry_sha256": sha256(self.geometry),
        }

    def write_placed(self, target, position, yaw):
        tree = ET.parse(self.path)
        b = tree.getroot().find("worldbody/body[@name='bin']")
        b.set("pos", " ".join(map(str, position)))
        b.set("quat", f"{np.cos(yaw / 2)} 0 0 {np.sin(yaw / 2)}")
        tree.write(target, encoding="unicode")

    def lid_clearance(self, radius):
        """Check clearance around a square enclosing the requested circular footprint."""
        m, d = self.model, self.data
        lg = m.geom("lid_geom").id
        xy = (
            np.array([[x, y] for x in (-radius, 0, radius) for y in (-radius, 0, radius)])
            + self.release_center
        )
        zz = np.linspace(self.upper[2], self.upper[2] + 0.45, 80)
        points = np.column_stack([np.repeat(xy, len(zz), axis=0), np.tile(zz, len(xy))])
        bin_id = m.body("bin").id
        world = points @ d.xmat[bin_id].reshape(3, 3).T + d.xpos[bin_id]
        local = (world - d.geom_xpos[lg]) @ d.geom_xmat[lg].reshape(3, 3)
        outside = np.maximum(np.abs(local) - m.geom_size[lg], 0)
        return float(np.linalg.norm(outside, axis=-1).min())

    def opening_angle(self):
        """Smallest legal opening whose lid clears a vertical release corridor."""
        m = self.model
        radius = self.paper_radius + 0.006
        if radius > self.wall_clearance():
            raise ValueError("The object footprint does not fit inside the container opening")
        for p in np.linspace(*m.jnt_range[self.pedal], 191):
            lid = np.polynomial.polynomial.polyval(p, self.polynomial)
            if not (m.jnt_range[self.lid, 0] <= lid <= m.jnt_range[self.lid, 1]):
                continue
            self.set_state(p)
            if self.lid_clearance(radius) >= 0.006:
                return float(p), float(lid)
        raise ValueError("No legal mechanism opening clears the carried object corridor")

    def corridor_radius(self, pedal):
        self.set_state(pedal)
        lo, hi = 0.0, max(0.0, self.wall_clearance() - 0.006)
        for _ in range(12):
            middle = (lo + hi) / 2
            if self.lid_clearance(middle + 0.006) >= 0.006:
                lo = middle
            else:
                hi = middle
        return lo

    def horizontal_drop(self, initial_rotation, pedal, center, *, palm_axis=None, inward=None,
                        wrist_cost=None):
        """Find a level mesh footprint that clears both the opening and the open lid."""
        from scipy.spatial.transform import Rotation

        from .planning import insertion_geometry

        axis, _ = insertion_geometry(self.paper_vertices)
        current = initial_rotation @ axis
        yaw = np.arctan2(current[1], current[0])
        self.set_state(pedal)
        lid = self.model.geom("lid_geom").id
        # The lid spans the opening in X; a vertical drop needs to be wholly on
        # the front side of its swept horizontal projection.
        lid_y = (self.data.geom_xpos[lid] - np.abs(self.data.geom_xmat[lid].reshape(3, 3))
                 @ self.model.geom_size[lid])[1]
        low = self.lower[:2]
        high = np.minimum(self.upper[:2], [self.upper[0], lid_y])
        candidates = []
        incoming = Rotation.from_matrix(initial_rotation)
        for angle in np.r_[yaw, np.linspace(-np.pi, np.pi, 37)]:
            direction = np.array([np.cos(angle), np.sin(angle), 0.0])
            swing, _ = Rotation.align_vectors(direction, current)
            orientation = (swing * incoming).as_matrix()
            orientations = [orientation]
            if palm_axis is not None:
                palm = orientation @ palm_axis
                radial_palm = palm - (palm @ direction) * direction
                radial_inward = inward - (inward @ direction) * direction
                if min(np.linalg.norm(radial_palm), np.linalg.norm(radial_inward)) < 1e-6:
                    continue
                roll = np.arctan2(direction @ np.cross(radial_palm, radial_inward),
                                  radial_palm @ radial_inward)
                # Roll can relax the wrist while leaving the palm medial.
                orientations = [
                    Rotation.from_rotvec((roll + offset) * direction).as_matrix() @ orientation
                    for offset in np.deg2rad([0., -22., 22., -40., 40.])
                ]
            for orientation in orientations:
                if palm_axis is not None and (orientation @ palm_axis) @ inward < .55:
                    continue
                footprint = self.paper_vertices @ orientation.T
                first = low + 0.008 - footprint[:, :2].min(axis=0)
                last = high - 0.008 - footprint[:, :2].max(axis=0)
                if np.any(first > last):
                    continue
                actual = np.clip(center, first, last)
                change = Rotation.from_matrix(orientation @ initial_rotation.T).magnitude()
                clearance_cost = float(change + 6 * np.linalg.norm(actual - center))
                ergonomic_cost = () if wrist_cost is None else wrist_cost(actual, orientation)
                if ergonomic_cost is not None:
                    candidates.append(((*ergonomic_cost, clearance_cost), actual, orientation))
        if not candidates:
            raise ValueError("The horizontal object footprint has no clear path through the open bin")
        _, center, orientation = min(candidates, key=lambda item: item[0])
        return center, orientation

    def wall_clearance(self):
        return float(np.minimum(
            self.release_center - self.lower[:2], self.upper[:2] - self.release_center
        ).min())
