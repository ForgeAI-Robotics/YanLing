"""Geometry, provenance and bounded replay tests for compound rigid parts."""

import hashlib
import importlib.util
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import numpy as np

from Video2Sim.retargeting import contact_regions as regions
from Video2Sim.retargeting import region_search
from Video2Sim.retargeting.grasp_search import select_grasp
from Video2Sim.scene.convex_decomposition import collision_parts
from Video2Sim.scene.mesh_binding import bind_meshes


class RegionTests(unittest.TestCase):
    def test_return_correction_preserves_successful_windows(self):
        from Video2Sim.retargeting.return_search import _phases

        t = np.arange(40) / 30
        z = np.zeros(40)
        z[[9, 28]] = .05
        events = [
            {"event_id": "first", "start_frame": 2, "end_frame": 17},
            {"event_id": "second", "start_frame": 21, "end_frame": 36},
        ]
        records = [
            {"event_id": "second", "passed": False},
            {"event_id": "first", "passed": True},
        ]
        p, dz = _phases(t, z, events, records, .125, .13)
        outside = (np.arange(40) <= 21) | (np.arange(40) >= 35)
        np.testing.assert_array_equal(dz[outside], 0)
        np.testing.assert_array_equal(p[outside], 0)
        self.assertGreater(p[28], .9)
        self.assertLess(np.argmax(z[21:36] + dz[21:36]), 7)
        with self.assertRaisesRegex(ValueError, "match"):
            _phases(t, z, events, records[:1], .125, .13)

    def test_geometry_first_then_rank_by_load(self):
        events = [{"target_body": 1, "tabletop_release": {"destination": "table"}}]
        attempts = []
        with (
            patch.object(region_search.mesh_grasp, "calibrate", return_value=(None, {})),
            patch.object(region_search, "load_deficit", side_effect=[0.8, 0.1]),
        ):
            results = list(
                region_search.proposals(None, None, None, events, events, 0, 2, attempts)
            )
        self.assertEqual([r[0]["index"] for r in results], [14, 13])
        self.assertEqual(len(attempts), 2)
        self.assertIs(results[0][3][0], results[0][4][0])
        self.assertNotIn("tabletop_support", events[0])
        self.assertTrue(all("passed" not in entry for entry in attempts))

    def test_bounded_settings(self):
        for name, maximum in [
            ("region_attempts", 32),
            ("refinement_attempts", 24),
            ("tracking_attempts", 12),
        ]:
            for value in (True, -1, maximum + 1, 2.3):
                with self.assertRaisesRegex(ValueError, name):
                    select_grasp(None, None, None, None, None, {name: value}, None, None)

    def test_finger_feedback_does_not_import_base_or_object_motion(self):
        from types import SimpleNamespace

        model = SimpleNamespace(
            jnt_qposadr=np.arange(20), neq=0, jnt_range=np.tile([-1.0, 1.0], (20, 1))
        )
        q = np.zeros((15, 20))
        measured = np.ones_like(q)
        with patch.object(region_search.mesh_grasp, "_motors", return_value=np.arange(7, 13)):
            adjusted = region_search.relax_targets(model, q, measured, "left", 0.35)
        np.testing.assert_allclose(adjusted[:, 7:13], 0.35)
        np.testing.assert_array_equal(adjusted[:, :7], q[:, :7])
        np.testing.assert_array_equal(adjusted[:, 13:], q[:, 13:])
        self.assertFalse(q.any())

    def test_foreign_assembly_is_ineligible(self):
        import mujoco as mj

        m = mj.MjModel.from_xml_string("""<mujoco><worldbody><body>
        <geom type="sphere" size=".01"/><geom type="sphere" size=".01" pos=".04 0 0"/>
        </body></worldbody></mujoco>""")
        with self.assertRaisesRegex(ValueError, "source surface"):
            regions.surface_id(m, 1)

    @unittest.skipUnless(importlib.util.find_spec("trimesh"), "requires the mesh extra")
    def test_area_sampling_and_orientation(self):
        import trimesh

        mesh = trimesh.creation.box(extents=[0.036, 0.07, 0.05])
        self.assertEqual(collision_parts(mesh, None), ([], "near_convex"))
        args = (mesh.vertices, mesh.faces, np.zeros(3))
        pairs = regions.sample_pairs(*args, friction=0.8)
        again = regions.sample_pairs(*args, friction=0.8)
        self.assertGreater(len(pairs), 1)
        for pair, other in zip(pairs, again, strict=True):
            np.testing.assert_array_equal(pair["contacts"], other["contacts"])
            self.assertLessEqual(pair["width"], 0.095)
            self.assertAlmostEqual(np.linalg.norm(pair["axis"]), 1.0)
        pose = np.array([0.4, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0])
        result, vertices, _ = regions.align_pair(pose, mesh.vertices, pairs[0])
        np.testing.assert_allclose(result[:3], pose[:3])
        np.testing.assert_allclose(vertices[:, 2], mesh.vertices[:, 2])

    @unittest.skipUnless(
        importlib.util.find_spec("coacd") and importlib.util.find_spec("trimesh"),
        "requires the mesh extra",
    )
    def test_free_ring_preserves_inertia_and_admits_a_probe(self):
        import mujoco as mj
        import trimesh

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "ring.ply"
            mesh = trimesh.creation.torus(
                major_radius=0.03, minor_radius=0.009, major_sections=32, minor_sections=12
            )
            mesh.export(source)
            binding = {
                "object": "ring",
                "part": "base",
                "size_m": mesh.extents.tolist(),
                "path": str(source),
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            }

            def build(config):
                root = ET.fromstring("""<mujoco><asset/><worldbody>
                <geom name="probe" type="sphere" size=".002" pos=".001 0 .001"/>
                <body name="object_ring"><freejoint/><body name="object_ring_base">
                <geom type="box" size=".02 .02 .02" mass=".13" friction=".6 .002 .0001"/>
                </body></body></worldbody></mujoco>""")
                record = bind_meshes(root, [config], folder, 0.85)[0]
                ET.ElementTree(root).write(folder / "test.xml")
                m = mj.MjModel.from_xml_path(str(folder / "test.xml"))
                d = mj.MjData(m)
                mj.mj_forward(m, d)
                return record, m, d

            _, before, d0 = build(dict(binding, convex_decomposition=False))
            record, after, d1 = build(binding)
            with patch("coacd.run_coacd", side_effect=AssertionError("cache miss")):
                self.assertEqual(build(binding)[0], record)
            body = after.body("object_ring_base").id
            self.assertGreater(record["collision_parts"], 1)
            self.assertGreater(d0.ncon, 0)
            self.assertEqual(d1.ncon, 0)
            for name in ("body_mass", "body_inertia", "body_ipos", "body_iquat"):
                np.testing.assert_allclose(getattr(before, name), getattr(after, name), atol=1e-10)
            parts = regions.collision_ids(after, body)
            self.assertNotIn(regions.surface_id(after, body), parts)
            np.testing.assert_allclose(after.geom_friction[parts, 0], 0.6)
            gap = regions.pad_distances(after, d1, [0], parts, 0.1)[0]
            exact = min(mj.mj_geomDistance(after, d1, 0, i, 0.1, None) for i in parts)
            self.assertAlmostEqual(gap, exact)
            self.assertGreater(gap, 0.01)
