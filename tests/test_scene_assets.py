import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from Text2Video.interaction.generic_scene import UnsupportedPush, compile_push_scene, validate_push


class SceneAssetTests(unittest.TestCase):
    def test_local_operator_rejects_unrepresentable_prompt_constraints(self):
        intent = {"supported": True, "joint": "slide", "travel": .08,
                  "label": "panel", "hand": "right"}
        for request in ("Push the panel sideways.", "Push with the left palm.",
                        "Push with both hands.", "Walk to the panel and push it.",
                        "Push the panel in six seconds."):
            with self.subTest(request=request), self.assertRaises(UnsupportedPush):
                validate_push(intent, request)

    def test_primitive_compiles_bounded_object_kinematics(self):
        joints = np.zeros((22, 3))
        joints[11, 1] = .1
        joints[17, 2] = 1.3
        for kind, travel in [("slide", .08), ("hinge", .3)]:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                intent = validate_push({"supported": True, "joint": kind, "travel": travel,
                                        "label": "test_panel", "hand": "right"}, "Push a panel.")
                plan = compile_push_scene(intent, joints, Path(tmp) / "assets")
                model = mujoco.MjModel.from_xml_path(plan["scene"])
                self.assertEqual(model.njnt, 1)
                self.assertAlmostEqual(model.joint(plan["joint"]).range[1], travel)
                self.assertEqual(plan["asset"]["type"], "procedural_proxy")

    def test_registered_urdf_keeps_joint_and_collision_face(self):
        text = """<robot name="native_panel">
<link name="base"/>
<link name="moving"><inertial><mass value="0.2"/>
<inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
<collision name="face"><origin xyz="0 0.02 0"/><geometry><box size="0.18 0.04 0.18"/></geometry></collision>
</link>
<joint name="native_slide" type="prismatic"><parent link="base"/><child link="moving"/>
<axis xyz="0 1 0"/><limit lower="0" upper="0.2" effort="30" velocity="1"/></joint></robot>"""
        joints = np.zeros((22, 3))
        joints[11, 1] = .1
        joints[17, 2] = 1.3
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "panel.urdf").write_text(text)
            registry = folder / "registry.json"
            registry.write_text(json.dumps({"panel": {
                "urdf": "panel.urdf", "joint": "native_slide", "contact_geom": "face",
                "contact_body_m": [0, 0, 0], "provenance": "unit test fixture", "license": "fixture",
            }}))
            with patch.dict("os.environ", {"YANLING_INTERACTION_ASSETS": str(registry)}):
                plan = compile_push_scene(
                    {"operator": "palm_push", "joint": "slide", "travel": .1, "label": "panel"},
                    joints, folder / "assets",
                )
            model = mujoco.MjModel.from_xml_path(plan["scene"])
            self.assertEqual(model.njnt, 1)
            self.assertEqual(plan["asset"]["type"], "registered_urdf")
            self.assertEqual(model.geom("face").type[0], mujoco.mjtGeom.mjGEOM_BOX)
            self.assertEqual(plan["joint_end"], .1)

    def test_pedal_travel_clears_floor_and_drives_only_the_linked_lid(self):
        import xml.etree.ElementTree as ET

        from Text2Video.interaction.assets import calibrate_pedal_linkage

        root = ET.fromstring("""<mujoco>
          <worldbody>
            <geom name="floor" type="plane" size="1 1 .1"/>
            <body name="bin">
              <geom type="box" size=".1 .1 .02" pos="0 0 .02"/>
              <body name="lid" pos="0 .1 .21">
                <joint name="lid_hinge" type="hinge" axis="-1 0 0" range="0 90"/>
                <geom type="box" size=".1 .1 .004" pos="0 -.10 0" mass=".08"/>
              </body>
              <body name="pedal" pos="0 -.12 .012">
                <joint name="pedal_hinge" type="hinge" axis="1 0 0" range="0 11" damping=".2"/>
                <geom name="pedal_geom" type="box" size=".05 .035 .005" pos="0 -.035 0" mass=".05"/>
              </body>
            </body>
          </worldbody>
          <equality>
            <joint name="pedal_to_lid" joint1="lid_hinge" joint2="pedal_hinge" polycoef="0 6.25 0 0 0"/>
          </equality>
        </mujoco>""")
        report = calibrate_pedal_linkage(root)
        self.assertGreater(report["pedal_hinge_raise_m"], 0.)
        self.assertGreater(report["floor_clearance_m"], 0.)
        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        data = mujoco.MjData(model)
        pedal, lid = model.joint("pedal_hinge"), model.joint("lid_hinge")
        for frame in range(600):
            data.qfrc_applied[pedal.dofadr[0]] = 1.5 * min(frame / 150, 1.)
            mujoco.mj_step(model, data)
        self.assertGreater(float(data.qpos[lid.qposadr[0]]), .7)
        self.assertAlmostEqual(float(data.qpos[lid.qposadr[0]]),
                               6.25 * float(data.qpos[pedal.qposadr[0]]), delta=.02)
        self.assertEqual(model.nu, 0)
