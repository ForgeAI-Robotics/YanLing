import unittest
import xml.etree.ElementTree as ET

import mujoco

from Video2Sim.scene.build import install_reference_bin
from Video2Sim.simulation.goals import box_container


class MeasuredBinTests(unittest.TestCase):
    def test_registered_asset_retains_rest_heights_and_linkage(self):
        root = ET.fromstring("""<mujoco><compiler angle="radian"/><asset/><worldbody>
          <body name="object_bin" pos=".5 1 -.02"><body/></body></worldbody>
          <equality/></mujoco>""")
        install_reference_bin(
            root, {"id": "bin", "parts": [{"id": role} for role in ("base", "foot_pedal", "lid")]}
        )
        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        for name, height in (("pedal_geom", 0.10), ("lid_top", 0.57)):
            geom = model.geom("object_bin_" + name)
            self.assertAlmostEqual(data.geom_xpos[geom.id, 2] + geom.size[2], height)
        self.assertAlmostEqual(model.eq_data[0, 1], 7.2)
        self.assertEqual(box_container(model, "object_bin")["upper_m"][2], 0.526)

    def test_height_check_uses_lower_front_pad_before_press(self):
        import numpy as np

        from Video2Sim.scene.replay_placement import press_heights

        model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <body name="right_ankle_roll_link"><freejoint/>
            <geom type="sphere" pos=".08 -.03 0" size=".01"/>
            <geom type="sphere" pos=".08 .03 -.02" size=".01"/></body>
          <body name="tread" pos="0 0 .09"><geom type="box" size=".1 .1 .01"/></body>
          </worldbody></mujoco>""")
        q = np.tile(model.qpos0, (4, 1))
        q[:, 2] = [0.03, 0.122, 0.09, 0.20]
        event = {
            "kind": "press",
            "effector": "right_foot",
            "target_body": model.body("tread").id,
            "point_local_m": [0, 0, 0.01],
            "start_frame": 2,
        }
        heights = press_heights(model, q, np.arange(4) / 10, [event])[0]
        self.assertGreater(heights["peak_mean_toe_z_m"], 0.10)
        self.assertFalse(heights["cleared_before_press"])
