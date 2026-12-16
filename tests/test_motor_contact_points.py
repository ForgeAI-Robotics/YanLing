import unittest

import mujoco
import numpy as np

from Video2Sim.simulation.contact_audit import ContactAudit


class MotorContactTests(unittest.TestCase):
    def test_loaded_contact_must_reach_the_annotated_point(self):
        model = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <worldbody>
            <body name="left_ankle_roll_link" pos="0 0 0.099"><freejoint/>
              <geom type="sphere" size=".05" mass="2"/>
            </body>
            <body name="work_surface"><geom type="box" size=".4 .4 .05"/></body>
          </worldbody>
        </mujoco>""")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        event = {
            "effector": "left_foot",
            "kind": "press",
            "start_frame": 0,
            "end_frame": 3,
            "target_body": model.body("work_surface").id,
        }
        near = {**event, "point_local_m": [0, 0, 0.05]}
        far = {**event, "point_local_m": [0.20, 0, 0.05]}
        monitor = ContactAudit(model, [near, far], 3)
        for frame in range(3):
            mujoco.mj_step(model, data)
            monitor.sample(data, frame)
        self.assertTrue(monitor.report()[0]["passed"])
        self.assertFalse(monitor.report()[1]["passed"])

    def test_body_feedback_is_local_to_observed_contacts_and_preserves_reset(self):
        from Video2Sim.retargeting.tracking_feedback import contact_window

        times = np.arange(0, 4, 0.05)
        event = {"start_frame": 24, "end_frame": 40, "point_local_m": [0, 0, 0]}
        weights = contact_window(times, [event])
        np.testing.assert_array_equal(weights[:10], 0)
        np.testing.assert_array_equal(weights[24:40], 1)
        np.testing.assert_array_equal(weights[-25:], 0)
        self.assertEqual(contact_window(times, [{**event, "start_frame": 0}])[0], 0)
        np.testing.assert_array_equal(contact_window(times, [{**event, "point_local_m": None}]), 0)

    def test_image_ray_binds_only_the_visible_target_surface(self):
        from Video2Sim.retargeting.contacts import bind_image_anchors

        model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
            <body name="target" pos="0 0 2"><geom type="box" size=".2 .2 .1"/></body>
        </worldbody></mujoco>""")
        poses = model.qpos0[None]
        event = {
            "event_id": "visible",
            "target_body": 1,
            "point_local_m": [0.1, 0.1, 0],
            "image_anchor": {"time_s": 0, "uv_normalized": [0.5, 0.5]},
        }
        miss = {
            **event,
            "event_id": "miss",
            "image_anchor": {"time_s": 0, "uv_normalized": [0.0, 0.0]},
        }
        matrix = np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]])
        camera = (np.eye(3)[None], np.zeros((1, 3)), matrix[None])
        rejected = bind_image_anchors(
            model,
            poses,
            np.array([0]),
            [event, miss],
            camera,
            np.array([0]),
            np.array([100, 100]),
            1,
            0,
        )
        self.assertEqual(rejected, ["miss"])
        np.testing.assert_allclose(event["point_local_m"], [0, 0, -0.1], atol=1e-12)
        self.assertEqual(miss["image_anchor_binding"], "observed_ray_misses_target_part")
