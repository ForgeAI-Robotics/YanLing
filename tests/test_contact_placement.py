import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

from Video2Sim.retargeting.release import audit, waypoints
from Video2Sim.scene.contact_placement import relocate, source_layout
from Video2Sim.simulation.validation import observed_events


class ContactPlacementTests(unittest.TestCase):
    def test_rotates_grounded_object_and_checks_release_above_opening(self):
        model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <body name='pelvis'><freejoint/><geom size='.02'/>
            <body name='right_o6_hand_base_link' pos='0 .5 .6'><geom size='.01'/></body>
          </body><body name='object_receiver' pos='.4 0 .2'><geom size='.01'/></body>
          <body name='object_ball' pos='0 .5 .5'><freejoint/><geom size='.02'/></body>
        </worldbody></mujoco>""")
        receiver = model.body("object_receiver").id
        robot = model.qpos0.copy()
        robot[3:7] = [2**-0.5, 0, 0, 2**-0.5]
        layout = source_layout(model, [{"target_body": receiver}], np.zeros(2), 0, robot)
        np.testing.assert_allclose(layout["object_receiver"]["bearing_xy"], [0, 1], atol=1e-10)
        times = np.arange(40) / 30
        qpos = np.tile(model.qpos0, (len(times), 1))
        event = {
            "target_body": model.body("object_ball").id,
            "effector": "right_hand",
            "end_frame": 12,
            "goal_region": {
                "destination_body": receiver,
                "lower_m": [-0.1, -0.1, 0.1],
                "upper_m": [0.1, 0.1, 0.3],
            },
        }
        goals = waypoints(model, qpos, times, [event], recovery=0.05)[0][2]
        np.testing.assert_allclose(goals[12][0], [0.4, 0, 0.57])
        self.assertLess(goals[29][0][0], goals[12][0][0])
        physics = {
            "release_alignment": [{"object": "object_ball", "measured_detachment_frame": 12}]
        }
        self.assertFalse(audit(model, qpos, times, [event], physics)[0]["passed"])
        qpos[:, :2] = [0.4, -0.5]
        self.assertTrue(audit(model, qpos, times, [event], physics)[0]["passed"])

    def test_relocates_shared_hierarchy_and_free_track_without_changing_robot_or_height(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene.xml"
            path.write_text("""<mujoco><worldbody>
              <body name='pelvis' pos='0 0 .6'><freejoint/><geom size='.04'/></body>
              <body name='object_bin' pos='.4 .1 0'>
                <body name='pedal' pos='.1 0 .08'><joint type='hinge'/><geom size='.02'/></body>
              </body>
              <body name='object_payload' pos='.2 .1 .5'><freejoint name='free'/><geom size='.03'/></body>
            </worldbody></mujoco>""")
            model = mujoco.MjModel.from_xml_path(str(path))
            q = np.tile(model.qpos0, (3, 1))
            free = model.joint("free").qposadr[0]
            q[:, free] += np.linspace(0, 0.2, 3)
            placed, moved = relocate(
                path, model, q.copy(), {"object_bin": [-0.1, 0.02], "object_payload": [0.03, -0.02]}
            )
            np.testing.assert_allclose(placed.body("object_bin").pos, [0.3, 0.12, 0])
            np.testing.assert_allclose(placed.body("pedal").pos, model.body("pedal").pos)
            np.testing.assert_allclose(moved[:, :free], q[:, :free])
            np.testing.assert_allclose(
                moved[:, free : free + 2], q[:, free : free + 2] + [0.03, -0.02]
            )
            np.testing.assert_allclose(moved[:, free + 2 :], q[:, free + 2 :])

    def test_release_metadata_preserves_other_contacts_on_the_same_object(self):
        model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <body name='object_ball'><freejoint/><geom size='.03'/></body>
        </worldbody></mujoco>""")
        common = {"effector": "right_hand", "target_body": 1, "start_frame": 0}
        touch = {
            **common,
            "event_id": "touch",
            "end_frame": 2,
            "kind": "touch",
            "point_local_m": [0.03, 0, 0],
        }
        hold = {
            **common,
            "event_id": "hold",
            "end_frame": 4,
            "kind": "grasp",
            "point_local_m": [0, 0.03, 0],
        }
        events = observed_events(
            model,
            np.arange(6) / 10,
            [touch, hold],
            {
                "side": "right",
                "start_s": 0,
                "end_s": 0.4,
                "opening_start_s": 0.3,
                "source": "observed",
            },
        )
        self.assertEqual(events[0], touch)
        self.assertEqual(events[1]["point_local_m"], hold["point_local_m"])
        self.assertEqual(events[1]["opening_frame"], 3)

    def test_distance_fit_uses_descending_sole_before_loaded_interval(self):
        from Video2Sim.scene.contact_placement import propose

        model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
            <body name="right_ankle_roll_link"><freejoint/><geom size=".015"/></body>
            <body name="left_ankle_roll_link"><geom size=".015"/></body>
            <body name="object_tread" pos=".1 0 .10"><geom size=".02"/></body>
        </worldbody></mujoco>""")
        times = np.arange(12) / 10
        trajectory = np.tile(model.qpos0, (len(times), 1))
        trajectory[:, 0] = 0.15
        trajectory[:, 2] = 0.015
        trajectory[3:6, 2] = [0.17, 0.14, 0.09]
        event = {
            "event_id": "press",
            "effector": "right_foot",
            "kind": "press",
            "target_body": model.body("object_tread").id,
            "point_local_m": [0, 0, 0],
            "start_frame": 7,
            "end_frame": 12,
        }
        shifts, evidence = propose(model, trajectory, [event], [], {}, times=times)
        self.assertEqual(evidence[0]["reachable_contact_frame"], 5)
        np.testing.assert_allclose(shifts["object_tread"], [0.05, 0])
        trajectory[:, 2] = 0.015
        shifts, _ = propose(model, trajectory, [event], [], {}, times=times)
        self.assertEqual(shifts, {})
        trajectory[7:, 1] += 0.08
        shifts, evidence = propose(
            model,
            trajectory,
            [event],
            [],
            {},
            layout={"object_tread": {"bearing_xy": [1.0, 0.0]}},
            times=times,
        )
        np.testing.assert_allclose(shifts["object_tread"], [0.05, 0.08])
        self.assertTrue(evidence[0]["projected_landing_xy"])
        self.assertIsNone(evidence[0]["reachable_contact_frame"])

    def test_one_object_must_fit_both_foot_and_release_regions(self):
        from Video2Sim.scene.replay_placement import _fit

        pedal = (np.eye(2), np.array([0.1, 0.02]), np.array([0.03, 0.03]))
        opening = (np.eye(2), np.array([0.12, 0.04]), np.array([0.03, 0.03]))
        np.testing.assert_allclose(_fit([pedal, opening], 0.22), [0.11, 0.03])
        distant = (np.eye(2), np.array([-0.08, 0.02]), np.array([0.03, 0.03]))
        self.assertIsNone(_fit([pedal, distant], 0.22))
