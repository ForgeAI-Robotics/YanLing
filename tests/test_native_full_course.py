import unittest
from importlib.util import find_spec
from types import SimpleNamespace

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional Torch policy runtime")
import torch

from Policy.native.course import FullCourse, collection_offset, vary_heading, weighted_indices


class FullTests(unittest.TestCase):
    def test_full_horizon_before_first_update(self):
        for length in (417, 542, 720):
            self.assertEqual(collection_offset(length, 800, False), 0)
            offset = collection_offset(length, 800, True)
            self.assertGreaterEqual(42 + offset, length)
            self.assertEqual(((1040 + offset - offset - 39) * 2) // 5, 400)
            with self.assertRaises(ValueError):
                collection_offset(length, length - 1, True)

    def test_heading(self):
        q = torch.zeros(2, 67)
        q[:, 3] = q[:, 63] = 1
        q[:, 0] = 2
        q[:, 60] = 3
        q[:, 58] = 0.4
        v = torch.zeros(2, 65)
        v[:, 0] = 1
        pivot = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        angle = torch.tensor([torch.pi / 2, 0.0])
        raw = q.clone()
        vary_heading(q, v, pivot, angle, "pedal")
        torch.testing.assert_close(q[0, :2], torch.tensor([1.0, -1.0]))
        torch.testing.assert_close(q[0, 60:62], torch.tensor([1.0, -2.0]))
        torch.testing.assert_close(v[0, :2], torch.tensor([0.0, -1.0]))
        torch.testing.assert_close(q[:, 58], raw[:, 58])
        vary_heading(q, v, pivot, -angle, "pedal")
        torch.testing.assert_close(q, raw)
        vary_heading(q, v, pivot, angle, "chair")
        torch.testing.assert_close(q[:, 58:], raw[:, 58:])

    def test_priority(self):
        valid = torch.tensor([1, 3, 4])
        chosen = weighted_indices(valid, torch.tensor([5.0, 0.0, 4.0, 1.0, 0.0]), 6)
        self.assertEqual(chosen.tolist(), [1, 3, 4, 3, 3, 3])

    def test_partial_and_early_exits(self):
        l = SimpleNamespace(
            t=torch.tensor([9, 9, 3, 9]),
            it=9,
            bank=SimpleNamespace(pedal=False, jug=False, length=10),
            first=torch.ones(4, dtype=torch.bool),
            sim=SimpleNamespace(
                fault=torch.tensor([0, 0, 0, 1]),
                p=SimpleNamespace(q=torch.zeros(4, 66)),
            ),
            withdraw=torch.zeros(4, 2),
        )
        c = FullCourse(l)
        c.complete[:] = torch.tensor([True, False, True, True])
        l.withdraw[3, 1] = 1
        l.sim.p.q[:3, 58] = 0.55
        y = torch.zeros(4, 130)
        y[:, 2] = 0.7
        c.observe(y, l.first)
        self.assertEqual(c.counts.tolist(), [[2, 1, 1, 1, 1], [1, 1, 1, 1, 1]])
        c.restart_window(95)
        self.assertEqual(c.counts.sum().item(), 0)
        l.it = 99
        c.counts.fill_(100)
        c.observe(y, l.first)
        self.assertEqual(c.level, 0)
        self.assertEqual(c.counts[0, 0].item(), 102)

    def test_disturbance_clock_excludes_collection_and_caps_by_level(self):
        loop = SimpleNamespace(t=torch.zeros(1), first=torch.ones(1), bank=SimpleNamespace())
        course = FullCourse(loop)
        for update, expected in [(0, 0), (20, 20), (760, 500), (760, 500)]:
            self.assertEqual(course.disturbance_clock(update, 2500), expected)
        course.restart_window(1000)
        course.level = 1
        self.assertEqual(course.disturbance_clock(760, 2500), 500)
        self.assertEqual(course.disturbance_clock(761, 2500), 501)
        self.assertEqual(course.disturbance_clock(2000, 2500), 1250)
        course.level = 2
        self.assertEqual(course.disturbance_clock(3250, 2500), 2500)
        with self.assertRaises(ValueError):
            course.disturbance_clock(0, 2500)
