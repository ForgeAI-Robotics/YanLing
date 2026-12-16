import tempfile
import unittest
from concurrent.futures import Future
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional Torch policy runtime")
import torch

from Policy.native.adaptive_rate import next_rate, verdict
from Policy.native.schedule import Schedule


def panel(normal=17, fault=9, incomplete=1, veto=8):
    return [
        {
            "normal": normal,
            "fault": fault,
            "incomplete": incomplete,
            "vetoed_trials": veto,
        }
        for _ in range(2)
    ]


class OnlineRateTests(unittest.TestCase):
    def test_bounds_and_direction(self):
        self.assertGreater(next_rate(1e-6, 1e-5, 1e-5), 1e-6)
        self.assertLess(next_rate(1e-6, 4e-4, 1e-5), 1e-6)
        self.assertEqual(next_rate(1e-5, 0, 1e-5), 1e-5)
        self.assertEqual(next_rate(1e-7, 0.01, 1e-5), 1e-7)
        self.assertEqual(next_rate(1e-6, 0.0001, 1e-5), 1e-6)

    def test_two_panels(self):
        self.assertEqual(verdict(panel(), panel(normal=18)), "improved")
        self.assertEqual(verdict(panel(), panel()), "flat")
        for row in (panel(incomplete=2), panel(veto=9), panel(normal=23, fault=8)):
            self.assertEqual(verdict(panel(), [panel()[0], row[1]]), "rollback")
        with self.assertRaises(ValueError):
            verdict(panel(), [])

    def test_adam_state_and_recovery(self):
        with tempfile.TemporaryDirectory() as temp:
            windows = []
            loop = SimpleNamespace(
                out=Path(temp),
                updates=10,
                it=840,
                bank=SimpleNamespace(length=417),
                course=SimpleNamespace(restart_window=lambda step: windows.append(step)),
                first=torch.zeros(2, dtype=torch.bool),
                reset=lambda x: None,
            )
            for name, key in [("actor", "aopt"), ("world", "wopt"), ("value", "vopt")]:
                module = torch.nn.Linear(2, 1)
                opt = torch.optim.Adam(module.parameters(), lr=1e-6)
                module(torch.ones(1, 2)).sum().backward()
                opt.step()
                setattr(loop, name, module)
                setattr(loop, key, opt)
            s = Schedule.__new__(Schedule)
            s.l = loop
            s.ceiling = 1e-5
            s.inputs = torch.ones(2, 2)
            s.best_step = 0
            s.pending = None
            s.best = panel()
            s.flat = False
            s.prev = s.probe()
            s.save("best")
            state = loop.aopt.state[loop.actor.weight]
            s.update(False)
            self.assertAlmostEqual(loop.aopt.param_groups[0]["lr"], 1.25e-6, places=15)
            self.assertIs(loop.aopt.state[loop.actor.weight], state)
            before = loop.actor.weight.clone()
            loop.aopt.step()
            f = Future()
            f.set_result(panel(fault=8))
            s.pending = (100, f)
            loop.updates = 101
            self.assertEqual(s.update(False), 417)
            self.assertEqual(loop.replay_floor, 840)
            self.assertEqual(windows, [840])
            torch.testing.assert_close(before, loop.actor.weight)
            self.assertEqual(loop.aopt.state[loop.actor.weight]["step"].item(), 1)
            self.assertAlmostEqual(loop.aopt.param_groups[0]["lr"], 0.625e-6, places=15)
            self.assertTrue(loop.first.all())
