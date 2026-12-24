"""Run a sensor-only scalar policy and independently replay its 41 recorded commands."""

from copy import copy, deepcopy

import mujoco as mj
import numpy as np
import torch

from Text2Video.artifacts import sha256, write_json

from . import metrics
from .course import vary_heading
from .grasp import JugGrasp
from .paired_eval import assess
from .scene import Sim


class ScalarReplay:
    def __init__(self, task, model, bank, student, reference):
        self.task = task
        self.held_out_stances = False
        self.model = copy(model)
        self.bank = deepcopy(bank)
        self.bank["limits"] = self.model.jnt_range[self.model.actuator_trnid[:, 0]]
        self.student = student.cpu().eval()
        self.ref = reference
        self.ids = metrics.names(self.model, self.task)
        self.pairs = metrics.topology(self.model, self.task)
        self.forbidden = metrics.forbidden(self.model)
        allowed = self.ids[5:7] + ([self.ids[4]] if self.task == "jug" else [])
        geom = self.model.geom_bodyid
        bad = (self.model.body_rootid[geom] == self.ids[0]) & ~np.isin(geom, allowed)
        floor = (self.model.geom_type == mj.mjtGeom.mjGEOM_PLANE)[:, None] & bad[None, :]
        self.floor = floor | floor.T
        self.qi = torch.as_tensor(self.bank["q"], dtype=torch.long)
        self.f = torch.as_tensor(self.bank["fingers"], dtype=torch.long)
        if self.task == "pedal":
            self.bin = torch.tensor(
                np.r_[model.body("bin").pos, model.body("bin").quat, np.zeros(6)][None]
            )
        self.pivot = self.bin[0, :2].numpy() if self.task == "pedal" else self.ref[0, 58:60]

    def scenario(self, case, fault, seed):
        rng = np.random.default_rng(seed + case)
        m = copy(self.model)
        q = self.ref[0].copy()
        stance = None
        if self.held_out_stances:
            from Policy.stance import StandingStart

            q, stance = StandingStart(m, q, carry_paper=self.task == "pedal").sample(
                seed, case, held_out=True
            )
            if q is None:
                q = self.ref[0].copy()
        shift = rng.uniform(-0.018, 0.018, 2)
        angle = rng.uniform(-6, 6)
        if self.task == "jug":
            q[58:60] += shift
            if fault:
                q[58:60] += [0.14, -0.07]
        else:
            # Equivalent shift of the carrier keeps the desk or bin in canonical axes.
            q[:2] -= shift
            if self.task == "pedal":
                q[60:62] -= shift
                if fault:
                    m.joint("lid_hinge").range[1] = 0.03
            elif fault:
                m.dof_frictionloss[57:59] = 250
        vary_heading(
            torch.from_numpy(q[None]),
            torch.zeros(1, m.nv, dtype=torch.double),
            torch.as_tensor(self.pivot[None]),
            torch.tensor([np.deg2rad(angle)]),
            self.task,
        )
        roll, pitch = rng.uniform(-0.008, 0.008), rng.uniform(-0.006, 0.006)
        if stance is not None:
            roll = pitch = 0.0
        for side, sign in (("left", 1), ("right", -1)):
            for axis, delta in (("roll", roll), ("pitch", pitch)):
                for part, factor in (("hip", sign), ("ankle", -sign)):
                    q[m.joint(f"{side}_{part}_{axis}_joint").qposadr[0]] += factor * delta
        bias = rng.normal(size=3) * 0.002
        frame = int(rng.integers(60, {"jug": 310, "chair": 430, "pedal": 200}[self.task]))
        force = np.zeros(3)
        force[case % 2] = rng.choice([-1, 1]) * 10
        info = {
            "case": case,
            "fault": fault,
            "stance": stance,
            "roll": roll,
            "pitch": pitch,
            "bias": bias.tolist(),
            "push_frame": frame,
            "push": force.tolist(),
            "offset": [*shift, angle],
            "reference_conditioned": False,
        }
        return m, q, rng, info

    @torch.inference_mode()
    def episode(self, case, fault, seed, sensing="live"):
        from .sensor import ObjectStream

        stream = ObjectStream(sensing)
        m, q, rng, info = self.scenario(case, fault, seed)
        if info["stance"] is not None and not info["stance"]["applied"]:
            return dict(info, passed=False, steps=0, veto=["infeasible_stance"])
        bank = self.bank
        history = torch.zeros(10, 1, 93)
        prev = torch.zeros(1, 41)
        last = pre = torch.zeros(1, 29)
        mem = torch.zeros(1, self.student.memsize)
        targets = []
        expected = len(self.ref) - 1
        finger = m.body("right_o6_middle_proximal").id
        trajectories = []
        unsafe = braced = False
        for replay in (False, True):
            d = mj.MjData(m)
            d.qpos[:] = q
            jug = JugGrasp(m, d, bank) if self.task == "jug" else None
            if self.task == "pedal":
                paper = m.equality("right_o6_pregrasped_paper").id
                d.eq_active[paper] = 1
                count = 0
            mj.mj_forward(m, d)
            poses = []
            velocities = []
            bodies = []
            tilt = []
            palm = []
            contacts = []
            held = []
            for i in range(expected + 1):
                poses.append(d.qpos.copy())
                velocities.append(d.qvel.copy())
                bodies.append(d.xpos[self.ids].copy())
                tilt.append(d.xmat[self.ids, 8].copy())
                palm.append(0.5 * (d.xpos[self.ids[10]] + d.xpos[finger]))
                if i == expected:
                    break
                d.xfrc_applied[1, :3] = info["push"] if 0 <= i - info["push_frame"] < 5 else 0
                if not replay:
                    x = Sim.encode(
                        self, torch.from_numpy(d.qpos[None]), torch.from_numpy(d.qvel[None])
                    ).float()
                    x[:, 36:39] = 0
                    x[:, 93:115] = 0
                    x[:, 122:128] = 0
                    x[:, 133 if self.task == "pedal" else 129 :] = 0
                    x[:, 115:118] += torch.tensor(info["bias"] + rng.normal(size=3) * 0.001)
                    x[:, 7:36] += torch.tensor(rng.normal(size=29) * 0.0005)
                    x[:, 39:42] += torch.tensor(rng.normal(size=3) * 0.002)
                    if self.task == "pedal":
                        x[:, 128:130] += torch.tensor(rng.normal(size=2) * 0.002)
                    stream.apply(x, i)
                    prev, last, history, pre, mem = self.student(
                        x, last, history, torch.tensor([i == 0]), prev, pre, mem
                    )
                    targets.append(prev[0].double().numpy().copy())
                cmd = targets[i]
                if jug:
                    jug.step(cmd)
                    held.append(jug.active)
                if self.task == "pedal":
                    count = (
                        count + 1
                        if cmd[-4:].mean() < 0.4 and d.qpos[bank["q"][-4:]].mean() < 0.5
                        else 0
                    )
                    if count >= 2:
                        d.eq_active[paper] = 0
                    held.append(bool(d.eq_active[paper]))
                flags = np.zeros(5)
                for _ in range(round(0.02 / m.opt.timestep)):
                    torque = bank["kp"] * (cmd - d.qpos[bank["q"]]) - bank["kd"] * d.qvel[bank["v"]]
                    d.ctrl[:] = np.clip(torque, -bank["limit"], bank["limit"])
                    mj.mj_step(m, d)
                    if replay:
                        for c in d.contact:
                            if c.dist <= 0 and c.efc_address >= 0:
                                a, b = c.geom
                                unsafe |= bool(self.floor[a, b])
                                braced |= bool(self.forbidden[a, b])
                                if self.pairs[a, b] >= 0:
                                    flags[self.pairs[a, b]] = 1
                contacts.append(flags)
                if d.warning.number.any() or d.qpos[2] < 0.25 or not np.isfinite(cmd).all():
                    return dict(
                        info,
                        fall=True,
                        steps=i + 1,
                        expected=expected,
                        veto=["incomplete"],
                        passed=False,
                    )
            trajectories.append(np.column_stack((poses, velocities)))
        error = float(np.abs(trajectories[0] - trajectories[1]).max())
        r = metrics.measure(
            self.task,
            np.array(poses),
            np.array(velocities),
            np.array(targets),
            np.array(bodies),
            np.array(tilt),
            np.array(contacts),
            bank,
            self.ref,
            fault,
            np.array(palm),
            unsafe,
            metrics.desk_error(d) if self.task == "chair" else None,
        )
        if self.task in ("pedal", "jug"):
            feet = np.asarray(bodies)[-100:, 5:7]
            axes = np.asarray(tilt)[-100:]
            checks = {
                "speed": np.linalg.norm(np.asarray(velocities)[-100:, :2], axis=1).mean() < 0.08,
                "height": np.asarray(poses)[-100:, 2].min() > 0.61,
                "support": (np.asarray(contacts)[-100:, :2] > 0).all(1).mean() >= 0.8,
                "drift": np.linalg.norm(feet - feet.mean(0), axis=-1).max() < 0.03,
                "tilt": axes[:, 5:7].min() > np.cos(np.deg2rad(15)),
                "torso": axes[:, 1].min() > np.cos(np.deg2rad(12)),
            }
            r["terminal_veto"] = [k for k, ok in checks.items() if not ok]
        if self.task == "pedal":
            r["lid_peak_rad"] = float(np.asarray(poses)[:, 58].max())
            r["detached"] = not held[-1]
        if fault:
            travel = float(np.linalg.norm(poses[-1][58:60] - poses[0][58:60]))
            veto = metrics.fault_veto(
                self.task, np.asarray(targets), held, r["contact_milestone"], travel
            )
            if veto:
                r["veto"].append(veto)
        if braced:
            r["veto"].append("asset_support")
        if self.task == "jug" and (held[-1] == fault or (fault and any(held))):
            r["veto"].append("grasp")
        if self.task == "pedal" and held[-1] != fault:
            r["veto"].append("paper_retention")
        if error >= 1e-7:
            r["veto"].append("physical_replay")
        r.update(info, fall=False, error=error, passed=bool(r["passed"] and not r["veto"]))
        return r

    def __call__(self, work, step):
        snapshot = work / ("candidate.pt" if step else "best.pt")
        digest = sha256(snapshot)
        self.student.actor.load_state_dict(
            torch.load(snapshot, map_location="cpu", weights_only=True)["actor"]
        )
        scores = []
        (work / "development" / str(step)).mkdir(parents=True, exist_ok=False)
        for seed in (8416, 9330):
            rows = [
                self.episode(i, f, seed) for f, n in [(False, 24), (True, 12)] for i in range(n)
            ]
            write_json(
                work / "development" / str(step) / f"{seed}.json",
                {"sha256": digest, "seed": seed, "rows": rows},
            )
            scores.append(assess(rows))
        return scores
