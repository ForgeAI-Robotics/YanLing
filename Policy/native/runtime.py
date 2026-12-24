"""Assemble one task from a verified motor bank and a pinned motion prior."""

import json
from copy import deepcopy
from types import SimpleNamespace

import torch

from Text2Video.artifacts import sha256
from Video2Sim.simulation.boneseed import EXPORT_SHA256

from .course import FullCourse, collection_offset
from .history import reset_history
from .joint import JointTraining
from .scene import Sim, fixture
from .schedule import Schedule
from .student import Student, net
from .transitions import Bank
from .world import native_world

# Motor profile, temporal rank and initial residual step size.
PROFILES = {
    "pedal": ("native_pd", 320, 3e-6),
    "chair": ("boneseed", 192, 1e-6),
    "jug": ("boneseed", 160, 3.5e-7),
}


class Runtime(JointTraining):
    def __init__(self, options, work, validate=None):
        task = options.task
        profile, rank, rate = PROFILES[task]
        if sha256(options.controller) != EXPORT_SHA256:
            raise ValueError("Unexpected BONES controller")
        n = options.count
        torch.manual_seed(options.seed)
        self.out = work
        self.validate = validate
        self.args = args = SimpleNamespace(
            task=task,
            full_course=True,
            retain_actor_history=False,
            robust=True,
            radial_start=False,
            dynamic_rate=options.mode == "train",
            capacity=800,
            batch=options.batch,
            steps=options.steps,
            actor_lr=rate,
            motor_profile=profile,
            jug_recovery=options.jug_recovery,
            blind_actor=getattr(options, "blind_actor", False),
            blind_dynamics=getattr(options, "blind_dynamics", False),
        )
        self.sim = s = Sim(task, n, fixture(task, options.folder, options.xml, profile))
        self.bank = b = Bank(s, options.folder, "cuda")
        args.prefill_ticks = collection_offset(b.length, args.capacity, True)
        self.student = Student(
            task, rank, options.folder, options.controller, s.p.bank, jug_recovery=args.jug_recovery
        ).cuda()
        self.student.requires_grad_(False)
        self.actor = self.student.actor.requires_grad_(True)
        self.world = native_world(task, options.weights, "cuda")
        self.student.blind_actor = args.blind_actor
        self.world.blind_dynamics = args.blind_dynamics
        self.value = net(b.x.shape[-1] + 41, 1).cuda()
        parent = None
        if options.warm_start:
            path = options.warm_start
            cfg = json.loads((path.parent / "config.json").read_text())
            expected = {
                "digest": b.digest,
                "task": task,
                "motor_profile": profile,
                "rank": rank,
                "xml_sha256": sha256(options.xml),
                "controller": EXPORT_SHA256,
            }
            for flag in ("blind_actor", "blind_dynamics"):
                if cfg.get(flag, False) != getattr(args, flag):
                    raise ValueError(f"Incompatible observation mode: {flag}")
            if cfg.get("jug_recovery", False) != args.jug_recovery:
                raise ValueError("Parent and child recovery profiles must match")
            if any(cfg.get(k) != v for k, v in expected.items()):
                raise ValueError("Incompatible parent training attempt")
            parent = sha256(path)
            state = torch.load(path, map_location="cpu", weights_only=True)
            self.student.load_state_dict(
                torch.load(path.parent / "prior.pt", map_location="cpu", weights_only=True)
            )
            self.actor.load_state_dict(state["actor"])
            self.world.load_state_dict(state["world"])
            self.value.load_state_dict(state["value"] if "value" in state else state["critic"])
            if sha256(path) != parent:
                raise ValueError("Parent changed while loading")
        self.anchor = deepcopy(self.actor).requires_grad_(False)
        self.domain = self.world.body.xi_offset.repeat(n, 1)
        self.domain[:, 0] = torch.as_tensor(s.p.random.friction, device="cuda")
        self.domain[:, -1] = s.fault.float() * 0.05
        self.aopt = torch.optim.Adam(self.actor.parameters(), lr=rate, betas=(0.9, 0.95))
        self.wopt = torch.optim.AdamW(self.world.parameters(), lr=2e-5, weight_decay=0)
        self.vopt = torch.optim.Adam(self.value.parameters(), lr=2e-4)
        self.t = torch.zeros(n, dtype=torch.long, device="cuda")
        self.layout = self.t.clone()
        self.hist = torch.zeros(10, n, 93, device="cuda")
        self.last = torch.zeros(n, 29, device="cuda")
        self.pre = self.last.clone()
        self.prev = torch.zeros(n, 41, device="cuda")
        self.bias = torch.zeros(n, 3, device="cuda")
        self.withdraw = torch.zeros(n, self.student.memsize, device="cuda")
        self.first = torch.ones(n, dtype=torch.bool, device="cuda")
        self.buf = {}
        self.it = self.updates = 0
        b.right_arm = torch.where(torch.as_tensor(s.p.bank["q"][:29], device="cuda") >= 40)[0]
        if len(b.right_arm) != 7:
            raise ValueError("Incompatible G1 arm layout")
        self.course = FullCourse(self)
        self.stances = None
        if not getattr(options, "fixed_stance", False):
            from .stance_bank import StanceBank

            self.stances = StanceBank(s.p.model, b, options.seed)
        self.warm_history = reset_history(self)
        self.reset(self.first.clone())
        self.spec = dict(
            **vars(args),
            count=n,
            seed=options.seed,
            rank=rank,
            parent_sha256=parent,
            stance_bank=self.stances.metadata if self.stances else None,
            motor_order=[s.p.model.joint(s.p.model.actuator_trnid[j, 0]).name for j in range(41)],
            digest=b.digest,
            controller=EXPORT_SHA256,
            xml_sha256=sha256(options.xml),
            observation_width=self.student.width,
            hardware_approved=False,
        )
        (work / "config.json").write_text(json.dumps(self.spec, indent=2))
        torch.save(self.student.state_dict(), work / "prior.pt")

    def make_schedule(self):
        if self.validate is None:
            from .replay import ScalarReplay

            self.validate = ScalarReplay(
                self.args.task,
                self.sim.p.model,
                self.sim.p.bank,
                deepcopy(self.student),
                self.bank.q[0].cpu().double().numpy(),
            )
        # Baseline evaluation uses the same immutable state format as later candidates.
        return Schedule(self, None, self.validate)
