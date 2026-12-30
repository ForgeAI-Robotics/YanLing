"""Fit small residual gains using unassisted physical rollouts on training resets."""

import argparse
import fcntl
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from Text2Video.artifacts import sha256, write_json

from . import worker
from .environment import BODY, HAND_END
from .evaluate_manipulation import Contacts
from .evaluate_paper import PhysicalChecks
from .events import grasp_start, score
from .inputs import dataset, load

# Optimize one coefficient per motor group in free motion and during contact.
GROUPS = ("locomotion", "arm", "wrist", "thumb", "finger")
DIM = 2 * len(GROUPS)


def expand(x):
    arm = ("elbow", "shoulder")
    groups = [2 if "wrist" in name else int(any(s in name for s in arm)) for name in BODY]
    groups += [3, 3, 4, 4, 4, 4] * 2
    return x.reshape(-1, 2, len(GROUPS))[:, :, groups]


def quarter(mean):
    x = np.zeros_like(mean)
    x[:DIM] = 0.25
    return x


def grip_parameters(pop):
    return pop[..., DIM : DIM + 8] * np.array([0.06] * 6 + [1.0, 1.0])


def propose(rng, n, mean, std, champion):
    size = (n - 4) // 2
    delta = rng.normal(size=(size, len(mean))) * std
    pop = np.vstack(
        (champion, np.zeros_like(mean), quarter(mean), mean, mean + delta, mean - delta)
    )
    pop[:, :DIM] = pop[:, :DIM].clip(0, 0.6)
    if len(mean) == DIM + 32:
        pop[:, DIM:] = pop[:, DIM:].clip(-1, 1)
        pop[:, DIM + 7] = pop[:, DIM + 7].clip(0, 1)
        pop[6::3, : DIM + 20] = champion[: DIM + 20]
        pop[7::3, DIM + 20 : DIM + 26] = 0
        pop[8::3, DIM + 26 :] = 0
    elif len(mean) in (DIM + 17, DIM + 20):
        pop[:, DIM:] = pop[:, DIM:].clip(-1, 1)
        pop[:, DIM + 7] = pop[:, DIM + 7].clip(0, 1)
        # Include both single-factor proposals alongside joint samples.
        pop[5::6, DIM + 8 :] = 0
        pop[6::6, : DIM + 8] = champion[: DIM + 8]
    elif len(mean) == DIM + 12:
        pop[:, DIM:] = pop[:, DIM:].clip(-1, 1)
        pop[4:8] = quarter(mean)
        pop[4, DIM : DIM + 6] = 0.33
        pop[5, DIM : DIM + 6] = 0.8
        pop[6, DIM + 6 : DIM + 9] = 0.8
        pop[7, DIM : DIM + 3] = 0.55
    elif len(mean) == DIM + 9:
        pop[:, DIM:] = pop[:, DIM:].clip(-1, 1)
        # Controlled ablations of direct palm feedback and object displacement.
        pop[4:7] = quarter(mean)
        pop[4, DIM + 3 : DIM + 6] = 0.5
        pop[5, DIM + 6 :] = 0.7
        pop[6, DIM + 3 :] = 0.45
    elif len(mean) == DIM + 8:
        pop[:, DIM:] = pop[:, DIM:].clip(-1, 1)
        pop[:, -1] = pop[:, -1].clip(0, 1)
        # Matched quarter-scale lag probe, repeated on every generated batch.
        pop[4] = quarter(mean)
        pop[4, -1] = 1
    return pop


def update(pop, rates, mean, std):
    # With equal completion rates, keep lower corrections.
    indices = np.lexsort((np.mean(pop**2, axis=-1), -rates))
    elite = pop[indices[: max(3, len(pop) // 6)]]
    return (
        pop[indices[0]],
        0.15 * mean + 0.85 * elite.mean(0),
        np.maximum(0.012, 0.35 * std + 0.65 * elite.std(0)),
    )


def training_groups(noise):
    """Independent layout, robot and combined draws. Never use evaluation offsets."""
    group = torch.arange(len(noise), device=noise.device) % 3
    offsets = noise * noise.new_tensor([0.009, 0.007, 0.04, 0.008, 0.005, 0.06])
    offsets[group == 0, 3:] = 0
    offsets[group == 1, :3] = 0
    offsets[group == 2] *= 0.6
    return offsets


def balanced_return(success):
    # Full completion dominates, with an additional penalty for a weak group.
    grouped = np.stack([success[:, i::3].mean(1) for i in range(3)])
    return 0.7 * success.mean(1) + 0.3 * grouped.min(0)


class DisposalTeacher:
    """Track the deposit event for training examples only."""

    def __init__(self, env, active):
        self.checks = PhysicalChecks(env)
        self.grip = torch.zeros_like(active, dtype=torch.long)
        self.opened = torch.zeros_like(active)
        self.released = torch.zeros_like(active)
        self.settled = torch.zeros_like(self.grip)
        self.stable = torch.zeros_like(self.grip)

    def step(self, state, held, valid):
        right, hand, pedal = self.checks.contacts()
        self.grip += valid & right & held
        self.opened |= valid & right & held & pedal & (state[:, 79] >= 0.65)
        self.released |= valid & self.opened & ~held & ~hand & (self.grip >= 3)
        inside = self.checks.inside(state)
        still = state[:, HAND_END + 7 : HAND_END + 10].norm(dim=-1) < 0.15
        settled = self.released & ~hand & inside & still
        upright = (
            (state[:, 2] >= 0.6)
            & (1 - 2 * state[:, 4:6].square().sum(-1) >= 0.94)
            & (state[:, 36:39].norm(dim=-1) < 0.25)
            & (state[:, 39:42].norm(dim=-1) < 0.55)
        )
        self.settled = torch.where(valid, (self.settled + 1) * settled, self.settled)
        self.stable = torch.where(valid, (self.stable + 1) * upright, self.stable)

    def passed(self, complete):
        return complete & self.released & (self.settled >= 15) & (self.stable >= 15)


@torch.no_grad()
def simulate(trainer, task, pop, cases, generator, onset):
    env, cmd, device = trainer.env, trainer.command, trainer.device
    paper = task == "pedal"
    size = len(pop)
    gains = torch.as_tensor(expand(pop[:, :DIM]), device=device, dtype=torch.float32)
    trainer.policy.phase_gains = gains.repeat_interleave(cases, 0).transpose(0, 1).contiguous()
    if pop.shape[1] == DIM + 32:
        params = torch.as_tensor(pop[:, DIM + 20 :], device=device, dtype=torch.float32)
        trainer.policy.closure_parameters = params.repeat_interleave(cases, 0)
        pop = pop[:, : DIM + 20]
    if pop.shape[1] in (DIM + 17, DIM + 20):
        channel = "servo_parameters" if pop.shape[1] == DIM + 17 else "approach_parameters"
        for attr, values in (
            ("grip_parameters", grip_parameters(pop)),
            (channel, pop[:, DIM + 8 :]),
        ):
            params = torch.as_tensor(values, device=device, dtype=torch.float32)
            setattr(trainer.policy, attr, params.repeat_interleave(cases, 0))
    elif pop.shape[1] == DIM + 12:
        params = torch.as_tensor(pop[:, DIM:], device=device, dtype=torch.float32)
        trainer.policy.approach_parameters = params.repeat_interleave(cases, 0)
    elif pop.shape[1] == DIM + 9:
        params = torch.as_tensor(pop[:, DIM:], device=device, dtype=torch.float32)
        trainer.policy.servo_parameters = params.repeat_interleave(cases, 0)
    elif pop.shape[1] == DIM + 8:
        params = torch.as_tensor(grip_parameters(pop), device=device, dtype=torch.float32)
        trainer.policy.grip_parameters = params.repeat_interleave(cases, 0)
    lib = cmd.library
    balanced = getattr(trainer, "balanced_resets", False)
    if paper:
        starts = lib.clip_start[
            torch.randperm(len(lib.clip_start), generator=generator, device=device)[:cases]
        ]
        if balanced:
            noise = torch.rand(cases, 6, device=device, generator=generator) * 2 - 1
            offsets = training_groups(noise)
            # Keep the free object registered to the palm at reset only.
            cmd.training_xy = offsets[:, 3:5].repeat(size, 1)
            trainer.offset_log = {"clips": starts.tolist(), "xy": offsets[:, 3:5].tolist()}
    else:
        starts = lib.clip_start[:1].repeat(cases)
        noise = torch.rand(cases, 6, device=device, generator=generator) * 2 - 1
        offsets = noise * noise.new_tensor([0.008, 0.006, 0.032, 0.004, 0.004, 0.02])
        if balanced:
            offsets = training_groups(noise)
            trainer.offset_log = {"offset": offsets.tolist()}
        cmd.offset[:] = offsets[:, :3].repeat(size, 1)
        cmd.start_xy[:] = offsets[:, 3:5].repeat(size, 1)
        cmd.elbow[:] = offsets[:, 5].repeat(size)
    bias = None
    if getattr(trainer, "observe_noise", False):
        # Apply persistent measurement bias to the third group. Manipulation
        # resets in this group use the nominal layout and start pose.
        draw = torch.rand((cases, 2), device=device, generator=generator) * 2 - 1
        ids = torch.arange(cases, device=device) % 3
        shift = draw * draw.new_tensor([0.006, 0.004]) * (ids == 2)[:, None]
        if not paper:
            clean = (ids == 2).repeat(size)
            cmd.offset[clean] = 0
            cmd.start_xy[clean] = 0
            cmd.elbow[clean] = 0
        trainer.offset_log["measured_bias"] = shift.tolist()
        bias = shift.repeat(size, 1)
    cmd.forced_frame[:] = starts.repeat(size)
    ends = lib.last_frame_of(cmd.forced_frame)
    obs, _ = env.reset()
    state = trainer.state_io.read()
    mismatch = (state.view(size, cases, -1) - state[:cases]).abs().max()
    if float(mismatch) > 1e-4 or not torch.equal(cmd.frame, cmd.forced_frame + 1):
        raise ValueError("Unequal physical training resets")
    active = torch.ones(size * cases, dtype=torch.bool, device=device)
    complete = active.clone()
    checks = DisposalTeacher(env, active) if paper else Contacts(env, task)
    states, flags = [state], []
    for _ in range(int((ends - cmd.forced_frame).max())):
        frame = cmd.frame.clone()
        if bias is None:
            action = trainer.act(obs)
        else:
            measured = state.clone()
            measured[:, 71:73] += bias
            if task != "panel":
                measured[:, HAND_END : HAND_END + 2] += bias
            action = trainer.policy.act_for_frame(obs["policy"], obs["goal"], measured, frame)
        obs, _, term, timeout, _ = env.step(action)
        state = trainer.state_io.read()
        valid = active & ~term & ~timeout
        complete &= ~(active & (term | timeout))
        if paper:
            checks.step(state, cmd.grasp[frame], valid)
        else:
            flags.append(checks.read())
            states.append(state)
        active = valid & (frame < ends)
    complete &= ~active
    if paper:
        success = checks.passed(complete).cpu().numpy()
    else:
        traces, flags = torch.stack(states).cpu().numpy(), torch.stack(flags).cpu().numpy()
        target = cmd.traj[: lib.clips[0].length].cpu().numpy()
        if pop.shape[1] in (DIM + 12, DIM + 20):
            end = max(1, cmd.first - 35)
            drift = np.linalg.norm(traces[end, :, -13:-10] - traces[0, :, -13:-10], axis=-1)
            trainer.precontact = {
                "early_touch": (flags[:end, :, 0] > 0).any(0).reshape(size, cases).sum(1).tolist(),
                "mean_displacement_m": drift.reshape(size, cases).mean(1).tolist(),
                "cutoff": end,
            }
        scores = [
            score(task, traces[:, i], flags[:, i], target, onset, ok)
            for i, ok in enumerate(complete.tolist())
        ]
        success = np.array([r["passed"] for r in scores])
    if paper:
        stages = {
            "opened_with_grip": checks.opened.cpu().numpy(),
            "released": checks.released.cpu().numpy(),
            "settled": (checks.settled >= 15).cpu().numpy(),
            "standing": (checks.stable >= 15).cpu().numpy(),
        }
    else:
        stages = {
            "contact": np.array([r["contact_ok"] for r in scores]),
            "progress": np.array([r["progress_ok"] for r in scores]),
            "goal": np.array([r["goal"] for r in scores]),
            "standing": np.array(["terminal_stand" not in r["veto"] for r in scores]),
        }
    trainer.training_stages = {k: v.reshape(size, cases).sum(1).tolist() for k, v in stages.items()}
    return success.reshape(size, cases), float(mismatch)


def run(
    base,
    seed,
    rounds,
    population,
    cases,
    grip=False,
    servo=False,
    approach=False,
    joint=None,
    balanced=False,
    robust=False,
    closure=False,
):
    job = base.parent.parent
    request = load(job / "request.json")
    task = request["task"]
    _, data, inputs = worker.resolve_inputs(task)
    source = job / "evaluation/600/candidate.pt"
    record = load(source.parent / "decision.json")["candidate"]
    if request["inputs"] != inputs or sha256(source) != record["sha256"]:
        raise ValueError("Unverified source actor or input")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    name = "grip-search" if grip else "phase-search"
    if servo:
        name = "servo-search"
    if approach:
        name = "approach-search"
    parent = None
    if joint is not None:
        coarse = load(joint / "request.json")
        result = load(joint / "summary.json")
        if (
            not coarse["grip"]
            or coarse.get("servo")
            or coarse["task"] != task
            or coarse["inputs"] != inputs
            or coarse["teacher"] != record
            or result["purpose"] != "training_only"
            or len(result["gains"]) != DIM + (20 if robust else 8)
            or (robust and not coarse.get("balanced"))
            or result["sha256"] != sha256(joint / "candidate.pt")
        ):
            raise ValueError("Incompatible training proposal")
        parent = {"folder": str(joint.resolve()), "digest": sha256(joint / "summary.json")}
        name, grip, servo = ("aligned-search" if approach else "joint-search"), True, not approach
    if balanced:
        if not approach or joint is None:
            raise ValueError("A calibrated training parent is required")
        name = "robust-search" if robust else "balanced-search"
    if closure:
        name = "closure-search"
    out = base / "calibration" / name / f"seed-{seed}" / stamp
    out.parent.mkdir(parents=True, exist_ok=True)
    lock = (out.parent / "fit.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock.close()
        raise RuntimeError(f"Already running {name} for {task} seed {seed}") from exc
    out.mkdir()
    (out / "training").mkdir()
    print("Phase search", out, flush=True)
    cfg = worker.configuration(task, out / "foundation", data, None)
    cfg.seed = seed
    cfg.reward_profile = "contact-v2"
    cfg.env.num_envs = cases * population
    cfg.env.obs_noise = cfg.env.reset_noise = cfg.env.domain_randomization = False
    cfg.env.action_noise_std = 0.0
    cfg.env.replay_capacity = 32
    cfg.wm_trainer.compile = cfg.policy_trainer.compile = None
    write_json(
        out / "request.json",
        dict(
            request,
            phase="phase-search",
            seed=seed,
            source=str(source),
            teacher=record,
            population=population,
            cases=cases,
            rounds=rounds,
            groups=GROUPS,
            grip=grip,
            servo=servo,
            approach=approach,
            parent=parent,
            balanced=balanced,
            robust=robust,
            closure=closure,
            code_digest=sha256(Path(__file__)),
        ),
    )
    trainer = worker.make_trainer(task, cfg)
    try:
        worker.attach_task(task, trainer)
        plant = job / "training/plant.json"
        worker.audit(trainer.env, out / "training/plant.json", plant.resolve(strict=True))
        saved = torch.load(source, weights_only=False, map_location="cpu")
        trainer.policy.enable_schedule()
        trainer.policy.load_state_dict(saved["policy"])
        trainer.policy.enable_gains()
        if grip:
            trainer.policy.enable_grip()
        if servo:
            trainer.policy.enable_servo()
        if approach:
            trainer.policy.enable_approach()
        if closure:
            trainer.policy.enable_closure()
        trainer.policy.eval()
        trainer.balanced_resets = balanced
        trainer.observe_noise = robust
        cmd = trainer.command
        cmd.cfg.pose_range = {}
        cmd.cfg.velocity_range = {}
        cmd.cfg.joint_position_range = (0.0, 0.0)
        if task != "pedal":
            cmd.cfg.augment = False
        onset = (
            grasp_start(dataset()["grasp"], cmd.library.clips[0].length - 1) if task == "bag" else 0
        )
        rng = np.random.default_rng(seed + (4537 if robust else 0))
        generator = torch.Generator(device=trainer.device).manual_seed(
            seed
            + (137777 if robust else (90109 if balanced else (737 if joint is None else 70107)))
        )
        if closure:
            generator.manual_seed(seed + 243529)
            rng = np.random.default_rng(seed + 103284)
        mean = np.full(DIM, 0.25)
        std = np.full(DIM, 0.14)
        if grip:
            mean = np.r_[mean, np.zeros(8)]
            std = np.r_[std * 0.65, np.full(8, 0.55)]
        if servo and not grip:
            mean = np.r_[mean, np.zeros(3), np.full(3, 0.36), np.full(3, 0.4)]
            std = np.r_[std * 0.42, np.full(3, 0.41), np.full(6, 0.32)]
        if robust:
            parent_weights = torch.load(
                joint / "candidate.pt", weights_only=False, map_location="cpu"
            )["policy"]
            trainer.policy.palm_path.copy_(parent_weights["palm_path"])
            initial = mean = np.asarray(result["gains"])
        elif approach:
            if joint is not None:
                mean = np.asarray(result["gains"])
            mean = np.r_[mean, np.full(6, 0.32), np.zeros(6)]
            std = np.r_[std * 0.23, np.full(6, 0.37), np.full(3, 0.23), np.full(3, 0.32)]
            controller = trainer.policy.approach_controller
            controller.recording = []
            initial = quarter(mean) if joint is None else np.r_[result["gains"], np.zeros(12)]
            pilot = np.tile(initial, (population, 1))
            success, mismatch = simulate(trainer, task, pilot, cases, generator, onset)
            template = controller.fit(torch.as_tensor(success.flatten(), device=trainer.device))
            trainer.policy.palm_path.copy_(template)
            write_json(
                out / "calibration.json",
                {
                    "passed": success.tolist(),
                    "mismatch": mismatch,
                    "offset": template.tolist(),
                    "precontact": getattr(trainer, "precontact", None),
                },
            )
            print("Pilot", success.sum(), "/", success.size, flush=True)
        if joint is not None and approach:
            anchor = initial
            std = np.r_[
                np.full(DIM, 0.028),
                np.full(8, 0.17),
                np.full(6, 0.23),
                np.full(3, 0.10),
                np.full(3, 0.13),
            ]
        elif joint is not None:
            mean = np.r_[result["gains"], np.zeros(9)]
            std = np.r_[np.full(DIM, 0.046), np.full(8, 0.24), np.full(3, 0.28), np.full(6, 0.16)]
            anchor = mean.copy()
        if robust:
            std = np.r_[
                np.full(DIM, 0.018),
                np.full(8, 0.10),
                np.full(6, 0.12),
                np.full(3, 0.035),
                np.full(3, 0.078),
            ]
        if closure:
            mean = anchor = np.r_[mean, np.zeros(12)]
            std = np.r_[std * 0.24, np.full(12, 0.47)]
        champion = mean.copy()
        results = []
        for i in range(rounds):
            pop = propose(rng, population, mean, std, champion)
            if joint is not None:
                pop[4] = anchor
                if approach:
                    pop[5] = anchor
                    pop[5, DIM + 8 : DIM + 14] = 1 / 3
            success, mismatch = simulate(trainer, task, pop, cases, generator, onset)
            hits = success.sum(1)
            rates = balanced_return(success) if balanced else hits
            champion, mean, std = update(pop, rates, mean, std)
            row = {
                "round": i,
                "draws": getattr(trainer, "offset_log", None),
                "stages": trainer.training_stages,
                "precontact": getattr(trainer, "precontact", None),
                "population": pop.tolist(),
                "passed": hits.tolist(),
                "outcomes": success.tolist(),
                "mismatch": mismatch,
                "champion": champion.tolist(),
                "mean": mean.tolist(),
                "std": std.tolist(),
            }
            results.append(row)
            write_json(out / "progress.json", results)
            print(
                task,
                i,
                "previous/prior/quarter/mean",
                hits[:4],
                "best",
                hits.max(),
                "/",
                cases,
                flush=True,
            )
        # Re-rank the final population on fresh training cases. Only development
        # trials may later promote the fixed proposal over the retained policy.
        pop = np.array(
            [np.zeros_like(mean), quarter(mean), mean, champion]
            + [r["champion"] for r in results[:-1]]
            + [r["mean"] for r in results[:-1]]
        )
        if joint is not None:
            pop = np.insert(pop, 2, anchor, axis=0)
        pop = np.vstack([pop[:population], np.tile(mean, (max(0, population - len(pop)), 1))])
        repeats = [simulate(trainer, task, pop, cases, generator, onset)[0] for _ in range(3)]
        totals = np.stack(repeats).sum((0, 2))
        unique = min(population, 2 + 2 * rounds + int(joint is not None))
        rates = balanced_return(np.concatenate(repeats, axis=1)) if balanced else totals
        winner = update(pop[:unique], rates[:unique], mean, std)[0]
        validation = None
        if robust:
            # Fresh draws, two arms only. Both use identical observations per pair.
            # Independent cases are drawn in blocks, repeated actors are separate
            # simulator replicas. No access to comparison or development trials.
            pair = np.stack((anchor, winner))
            matched = np.tile(pair, (population // 2, 1))
            validation = []
            # Preserve the replicate structure when reporting each case.
            for _ in range(3):
                trials = simulate(trainer, task, matched, cases, generator, onset)[0]
                validation.append({"outcomes": trials.tolist(), "draws": trainer.offset_log})
        state = dict(
            saved["policy"],
            phase_gains=torch.as_tensor(expand(winner[:DIM])[0], dtype=torch.float32),
        )
        if grip:
            state["grip_parameters"] = torch.as_tensor(grip_parameters(winner), dtype=torch.float32)
        if servo:
            state["servo_parameters"] = torch.as_tensor(winner[-9:], dtype=torch.float32)
        if approach:
            if closure:
                state["closure_parameters"] = torch.as_tensor(winner[-12:], dtype=torch.float32)
            path = winner[DIM + 8 : DIM + 20] if grip else winner[-12:]
            state["approach_parameters"] = torch.as_tensor(path, dtype=torch.float32)
            state["palm_path"] = trainer.policy.palm_path.cpu()
        checkpoint = out / "candidate.pt"
        torch.save(
            {"policy": state, "config": saved["config"], "iteration": saved["iteration"]},
            checkpoint,
        )
        write_json(
            out / "summary.json",
            {
                "task": task,
                "seed": seed,
                "purpose": "training_only",
                "matched_validation": validation,
                "gains": winner.tolist(),
                "candidates": pop.tolist(),
                "total": cases * 3,
                "outcomes": np.stack(repeats).tolist(),
                "passed": totals.tolist(),
                "sha256": sha256(checkpoint),
                "iteration": record["iteration"],
            },
        )
        print("Training selection", totals[:unique], winner, flush=True)
        return out
    finally:
        trainer.env.close()
        lock.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--population", type=int, default=32)
    parser.add_argument("--cases", type=int, default=24)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--grip", action="store_true")
    group.add_argument("--servo", action="store_true")
    group.add_argument("--approach", action="store_true")
    group.add_argument("--joint", type=Path)
    group.add_argument("--align", type=Path)
    group.add_argument("--balanced", type=Path)
    group.add_argument("--robust", type=Path)
    group.add_argument("--closure", type=Path)
    args = parser.parse_args()
    if args.closure is not None:
        args.robust = args.closure
    if (
        ((args.balanced or args.robust) and args.cases % 3 != 0)
        or args.seed < 0
        or args.rounds < 1
        or args.population < 8
        or args.population % 2
        or not 1 <= args.cases <= 51
    ):
        parser.error("Invalid search budget")
    run(
        args.base.resolve(strict=True),
        args.seed,
        args.rounds,
        args.population,
        args.cases,
        args.grip,
        args.servo,
        args.approach
        or args.align is not None
        or args.balanced is not None
        or args.robust is not None,
        args.joint or args.align or args.balanced or args.robust,
        args.balanced is not None or args.robust is not None,
        args.robust is not None,
        args.closure is not None,
    )
