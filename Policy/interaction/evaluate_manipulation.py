"""Frozen actor in physical simulation. Reset each trial at reference frame zero."""

import argparse
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import torch
import warp as wp
from supermimic.envs import SuperMimicEnvCfgArgs
from supermimic.policy.nets import PolicyCfg

from Text2Video.artifacts import sha256, write_json

from .conditions import native_cases, summarize
from .environment import HAND_END
from .events import grasp_start, score
from .inputs import dataset, load, resolve_inputs
from .manipulation import Adapter, ManipulationActor, TaskState
from .paper import bind_policy
from .plant import audit


class Contacts:
    def __init__(self, env, task):
        self.env = env
        model = env.sim.mj_model
        obj = {"bag": "object_tote", "jug": "task_water_jug", "panel": "object_button5"}[task]
        self.target = model.body("target/" + obj).id
        self.owner = torch.tensor(model.geom_bodyid.copy(), device=env.device)
        names = [model.body(i).name for i in range(model.nbody)]
        tip = "robot/right_o6_index_distal"
        masks = [
            [n.startswith("robot/right_o6_" + digit + "_") for n in names]
            for digit in ("thumb", "index", "middle", "ring", "pinky")
        ]
        masks.extend(
            [
                [n == tip for n in names],
                [n.startswith("robot/") and n != tip for n in names],
                [n.startswith("robot/left_o6_") for n in names],
            ]
        )
        self.flags = torch.tensor(masks, device=env.device, dtype=torch.int32).T.contiguous()

    def read(self):
        data = self.env.sim.wp_data
        count = int(data.nacon.numpy()[0])
        geoms = wp.to_torch(data.contact.geom)[:count].long()
        worlds = wp.to_torch(data.contact.worldid)[:count].long()
        depth = wp.to_torch(data.contact.dist)[:count]
        a, b = self.owner[geoms.clamp_min(0)].unbind(-1)
        valid = (
            (worlds >= 0)
            & (worlds < self.env.num_envs)
            & (geoms >= 0).all(-1)
            & (depth <= 0)
            & ((a == self.target) | (b == self.target))
        )
        body = torch.where(a == self.target, b, a)[valid].long()
        hit = self.flags.new_zeros((self.env.num_envs, 8))
        hit.index_add_(0, worlds[valid], self.flags[body])
        hit = hit > 0
        return torch.cat([hit[:, :5].sum(-1, keepdim=True), hit[:, 5:]], -1)


def load_actor(saved, task):
    actor = ManipulationActor
    if "correction.0.weight" in saved["policy"]:
        from .contact_control import ContactManipulationActor

        actor = ContactManipulationActor
    policy = actor(PolicyCfg(**saved["config"]["policy"]), task)
    if "correction.0.weight" in saved["policy"]:
        policy.prepare_buffers(saved["policy"])
    policy.load_state_dict(saved["policy"])
    return policy


@torch.inference_mode()
def evaluate(
    task,
    job,
    output,
    *,
    masked=False,
    diagnostic=False,
    snapshot=None,
    validation=False,
    candidate=None,
    report_only=False,
):
    _, data, inputs = resolve_inputs(task)
    request = load(job / "request.json")
    if (
        request["task"] != task
        or request["data"] != sha256(data / "manifest.json")
        or any(request["inputs"].get(k) != v for k, v in inputs.items())
        or request["method"] != "interaction.world"
    ):
        raise ValueError("Wrong task, training method or reference digest")
    checkpoint = job / "training/ckpt_latest.pt"
    if snapshot is not None:
        if snapshot % 2000 or not 2000 <= snapshot <= 24000:
            raise ValueError("Unexpected snapshot")
        checkpoint = job / f"snapshots/ckpt_{snapshot:07d}.pt"
    if candidate is not None:
        if snapshot is not None or not candidate.resolve().is_relative_to(job.resolve()):
            raise ValueError("Invalid candidate path")
        checkpoint = candidate
    digest = sha256(checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    iteration = saved["iteration"]
    if (candidate is None and not diagnostic and iteration != (snapshot or 24000)) or saved[
        "config"
    ]["algorithm"] != "world":
        raise ValueError("Unexpected checkpoint")
    device = "cuda:0"
    policy = load_actor(saved, task)
    policy.to(device).eval()
    del saved
    cases = native_cases()
    if validation:
        from .conditions import validation_cases

        cases = validation_cases()
    elif diagnostic:
        cases = cases[:1]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "cases.json", [asdict(c) for c in cases])
    args = SuperMimicEnvCfgArgs(
        npz_files=[str(data / "reference_0000.npz")],
        num_envs=len(cases),
        sampling_mode="start",
        obs_noise=False,
        action_noise_std=0,
        reset_noise=False,
        domain_randomization=False,
        record_transitions=False,
        episode_length_s=1e5,
        seed=198,
    )
    torch.manual_seed(args.seed)
    env = Adapter(data)(args, device, evaluation=True)
    try:
        plant = job / "training/plant.json"
        audit(env, output / "plant.json", plant.resolve(strict=True))
        cmd = env.command_manager.get_term("motion")
        io = TaskState(env)
        bind_policy(policy, env, cmd)
        cmd.forced_frame[:] = 0
        cmd.offset[:] = cmd.offset.new_tensor([[*c.xy, np.radians(c.yaw)] for c in cases])
        cmd.start_xy[:] = cmd.offset.new_tensor([c.base for c in cases])
        cmd.elbow[:] = cmd.offset.new_tensor([np.radians(c.arm) for c in cases])
        bias = cmd.offset.new_tensor([c.bias for c in cases])
        push = cmd.offset.new_tensor([c.push for c in cases])
        tick = {"bag": 88, "jug": 260, "panel": 70}[task]
        model = env.sim.mj_model
        pelvis = model.body("robot/pelvis").id
        checks = Contacts(env, task)
        obs, _ = env.reset()
        anchor = cmd.anchor.clone()
        active = torch.ones(len(cases), dtype=torch.bool, device=device)
        states = [io.read()]
        histories = [env.sim.data.qpos.clone()]
        flags = []
        for i in range(len(cmd.hand) - 1):
            state = states[-1].clone()
            state[:, 71:73] += bias
            if task != "panel":
                state[:, HAND_END : HAND_END + 2] += bias
            policy.mask_actor = masked
            action = policy.act_for_frame(obs["policy"], obs["goal"], state, cmd.frame)
            if hasattr(policy, "record_feedback"):
                policy.record_feedback(active)
            env.sim.data.xfrc_applied[:, pelvis, 1] = push if tick <= i < tick + 5 else 0.0
            obs, _, term, timeout, _ = env.step(action)
            active &= ~(term | timeout)
            flags.append(checks.read())
            states.append(io.read())
            histories.append(env.sim.data.qpos.clone())
        states = torch.stack(states).cpu().numpy()
        flags = torch.stack(flags).cpu().numpy()
        active = active.cpu().numpy()
        target = cmd.traj.cpu().numpy()
        mode = "diagnostic" if diagnostic else ("masked" if masked else "full")
        first = cmd.first
        if task == "bag":
            first = grasp_start(dataset()["grasp"], len(flags))
        if validation:
            mode = "validation"
        rows = [
            dict(
                mode=mode,
                name=c.name,
                **score(task, states[:, i], flags[:, i], target, first, active[i]),
            )
            for i, c in enumerate(cases)
        ]
        counts = summarize(rows, [mode], [c.name for c in cases])[mode]
        report = {
            "task": task,
            "iteration": iteration,
            "method": request["method"],
            "mode": mode,
            "sha256": digest,
            "counts": counts,
            "trials": rows,
        }
        if not masked and not validation and not report_only:
            np.savez_compressed(
                output / "physical_rollout.npz",
                qpos=torch.stack(histories).cpu().numpy(),
                origins=io.origins.cpu().numpy(),
                anchors=anchor.cpu().numpy(),
                contacts=flags,
                complete=active,
                fps=50,
            )
            mujoco.mj_saveModel(model, str(output / "scene.mjb"))
        if hasattr(policy, "feedback_metrics"):
            report["feedback"] = policy.feedback_metrics()
        write_json(output / "evaluation.json", report)
        print(task, counts, flush=True)
        return report
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("bag", "jug", "panel"))
    parser.add_argument("job", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    evaluate(
        args.task,
        args.job,
        args.output,
        candidate=args.candidate,
        validation=args.validation,
        report_only=args.report_only,
    )
