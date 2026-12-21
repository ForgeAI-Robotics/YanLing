"""Ingress -> human -> scene -> G1 body/hands -> contacts -> audit -> replay."""

import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from Text2Video.artifacts import containing_run, index_run, task_run

from .adapters import ingest
from .artifacts import Stages, sha256
from .contracts import write_json

ROOT = Path(__file__).resolve().parents[1]


def _run(
    route,
    source,
    *,
    prompt=None,
    name=None,
    config=None,
    gpu="0",
    work=None,
    scene_spec=None,
    results=None,
    run_directory=None,
):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    bundle = ingest(route, source, prompt=prompt, name=name)
    config = Path(config or ROOT / "config/video2sim.json").resolve()
    from .retargeting.mesh_grasp import resolve_profile

    settings = json.loads(config.read_text())
    lift_profile = resolve_profile(settings)
    resources = {k: (ROOT / v).resolve() for k, v in settings["models"].items()}
    robot = (ROOT / settings["robot"]).resolve()
    motor_weights = None
    motor_policy = None
    actuation = settings["replay"].get("actuation")
    mode = settings["replay"].get("mode", "motor" if actuation else "reference")
    if mode not in ("motor", "reference") or (mode == "motor" and not actuation):
        raise ValueError("Invalid replay mode or missing motor actuation")
    if mode == "motor":
        from .simulation.g1 import Sonic

        motor_weights = (ROOT / actuation["sonic_dir"]).resolve()
        motor_policy = Sonic(motor_weights)
    for path in [robot, *resources.values()]:
        if not path.exists():
            raise FileNotFoundError(path)
    task_root, work, public = task_run(
        Path(results or ROOT / "results"),
        bundle.prompt,
        "video-to-sim",
        route,
        bundle.task,
        work,
        run_directory=run_directory,
    )
    os.environ["YOLO_CONFIG_DIR"] = str(work / "runtime/ultralytics")
    store = Stages(work)
    write_json(work / "input.json", bundle.report())
    write_json(work / "configuration.json", settings)
    code = {
        str(p.relative_to(ROOT)): sha256(p)
        for p in (ROOT / "Video2Sim").rglob("*")
        if p.is_file() and p.suffix in (".py", ".txt")
    }
    common = {
        "code": code,
        "replay_mode": mode,
        "source_sha256": sha256(bundle.video),
        "source_contract": bundle.report(),
        "measured_assets": {p.name: sha256(p) for p in (ROOT / "Video2Sim/assets").glob("*.xml")},
        "measured_objects": settings.get("measured_objects_by_video", {}),
    }
    measured_objects = settings.get("measured_objects_by_video", {}).get(common["source_sha256"], {})
    measured_names = {"object_" + name for name in measured_objects}
    bones = None
    if measured_objects and motor_policy is not None and settings.get("boneseed_bundle"):
        from .simulation.boneseed import Boneseed, require_manipulation

        bones = Boneseed(ROOT / settings["boneseed_bundle"])
    from .perception.media import decode, keyframes

    video = store.run("01_video", common, lambda p: decode(bundle.video, p / "frames"))
    times = np.load(video / "time_s.npy")
    from .perception.human import joints_z_up, reconstruct

    chord_inputs = None
    chord_fingerprint = None
    if route != "interaction":
        from .perception.chord_runtime import resolve_inputs

        files, runtime, chord_fingerprint = resolve_inputs(
            settings["perception"]["chord"], ROOT, bundle.video
        )
        chord_fingerprint["mano_right"] = sha256(resources["mano"] / "MANO_RIGHT.pkl")
        native_mano_hash = chord_fingerprint.get("dynhamr_mano")
        if native_mano_hash and native_mano_hash != chord_fingerprint["mano_right"]:
            raise ValueError("Dyn-HaMR and the O6 hand adapter must use the same right MANO model")
        chord_inputs = (files, runtime)

    def observe(p):
        motion = reconstruct(bundle, times, settings, resources, p, chord_inputs)
        np.save(p / "joints_z_up.npy", joints_z_up(motion, resources["smplx"]))

    human = store.run(
        "02_human",
        {
            **common,
            "settings": settings["perception"],
            "hand_backend_inputs": chord_fingerprint,
            "native_motion": sha256(bundle.motion) if bundle.motion else None,
            "resources": {k: sha256(p) if p.is_file() else str(p) for k, p in resources.items()},
        },
        observe,
    )
    with np.load(human / "human_motion.npz", allow_pickle=False) as f:
        motion = {k: f[k] for k in f.files}
    times = motion["time_s"]
    human_joints = np.load(human / "joints_z_up.npy")
    from .scene.contact_placement import human_headings

    source_heading = human_headings(human_joints)

    from .scene import build

    def register_visual_scene(proposal, process, p, director):
        import cv2

        from .scene.director import orient_scene

        write_json(p / "scene_proposal.json", proposal)
        grounded = [o for o in proposal["objects"] if o["mobility"] != "free"]
        if grounded and settings.get("source_orientation", {}).get("enabled", True):
            source_times = np.load(video / "time_s.npy")
            focus = [
                t
                for event in (process or {}).get("events", [])
                if event["object"] != "ground"
                for t in (event["start_s"], event["end_s"])
            ]
            images = keyframes(
                video / "frames",
                source_times,
                p / "orientation_keyframes",
                count=14,
                focus_times=focus,
            )
            image = cv2.imread(str(video / "frames/000000.png"))
            if image is None:
                raise OSError("Cannot read the first decoded source frame")
            proposal, orientation = orient_scene(
                proposal,
                images,
                source_times,
                human / "body",
                image.shape[:2][::-1],
                director,
                p / "orientation_analysis",
                actor_joints=human_joints,
                actor_times=times,
            )
        else:
            orientation = {
                "mode": "disabled" if grounded else "no_grounded_objects",
                "objects": {o["id"]: {"status": "unverified"} for o in grounded},
            }
        write_json(p / "source_orientation.json", orientation)
        write_json(p / "scene_spec.json", proposal)

    def propose(p):
        from .scene.contact_process import local_native_process, native_catalog
        from .scene.director import analyze_contacts, analyze_demonstration
        from .scene.specification import validate

        native_process = None
        if route == "interaction":
            from .adapters.interaction import placed_scene
            from .retargeting.contacts import infer_native

            placed = placed_scene(bundle, p)
            source_model, source_states = build.native_states(placed.scene, placed.object_motion)
            ground, _ = build.native_ground_height(source_model, 0.0)
            observed_contacts = infer_native(
                source_model,
                source_states,
                human_joints,
                times,
                source_model,
                1.0,
                ground,
                settings["contacts"]["proximity_m"],
                motion["hand_observed"],
            )
            write_json(
                p / "native_contact_points.json",
                [
                    {
                        **event,
                        "target_body": source_model.body(event["target_body"]).name
                        if event["target_body"]
                        else None,
                    }
                    for event in observed_contacts
                ],
            )
            native_process = local_native_process(
                source_model,
                source_states,
                human_joints,
                times,
                motion["hand_observed"],
                settings["contacts"]["proximity_m"],
                bundle.provenance.get("native_grasp"),
                observations=observed_contacts,
            )
        if native_process is not None:
            process = native_process
            write_json(p / "planner_origin.json", {"type": "local_native_geometry"})
        elif scene_spec and route != "interaction":
            proposal = validate(json.loads(Path(scene_spec).read_text()), float(times[-1]))
            write_json(
                p / "planner_origin.json",
                {"type": "explicit_scene_spec", "path": str(Path(scene_spec).resolve())},
            )
            process = proposal.get("contact_process")
        else:
            duration = float(times[-1])
            count = min(
                settings["director"].get("max_contact_frames", 48),
                max(
                    8,
                    int(np.ceil(duration * settings["director"].get("contact_sample_fps", 2))) + 1,
                ),
            )
            images = keyframes(
                video / "frames", np.load(video / "time_s.npy"), p / "keyframes", count=count
            )
            if route == "interaction":
                process = analyze_contacts(
                    bundle.prompt,
                    images,
                    duration,
                    settings["director"],
                    p / "contact_analysis",
                    native_catalog(bundle.scene),
                )
                write_json(p / "planner_origin.json", {"type": "visual_contact_fallback"})
            else:
                indices = np.linspace(0, len(times) - 1, min(count, len(times))).astype(int)
                anchors = [
                    {
                        "time_s": float(times[i]),
                        **{
                            name: human_joints[i, j].tolist()
                            for name, j in (
                                ("pelvis_m", 0),
                                ("left_hand_m", 20),
                                ("right_hand_m", 21),
                                ("left_foot_m", 10),
                                ("right_foot_m", 11),
                            )
                        },
                    }
                    for i in indices
                ]
                director = dict(settings["director"])
                if lift_profile is None or mode != "reference" or not settings.get("contact_calibration"):
                    director["review_tabletop_release"] = False
                process, proposal = analyze_demonstration(
                    bundle.prompt,
                    images,
                    duration,
                    director,
                    p / "director",
                    anchors,
                )
                write_json(p / "planner_origin.json", {"type": "coordinated_visual_scene_analysis"})
        write_json(
            p / "contact_process.json",
            process or {"schema": "legacy_explicit_scene", "status": "not_visually_analyzed"},
        )
        if route == "interaction":
            write_json(
                p / "native.json",
                {"scene": str(bundle.scene), "object_motion": str(bundle.object_motion)},
            )
            write_json(
                p / "source_orientation.json",
                {"mode": "native_scene_and_object_track", "objects": {}},
            )
        else:
            register_visual_scene(proposal, process, p, settings["director"])

    scene = store.run(
        "03_scene_analysis",
        {
            **common,
            "director": settings["director"],
            "human": sha256(human / "human_motion.npz"),
            "native_scene": sha256(bundle.scene) if bundle.scene else None,
            "native_objects": sha256(bundle.object_motion) if bundle.object_motion else None,
            "override": sha256(scene_spec) if scene_spec else None,
            "source_orientation": settings.get("source_orientation", {}),
            "camera_inputs": {
                name: sha256(human / "body" / name)
                for name in ("global_pose.npz", "camera_pose.npz")
                if (human / "body" / name).is_file()
            },
        },
        propose,
    )
    contact_source = scene
    objects = None
    tracking = settings.get("object_observation")
    if route != "interaction" and tracking:
        proposal = json.loads((scene / "scene_spec.json").read_text())
        checkpoint = ROOT / tracking["sam3_checkpoint"]
        if proposal["objects"]:

            def track_objects(p):
                from .perception.objects import observe as observe_objects

                if not checkpoint.is_file():
                    write_json(
                        p / "tracks.json",
                        {"status": "unavailable", "reason": "sam3_weight_missing"},
                    )
                    return
                try:
                    observe_objects(
                        bundle.video, np.load(video / "time_s.npy"), proposal, checkpoint, p
                    )
                except (ImportError, KeyError, OSError, RuntimeError, ValueError) as error:
                    write_json(
                        p / "tracks.json",
                        {"status": "unavailable", "reason": f"{type(error).__name__}: {error}"},
                    )

            objects = store.run(
                "03b_object_observations",
                {
                    **common,
                    "scene": sha256(scene / "scene_spec.json"),
                    "weight_sha256": sha256(checkpoint) if checkpoint.is_file() else None,
                    "tracking": tracking,
                },
                track_objects,
            )

    from .retargeting.body import retarget

    def solve_body(output):
        probe = None
        if settings["retarget"].get("motor_probe", False) and actuation and settings.get("boneseed_bundle"):
            from .simulation.body_probe import make_probe
            from .simulation.boneseed import Boneseed

            policy = bones if bones is not None else Boneseed(ROOT / settings["boneseed_bundle"])
            probe = make_probe(robot, policy, actuation["o6"], motion["time_s"])
        retarget(
            motion, resources, robot, settings["retarget"], output, work / "runtime/retarget",
            replay=probe,
        )

    body = store.run(
        "04_body_retarget",
        {
            **common,
            "human": sha256(human / "human_motion.npz"),
            "robot": sha256(robot),
            "settings": settings["retarget"],
            "o6": actuation.get("o6") if actuation else None,
            "body_probe": settings.get("boneseed_bundle"),
            "templates": sha256(resources["smplx"] / f"SMPLX_{str(motion['gender']).upper()}.npz"),
        },
        solve_body,
    )
    import mujoco

    from .retargeting.fingers import fit

    robot_model = mujoco.MjModel.from_xml_path(str(robot))
    with np.load(body / "robot_body.npz", allow_pickle=False) as f:
        body_motion = {k: f[k] for k in f.files}
    fingers = store.run(
        "05_hand_retarget",
        {
            **common,
            "body": sha256(body / "robot_body.npz"),
            "human": sha256(human / "human_motion.npz"),
        },
        lambda p: fit(
            motion,
            robot_model,
            body_motion["qpos"],
            resources["mano"],
            p / "robot_hands.npz",
            smplx_dir=resources["smplx"],
        ),
    )
    robot_q = np.load(fingers / "robot_hands.npz")["qpos"]
    from .retargeting.contacts import from_proposal, refine

    free_sweep = None
    if motor_policy is not None:
        from .retargeting.motor_synthesis import registered_stance, synthesize

        def replay_without_objects(p):
            tree = build.scene_base(robot, p)
            path = p / "robot_and_floor.xml"
            ET.ElementTree(tree).write(path, encoding="utf-8")
            bare = mujoco.MjModel.from_xml_path(str(path))
            scale = float(body_motion["smpl_scale"][0])
            initial = registered_stance(
                bare,
                robot_q[0],
                human_joints[0, [7, 8], :2].mean(0) * scale,
                source_heading[0],
                motor_policy.default,
            )
            synthesize(
                bare,
                robot_q,
                times,
                motion,
                resources["smplx"] / "SMPLX_NEUTRAL.npz",
                [],
                motor_policy,
                actuation["o6"],
                p,
                stance=initial,
            )

        sweep = store.run(
            "05_motor_sweep",
            {
                **common,
                "hand": sha256(fingers / "robot_hands.npz"),
                "motion": sha256(human / "human_motion.npz"),
                "robot": sha256(robot),
                "actuation": actuation,
            },
            replay_without_objects,
        )
        with np.load(sweep / "motor_synthesis.npz", allow_pickle=False) as recorded:
            free_sweep = (recorded["qpos"], recorded["time_s"])
        sweep_complete = json.loads((sweep / "motor_synthesis.json").read_text())["complete"]

    def assemble(candidate_scene, p, profile):
        p.mkdir(parents=True, exist_ok=True)
        from .retargeting.release import bind_visible, waypoints
        from .scene.contact_placement import relocate, source_layout
        from .scene.contact_process import contact_requirements, select_native
        from .simulation.validation import observed_events

        profile = dict(profile)
        measured_adjustments = profile.pop("measured_motor_adjustments", [])
        prefer_palm_support = profile.pop("prefer_palm_support", False)
        replay_shift = profile.pop("replay_release_shift", None)
        placement = profile.pop("object_placement_xy_m", {})
        clearance = profile.pop("release_clearance_m", 0.07)
        recovery = profile.pop("release_recovery_m", 0.0)
        process = json.loads((candidate_scene / "contact_process.json").read_text())
        if process.get("schema") != "yanling.contact-process.v1":
            process = None
        missing = []
        if route == "interaction":
            from .adapters.interaction import placed_scene

            native_bundle = placed_scene(bundle, p)
            model, q = build.native(robot, native_bundle, body_motion, robot_q, p)
            source_contacts = json.loads(
                (contact_source / "native_contact_points.json").read_text()
            )
            scale = float(body_motion["smpl_scale"][0])
            events = [
                {
                    **event,
                    "target_body": model.body("object_" + event["target_body"]).id
                    if event["target_body"]
                    else 0,
                    "point_local_m": (np.asarray(event["point_local_m"]) * scale).tolist(),
                    "surface_offset_m": event["surface_offset_m"],
                }
                for event in source_contacts
            ]
            if process:
                events, missing = select_native(events, process, model, times)
        else:
            proposal = json.loads((candidate_scene / "scene_spec.json").read_text())
            model, q = build.proposed(robot, proposal, times, body_motion, robot_q, p,
                measured_objects=measured_objects, mesh_bindings=settings.get("mesh_bindings"))
            events = from_proposal(
                proposal,
                times,
                model,
                float(body_motion["smpl_scale"][0]),
                float(body_motion["ground_z"][0]),
            )
            orientation = json.loads((candidate_scene / "source_orientation.json").read_text())
            if orientation.get("camera", {}).get("passed") and any(
                e.get("image_anchor") for e in events
            ):
                import cv2

                from .retargeting.contacts import bind_image_anchors
                from .scene.orientation import cameras

                with (
                    np.load(human / "body/global_pose.npz") as raw,
                    np.load(human / "body/camera_pose.npz") as image,
                ):
                    camera = cameras(raw, image, human_joints[0, 0])
                frame = cv2.imread(str(video / "frames/000000.png"))
                if frame is None:
                    raise OSError("Cannot read the decoded source frame for contact registration")
                missing.extend(
                    bind_image_anchors(
                        model,
                        q,
                        times,
                        events,
                        camera,
                        np.load(video / "time_s.npy"),
                        np.asarray(frame.shape[:2][::-1]),
                        float(body_motion["smpl_scale"][0]),
                        float(body_motion["ground_z"][0]),
                    )
                )
        scale = float(body_motion["smpl_scale"][0])
        layout_events = list(events)
        native_grasp = bundle.provenance.get("native_grasp")
        destinations = [release["destination"] for release in (process or {}).get("releases", [])]
        if native_grasp and native_grasp.get("destination"):
            destinations.append(native_grasp["destination"])
        for destination in destinations:
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object_" + destination)
            if body_id > 0:
                layout_events.append({"target_body": body_id})
        stance = None
        if motor_policy is not None:
            from .retargeting.motor_synthesis import registered_stance

            stance = registered_stance(
                model,
                q[0],
                human_joints[0, [7, 8], :2].mean(axis=0) * scale,
                source_heading[0],
                motor_policy.default,
            )
        layout = source_layout(
            model,
            layout_events,
            human_joints[0, 0, :2] * scale,
            source_heading[0],
            q[0] if stance is None else stance,
        )
        model, q = relocate(p / "scene.xml", model, q, {}, layout=layout)
        lifts = None
        if (
            lift_profile is not None
            and route != "interaction"
            and mode == "reference"
            and settings.get("contact_calibration")
            and not native_grasp
        ):
            from .retargeting.mesh_grasp import observed_lifts

            lifts = observed_lifts(model, q, times, events, process, motion["hand_observed"])
        if not lifts:
            missing.extend(bind_visible(model, times, events, process))
        elif process.get("releases"):
            lifts[-1]["tabletop_release"] = process["releases"][0]
        adjustments = []
        sweep_report = {}
        align_swing = profile.pop("align_swing_to_contact", False)
        if free_sweep is not None:
            from .scene.replay_placement import from_replay

            sweep_events = observed_events(model, times, events, native_grasp)
            from .retargeting.contact_feedback import correct_sweep

            limit = settings.get("repair", {}).get("object_alignment_max_m", 0.22)

            def measure(states, ticks):
                return from_replay(model, q, times, states, ticks, sweep_events, limit=limit)

            def rerun(changes, trial):
                from .retargeting.motor_synthesis import synthesize

                trial_dir = p / "contact_feedback" / f"trial_{trial:02d}"
                trial_dir.mkdir(parents=True, exist_ok=True)
                bare = mujoco.MjModel.from_xml_path(str(sweep / "robot_and_floor.xml"))
                initial = registered_stance(
                    bare, robot_q[0], human_joints[0, [7, 8], :2].mean(0) * scale,
                    source_heading[0], motor_policy.default,
                )
                _, trial_report = synthesize(
                    bare, robot_q, times, motion, resources["smplx"] / "SMPLX_NEUTRAL.npz",
                    [], motor_policy, actuation["o6"], trial_dir, stance=initial, adjustments=changes,
                )
                with np.load(trial_dir / "motor_synthesis.npz") as trace:
                    return trace["qpos"], trace["time_s"], trial_report["complete"]

            proposed, sweep_report, adjustments = correct_sweep(
                measure, rerun, free_sweep, sweep_complete, limit
            )
            governed = {e["object"] for e in sweep_report["events"]}
            measured_retry = {k: v for k, v in placement.items()
                              if k in governed and k in proposed and k in measured_names}
            placement = {k: v for k, v in placement.items() if k not in governed}
            if sweep_complete:
                placement.update(proposed)
                placement.update(measured_retry)
            sweep_report["independent_motor_placement_xy_m"] = measured_retry
            if measured_retry and align_swing:
                from .retargeting.contact_feedback import align_swing_to_contact
                timed = align_swing_to_contact(adjustments, sweep_events, times)
                if timed != adjustments:
                    states, ticks, completed = rerun(timed, len(sweep_report["trials"]))
                    _, measured = measure(states, ticks)
                    sweep_report["contact_timing_trial"] = {
                        "adjustments": timed, "complete": completed, "measurement": measured
                    }
                    if completed and not measured["infeasible_objects"]:
                        adjustments = timed
                        sweep_report["contact_timed_commands"] = adjustments
            sweep_report["complete"] = sweep_complete
        model, q = relocate(p / "scene.xml", model, q, placement)
        write_json(
            p / "scene_alignment.json",
            {
                "translations_xy_m": placement,
                "free_motor_sweep": sweep_report,
                "loaded_motor_adjustments": measured_adjustments,
                "source_layout": layout,
                "orientation_evidence": json.loads(
                    (candidate_scene / "source_orientation.json").read_text()
                ),
            },
        )
        np.savez_compressed(p / "before_contacts.npz", qpos=q, time_s=times)
        fitted_grasp = None
        if native_grasp and profile.get("use_grasp_surface_targets"):
            from .retargeting.grasp import fit_closed_grasp

            effector = native_grasp["side"] + "_hand"
            held = [
                event
                for event in events
                if event.get("kind") == "grasp" and event["effector"] == effector
            ]
            if held:
                event = max(held, key=lambda item: item["end_frame"] - item["start_frame"])
                start = int(np.searchsorted(times, native_grasp["start_s"]))
                end = int(np.searchsorted(times, native_grasp["end_s"]))
                opening = native_grasp.get("opening_start_s")
                if opening is not None and start + 2 < end <= len(times):
                    event.update(start_frame=start, end_frame=end)
                    q, fitted_grasp, grasp_report = fit_closed_grasp(
                        model,
                        q,
                        times,
                        event,
                        opening,
                        extended_search=profile["iterations"] >= 70,
                        palm_supported=prefer_palm_support
                        and native_grasp.get("palm_supported", False),
                        destination="object_" + native_grasp["destination"]
                        if native_grasp.get("destination")
                        else None,
                        medial_until_s=native_grasp.get("medial_until_s"),
                        replay_release_shift=replay_shift,
                    )
                    fitted_grasp["event"] = event
                    write_json(p / "o6_grasp_adaptation.json", grasp_report)
        if any(
            event.get("kind") == "press" and event["effector"].endswith("_foot") for event in events
        ):
            profile["use_sole_targets"] = True
        write_json(p / "contacts.json", events)
        retarget_scale = float(body_motion["smpl_scale"][0])
        wrist_targets = human_joints[:, [20, 21]].copy() * retarget_scale
        wrist_targets[..., 2] -= float(body_motion["ground_z"][0]) * retarget_scale
        hand_joints = [j for j in range(robot_model.njnt) if "_o6_" in robot_model.joint(j).name]
        hand_addresses = [model.joint(robot_model.joint(j).name).qposadr[0] for j in hand_joints]
        source_addresses = [robot_model.jnt_qposadr[j] for j in hand_joints]
        hand_targets = (
            q[:, hand_addresses].copy()
            if fitted_grasp is not None
            else robot_q[:, source_addresses]
        )
        calibration_enabled = settings.get("contact_calibration", False)
        if calibration_enabled:
            from .retargeting.calibration import prepare_motion

            protected = fitted_grasp["event"]["effector"] if fitted_grasp else None
            if not np.array_equal(q[:, hand_addresses], hand_targets):
                raise ValueError("Unexpected O6 change before calibration")
            q = prepare_motion(model, q, times, protected)
            np.savez_compressed(p / "source_hand_targets.npz", targets=hand_targets, time_s=times)
        if lifts:
            from .retargeting.grasp_search import select_grasp

            q, report = select_grasp(
                model, q, times, events, lifts, lift_profile, p / "scene.xml", p / "grasp_search"
            )
            write_json(p / "contacts.json", events)
            write_json(p / "o6_grasp_adaptation.json", report["mesh_grasp"])
        else:
            q, report = refine(
                model,
                q,
                times,
                events,
                robot_model.nq,
                calibrate_contacts=calibration_enabled,
                bound_reference=calibration_enabled and mode == "reference",
                wrist_targets=wrist_targets,
                fitted_grasp=fitted_grasp,
                release_waypoints=waypoints(
                    model,
                    q,
                    times,
                    observed_events(model, times, events, native_grasp),
                    clearance=clearance,
                    recovery=recovery,
                ),
                **profile,
            )
        changed = not np.array_equal(q[:, hand_addresses], hand_targets)
        if changed and not calibration_enabled:
            raise ValueError("Body refinement altered the retargeted O6 joint targets")
        report["source_hand_targets_preserved"] = fitted_grasp is None and not changed
        report["hand_calibration_max_rad"] = float(
            np.max(np.abs(q[:, hand_addresses] - hand_targets), initial=0)
        )
        report["calibration_enabled"] = calibration_enabled
        report["o6_grasp_adaptation"] = fitted_grasp is not None or bool(lifts)
        np.savez_compressed(
            p / "reference.npz",
            qpos=q,
            time_s=times,
            hand_observed=motion["hand_observed"],
            joint_names=np.array([model.joint(i).name for i in range(model.njnt)]),
        )
        report.update(
            contact_requirements(events, process, motion["hand_observed"], times, missing)
        )
        write_json(p / "contact_report.json", report)

        from .replay import assess

        audit = assess(model, q, times, motion["hand_observed"], report)
        addresses = [
            robot_model.jnt_qposadr[j]
            for j in range(robot_model.njnt)
            if robot_model.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
            and "_o6_" not in robot_model.joint(j).name
        ]
        audit["max_body_joint_deviation_rad"] = float(
            np.max(np.abs(q[:, addresses] - robot_q[:, addresses]))
        )
        if motor_policy is not None:
            from .retargeting.motor_synthesis import synthesize

            # Free objects may have moved during scene registration. Only reuse the G1 stance.
            motor_initial = q[0].copy()
            motor_initial[:7] = stance[:7]
            from .simulation.g1 import JOINT_NAMES

            for name in JOINT_NAMES:
                address = model.joint(name).qposadr[0]
                motor_initial[address] = stance[address]
            command, synthesis = synthesize(
                model,
                q,
                times,
                motion,
                resources["smplx"] / "SMPLX_NEUTRAL.npz",
                observed_events(model, times, events, native_grasp),
                motor_policy,
                actuation["o6"],
                p,
                stance=motor_initial,
                adjustments=[*adjustments, *measured_adjustments],
                press_assist_n=actuation.get("reference_press_assist_n", 0.0),
            )
            if synthesis["complete"]:
                from .retargeting.tracking_feedback import fit as fit_tracking

                command = fit_tracking(
                    p / "scene.xml",
                    model,
                    command,
                    times,
                    observed_events(model, times, events, native_grasp),
                    motor_policy,
                    actuation["o6"],
                    p / "tracking_feedback",
                )
            if synthesis.get("assisted_diagnostic_trial") is not None and synthesis["complete"]:
                from scipy.spatial.transform import Slerp

                from .retargeting.human_motor import quat
                from .simulation.g1 import rotation

                ordinal = synthesis["assisted_diagnostic_trial"]
                assisted = synthesis["attempts"][ordinal]
                with np.load(p / "assisted_diagnostic.npz", allow_pickle=False) as trace:
                    ticks, states = trace["time_s"], trace["qpos"]
                if assisted["fall_tick"] is None and ticks[-1] >= times[-1]:
                    trial = command.copy()
                    for address in (*range(3), *(model.joint(name).qposadr[0] for name in JOINT_NAMES)):
                        trial[:, address] = np.interp(times, ticks, states[:, address])
                    trial[:, 3:7] = quat(Slerp(ticks, rotation(states[:, 3:7]))(times))
                    trial[0] = states[0]
                    fitted = fit_tracking(
                        p / "scene.xml", model, trial, times,
                        observed_events(model, times, events, native_grasp),
                        motor_policy, actuation["o6"], p / "assisted_tracking_feedback",
                    )

                    def fit_score(folder):
                        report_path = p / folder / "selection.json"
                        if not report_path.exists():
                            return ()
                        summary = json.loads(report_path.read_text())
                        return tuple(summary["attempts"][summary["selected"]]["score"])

                    if fit_score("assisted_tracking_feedback") > fit_score("tracking_feedback"):
                        command = fitted
                        synthesis["body_command_source"] = "assisted_synthesis"
                        write_json(p / "motor_synthesis.json", synthesis)
            np.savez_compressed(p / "motor_reference.npz", qpos=command, time_s=times)
        return audit

    def candidate_inputs(candidate):
        from .simulation.validation import observed_events

        candidate_model = mujoco.MjModel.from_xml_path(str(candidate / "scene.xml"))
        command_file = "motor_reference.npz" if motor_policy is not None else "reference.npz"
        with np.load(candidate / command_file, allow_pickle=False) as motion_file:
            candidate_qpos = motion_file["qpos"]
        events = json.loads((candidate / "contacts.json").read_text())
        return (
            candidate_model,
            candidate_qpos,
            observed_events(candidate_model, times, events, bundle.provenance.get("native_grasp")),
        )

    with np.load(fingers / "robot_hands.npz", allow_pickle=False) as hand_data:
        fidelity_targets = hand_data.get("source_fingertip_targets", None)

    from .retargeting.human_prior import human_skeleton, tracking_metrics

    template = resources["smplx"] / f"SMPLX_{str(motion['gender']).upper()}.npz"
    source_body = human_skeleton(body / "surface_input.npz", template)

    def body_metrics(model, states):
        if len(states) != len(source_body):
            return {"status": "incomplete_replay"}
        return tracking_metrics(model, states, source_body, 1.0 / np.median(np.diff(times)))

    def source_fidelity(model, states, reference, events):
        from .evaluation.fidelity import assess

        return assess(
            model,
            states,
            reference,
            times,
            motion["time_s"],
            human_joints,
            float(body_motion["smpl_scale"][0]),
            float(body_motion["ground_z"][0]),
            fidelity_targets,
            motion["hand_observed"],
            events=events,
            **settings["replay"].get("fidelity", {}),
        )

    def audit_motion(model, reference, states, events, physics, output, candidate):
        from .retargeting.release import audit as audit_release
        from .scene.contact_placement import heading_error
        from .scene.orientation import relative_audit

        retargeted = source_fidelity(model, reference, reference, events)
        realized = source_fidelity(model, states, reference, events)
        retargeted["coordination"] = body_metrics(model, reference)
        realized["coordination"] = body_metrics(model, states)
        release_checks = physics["release_tracking"]
        failures = [f"retargeted_{code}" for code in retargeted["failure_codes"]]
        failures.extend(f"executed_{code}" for code in realized["failure_codes"])
        if not physics["hand_tracking_passed"]:
            failures.append("executed_hand_joint_tracking_failed")
        if any(not event["detachment_tracking_passed"] for event in release_checks):
            failures.append("executed_hand_detachment_tracking_failed")
        heading = heading_error(states, source_heading, events)
        release_pose = audit_release(model, states, times, events, physics)
        registration = json.loads((candidate / "scene_alignment.json").read_text())
        sweep_evidence = registration.get("free_motor_sweep", {})
        if sweep_evidence.get("events"):
            physics["acceptance_checks"]["replay_contact_placement"] = (
                sweep_evidence["complete"] and not sweep_evidence["infeasible_objects"]
            )
        evidence = registration["orientation_evidence"]
        facing_events = list(events)
        for event in events:
            if region := event.get("goal_region"):
                facing_events.append(
                    {
                        **event,
                        "target_body": region["destination_body"],
                        "start_frame": event["end_frame"] - 1,
                    }
                )
        checks = relative_audit(
            model,
            states,
            facing_events,
            registration["source_layout"],
            human_joints[:, 0, :2] * float(body_motion["smpl_scale"][0]),
            source_heading,
            limit_deg=settings["replay"].get("max_relative_object_heading_error_deg", 25),
        )
        geometry_passed = all(
            o["status"] == "visual_reprojection_passed" for o in evidence["objects"].values()
        )
        relative_passed = geometry_passed and all(c["passed"] for c in checks)
        physics["acceptance_checks"]["source_contact_heading"] = heading <= settings["replay"].get(
            "max_contact_heading_error_deg", 25
        )
        physics["acceptance_checks"]["source_relative_object_orientation"] = relative_passed
        support_fit = json.loads((candidate / "contact_report.json").read_text()).get("support_fit")
        if support_fit is not None:
            physics["acceptance_checks"]["reference_support"] = support_fit["passed"]
        physics["acceptance_checks"]["release_pose_and_clearance"] = all(
            item["passed"] for item in release_pose
        )
        if motor_policy is not None:
            synthesis = json.loads((candidate / "motor_synthesis.json").read_text())
            selected = synthesis["attempts"][synthesis["selected"]]
            physics["acceptance_checks"]["human_motor_synthesis"] = synthesis["complete"] and all(
                check["passed"] for check in selected["contacts"]
            )
        physics["passed"] = all(physics["acceptance_checks"].values())
        physics["keyframe_heading_error_deg"] = heading
        physics["relative_object_orientation"] = {
            "passed": relative_passed,
            "source_evidence_passed": geometry_passed,
            "keyframes": checks,
            "source_mode": evidence["mode"],
        }
        physics["release_pose"] = release_pose
        write_json(output / "physics.json", physics)
        audit = {
            "passed": not failures,
            "failure_codes": failures,
            "retargeted_against_source": retargeted,
            "executed_against_source": realized,
            "executed_hand_against_robot_reference": physics["hand_joint_tracking"],
            "executed_release_against_robot_reference": release_checks,
            "relative_object_orientation": physics["relative_object_orientation"],
        }
        write_json(output / "motion_fidelity.json", audit)
        write_json(output / "source_fidelity.json", realized)
        return audit

    def screen_physics(candidate, output):
        from .scene.contact_placement import propose
        from .simulation.constraints import rollout

        model, qpos, events = candidate_inputs(candidate)
        report, states = rollout(
            candidate / "scene.xml",
            qpos,
            times,
            events,
            output,
            motor_policy=motor_policy,
            motor_control=actuation.get("o6") if motor_policy is not None else None,
        )
        fidelity = audit_motion(model, qpos, states, events, report, output, candidate)
        motor_evidence = report
        measurement_states = states
        if bones is not None and report["passed"]:
            motor_evidence, measurement_states = rollout(
                candidate / "scene.xml", states, times, events, output / "boneseed",
                motor_policy=bones, motor_control=actuation["o6"], mechanism_reference=qpos,
            )
            motor_evidence["coordination"] = body_metrics(model, measurement_states)
            require_manipulation(motor_evidence)
            write_json(output / "boneseed/physics.json", motor_evidence)
            report["acceptance_checks"]["boneseed_tracking"] = motor_evidence["passed"]
            report["passed"] = motor_evidence["passed"]
            write_json(output / "physics.json", report)
        from .simulation.goals import release_feedback

        alignment = json.loads((candidate / "scene_alignment.json").read_text())
        placement, placement_evidence = propose(
            model,
            states,
            events,
            report["contact_point_checks"],
            alignment["translations_xy_m"],
            limit=settings.get("repair", {}).get("object_alignment_max_m", 0.22),
            layout=alignment["source_layout"],
            times=times,
        )
        if (
            motor_policy
            and not placement
            and not all(check["passed"] for check in report["contact_point_checks"])
        ):
            # A lower lift on independent replay can obscure a reachable landing.
            # Use the first physical pass for distance fitting and re-test both passes.
            with np.load(candidate / "motor_synthesis.npz") as integrated:
                indices = np.searchsorted(integrated["time_s"], times)
                if indices[-1] < len(integrated["qpos"]):
                    generated = integrated["qpos"][indices]
                    placement, placement_evidence = propose(
                        model,
                        generated,
                        events,
                        report["contact_point_checks"],
                        alignment["translations_xy_m"],
                        limit=settings.get("repair", {}).get("object_alignment_max_m", 0.22),
                        layout=alignment["source_layout"],
                        times=times,
                    )
        if motor_policy:
            # A balanced trial may preserve a grasp by leaving the foot on the floor.
            # A different upright trial can independently supply the missing landing evidence.
            synthesis = json.loads((candidate / "motor_synthesis.json").read_text())
            for item in synthesis.get("reachable_press_points", []):
                name = item["object"]
                if (
                    item["reachable_contact_frame"] is None
                    or name in placement
                    or name not in alignment["source_layout"]
                ):
                    continue
                delta = np.asarray(item["reachable_xy_error_m"])
                if np.linalg.norm(delta) < 0.003:
                    continue
                offset = np.asarray(alignment["translations_xy_m"].get(name, (0, 0))) + delta
                limit = settings.get("repair", {}).get("object_alignment_max_m", 0.22)
                placement[name] = (
                    offset * min(1, limit / max(np.linalg.norm(offset), 1e-12))
                ).tolist()
                placement_evidence.append({**item, "source": "alternate_upright_motor_trial"})
        for event in alignment.get("free_motor_sweep", {}).get("events", []):
            placement.pop(event["object"], None)
        next_motor_adjustments = []
        if measured_names and motor_policy and motor_evidence["fall_frame"] is None:
            from .scene.replay_placement import from_replay, joint_contact_shift

            prior = alignment["translations_xy_m"]
            limit = settings.get("repair", {}).get("object_alignment_max_m", 0.22)
            shifts, measured = from_replay(
                model, qpos, times, measurement_states, times, events, previous=prior, limit=limit
            )
            joint_shifts, limb_xy = joint_contact_shift(measured, prior, limit)
            shifts.update(joint_shifts)
            from .retargeting.contact_feedback import measured_press_adjustments

            next_motor_adjustments = measured_press_adjustments(
                measured, {check["event_id"] for check in motor_evidence["contact_point_checks"]
                           if check["kind"] == "press" and not check["passed"]}, shifts, limb_xy)
            failed_parts = {check["target_body"] for check in motor_evidence["contact_point_checks"]
                            if check["kind"] == "press" and not check["passed"]}
            for name in measured_names.intersection(shifts):
                if any(model.body_rootid[model.body(part).id] == model.body(name).id for part in failed_parts):
                    placement[name] = (np.array(prior.get(name, (0, 0))) + shifts[name]).tolist()
                    placement_evidence.append({"object": name, "source": "independent_motor_crossing",
                                               "events": measured["events"]})
        return {
            "passed": report["passed"],
            "replay_release_shift": release_feedback(report),
            "held_contact_fraction": report["held_contact_fraction"],
            "fidelity_warnings": fidelity["failure_codes"],
            "acceptance_checks": report["acceptance_checks"],
            "leg_quality": report.get("leg_quality", {}),
            "loaded_contact_count": sum(
                check["passed"] for check in report["contact_point_checks"]
            ),
            "loaded_contact_coverage": sum(
                check["loaded_contact_fraction"] for check in report["contact_point_checks"]
            ),
            "next_placement_xy_m": placement,
            "next_motor_adjustments": next_motor_adjustments,
            "placement_evidence": placement_evidence,
            **report["acceptance_checks"],
        }

    def repair(p):
        from .repair import solve_loop
        from .scene.revision import revise_scene

        def revise(previous, diagnostic, destination, attempt, deadline):
            revised = revise_scene(
                previous,
                diagnostic,
                destination,
                attempt,
                deadline,
                bundle,
                video,
                times,
                human_joints,
                settings["director"],
            )
            if route != "interaction":
                proposal = json.loads((revised / "scene_spec.json").read_text())
                process = json.loads((revised / "contact_process.json").read_text())
                register_visual_scene(
                    proposal,
                    process,
                    revised,
                    {**settings["director"], "deadline_monotonic": deadline},
                )
            else:
                write_json(
                    revised / "source_orientation.json",
                    {"mode": "native_scene_and_object_track", "objects": {}},
                )
            return revised

        repair_config = {
            **settings.get("repair", {}),
            "allow_geometry_revision": route != "interaction" and scene_spec is None,
            "release_pose_candidates": True,
        }
        solve_loop(
            scene,
            p,
            assemble,
            revise,
            repair_config,
            settings["replay"],
            screen=screen_physics,
        )

    repair_stage = store.run(
        "06_scene_and_contacts",
        {
            **common,
            "body": sha256(body / "robot_body.npz"),
            "hands": sha256(fingers / "robot_hands.npz"),
            "scene_stage": store.state["03_scene_analysis"]["signature"],
            "source_objects": sha256(bundle.object_motion) if bundle.object_motion else None,
            "contacts": settings["contacts"],
            "repair": settings.get("repair", {}),
            "quality_limits": settings["replay"],
            "contact_placement_revision": 4,
            "upright_mesh_grasp": lift_profile,
            "mesh_bindings": settings.get("mesh_bindings", []),
            "contact_calibration": settings.get("contact_calibration", False),
        },
        repair,
    )
    repair_report = json.loads((repair_stage / "repair_report.json").read_text())
    if not repair_report["selected_candidate"]:
        raise RuntimeError(
            "Automatic repair produced no valid candidate; see "
            + str(repair_stage / "repair_report.json")
        )
    assembled = Path(repair_report["selected_candidate"])
    scene = Path(repair_report["selected_scene"])
    from .replay import render

    def replay(p):
        model = mujoco.MjModel.from_xml_path(str(assembled / "scene.xml"))
        q = np.load(assembled / "reference.npz")["qpos"]
        report = json.loads((assembled / "assessment.json").read_text())
        write_json(p / "assessment.json", report)
        render(
            model,
            q,
            times,
            p / "replay.mp4",
            settings["replay"]["width"],
            settings["replay"]["height"],
        )
        render(model, q, times, p / "hands.mp4", 640, 480, True)

    rendered = store.run(
        "07_replay",
        {
            **common,
            "scene": sha256(assembled / "scene.xml"),
            "reference": sha256(assembled / "reference.npz"),
            "render": settings["replay"],
        },
        replay,
    )

    def physical_replay(p):
        from .simulation.validation import validate_reference

        model, q, events = candidate_inputs(assembled)
        write_json(p / "physical_contacts.json", events)
        _report, states, corrected = validate_reference(
            assembled / "scene.xml",
            q,
            times,
            events,
            p,
            motor_probe=settings["replay"].get("o6_motor_probe"),
            motor_policy=motor_policy,
            o6=actuation.get("o6") if actuation else None,
        )
        audit_motion(model, q, states, events, _report, p, assembled)
        from .replay import assess

        original_audit = json.loads((assembled / "assessment.json").read_text())
        contact_reassessment = {
            "status": "geometric_target_alignment_not_reassessed",
            "upstream_contact_evidence": original_audit["contacts"],
            "physical_holding_passed": _report["holding_passed"],
            "physical_goal_passed": _report["goal_passed"],
        }
        actual_audit = assess(model, states, times, motion["hand_observed"], contact_reassessment)
        actual_audit["mode"] = _report["mode"]
        actual_audit["limitations"] = _report["limitations"] + [
            "Geometric contact target coverage has not been reassessed for the corrected candidate."
        ]
        write_json(p / "physical_assessment.json", actual_audit)
        write_json(
            p / "corrected_assessment.json",
            assess(model, corrected, times, motion["hand_observed"], contact_reassessment),
        )
        if bones is not None:
            from .simulation.constraints import rollout

            target = p / "boneseed"
            verification, executed = rollout(
                assembled / "scene.xml", states, times, events, target,
                motor_policy=bones, motor_control=actuation["o6"],
                mechanism_reference=q,
            )
            write_json(target / "physics.json", require_manipulation(verification))
            render(model, executed, times, target / "replay.mp4", 800, 600,
                   mode="BONES-SEED 100k motor replay")
        guided = assembled / "assisted_diagnostic.npz"
        if guided.is_file():
            with np.load(guided, allow_pickle=False) as trace:
                render(
                    model, trace["qpos"], trace["time_s"], p / "assisted-synthesis.mp4",
                    800, 600, mode="Assisted reference synthesis",
                )
        label = (
            "physics; G1 and O6 torque motors"
            if motor_policy
            else "physics; constrained robot, free objects"
        )
        render(
            model,
            corrected,
            times,
            p / "corrected-reference.mp4",
            settings["replay"]["width"],
            settings["replay"]["height"],
        )
        render(
            model,
            states,
            times,
            p / "physical-hands.mp4",
            640,
            480,
            True,
            mode=label,
        )
        render(
            model,
            states,
            times,
            p / "physical-replay.mp4",
            settings["replay"]["width"],
            settings["replay"]["height"],
            mode=label,
        )

    physical = store.run(
        "08_physics",
        {
            **common,
            "human_motion": sha256(human / "human_motion.npz"),
            "body_mapping": sha256(body / "robot_body.npz"),
            "hand_mapping": sha256(fingers / "robot_hands.npz"),
            "scene": sha256(assembled / "scene.xml"),
            "reference": sha256(assembled / "reference.npz"),
            "contacts": sha256(assembled / "contacts.json"),
            "source_orientation": sha256(assembled / "scene_alignment.json"),
            "o6_motor_probe": settings["replay"].get("o6_motor_probe"),
            "actuation": actuation,
            "boneseed_bundle": settings.get("boneseed_bundle"),
            "fidelity": settings["replay"].get("fidelity", {}),
        },
        physical_replay,
    )
    physical_report = json.loads((physical / "physics.json").read_text())
    physical_selection = json.loads((physical / "selection.json").read_text())
    fidelity_report = json.loads((physical / "source_fidelity.json").read_text())
    motion_fidelity_report = json.loads((physical / "motion_fidelity.json").read_text())
    external_without_objects = False
    if route != "interaction":
        process = json.loads((scene / "contact_process.json").read_text())
        external_without_objects = (
            process.get("schema") == "yanling.contact-process.v1"
            and not process["objects"]
            and all(item["status"] != "unknown" for item in process["coverage"].values())
        )
    bones_passed = (
        json.loads((physical / "boneseed/physics.json").read_text())["passed"]
        if bones is not None else None
    )
    measured_verified = bool(measured_objects and (mode == "reference" or bones_passed))
    accepted = (
        (route == "interaction" or external_without_objects or measured_verified)
        and (not measured_objects or measured_verified)
        and repair_report["status"] == "accepted"
        and physical_report["passed"]
        and physical_selection["selected"] == "baseline"
    )
    assets = public / "assets"
    assets.mkdir(exist_ok=True)
    tree = ET.parse(assembled / "scene.xml")
    published_assets = {}
    for node in tree.findall(".//*[@file]"):
        src = (assembled / node.get("file")).resolve()
        dst = assets / src.name
        if not dst.exists() or sha256(dst) != sha256(src):
            temporary = dst.with_name("." + dst.name + ".tmp")
            temporary.unlink(missing_ok=True)
            temporary.hardlink_to(src)
            temporary.replace(dst)
        node.set("file", os.path.relpath(dst, public))
        name = str(dst.relative_to(public))
        published_assets[name] = {"path": name, "sha256": sha256(dst)}
    if not accepted:
        from .artifacts import timestamp

        stale = [
            public / name
            for name in ("replay.mp4", "hands.mp4", "reference.npz")
            if (public / name).exists()
        ]
        if stale:
            archive = public.parent / "intermediate/publication_history" / timestamp()
            archive.mkdir(parents=True)
            for old in stale:
                old.rename(archive / old.name)
    published = published_assets
    for label, src in [
        ("replay" if accepted else "diagnostic-replay", physical / "physical-replay.mp4"),
        ("hands" if accepted else "diagnostic-hands", physical / "physical-hands.mp4"),
        ("kinematic-preview", rendered / "replay.mp4"),
        ("reference" if accepted else "diagnostic-reference", physical / "trajectory.npz"),
        ("kinematic-reference", assembled / "reference.npz"),
        ("assessment", physical / "physical_assessment.json"),
        ("kinematic-assessment", rendered / "assessment.json"),
        ("candidate-assessment", physical / "corrected_assessment.json"),
        *(
            [
                ("motor-synthesis", assembled / "motor_synthesis.json"),
                ("motor-synthesis-trajectory", assembled / "motor_synthesis.npz"),
                ("motor-command-reference", assembled / "motor_reference.npz"),
            ]
            if motor_policy
            else []
        ),
        *(([("boneseed-physics", physical / "boneseed/physics.json"),
             ("boneseed-replay", physical / "boneseed/replay.mp4")]) if bones is not None else []),
        *(([("assisted-synthesis", physical / "assisted-synthesis.mp4")])
          if (physical / "assisted-synthesis.mp4").is_file() else []),
        ("physical-contacts", physical / "physical_contacts.json"),
        ("contacts", assembled / "contacts.json"),
        ("contact-process", scene / "contact_process.json"),
        ("scene-alignment", assembled / "scene_alignment.json"),
        ("source-orientation", scene / "source_orientation.json"),
        ("assets", assembled / "asset_report.json"),
        ("repair", repair_stage / "repair_report.json"),
        ("physical-replay", physical / "physical-replay.mp4"),
        ("physics", physical / "physics.json"),
        ("source-fidelity", physical / "source_fidelity.json"),
        ("motion-fidelity", physical / "motion_fidelity.json"),
        ("physical-trajectory", physical / "trajectory.npz"),
        ("physical-hands", physical / "physical-hands.mp4"),
        ("grasp-candidate", physical / "reference.npz"),
        ("grasp-preview", physical / "corrected-reference.mp4"),
        ("physics-selection", physical / "selection.json"),
    ]:
        dst = public / f"{label}{src.suffix}"
        if not dst.exists() or sha256(dst) != sha256(src):
            temporary = dst.with_name("." + dst.name + ".tmp")
            temporary.unlink(missing_ok=True)
            temporary.hardlink_to(src)
            temporary.replace(dst)
        published[label] = {"path": dst.name, "sha256": sha256(dst)}
    if objects is not None:
        dst = public / "object-observations.json"
        write_json(dst, json.loads((objects / "tracks.json").read_text()))
        published["object-observations"] = {"path": dst.name, "sha256": sha256(dst)}
    hand_report = human / "hands/provenance.json"
    if hand_report.is_file():
        dst = public / "hand-observations.json"
        write_json(dst, json.loads(hand_report.read_text()))
        published["hand-observations"] = {"path": dst.name, "sha256": sha256(dst)}
    scene_path = public / "scene.xml"
    tree.write(scene_path, encoding="utf-8", xml_declaration=True)
    published["scene"] = {"path": scene_path.name, "sha256": sha256(scene_path)}
    report = json.loads((rendered / "assessment.json").read_text())
    result = {
        "schema": "yanling.video2sim.v1",
        "task": task_root.name,
        "route": route,
        "prompt": bundle.prompt,
        "status": "reference_ready" if accepted else "failed",
        "acceptance_policy": physical_report["acceptance_policy"],
        "physical_acceptance_checks": physical_report["acceptance_checks"],
        "source_fidelity_passed": fidelity_report["passed"],
        "source_fidelity_failures": fidelity_report["failure_codes"],
        "motion_fidelity_passed": motion_fidelity_report["passed"],
        "motion_fidelity_failures": motion_fidelity_report["failure_codes"],
        "relative_object_orientation": physical_report["relative_object_orientation"],
        "reference_kind": "integrated_motor_states"
        if motor_policy
        else "integrated_reference_constrained_states",
        "object_motion_provenance": "native_animation_states"
        if route == "interaction"
        else "no_interaction_objects_detected"
        if external_without_objects
        else "scene_hypothesis_not_measured_object_tracking",
        "human_hand_pose_synthesis_allowed": False,
        "hand_observation_backend": str(motion["hand_provenance"]),
        "hand_observed_frames_left_right": motion["hand_observed"].sum(axis=0).tolist(),
        "wholebody_experiment_parity_verified": False,
        "missing_wholebody_evaluation": [
            "measured_image_action_overlap",
            "pedal_support_force",
            "multi_parameter_robustness",
        ],
        "physical_reference_passed": physical_report["passed"],
        "boneseed_passed": bones_passed,
        "replay_mode": mode,
        "physical_reference_selected": physical_selection["selected"],
        "reference_grasp_candidate_requires_contact_reassessment": physical_selection["selected"]
        != "baseline",
        "termination_reason": (
            "measured_object_tracking_not_implemented"
            if route != "interaction" and not external_without_objects and not measured_objects
            else "physical_validation_failed"
            if not physical_report["passed"]
            else "corrected_candidate_requires_geometric_reassessment"
            if physical_selection["selected"] != "baseline"
            else "boneseed_validation_failed"
            if measured_objects and not measured_verified
            else repair_report["termination_reason"]
        ),
        "requires_human_takeover": False,
        "preview_available": True,
        "mode": physical_report["mode"],
        "dynamic_execution_verified": bool(motor_policy and accepted),
        "kinematic_quality_passed": report["kinematic_quality_passed"],
        "files": published,
        "work_directory": str(work),
        "source": {**bundle.report(), "source_sha256": common["source_sha256"]},
        "configuration": str(config),
    }
    write_json(public / "result.json", result)
    index_run(work, public, result["status"])
    write_json(
        work / "result.json",
        {
            **result,
            "files": {
                key: {**item, "path": os.path.relpath(public / item["path"], work)}
                for key, item in published.items()
            },
        },
    )
    return result


def run(route, source, **kwargs):
    """Turn dependency/transport failures into terminal machine-readable results."""
    import traceback

    # Allocate before ingress so even dependency/input failures stay with their task.
    from Text2Video.artifacts import task_id

    prompt = kwargs.get("prompt") or ""
    name = kwargs.get("name")
    if Path(source).suffix.lower() == ".json" and Path(source).is_file():
        try:
            data = json.loads(Path(source).read_text())
            prompt = prompt or data.get("prompt", "")
            name = name or data.get("task")
        except (ValueError, OSError):
            pass
    prompt = prompt or f"Reconstruct {Path(source).stem}"
    name = name or task_id(prompt)
    task, work, public = task_run(
        Path(kwargs.get("results") or ROOT / "results"),
        prompt,
        "video-to-sim",
        route,
        name,
        kwargs.get("work"),
        run_directory=kwargs.get("run_directory") or containing_run(source),
    )
    kwargs["work"] = str(work)
    kwargs["name"] = task.name
    try:
        return _run(route, source, **kwargs)
    except Exception as error:  # noqa: BLE001 - terminal CLI boundary, full traceback retained
        (work / "failure.log").write_text(traceback.format_exc())
        result = {
            "schema": "yanling.video2sim.v1",
            "task": task.name,
            "route": route,
            "prompt": prompt,
            "status": "failed",
            "preview_available": False,
            "requires_human_takeover": False,
            "termination_reason": "execution_error",
            "error": f"{type(error).__name__}: {error}",
            "work_directory": str(work),
        }
        write_json(work / "failure_report.json", result)
        write_json(work / "result.json", result)
        write_json(public / "result.json", result)
        index_run(work, public, "failed")
        return result
