"""Offline instruction-model planner; retain raw outputs and schema repair attempts."""

import gc
import json
import re
from copy import deepcopy
from pathlib import Path

OBJECT_LABELS = {
    "paper": "irregular crumpled paper",
    "bottle": "small empty cola bottle",
    "can": "small empty aluminum cola can",
}
CYLINDRICAL_OBJECTS = frozenset({"bottle", "can"})
OPS = ["hold", "step", "press", "transport", "release", "retract", "unpress", "settle"]


def ground_intent(raw):
    """Close a known task's operator dependencies; retain the model's exact hints.

    A wait-for-opening barrier cannot replace transport of the held object. The
    grounded plan inserts required operators and absorbs that barrier as a native
    mechanism precondition, rather than relabeling a wait as an arm movement.
    """
    if not isinstance(raw, dict) or raw.get("supported") is not True:
        return raw
    steps = raw.get("steps")
    if not isinstance(steps, list) or not steps or not all(isinstance(s, str) for s in steps):
        raise ValueError("Need an explicit list of semantic operator hints")
    unknown = set(steps) - set(OPS) - {"wait"}
    if unknown or "release" not in steps:
        raise ValueError(f"Unsupported task operators: {unknown or steps}")
    intent = deepcopy(raw)
    intent["steps"] = OPS.copy()
    intent["grounding"] = {
        "raw_operator_hints": steps,
        "inserted_required_operators": [s for s in OPS if s not in steps],
        "absorbed_preconditions": ["lid_open_before_release"] if "wait" in steps else [],
        "dependency_order_repaired": [s for s in steps if s in OPS]
        != [s for s in OPS if s in steps],
    }
    return intent


def validate_intent(intent):
    if not isinstance(intent, dict):
        raise TypeError("Planner must return a JSON object")
    if intent.get("supported") is not True:
        raise ValueError(f"Unsupported request: {intent.get('reason', 'missing support decision')}")
    if intent.get("object") not in OBJECT_LABELS:
        raise ValueError(f"Unsupported grasped object: {intent.get('object')!r}")
    for k, value in {
        "destination": "bin",
        "hand": "right",
        "foot": "right",
    }.items():
        if intent.get(k) != value:
            raise ValueError(f"Unsupported {k}: {intent.get(k)!r}; available {value!r}")
    steps = intent.get("steps")
    if steps != OPS:
        raise ValueError(f"Expected dependency-valid operators {OPS}, got {steps}")
    duration = intent.get("duration_seconds")
    if duration is not None and (
        isinstance(duration, bool)
        or not isinstance(duration, (int, float))
        or not 6 <= duration <= 20
    ):
        raise ValueError("Duration must be null or between 6 and 20 seconds")
    if intent.get("pace") not in ("normal", "slow", "fast"):
        raise ValueError("pace must be normal, slow or fast")
    return intent


def decode_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(text)


def validate_request(intent, prompt):
    """Prevent a model from silently replacing explicit unsupported effectors."""
    positive = re.sub(
        r"\b(?:not|without|do not use|don't use)\s+(?:the\s+)?left\s+(?:hand|foot)\b",
        "",
        prompt,
        flags=re.IGNORECASE,
    )
    if re.search(r"\bbottles?\b", positive, flags=re.IGNORECASE) and intent["object"] != "bottle":
        raise ValueError("The explicit bottle must be preserved in the animation plan")
    if re.search(r"\b(?:cola|soda|drink|beverage|alumin(?:um|ium))\s+cans?\b", positive, re.IGNORECASE) and intent["object"] != "can":
        raise ValueError("The explicit beverage can must be preserved in the animation plan")
    if re.search(r"\bleft\s+(?:hand|foot)\b", positive, flags=re.IGNORECASE):
        raise ValueError("Explicit left hand/foot requested; this generator supports right only")
    if re.search(r"\bslow(?:ly)?\b", positive, flags=re.IGNORECASE) and intent["pace"] != "slow":
        raise ValueError("User explicitly asked for slow motion; preserve pace=slow")
    words = dict(
        zip(
            [
                "six",
                "seven",
                "eight",
                "nine",
                "ten",
                "eleven",
                "twelve",
                "thirteen",
                "fourteen",
                "fifteen",
                "sixteen",
                "seventeen",
                "eighteen",
                "nineteen",
                "twenty",
            ],
            range(6, 21),
            strict=True,
        )
    )
    numeric = r"\d+(?:\.\d+)?"
    options = "|".join(sorted(words, key=len, reverse=True))
    match = re.search(rf"({numeric}|{options})\s*(?:[- ]?seconds?\b)", prompt, flags=re.IGNORECASE)
    explicit_duration = None
    if match:
        token = match.group(1).lower()
        explicit_duration = words[token] if token in words else float(token)
    if intent["duration_seconds"] != explicit_duration:
        raise ValueError(
            f"Preserve explicitly requested duration_seconds={explicit_duration!r}; do not invent a duration from pace"
        )
    return intent


def plan_language(prompt, scene, model_path, output, retries=3, *, family="deposit"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    path = Path(model_path).resolve()
    if not (path / "model.safetensors.index.json").exists():
        raise FileNotFoundError(f"Offline language model not found: {path}")
    from .scene import sha256

    index = path / "model.safetensors.index.json"
    shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    write_manifest = {
        "files": {
            name: {"bytes": (path / name).stat().st_size, "sha256": sha256(path / name)}
            for name in ["config.json", "tokenizer.json", index.name, *shards]
        },
        "source": "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct",
        "loaded_from": str(path),
        "downloaded": False,
    }
    (output / "model_manifest.json").write_text(json.dumps(write_manifest, indent=2) + "\n")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .cuda()
        .eval()
    )
    schema = {
        "supported": True,
        "reason": "",
        "object": "paper",
        "destination": "bin",
        "hand": "right",
        "foot": "right",
        "pace": "normal",
        "duration_seconds": None,
        "steps": OPS,
    }
    system = (
        "You compile English human animation instructions into a task intent. Write all text in English. "
        "Return ONE JSON object only, no markdown. Do not output coordinates or angles. "
        "Scene and supported effectors: "
        + json.dumps(
            {k: scene[k] for k in ("assets", "initial_state", "supported_effectors")},
            ensure_ascii=False,
        )
        + "\n"
        "The available task family is a standing person holding paper, a small soda bottle, or an aluminum beverage can, pressing a pedal, "
        "dropping the held item inside the bin, then withdrawing and closing it. Use object=bottle for a bottle and object=can for a beverage can. "
        "Use these eight operators in dependency order for that task: " + json.dumps(OPS) + ". "
        "Do not invent pickup from a table, walking, other objects or left effectors. "
        "For unsupported tasks set supported=false and explain reason. "
        "For supported tasks output exactly these keys: " + json.dumps(schema) + ". "
        "If the user omits a hand or foot use right. Preserve explicitly requested left "
        "as unsupported. pace is normal/slow/fast. "
        "All three paces (including slow) ARE supported; speed is NOT an unsupported task. "
        "duration_seconds=null unless explicitly requested (supported range 6..20). "
        "Do not invent a duration. "
        "Use pace=normal if the user does not explicitly ask for slow or fast motion, "
        "even when they specify a duration. "
        "The person's initial pose and assets are provided by the scene, not by the user."
    )
    examples = [
        (
            "Hold crumpled paper in the right hand, press the pedal with the right foot, drop the paper into the bin, and withdraw the hand and foot.",
            schema,
        ),
        (
            "Slowly press the pedal to open the lid, drop the paper with the right hand, and lift the foot to close the lid.",
            {**schema, "pace": "slow"},
        ),
        (
            "Open the trash bin with your foot and drop the cola bottle in.",
            {**schema, "object": "bottle"},
        ),
        (
            "Press the bin pedal and drop an empty aluminum cola can inside.",
            {**schema, "object": "can"},
        ),
        (
            "Please perform this task in ten seconds.",
            {**schema, "duration_seconds": 10},
        ),
        (
            "Press the bin pedal with the left foot and drop the paper inside.",
            {
                **schema,
                "supported": False,
                "foot": "left",
                "reason": "Left foot is not implemented",
            },
        ),
    ]
    if family == "push":
        from .generic_scene import validate_push

        system = (
            "Compile the user's English intent into a JSON object with supported, reason, label, "
            "joint, travel and hand. Only support a standing person pushing a single panel, drawer, "
            "button or door with the right open palm, without grasping. Return supported=false for "
            "pulling, gripping, carrying, walking, both hands, or multiple tasks. Use lowercase "
            "snake_case for the manipulated asset label. Use slide for linear travel in meters "
            "(.025 to .32) and hinge for rotation radians (.12 to .80). Keep requested travel when "
            "within bounds. If hand is unspecified use right. Return JSON only."
        )
        samples = (
            ("Push the sliding drawer closed with your right palm.", "drawer", "slide", .13),
            ("Push a hinged cabinet door open with your right palm.", "cabinet_door", "hinge", .29),
            ("Press the large sliding green button using your right palm.", "green_button", "slide", .04),
        )
        examples = [
            (instruction, {"supported": True, "reason": "", "label": label,
                           "joint": joint, "travel": travel, "hand": "right"})
            for instruction, label, joint, travel in samples
        ]
    messages = [{"role": "system", "content": system}]
    for example_prompt, example_answer in examples:
        messages.extend(
            [
                {"role": "user", "content": example_prompt},
                {
                    "role": "assistant",
                    "content": json.dumps(example_answer, ensure_ascii=False),
                },
            ]
        )
    messages.append({"role": "user", "content": prompt})
    errors = []
    try:
        for attempt in range(retries):
            encoded = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
            ).cuda()
            with torch.inference_mode():
                result = model.generate(
                    encoded,
                    attention_mask=torch.ones_like(encoded),
                    max_new_tokens=650,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=tokenizer.eos_token_id,
                )
            raw = tokenizer.decode(result[0, encoded.shape[1] :], skip_special_tokens=True)
            (output / f"attempt_{attempt:02d}.txt").write_text(raw)
            try:
                raw_intent = decode_json(raw)
                intent = (
                    validate_push(raw_intent, prompt) if family == "push"
                    else validate_request(validate_intent(ground_intent(raw_intent)), prompt)
                )
            except (ValueError, TypeError) as exc:
                errors.append(str(exc))
                # Unsupported tasks remain unsupported: do not coach the model to alter user intent.
                try:
                    unsupported = decode_json(raw).get("supported") is False
                except (ValueError, AttributeError):
                    unsupported = False
                if unsupported:
                    raise ValueError(errors[-1]) from exc
                messages.extend(
                    [
                        {"role": "assistant", "content": raw},
                        {
                            "role": "user",
                            "content": "Schema validation failed: "
                            + errors[-1]
                            + ". Correct JSON while preserving my request.",
                        },
                    ]
                )
                continue
            (output / "intent.json").write_text(
                json.dumps(intent, ensure_ascii=False, indent=2) + "\n"
            )
            (output / "raw_intent.json").write_text(
                json.dumps(raw_intent, ensure_ascii=False, indent=2) + "\n"
            )
            return intent
        raise ValueError(f"Language planner failed after {retries} attempts: {errors}")
    finally:
        (output / "provenance.json").write_text(
            json.dumps(
                {
                    "model_path": str(path),
                    "backend": "Qwen2.5-3B-Instruct, local transformers",
                    "offline": True,
                    "neural_language_planner_executed": True,
                    "sampling": "greedy",
                    "schema_errors": errors,
                    "messages": messages,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()
