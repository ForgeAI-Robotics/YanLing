"""Gemini Veo video provider, using the first-party Python client."""

import os
import time


def generate(prompt, config, output, *, client=None, wait=time.sleep, timeout=900):
    from pathlib import Path

    model = os.getenv(config["override_env"]) or config["model"]
    instructions = (Path(__file__).parents[1] / "prompts/video.txt").read_text()
    conditioned = instructions + "\n\nUSER TASK:\n" + prompt
    (output / "conditioned_prompt.txt").write_text(conditioned, encoding="utf-8")
    if client is None:
        key = os.getenv(config["credential_env"])
        if not key:
            raise RuntimeError(f"Missing video API credential {config['credential_env']}")
        from google import genai

        client = genai.Client(api_key=key)
    operation = client.models.generate_videos(
        model=model,
        prompt=conditioned,
        config={"aspect_ratio": "16:9", "number_of_videos": 1},
    )
    (output / "operation.txt").write_text(str(operation.name) + "\n")
    deadline = time.monotonic() + timeout
    while not operation.done:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Video operation still pending: {operation.name}")
        wait(10)
        operation = client.operations.get(operation)
    if getattr(operation, "error", None):
        raise RuntimeError(f"Veo operation failed: {operation.name}")
    result = getattr(operation, "response", None) or getattr(operation, "result", None)
    videos = getattr(result, "generated_videos", None)
    if not videos:
        raise RuntimeError("Veo did not return a downloadable video")
    target = output / "provider_original.mp4"
    video = videos[0].video
    client.files.download(file=video)
    video.save(str(target))
    return target, {"provider": config["provider"], "model": model, "operation": operation.name}
