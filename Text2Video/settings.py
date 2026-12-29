import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = ROOT / "config/models.json"


def registry(path=DEFAULT_REGISTRY):
    with Path(path).open("rb") as file:
        return json.load(file)


def resource(entry):
    value = os.getenv(entry.get("override_env", "")) or entry["path"]
    return (ROOT / value).expanduser().resolve()


def runtime_path(config, key):
    path = resource(config["interaction"][key])
    if not path.exists():
        raise FileNotFoundError(f"Missing interaction resource {key}: {path}")
    return path
