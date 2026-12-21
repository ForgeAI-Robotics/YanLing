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


def local_wan_settings(config):
    """Only read private settings for an explicitly selected Wan generation."""
    path = Path.home() / ".config/yanling/dashscope.env"
    if os.getenv("DASHSCOPE_API_KEY") or not path.is_file():
        return config
    if path.is_symlink() or path.stat().st_mode & 0o077 or path.stat().st_uid != os.getuid():
        raise PermissionError("Use a private, user-owned DashScope settings file (chmod 600)")
    allowed = {"DASHSCOPE_API_KEY", "YANLING_WAN_MODEL"}
    values = {}
    for line in path.read_text().splitlines():
        name, sep, value = line.partition("=")
        if sep and name in allowed:
            values[name] = value.strip()
    return {**config, "_wan_settings": values}
