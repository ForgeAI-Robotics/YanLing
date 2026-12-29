"""Build a deterministic source-only archive from a reviewed checksum inventory."""

import hashlib
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = "release/source.sha256"
SECRET = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|(?:sk-|hf_|ghp_|github_pat_)[\w-]{20,}"
    r"|(?:AKIA|ASIA)[A-Z0-9]{16}|LTAI[A-Za-z0-9]{12,}|AIza[\w-]{30,}"
    r"|(?i:bearer[ \t]+[\w./+=-]{18,})"
    r"|(?i:[?&](?:token|api_key|signature|x-(?:oss|amz|goog)-(?:credential|signature))=[\w/%.-]{12,})"
    r"""|(?i:(?:api[_-]?key|access[_-]?key[_-]?secret|auth[_-]?token)["']?[ \t]*[:=][ \t]*["'][\w+./=-]{12,}["'])"""
    r"|https?://[^/\s]+:[^/\s]+@"
    r"|/(?:data\d+|home|root|mnt)/[\w.-]+/"
)


ICONS = {f"assets/links/{name}.svg" for name in ("arxiv", "bibtex", "docs", "paper", "project")}
SHOWREEL = {"assets/gallery/open-bridge.mp4", "assets/gallery/open-bridge-poster.jpg"}
MEDIA = {f"assets/gallery/{name}.gif" for name in ("push", "lift", "drop", "fridge", "hardware")}


def validate(root, name, expected):
    path = Path(name)
    if (
        path.is_absolute()
        or path.as_posix() != name
        or ".." in path.parts
        or "\\" in name
        or not re.fullmatch(r"[A-Za-z0-9_./-]+", name)
        or any(part.startswith(".") for part in path.parts if part != ".gitignore")
        or path.name.lower()
        in {"auth.json", "credentials.json", "secrets.json", "operation.json", "operation.txt"}
        or (name != "checkpoints/README.md" and path.parts[0] == "checkpoints")
        or set(path.parts) & {"technical_report", "results", "experiments", "showcase"}
    ):
        raise ValueError(f"Not a release path: {name}")
    if name not in MEDIA | ICONS | SHOWREEL | {
        ".gitignore",
        "config/api.env.example",
        "assets/yanling.svg",
        "LICENSE",
        "NOTICE",
    } and path.suffix not in {
        ".py",
        ".md",
        ".json",
        ".sh",
        ".lock",
        ".toml",
        ".xml",
        ".txt",
    }:
        raise ValueError(f"Unexpected file type: {name}")
    src = root / path
    limit = (10 if name in MEDIA | SHOWREEL else 1) * 1024**2
    if src.resolve(strict=True) != src or not src.is_file() or src.stat().st_size > limit:
        raise ValueError(f"Not a regular source file: {name}")
    data = src.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Review changed content before updating the inventory: {name}")
    if name in SHOWREEL:
        if name.endswith(".mp4"):
            valid = data[4:8] == b"ftyp"
        else:
            valid = data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9")
        if not valid:
            raise ValueError(f"Invalid gallery media: {name}")
        return data
    if name in MEDIA:
        if not data.startswith((b"GIF87a", b"GIF89a")) or not data.endswith(b";"):
            raise ValueError(f"Expected a gallery GIF: {name}")
        return data
    text = data.decode("utf-8")
    if "\x00" in text or SECRET.search(text):
        raise ValueError(f"Check sensitive content: {name}")
    if name == "config/api.env.example":
        for line in text.splitlines():
            key, _, value = line.partition("=")
            if (
                key.strip().upper().endswith(("_KEY", "_SECRET", "_TOKEN", "_PASSWORD"))
                and value.strip()
            ):
                raise ValueError(f"Credential in example: {key}")
    return data


def build(root):
    inventory = root / INVENTORY
    if inventory.is_symlink() or inventory.resolve(strict=True) != inventory:
        raise ValueError("Inventory must be local")
    files = {}
    for line in inventory.read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name in files or name == INVENTORY:
            raise ValueError(f"Duplicate entry: {name}")
        files[name] = validate(root, name, digest)
    files[INVENTORY] = inventory.read_bytes()
    output = root / "dist"
    output.mkdir(exist_ok=True)
    if output.resolve() != output:
        raise ValueError("Expected local dist directory")
    target = output / "YanLing-source.zip"
    with ZipFile(target, "x") as archive:
        for name, data in sorted(files.items()):
            entry = ZipInfo(f"YanLing/{name}")
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data, compress_type=ZIP_DEFLATED)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    print(f"{len(files)} files: {target}\nSHA256 {digest}")


if __name__ == "__main__":
    build(ROOT)
