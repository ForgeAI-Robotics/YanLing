import hashlib
import tempfile
import unittest
from pathlib import Path

from scripts.build_source import validate


class ReleaseTest(unittest.TestCase):
    def test_public_input(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            file = root / "example.py"
            file.write_text("pass\n")
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            self.assertEqual(validate(root, file.name, digest), file.read_bytes())
            (root / "link.py").symlink_to(file)
            for path in ["../example.py", "link.py", "x.pt", ".env", "results/run.json"]:
                with self.subTest(path=path), self.assertRaises(ValueError):
                    validate(root, path, digest)
            file.write_text("changed\n")
            with self.assertRaisesRegex(ValueError, "changed content"):
                validate(root, file.name, digest)

    def test_reject_private_material(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            value = b"x" * 32
            for name, data in [
                ("auth.json", b"{}"),
                ("operation.json", b"{}"),
                ("sample.py", b'api_key = "' + value + b'"'),
                ("config.json", b'{"access_key_secret": "' + value + b'"}'),
                ("sample.md", b"https://example.org/file?signature=" + value),
                ("header.txt", b"Bearer " + value),
                ("doc.md", b"LTAI" + value),
            ]:
                with self.subTest(name=name):
                    (root / name).write_bytes(data)
                    with self.assertRaises(ValueError):
                        validate(root, name, hashlib.sha256(data).hexdigest())

    def test_reject_populated_example(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            (root / "config").mkdir()
            name = "config/api.env.example"
            data = b"EXAMPLE_API_KEY=not-empty\n"
            (root / name).write_bytes(data)
            with self.assertRaisesRegex(ValueError, "Credential"):
                validate(root, name, hashlib.sha256(data).hexdigest())


class DirectorSelectionTest(unittest.TestCase):
    def test_cli_defaults_and_explicit_override(self):
        import json
        from unittest.mock import patch

        from Text2Video.director import query

        item = {"type": "agent_message", "text": "{}"}
        with tempfile.TemporaryDirectory() as tmp, patch("subprocess.run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = json.dumps({"type": "item.completed", "item": item})
            run.return_value.stderr = ""
            config = {"model": "", "override_env": "YANLING_DIRECTOR_MODEL"}
            for value in ("", "example-model"):
                with patch.dict("os.environ", {"YANLING_DIRECTOR_MODEL": value}):
                    query("Instructions", {}, config, Path(tmp))
                    command = run.call_args.args[0]
                    if value:
                        self.assertEqual(command[command.index("--model") + 1], value)
                    else:
                        self.assertNotIn("--model", command)
