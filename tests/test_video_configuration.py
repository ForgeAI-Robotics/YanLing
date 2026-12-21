"""Offline checks: provider selection never needs real API credentials."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from Text2Video.__main__ import execute
from Text2Video.routes.video import MissingCredential, generate
from Text2Video.settings import DEFAULT_REGISTRY, registry


class VideoConfigurationTests(unittest.TestCase):
    def test_each_provider_without_credentials_makes_no_requests(self):
        for name, config in registry()["video_providers"].items():
            with self.subTest(provider=name), tempfile.TemporaryDirectory() as tmp:
                request = Mock()
                with patch.dict(os.environ, {}, clear=True), self.assertRaises(MissingCredential):
                    generate("A person walks.", config, Path(tmp), request=request)
                request.assert_not_called()

    def test_cli_records_missing_credential(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            _, result = execute(
                "generate", "A person walks.", Path(tmp)/"runs", DEFAULT_REGISTRY,
                video_provider="runway",
            )
            self.assertEqual(result["status"], "blocked_missing_credentials")
            self.assertIsNone(result["video"])
            self.assertIn("RUNWAYML_API_SECRET", result["error"])

    def test_wan_keeps_credentials_and_signed_urls_out_of_artifacts(self):
        config = registry()["video_providers"]["wan"]
        url = "https://example.org/movie.mp4?signature=temporary"
        request = Mock(side_effect=[
            {"output": {"task_id": "job", "task_status": "PENDING"}},
            {"output": {"task_status": "SUCCEEDED", "video_url": url}},
        ])
        fetch = Mock()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, {config["credential_env"]: "offline-key"}, clear=True
        ):
            target, metadata = generate(
                "A person walks.", config, Path(tmp), request=request, fetch=fetch, wait=lambda _: None,
            )
            fetch.assert_called_once_with(url, target)
            self.assertEqual(metadata["operation"], "job")
            artifacts = str(metadata) + "".join(p.read_text() for p in Path(tmp).iterdir())
            self.assertNotIn("offline-key", artifacts)
            self.assertNotIn("signature=temporary", artifacts)

    def test_provider_job_contracts(self):
        for name in ("openrouter", "runway", "luma"):
            config = registry()["video_providers"][name]
            completed = {
                "id": "example", "status": "completed", "state": "completed",
                "output": ["https://example.org/video.mp4"],
                "assets": {"video": "https://example.org/video.mp4"},
            }
            with self.subTest(provider=name), tempfile.TemporaryDirectory() as tmp:
                request = Mock(side_effect=[{"id": "example", "status": "pending"}, completed])
                fetch = Mock()
                with patch.dict(os.environ, {config["credential_env"]: "test-only"}):
                    _, metadata = generate(
                        "A person walks.", config, Path(tmp),
                        request=request, fetch=fetch, wait=lambda _: None,
                    )
                self.assertEqual(metadata["operation"], "example")
                self.assertEqual(request.call_count, 2)
                fetch.assert_called_once()


if __name__ == "__main__":
    unittest.main()
