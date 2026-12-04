"""Unit tests for Phase 2 shared utilities and manifest comparison CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.manifest import write_manifest
from shared.paths import artifact_dir, configure_offline_hf_env, hf_cache_dir, resolve_data_home, result_path


class TestSharedUtilities(unittest.TestCase):
    def test_paths_respect_env_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            prev = os.environ.get("MODEL_PROTOCOLS_HOME")
            try:
                os.environ["MODEL_PROTOCOLS_HOME"] = tmp
                self.assertEqual(resolve_data_home(), Path(tmp))
                self.assertEqual(hf_cache_dir(), Path(tmp) / "cache" / "huggingface")
                self.assertTrue(hf_cache_dir().is_dir())
                self.assertEqual(artifact_dir("lora-finetuning", "lab"), Path(tmp) / "artifacts" / "lora-finetuning" / "lab")
                self.assertEqual(result_path("lora-finetuning", "lab"), Path(tmp) / "results" / "lora-finetuning" / "lab.json")
                configure_offline_hf_env()
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                self.assertEqual(os.environ["HF_HOME"], str(Path(tmp) / "cache" / "huggingface"))
            finally:
                if prev is None:
                    os.environ.pop("MODEL_PROTOCOLS_HOME", None)
                else:
                    os.environ["MODEL_PROTOCOLS_HOME"] = prev

    def test_write_manifest_enriches_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results" / "smoke.json"
            record = write_manifest(out, {"protocol": "test", "metrics": {"loss": 0.5}}, repo_root=REPO_ROOT)
            self.assertTrue(out.is_file())
            loaded = json.loads(out.read_text())
            self.assertEqual(loaded["protocol"], "test")
            self.assertIn("timestamp_utc", loaded)
            self.assertIn("python_version", loaded)
            self.assertNotEqual(loaded["git_commit"], "unknown")
            self.assertEqual(loaded, record)


class TestCompareResultsCLI(unittest.TestCase):
    def test_matching_revisions_no_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.json"
            b = Path(tmp) / "b.json"
            base = {
                "tier": "benchmark",
                "model_id": "Qwen/Qwen2.5-0.5B",
                "model_revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
                "dataset_id": "openai/gsm8k",
                "dataset_revision": "740312add88f781978c0658806c59bc2815b9866",
            }
            a.write_text(json.dumps({**base, "protocol": "lora-finetuning", "metrics": {"base_eval_loss": 1.0}}))
            b.write_text(json.dumps({**base, "protocol": "post-training-quantization", "metrics": {"base_eval_loss": 1.05}}))

            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "scripts" / "compare_results.py"), str(a), str(b)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc.stderr.strip(), "")
            self.assertIn("| `metrics.base_eval_loss` | 1.0000 | 1.0500 | +0.0500 |", proc.stdout)

    def test_mismatched_revisions_emit_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.json"
            b = Path(tmp) / "b.json"
            a.write_text(json.dumps({"protocol": "p1", "tier": "lab", "model_id": "m1", "model_revision": "aaa", "dataset_id": "d1", "dataset_revision": "111", "metrics": {"loss": 1.0}}))
            b.write_text(json.dumps({"protocol": "p2", "tier": "lab", "model_id": "m1", "model_revision": "bbb", "dataset_id": "d1", "dataset_revision": "222", "metrics": {"loss": 0.8}}))

            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "scripts" / "compare_results.py"), str(a), str(b)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("WARNING: Model revision differs", proc.stderr)
            self.assertIn("WARNING: Dataset revision differs", proc.stderr)
            self.assertIn("> **Warning:**", proc.stdout)


if __name__ == "__main__":
    unittest.main()
