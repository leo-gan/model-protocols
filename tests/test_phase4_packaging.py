"""Unit tests for Phase 4 packaging tools (comparison matrix, MkDocs staging, asset audit)."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import audit_assets
import generate_comparison_matrix
import prepare_mkdocs


class TestPhase4Packaging(unittest.TestCase):
    def test_comparison_matrix_matches_committed_file(self) -> None:
        res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "generate_comparison_matrix.py"), "--check"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        rendered = generate_comparison_matrix.render_matrix(REPO_ROOT / "docs" / "reference-manifests")
        self.assertIn("Shared Lineage Comparison", rendered)
        self.assertIn("Causal LM Pretraining", rendered)
        self.assertIn("Model Merging", rendered)
        self.assertIn("Dataset Curation", rendered)

    def test_prepare_mkdocs_stages_all_protocols_and_excludes_internal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stage_dir = Path(tmp) / "mkdocs-stage"
            staged = prepare_mkdocs.stage_docs(REPO_ROOT, stage_dir)
            rel_paths = {p.relative_to(stage_dir).as_posix() for p in staged}

            self.assertIn("index.md", rel_paths)
            self.assertIn("comparison-matrix.md", rel_paths)
            self.assertIn("reference-environment.md", rel_paths)
            self.assertIn("assets-and-lineage.md", rel_paths)
            self.assertIn("protocol-template.md", rel_paths)

            protocol_readmes = [p for p in rel_paths if p.startswith("protocols/") and p.endswith("/README.md")]
            self.assertEqual(len(protocol_readmes), 12)

            # Critical guardrail: never leak docs/internal/ into staged site docs
            for rel in rel_paths:
                self.assertNotIn("internal", rel.lower(), f"Internal file leaked into MkDocs staging: {rel}")

    def test_audit_assets_discovers_pinned_permissive_assets(self) -> None:
        assets = audit_assets.collect_pinned_assets(REPO_ROOT)
        self.assertGreaterEqual(len(assets), 7)
        for repo_type, repo_id, rev, lic in assets:
            self.assertIn(repo_type, {"model", "dataset"})
            self.assertEqual(len(rev), 40, f"Unpinned revision for {repo_id}: {rev}")
            self.assertIn(lic.lower(), audit_assets.ALLOWED_LICENSES, f"Non-permissive license for {repo_id}: {lic}")


if __name__ == "__main__":
    unittest.main()
