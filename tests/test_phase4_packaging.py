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
import check_env
import generate_comparison_matrix
import plan_ci_smoke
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
            self.assertIn("learning-path.md", rel_paths)
            self.assertIn("capstone-pipeline.md", rel_paths)
            self.assertIn("reading-guide.md", rel_paths)
            self.assertIn("comparison-matrix.md", rel_paths)
            self.assertIn("assets/pareto-vram.svg", rel_paths)
            self.assertIn("assets/pareto-artifact.svg", rel_paths)
            self.assertIn("reference-environment.md", rel_paths)
            self.assertIn("assets-and-lineage.md", rel_paths)
            self.assertIn("protocol-template.md", rel_paths)

            protocol_readmes = [p for p in rel_paths if p.startswith("protocols/") and p.endswith("/README.md")]
            self.assertEqual(len(protocol_readmes), 12)

            # Critical guardrail: never leak docs/internal/ into staged site docs
            for rel in rel_paths:
                self.assertNotIn("internal", rel.lower(), f"Internal file leaked into MkDocs staging: {rel}")

    def test_mermaid_workflows_use_vertical_readable_layout(self) -> None:
        for readme in sorted((REPO_ROOT / "protocols").glob("*/*/README.md")):
            text = readme.read_text(encoding="utf-8")
            self.assertIn("flowchart TD", text, f"{readme} should use vertical flowchart TD for readable text")
            self.assertNotIn("flowchart LR", text, f"{readme} still uses cramped horizontal flowchart LR")
            self.assertIn("Expected output:", text, f"{readme} missing Section 4 verbatim expected output")
            self.assertGreaterEqual(
                text.count("<details>"),
                3,
                f"{readme} should include collapsible Hint & Expected Outcome blocks for all 3 exercises",
            )
            self.assertNotIn("TBD", text, f"{readme} still contains placeholder TBD metrics")

    def test_all_reference_manifests_are_benchmark_tier(self) -> None:
        import json

        manifests = sorted((REPO_ROOT / "docs" / "reference-manifests").glob("*.json"))
        self.assertEqual(len(manifests), 12)
        for p in manifests:
            rec = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(rec["tier"], "benchmark", f"{p.name} should be a verified benchmark manifest")

    def test_check_env_returns_structured_diagnostics(self) -> None:
        info = check_env.inspect_environment(REPO_ROOT)
        self.assertIn("python_version", info)
        self.assertIn("uv_ok", info)
        self.assertIn("free_disk_gb", info)
        self.assertGreaterEqual(float(info["free_disk_gb"]), 0.0)

    def test_plan_ci_smoke_selective_and_sharded(self) -> None:
        all_protos = plan_ci_smoke.discover_protocols(REPO_ROOT)
        self.assertEqual(len(all_protos), 12)

        # Docs-only PR skips smoke shards completely
        selected, _ = plan_ci_smoke.select_protocols(
            "pull_request",
            ["README.md", "mkdocs.yml", "protocols/creation/supervised-training/README.md"],
            all_protos,
        )
        self.assertEqual(selected, [])
        self.assertEqual(plan_ci_smoke.pack_shards(selected, max_shards=4), [])

        # Single-protocol code change runs only that protocol
        selected, _ = plan_ci_smoke.select_protocols(
            "pull_request",
            ["protocols/modification/weight-pruning/configs/smoke.yaml"],
            all_protos,
        )
        self.assertEqual(selected, ["protocols/modification/weight-pruning"])
        shards = plan_ci_smoke.pack_shards(selected, max_shards=4)
        self.assertEqual(len(shards), 1)
        self.assertEqual(shards[0]["protocols"], "protocols/modification/weight-pruning")

        # Shared/CI change triggers full 12-protocol 4-shard parallel run
        selected, _ = plan_ci_smoke.select_protocols(
            "pull_request",
            ["shared/paths.py"],
            all_protos,
        )
        self.assertEqual(len(selected), 12)
        shards = plan_ci_smoke.pack_shards(selected, max_shards=4)
        self.assertEqual(len(shards), 4)
        flattened = sorted(p for s in shards for p in str(s["protocols"]).split())
        self.assertEqual(flattened, all_protos)

    def test_audit_assets_discovers_pinned_permissive_assets(self) -> None:
        assets = audit_assets.collect_pinned_assets(REPO_ROOT)
        self.assertGreaterEqual(len(assets), 7)
        for repo_type, repo_id, rev, lic in assets:
            self.assertIn(repo_type, {"model", "dataset"})
            self.assertEqual(len(rev), 40, f"Unpinned revision for {repo_id}: {rev}")
            self.assertIn(lic.lower(), audit_assets.ALLOWED_LICENSES, f"Non-permissive license for {repo_id}: {lic}")


if __name__ == "__main__":
    unittest.main()
