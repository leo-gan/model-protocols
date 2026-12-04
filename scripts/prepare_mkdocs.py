#!/usr/bin/env python3
"""Stage README.md, docs/*.md (never docs/internal/), and protocols/*/*/README.md for MkDocs without Git duplication."""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGE_DIR = REPO_ROOT / ".mkdocs-docs"

MATHJAX_CONFIG = """window.MathJax = {
  tex: {
    inlineMath: [["\\\\(", "\\\\)"], ["$", "$"]],
    displayMath: [["\\\\[", "\\\\]"], ["$$", "$$"]],
    processEscapes: true,
    processEnvironments: true
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex"
  }
};
"""

EXTRA_CSS = """.mermaid {
  display: flex;
  justify-content: center;
  margin: 1.25rem 0;
  overflow-x: auto;
}

.mermaid svg {
  max-width: 100%;
  height: auto;
}

.md-typeset img[src$=".svg"] {
  display: block;
  margin: 1rem auto;
  max-width: 100%;
  height: auto;
  border-radius: 10px;
}

.md-typeset details {
  border-radius: 6px;
}

[data-md-color-scheme="slate"] .md-typeset img[src$=".svg"] {
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.35);
}
"""


def _rewrite_index_links(text: str) -> str:
    """Convert root README relative links (docs/foo.md -> foo.md) for MkDocs docs_dir root."""
    return re.sub(r"\(docs/([^)]+\.md)\)", r"(\1)", text)


def _rewrite_doc_links(text: str) -> str:
    """Convert docs/*.md relative links (../protocols/... -> protocols/...) for MkDocs docs_dir root."""
    return text.replace("](../protocols/", "](protocols/")


_DETAILS_RE = re.compile(
    r"^(?P<indent>[ \t]*)<details[^>]*>\n"
    r"[ \t]*<summary>(?:<strong>)?(?P<title>[^<]+?)(?:</strong>)?</summary>\n\n"
    r"(?P<body>.*?)\n"
    r"[ \t]*</details>",
    re.MULTILINE | re.DOTALL,
)


def _convert_details_to_admonitions(text: str) -> str:
    """Convert portable GitHub <details> hint blocks into native MkDocs Material collapsible tips."""

    def _repl(match: re.Match[str]) -> str:
        indent = match.group("indent")
        title = match.group("title").replace("&amp;", "&").strip()
        body_lines = [line.strip() for line in match.group("body").strip().splitlines()]
        indented_body = "\n".join(f"{indent}    {line}" if line else "" for line in body_lines)
        return f'{indent}??? tip "{title}"\n\n{indented_body}'

    return _DETAILS_RE.sub(_repl, text)


def stage_docs(repo_root: Path = REPO_ROOT, stage_dir: Path = DEFAULT_STAGE_DIR) -> list[Path]:
    """Build a fresh ephemeral MkDocs docs_dir pulling directly from source Markdown files."""
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    staged: list[Path] = []

    # 1. Root README.md -> index.md
    index_dst = stage_dir / "index.md"
    index_dst.write_text(_rewrite_index_links((repo_root / "README.md").read_text(encoding="utf-8")), encoding="utf-8")
    staged.append(index_dst)

    # 2. Top-level public docs/*.md and docs/assets/*.svg ONLY (never traverse docs/internal/)
    for md in sorted((repo_root / "docs").glob("*.md")):
        dst = stage_dir / md.name
        dst.write_text(_rewrite_doc_links(md.read_text(encoding="utf-8")), encoding="utf-8")
        staged.append(dst)

    assets_src = repo_root / "docs" / "assets"
    if assets_src.is_dir():
        for asset in sorted(assets_src.glob("*.svg")):
            dst = stage_dir / "assets" / asset.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(asset, dst)
            staged.append(dst)

    # 3. Every protocol README.md and configs/production.md
    for proto_readme in sorted((repo_root / "protocols").glob("*/*/README.md")):
        rel = proto_readme.relative_to(repo_root)
        dst = stage_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(_convert_details_to_admonitions(proto_readme.read_text(encoding="utf-8")), encoding="utf-8")
        staged.append(dst)

        prod_md = proto_readme.parent / "configs" / "production.md"
        if prod_md.is_file():
            prod_dst = stage_dir / prod_md.relative_to(repo_root)
            prod_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(prod_md, prod_dst)
            staged.append(prod_dst)

    # 4. MathJax helper script and Mermaid layout CSS
    js_path = stage_dir / "javascripts" / "mathjax.js"
    js_path.parent.mkdir(parents=True, exist_ok=True)
    js_path.write_text(MATHJAX_CONFIG, encoding="utf-8")
    staged.append(js_path)

    css_path = stage_dir / "stylesheets" / "extra.css"
    css_path.parent.mkdir(parents=True, exist_ok=True)
    css_path.write_text(EXTRA_CSS, encoding="utf-8")
    staged.append(css_path)

    return staged


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage course Markdown into ephemeral MkDocs docs_dir.")
    parser.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR)
    args = parser.parse_args()
    staged = stage_docs(REPO_ROOT, args.stage_dir)
    print(f"Staged {len(staged)} files into {args.stage_dir} (strictly excluding docs/internal/).")


if __name__ == "__main__":
    main()
