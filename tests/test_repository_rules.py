"""Local checks for project instructions and links in the active documentation."""

import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def test_ruff_discovers_project_python_files():
    output = subprocess.check_output(
        [sys.executable, "-m", "ruff", "check", "--show-files", "."],
        cwd=ROOT,
        text=True,
    )
    found = set(map(Path, output.splitlines()))
    missing = [
        str(path.relative_to(ROOT))
        for folder in ("src", "tests", "hpc")
        for path in (ROOT / folder).rglob("*.py")
        if path not in found
    ]
    assert not missing, "Ruff skipped: " + ", ".join(missing)


def test_project_instructions_fit_budget():
    instructions = (ROOT / "CLAUDE.md").read_text()
    assert len(instructions.splitlines()) < 50
    assert len(instructions.split()) < 500


def test_local_markdown_links():
    pages = [
        ROOT / "CLAUDE.md",
        ROOT / "README.md",
        ROOT / "src/README.md",
        ROOT / "hpc/README.md",
        *(ROOT / "docs").glob("*.md"),
        *(ROOT / "docs/data").glob("*.md"),
        *(ROOT / ".claude/skills").glob("*/SKILL.md"),
    ]
    missing = []
    for page in pages:
        for link in re.findall(r"\]\(([^)\s]+)", page.read_text()):
            url = urlsplit(link)
            if url.scheme or url.netloc or not url.path:
                continue
            target = (page.parent / unquote(url.path)).resolve()
            # These records exist only on the research machine.
            if any(
                target.is_relative_to(ROOT / folder)
                for folder in (
                    "results",
                    "docs/specs",
                    "docs/notes",
                    "docs/archive",
                    "docs/repo-scan",
                )
            ):
                continue
            if not target.exists():
                missing.append(f"{page.relative_to(ROOT)} -> {link}")
    assert not missing, "\n".join(missing)
