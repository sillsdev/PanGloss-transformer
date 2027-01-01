"""Public MIT hygiene checks for extracted models, training, and export packages."""

from __future__ import annotations

import re
from pathlib import Path

from pangloss_transformer import cli

REPO_ROOT = Path(__file__).resolve().parent.parent

EXTRACTED_PATHS = (
    REPO_ROOT / "src" / "pangloss_transformer" / "models",
    REPO_ROOT / "src" / "pangloss_transformer" / "export",
    REPO_ROOT / "src" / "pangloss_transformer" / "train",
    REPO_ROOT / "src" / "pangloss_transformer" / "semantics",
    REPO_ROOT / "src" / "pangloss_transformer" / "eval",
    REPO_ROOT / "tests" / "test_models_and_pgmlm1.py",
    REPO_ROOT / "tests" / "test_train_fixes.py",
    REPO_ROOT / "tests" / "test_gloss_resolver_and_codec.py",
    REPO_ROOT / "tests" / "test_mlv1_and_export_cli.py",
    REPO_ROOT / "tests" / "test_cli_subcommands.py",
)

FORBIDDEN_SUBSTRINGS = (
    "/home/" + "johnm",
    "linguistic" + "-assistant",
    "grammars" + "-rig",
    "la.work" + "trees",
    "research-morphlm" + "-diag",
    "C43",
    "c43",
    "\u2014",
    "\u2013",
)

GUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)


def _iter_python_files() -> list[Path]:
    files: list[Path] = []
    for target in EXTRACTED_PATHS:
        if target.is_file():
            files.append(target)
        elif target.is_dir():
            files.extend(sorted(target.rglob("*.py")))
    assert files, "expected extracted python files"
    return files


def test_extracted_files_have_zero_private_refs_jargon_or_dashes() -> None:
    violations: list[str] = []
    for path in _iter_python_files():
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPO_ROOT)
        for forbidden in FORBIDDEN_SUBSTRINGS:
            if forbidden in text:
                violations.append(f"{rel}: contains forbidden token {forbidden!r}")
        if GUID_RE.search(text):
            violations.append(f"{rel}: contains raw UUID/GUID literal")
    assert not violations, "\n".join(violations)


def test_cli_runs_without_eager_torch_import() -> None:
    rc = cli.main([])
    assert rc == 0
