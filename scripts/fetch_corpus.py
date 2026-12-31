#!/usr/bin/env python3
"""Thin wrapper delegating to ``pg-transformer corpus fetch``."""

from __future__ import annotations

import sys
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    try:
        from pangloss_transformer.cli import main as cli_main
    except ModuleNotFoundError:
        from pathlib import Path

        src_dir = str(Path(__file__).resolve().parent.parent / "src")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from pangloss_transformer.cli import main as cli_main

    args = list(sys.argv[1:] if argv is None else argv)
    return cli_main(["corpus", "fetch", *args])


if __name__ == "__main__":
    raise SystemExit(main())
