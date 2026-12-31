"""Command-line interface for ``pg-transformer``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from . import __version__


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser for ``pg-transformer``."""
    parser = argparse.ArgumentParser(
        prog="pg-transformer",
        description=(
            "PanGloss-U v2 universal morphology pretraining, fine-tuning, "
            "and PGMLM1/PGBASE1 export pipeline."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``pg-transformer`` console script."""
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
