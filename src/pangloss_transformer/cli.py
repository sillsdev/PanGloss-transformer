"""Command-line interface for ``pg-transformer``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .corpus import (
    CorpusConfigError,
    FetchOptions,
    fetch_profile,
    load_exclude_policy,
    load_profile,
)

DEFAULT_CORPORA_DIR = Path("configs/corpora")
DEFAULT_OUTPUT_DIR = Path("data/corpora")
DEFAULT_MANIFEST_DIR = Path("manifests")


def _parse_csv(raw: str | None) -> tuple[str, ...] | None:
    if raw is None:
        return None
    items = tuple(part.strip() for part in raw.split(",") if part.strip())
    return items or None


def _parse_kv_pairs(items: Sequence[str] | None, *, flag: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"{flag} expects LANG=VALUE, got {item!r}.")
        key, val = item.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key or not val:
            raise ValueError(f"{flag} expects non-empty LANG=VALUE, got {item!r}.")
        norm_key = key.lower().replace("_", "-")
        if norm_key in out:
            raise ValueError(f"Duplicate language {key!r} supplied to {flag}.")
        out[norm_key] = val
    return out


def _cmd_fast_shard(args: argparse.Namespace) -> int:
    if not str(args.out_dir).strip():
        print("ERROR: --out-dir must not be empty.", file=sys.stderr)
        return 2
    try:
        inputs = _parse_kv_pairs(args.input, flag="--input")
        spacy_models = _parse_kv_pairs(args.spacy_model, flag="--spacy-model") or None
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    sanitized_cmd = ["pg-transformer", "fast-shard"]
    for lang, raw_path in sorted(inputs.items()):
        sanitized_cmd.extend(["--input", f"{lang}={Path(raw_path).name}"])
    if spacy_models:
        for lang, model_name in sorted(spacy_models.items()):
            sanitized_cmd.extend(["--spacy-model", f"{lang}={Path(model_name).name}"])
    sanitized_cmd.extend(
        [
            "--out-dir",
            Path(args.out_dir).name or args.out_dir,
            "--n-shards",
            str(args.n_shards),
            "--alpha",
            str(args.alpha),
            "--seed",
            str(args.seed),
            "--device",
            str(args.device),
            "--min-root-freq",
            str(args.min_root_freq),
            "--batch-size",
            str(args.batch_size),
        ]
    )
    if args.total_sents is not None:
        sanitized_cmd.extend(["--total-sents", str(args.total_sents)])
    if args.no_rust:
        sanitized_cmd.append("--no-rust")
    if args.dry_run:
        sanitized_cmd.append("--dry-run")

    try:
        # Lazy import so lightweight environments without numpy can still use corpus CLI.
        from .fast_parse.pipeline import build_uv2_shards

        result = build_uv2_shards(
            inputs=inputs,
            out_dir=Path(args.out_dir),
            n_shards=args.n_shards,
            alpha=args.alpha,
            seed=args.seed,
            device=args.device,
            min_root_freq=args.min_root_freq,
            batch_size=args.batch_size,
            total_sents=args.total_sents,
            dry_run=bool(args.dry_run),
            exclude_path=Path(args.exclude) if args.exclude else None,
            spacy_models=spacy_models,
            use_rust=not bool(args.no_rust),
            command=sanitized_cmd,
        )
    except (CorpusConfigError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"ERROR: fast-shard failed: {exc}", file=sys.stderr)
        return 1

    if result.dry_run:
        langs = ",".join(result.manifest["languages"])
        print(
            f"OK [dry-run]: fast-shard validated langs=[{langs}] "
            f"n_shards={args.n_shards} alpha={args.alpha} seed={args.seed} "
            f"frontend={result.manifest['config']['frontend']}"
        )
        return 0

    totals = result.manifest["totals"]
    print(
        f"OK [fast-shard]: wrote {len(result.shard_paths)} shards to {result.out_dir} "
        f"(sents={totals['n_sents']}, tokens={totals['n_tokens']}, "
        f"ufeat={totals['n_ufeat']}, manifest={result.manifest_path})"
    )
    return 0


def _cmd_corpus_validate(args: argparse.Namespace) -> int:
    exclude_path = Path(args.exclude) if args.exclude else None
    if exclude_path is not None and not args.config:
        try:
            policy = load_exclude_policy(exclude_path)
        except CorpusConfigError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        print(
            f"OK: {exclude_path} "
            f"({len(policy.excluded_families)} families, "
            f"{len(policy.excluded_languages)} languages, "
            f"{len(policy.blocked_corpus_ids)} blocked corpora)"
        )
        return 0

    if args.config:
        config_paths = [Path(p) for p in args.config]
    else:
        config_dir = DEFAULT_CORPORA_DIR
        if not config_dir.is_dir():
            print(f"ERROR: default config directory not found: {config_dir}", file=sys.stderr)
            return 2
        config_paths = sorted(config_dir.glob("*.yaml"))

    if not config_paths:
        print("ERROR: no corpus YAML files found to validate.", file=sys.stderr)
        return 2

    errors = 0
    for path in config_paths:
        try:
            if path.name == "exclude-families.yaml":
                policy = load_exclude_policy(path)
                print(
                    f"OK: {path} "
                    f"({len(policy.excluded_families)} families, "
                    f"{len(policy.excluded_languages)} languages, "
                    f"{len(policy.blocked_corpus_ids)} blocked corpora)"
                )
            else:
                profile = load_profile(path, exclude_path=exclude_path)
                print(
                    f"OK: {path} "
                    f"(profile={profile.profile}, share_alike={profile.share_alike}, "
                    f"sources={len(profile.sources)})"
                )
        except CorpusConfigError as exc:
            print(f"ERROR: {path}: {exc}", file=sys.stderr)
            errors += 1

    return 2 if errors else 0


def _cmd_corpus_fetch(args: argparse.Namespace) -> int:
    config_path = Path(args.config)
    exclude_path = Path(args.exclude) if args.exclude else None
    try:
        profile = load_profile(config_path, exclude_path=exclude_path)
    except CorpusConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.validate_only:
        print(
            f"OK: {config_path} "
            f"(profile={profile.profile}, share_alike={profile.share_alike}, "
            f"sources={len(profile.sources)})"
        )
        return 0

    options = FetchOptions(
        output_dir=Path(args.output_dir),
        manifest_dir=Path(args.manifest_dir),
        seed=args.seed,
        dry_run=bool(args.dry_run),
        languages=_parse_csv(args.languages),
        sources=_parse_csv(args.sources),
        include_opt_in=bool(args.include_opt_in),
        max_sentences_per_lang=args.max_sentences_per_lang,
        local_fixtures_dir=Path(args.local_fixtures_dir) if args.local_fixtures_dir else None,
    )
    try:
        results = fetch_profile(profile, options)
    except CorpusConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: fetch failed: {exc}", file=sys.stderr)
        return 1

    mode = "dry-run" if options.dry_run else "fetch"
    fetched_ids = {item.corpus_id for item in results}
    if not options.sources and not options.include_opt_in:
        for src in profile.sources:
            if src.opt_in and src.corpus_id not in fetched_ids:
                print(
                    f"SKIP [opt-in]: {src.corpus_id} "
                    "(pass --include-opt-in or --sources to enable)"
                )
    for item in results:
        print(
            f"OK [{mode}]: {item.corpus_id} -> {item.manifest_path} "
            f"(sha256={item.manifest.sha256[:12]})"
        )
    return 0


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

    subparsers = parser.add_subparsers(dest="command")
    corpus_parser = subparsers.add_parser(
        "corpus",
        help="Validate and fetch declarative multi-domain corpora.",
    )
    corpus_sub = corpus_parser.add_subparsers(dest="corpus_command")

    validate_parser = corpus_sub.add_parser(
        "validate",
        help="Validate corpus profile and exclusion YAML files.",
    )
    validate_parser.add_argument(
        "--config",
        action="append",
        help="Path to a corpus YAML file (repeatable). Defaults to configs/corpora/*.yaml.",
    )
    validate_parser.add_argument(
        "--exclude",
        help="Optional path to an exclude-families.yaml policy file.",
    )

    fetch_parser = corpus_sub.add_parser(
        "fetch",
        help="Fetch corpora defined by a profile YAML and emit immutable JSON manifests.",
    )
    fetch_parser.add_argument(
        "--config",
        required=True,
        help="Path to a corpus profile YAML file.",
    )
    fetch_parser.add_argument(
        "--exclude",
        help="Optional path to an exclude-families.yaml policy file.",
    )
    fetch_parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for fetched raw/split text files (gitignored).",
    )
    fetch_parser.add_argument(
        "--manifest-dir",
        default=str(DEFAULT_MANIFEST_DIR),
        help="Directory for emitted manifest JSON files.",
    )
    fetch_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed for sampling and splitting.",
    )
    fetch_parser.add_argument(
        "--languages",
        help="Optional comma-separated language codes to process.",
    )
    fetch_parser.add_argument(
        "--sources",
        help="Optional comma-separated corpus IDs to process.",
    )
    fetch_parser.add_argument(
        "--include-opt-in",
        action="store_true",
        help="Include opt-in sources (such as MorphyNet) that are skipped by default.",
    )
    fetch_parser.add_argument(
        "--max-sentences-per-lang",
        type=int,
        help="Optional override cap on sentences per language.",
    )
    fetch_parser.add_argument(
        "--local-fixtures-dir",
        help="Read local fixture files instead of making network requests.",
    )
    fetch_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and write plan manifests without downloading data.",
    )
    fetch_parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate config and exit without downloading data or writing manifests.",
    )

    fast_shard_parser = subparsers.add_parser(
        "fast-shard",
        help="Build temperature-balanced PanGloss-U v2 .safetensors shards.",
    )
    fast_shard_parser.add_argument(
        "--input",
        action="append",
        required=True,
        metavar="LANG=PATH",
        help="Input raw text file for a language (repeatable, e.g. --input en=en.txt).",
    )
    fast_shard_parser.add_argument(
        "--out-dir",
        required=True,
        help="Output directory for shard_*.safetensors, root_vocab.json, and manifest.json.",
    )
    fast_shard_parser.add_argument(
        "--n-shards",
        type=int,
        default=4,
        help="Number of equal-sized output .safetensors shards.",
    )
    fast_shard_parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Temperature exponent in [0.0, 1.0] for language balancing (q_i ~ n_i ** alpha).",
    )
    fast_shard_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed for shuffling and interleaving.",
    )
    fast_shard_parser.add_argument(
        "--device",
        default="auto",
        help="Device for FastSpacyExactGPU inference ('auto', 'cpu', or 'cuda').",
    )
    fast_shard_parser.add_argument(
        "--min-root-freq",
        type=int,
        default=2,
        help="Minimum lemma frequency required for inclusion in root_vocab.json.",
    )
    fast_shard_parser.add_argument(
        "--batch-size",
        type=int,
        default=1024,
        help="Sentence batch size for FastSpacyExactGPU inference.",
    )
    fast_shard_parser.add_argument(
        "--total-sents",
        type=int,
        help="Optional override for total interleaved sentences across all shards.",
    )
    fast_shard_parser.add_argument(
        "--exclude",
        help="Optional path to an exclude-families.yaml policy file.",
    )
    fast_shard_parser.add_argument(
        "--spacy-model",
        action="append",
        metavar="LANG=MODEL",
        help="Optional override for spaCy _sm model name per language (repeatable).",
    )
    fast_shard_parser.add_argument(
        "--no-rust",
        action="store_true",
        help="Disable pg-fast-shard binary lookup and use pure-Python tokenization fallback.",
    )
    fast_shard_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate language exclusions and inputs without running annotation or writing files.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``pg-transformer`` console script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "corpus":
        if args.corpus_command == "validate":
            return _cmd_corpus_validate(args)
        if args.corpus_command == "fetch":
            return _cmd_corpus_fetch(args)
        parser.parse_args(["corpus", "--help"])
        return 0
    if args.command == "fast-shard":
        return _cmd_fast_shard(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
