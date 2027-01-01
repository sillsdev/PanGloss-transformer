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
            "--license-profile",
            str(args.license_profile),
        ]
    )
    if args.total_sents is not None:
        sanitized_cmd.extend(["--total-sents", str(args.total_sents)])
    if args.mit_deriv:
        sanitized_cmd.append("--mit-deriv")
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
            license_profile=args.license_profile,
            enable_mit_deriv=bool(args.mit_deriv),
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


def _resolve_export_paths(
    raw_out: str | None,
    raw_out_dir: str | None,
    mlv1_out_arg: str | None,
    *,
    lang: str | None,
    variant: str,
    dtype: str,
) -> tuple[Path, Path, Path | None]:
    if raw_out_dir:
        if not lang or not lang.strip():
            raise ValueError("--lang is required when using --out-dir")
        clean_lang = lang.strip()
        if any(sep in clean_lang for sep in ("/", "\\")) or clean_lang in (".", ".."):
            raise ValueError(f"--lang must be a simple identifier, got {lang!r}")
        out_dir = Path(raw_out_dir)
        mlm_out = out_dir / f"{clean_lang}_{variant}.{dtype}.pgmlm1"
        mlv1_out = (
            Path(mlv1_out_arg)
            if mlv1_out_arg
            else out_dir / f"{clean_lang}_{variant}.mlv1.json"
        )
        manifest_out = out_dir / "manifest.json"
        return mlm_out, mlv1_out, manifest_out

    assert raw_out is not None
    out = Path(raw_out)
    if out.suffix == ".pgmlm1":
        mlm_out = out
        mlv1_default = out.with_suffix(".mlv1.json")
    else:
        mlm_out = out.with_name(f"{out.name}.pgmlm1")
        mlv1_default = out.with_name(f"{out.name}.mlv1.json")
    mlv1_out = Path(mlv1_out_arg) if mlv1_out_arg else mlv1_default
    return mlm_out, mlv1_out, None


def _cmd_export(args: argparse.Namespace) -> int:
    # Lazy imports keep cli.py torch-free for --help and restamp operations.
    import json

    from .export.mlv1 import export_mlv1_json, validate_mlv1_json
    from .export.pgmlm1 import (
        ZERO_HASH,
        build_pgmlm1_config,
        decode_hex_32,
        extract_pgmlm1_tensors,
        read_pgpack_grammar_hash,
        resolve_vocab_hash,
        restamp_pgmlm1_grammar_hash,
        serialize_pgmlm1,
        validate_pgmlm1,
    )

    try:
        if args.pgpack:
            grammar_hash = read_pgpack_grammar_hash(args.pgpack)
        elif args.grammar_hash:
            decoded = decode_hex_32(args.grammar_hash)
            if decoded is None:
                raise ValueError(
                    "--grammar-hash must be a valid 64-hex SHA-256 string "
                    f"(optional 'sha256:' prefix), got {args.grammar_hash!r}"
                )
            grammar_hash = decoded
        else:
            raise ValueError("specify either --pgpack <file.pgpack> or --grammar-hash <64-hex>")

        if args.restamp:
            bad_flags = [
                flag
                for flag, val in (
                    ("--mlv1-out", args.mlv1_out),
                    ("--vocab", args.vocab),
                    ("--vocab-hash", args.vocab_hash),
                    ("--use-ema", args.use_ema),
                    ("--lang", args.lang),
                    ("--variant", args.variant),
                    ("--dtype", args.dtype),
                )
                if val
            ]
            if bad_flags:
                raise ValueError(
                    f"incompatible flag(s) with --restamp: {', '.join(bad_flags)}"
                )
            if args.out_dir:
                raise ValueError("--out-dir cannot be used with --restamp; pass --out instead")
            dst_path = Path(args.out)
            restamp_pgmlm1_grammar_hash(args.restamp, dst_path, grammar_hash)
            print(
                f"OK [export/restamp]: {args.restamp} -> {dst_path} "
                f"(grammar_hash={grammar_hash.hex()})"
            )
            return 0

        eff_dtype = args.dtype or "i8"
        eff_variant = args.variant or "base"
        vocab_hash = resolve_vocab_hash(args.vocab_hash) if args.vocab_hash else ZERO_HASH
        mlm_out, mlv1_out, manifest_out = _resolve_export_paths(
            args.out,
            args.out_dir,
            args.mlv1_out,
            lang=args.lang,
            variant=eff_variant,
            dtype=eff_dtype,
        )

        import torch

        ckpt = torch.load(str(args.ckpt), map_location="cpu", weights_only=False)
        cfg = ckpt["cfg"]
        if hasattr(cfg, "__dict__") and not isinstance(cfg, dict):
            cfg = vars(cfg)
        sd = ckpt["state_dict"]
        if args.use_ema and ckpt.get("ema_shadow"):
            merged = dict(sd)
            for k, v in ckpt["ema_shadow"].items():
                if k in merged:
                    merged[k] = v
            sd = merged

        vocab_obj = None
        if args.vocab:
            vocab_obj = json.loads(Path(args.vocab).read_text(encoding="utf-8"))
        elif ckpt.get("vocab") is not None:
            vocab_obj = ckpt["vocab"]
        elif args.mlv1_out:
            raise ValueError("--mlv1-out requested, but checkpoint has no vocab and --vocab unset")

        tensors = extract_pgmlm1_tensors(sd, cfg)
        config = build_pgmlm1_config(cfg, tensors, vocab_obj)

        mlv1_payload: dict | None = None
        if vocab_obj is not None:
            mlv1_payload = export_mlv1_json(vocab_obj, out_path=None, config=config)
            validate_mlv1_json(mlv1_payload, config=config)

        blob = serialize_pgmlm1(
            config,
            tensors,
            dtype=eff_dtype,
            grammar_hash=grammar_hash,
            vocab_hash=vocab_hash,
        )
        validate_pgmlm1(
            blob,
            expected_grammar_hash=grammar_hash,
            expected_vocab_hash=vocab_hash,
        )

        mlm_out.parent.mkdir(parents=True, exist_ok=True)
        mlm_out.write_bytes(blob)

        written_mlv1: str | None = None
        mlv_bytes = 0
        if mlv1_payload is not None:
            mlv1_text = json.dumps(mlv1_payload, indent=2, ensure_ascii=False) + "\n"
            mlv1_raw = mlv1_text.encode("utf-8")
            mlv1_out.parent.mkdir(parents=True, exist_ok=True)
            mlv1_out.write_bytes(mlv1_raw)
            written_mlv1 = str(mlv1_out)
            mlv_bytes = len(mlv1_raw)

        manifest_written: str | None = None
        if manifest_out is not None:
            manifest_data = {
                "lang": args.lang.strip(),
                "variant": eff_variant,
                "semanticHash": grammar_hash.hex(),
                "vocabHash": vocab_hash.hex(),
                "mlmFile": mlm_out.name,
                "mlvFile": mlv1_out.name if written_mlv1 is not None else None,
                "mlmBytes": len(blob),
                "mlvBytes": mlv_bytes,
                "modelVersion": __version__,
            }
            manifest_out.parent.mkdir(parents=True, exist_ok=True)
            manifest_out.write_text(
                json.dumps(manifest_data, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            manifest_written = str(manifest_out)

        summary = {
            "bytes": len(blob),
            "dtype": eff_dtype,
            "n_tensors": len(tensors),
            "d_model": config.d_model,
            "n_layers": config.n_layers,
            "n_roots": config.n_roots,
            "n_pos": config.n_pos,
            "grammar_hash": grammar_hash.hex(),
            "vocab_hash": vocab_hash.hex(),
            "out": str(mlm_out),
            "mlv1_out": written_mlv1,
        }
        if manifest_written is not None:
            summary["manifest_out"] = manifest_written
        print(json.dumps(summary, indent=2))
        return 0
    except (ValueError, KeyError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"ERROR: export failed: {exc}", file=sys.stderr)
        return 1


def _cmd_pull_base(args: argparse.Namespace) -> int:
    # Lazy import keeps top-level CLI lightweight and strictly torch-free.
    from .export.base_bundle import list_registry_models, pull_base

    try:
        if args.list:
            models = list_registry_models(args.registry)
            if not models:
                print("No base models registered.")
                return 0
            for entry in models:
                ver = entry.version or "-"
                desc = f"  {entry.description}" if entry.description else ""
                print(
                    f"{entry.name}\tversion={ver}\tdtype={entry.dtype}\t"
                    f"schema={entry.schema_version}{desc}"
                )
            return 0

        if not args.name:
            raise ValueError("specify a base model name or pass --list")
        target = pull_base(
            args.name,
            registry_path=args.registry,
            cache_dir=args.cache_dir,
            out_dir=args.out_dir,
        )
        print(f"OK [pull-base]: {args.name} -> {target}")
        return 0
    except (KeyError, ValueError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


def _cmd_export_base(args: argparse.Namespace) -> int:
    import json

    from .export.base_bundle import _validate_simple_name, export_base_bundle

    try:
        src_path = Path(args.ckpt)
        out_dir = Path(args.out_dir)
        if src_path.is_dir():
            if not args.pgbase1:
                raise ValueError("--ckpt directory input requires --pgbase1")
            from .export.pgbase1 import export_pgbase1, validate_pgbase1

            clean_name = _validate_simple_name(args.name, label="name")
            pgbase_out = out_dir / f"{clean_name}.pgbase1"
            export_pgbase1(src_path, pgbase_out, dtype=args.dtype, validate=True)
            arch = validate_pgbase1(pgbase_out)
            summary = {
                "out_dir": str(out_dir),
                "name": clean_name,
                "dtype": args.dtype,
                "pgbase1_out": str(pgbase_out),
                "pgbase1_bytes": pgbase_out.stat().st_size,
                "schema_version": arch.metadata["schema_version"],
                "schema_digest": arch.metadata["schema_digest"],
                "n_tensors": len(arch.tensors),
                "qk_norm": arch.config.qk_norm,
            }
            print(json.dumps(summary, indent=2))
            return 0

        bundle_dir = export_base_bundle(
            args.ckpt,
            args.out_dir,
            dtype=args.dtype,
            name=args.name,
        )
        manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
        summary = {
            "out_dir": str(bundle_dir),
            "name": manifest["name"],
            "dtype": manifest["dtype"],
            "weights_file": manifest["weights_file"],
            "schema_version": manifest["schema_version"],
            "schema_digest": manifest["schema_digest"],
            "stripped_keys": manifest["stripped_keys"],
        }
        if args.pgbase1:
            from .export.pgbase1 import export_pgbase1

            pgbase_out = bundle_dir / f"{manifest['name']}.pgbase1"
            export_pgbase1(bundle_dir, pgbase_out, dtype=args.dtype, validate=True)
            summary["pgbase1_out"] = str(pgbase_out)
            summary["pgbase1_bytes"] = pgbase_out.stat().st_size
        print(json.dumps(summary, indent=2))
        return 0
    except (ValueError, KeyError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ImportError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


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
        "--license-profile",
        choices=("A", "B"),
        default="A",
        help=(
            "License profile for corpora and spaCy models: 'A' (MIT-safe "
            "non-ShareAlike default) or 'B' (opt-in ShareAlike research)."
        ),
    )
    fast_shard_parser.add_argument(
        "--spacy-model",
        action="append",
        metavar="LANG=MODEL",
        help="Optional override for spaCy _sm model name per language (repeatable).",
    )
    fast_shard_parser.add_argument(
        "--mit-deriv",
        action="store_true",
        help=(
            "Enable the in-repo MIT derivational affix peeler for Profile A "
            "languages (emits derivational MorphElem entries and root_upos)."
        ),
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

    export_parser = subparsers.add_parser(
        "export",
        help="Export a checkpoint to PGMLM1 v1 + MLV1 v1 or restamp an existing PGMLM1 header.",
    )
    src_group = export_parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument(
        "--ckpt",
        help="Path to PyTorch .pt checkpoint to export.",
    )
    src_group.add_argument(
        "--restamp",
        help="Path to an existing .pgmlm1 file whose grammar_hash header should be restamped.",
    )
    out_group = export_parser.add_mutually_exclusive_group(required=True)
    out_group.add_argument(
        "--out",
        help="Destination path (or prefix when exporting --ckpt without a .pgmlm1 suffix).",
    )
    out_group.add_argument(
        "--out-dir",
        help=(
            "Release bundle directory; writes <lang>_<variant>.<dtype>.pgmlm1, "
            "<lang>_<variant>.mlv1.json, and manifest.json (requires --lang)."
        ),
    )
    export_parser.add_argument(
        "--lang",
        help="Language code used for release filenames when --out-dir is set.",
    )
    export_parser.add_argument(
        "--variant",
        choices=("base", "large"),
        default=None,
        help="Model variant label used with --out-dir (default: base).",
    )
    export_parser.add_argument(
        "--dtype",
        choices=("i8", "f32"),
        default=None,
        help="Weight quantization format for --ckpt export (default: i8).",
    )
    hash_group = export_parser.add_mutually_exclusive_group(required=True)
    hash_group.add_argument(
        "--pgpack",
        help="Path to a .pgpack v2 file; reads META.semanticHash directly.",
    )
    hash_group.add_argument(
        "--grammar-hash",
        help="Strict 64-hex SHA-256 grammar semanticHash (optional 'sha256:' prefix).",
    )
    export_parser.add_argument(
        "--vocab-hash",
        help="Optional 64-hex SHA-256 inventory digest for --ckpt export.",
    )
    export_parser.add_argument(
        "--vocab",
        help="Optional vocab JSON path for MLV1 export when --ckpt has no embedded vocab.",
    )
    export_parser.add_argument(
        "--mlv1-out",
        help="Optional destination path for .mlv1.json (defaults to <stem>.mlv1.json).",
    )
    export_parser.add_argument(
        "--use-ema",
        action="store_true",
        help="Export ema_shadow weights when present in --ckpt.",
    )

    pull_base_parser = subparsers.add_parser(
        "pull-base",
        help="List or download verified Stage 2 universal base-model bundles.",
    )
    pull_base_parser.add_argument(
        "name",
        nargs="?",
        help="Registered base model name to download and verify.",
    )
    pull_base_parser.add_argument(
        "--list",
        action="store_true",
        help="List available base models in the registry and exit.",
    )
    pull_base_parser.add_argument(
        "--registry",
        help="Optional path to registry.json (defaults to models/registry.json).",
    )
    pull_base_parser.add_argument(
        "--cache-dir",
        help=(
            "Optional local cache root directory "
            "(defaults to ~/.cache/pangloss-transformer/bases)."
        ),
    )
    pull_base_parser.add_argument(
        "--out-dir",
        help="Optional explicit output directory for the downloaded bundle.",
    )

    export_base_parser = subparsers.add_parser(
        "export-base",
        help="Export a universal base-model bundle (safetensors + JSON, zero pickle).",
    )
    export_base_parser.add_argument(
        "--ckpt",
        required=True,
        help="Path to PyTorch .pt checkpoint to export.",
    )
    export_base_parser.add_argument(
        "--out-dir",
        required=True,
        help=(
            "Destination directory for <name>.safetensors, config.json, "
            "schema.json, manifest.json."
        ),
    )
    export_base_parser.add_argument(
        "--dtype",
        choices=("fp16", "fp32"),
        default="fp16",
        help="Floating-point storage dtype for universal weights (default: fp16).",
    )
    export_base_parser.add_argument(
        "--name",
        default="base",
        help="Base filename stem for <name>.safetensors (default: base).",
    )
    export_base_parser.add_argument(
        "--pgbase1",
        action="store_true",
        help=(
            "Also emit a frozen PGBASE1 v1 binary (<name>.pgbase1) in --out-dir "
            "(also accepts an existing base-bundle directory as --ckpt torch-free)."
        ),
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
    if args.command == "export":
        return _cmd_export(args)
    if args.command == "pull-base":
        return _cmd_pull_base(args)
    if args.command == "export-base":
        return _cmd_export_base(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
