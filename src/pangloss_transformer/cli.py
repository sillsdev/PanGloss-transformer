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


def _parse_int_list(raw: str | None) -> list[int]:
    if not raw:
        return []
    out: list[int] = []
    for part in raw.replace(",", " ").split():
        val = int(part)
        if val <= 0:
            raise ValueError(f"milestone must be positive, got {val}")
        out.append(val)
    return sorted(set(out))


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
            export_pgbase1(args.ckpt, pgbase_out, dtype=args.dtype, validate=True)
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


def _cmd_pretrain(args: argparse.Namespace) -> int:
    # Lazy imports keep cli.py strictly torch-free for --help and lightweight subcommands.
    import json

    try:
        milestones = _parse_int_list(args.milestones)
        wsd_milestones = _parse_int_list(args.wsd_milestones)
        from .train.pretrain import run_pretrain

        res = run_pretrain(
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            labse_table_path=args.labse_table,
            mock_labse=bool(args.mock_labse),
            resume_ckpt=args.resume,
            out_ckpt=args.out_ckpt,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            d_ff=args.d_ff,
            sem_dim=args.sem_dim,
            sem_bottleneck=args.sem_bottleneck,
            max_seq_len=args.max_seq_len,
            dropout=args.dropout,
            delta_dropout=args.delta_dropout,
            delta_wd=args.delta_wd,
            max_delta_roots=args.max_delta_roots,
            bundle_flatten_p=args.bundle_flatten_p,
            qk_norm=bool(args.qk_norm),
            lr=args.lr,
            weight_decay=args.weight_decay,
            ffn_weight_decay=args.ffn_weight_decay,
            embed_weight_decay=args.embed_weight_decay,
            attn_weight_decay=args.attn_weight_decay,
            warmup_steps=args.warmup_steps,
            min_lr_ratio=args.min_lr_ratio,
            schedule=args.schedule,
            batch_size=args.batch_size,
            mask_prob=args.mask_prob,
            context_noise_prob=args.context_noise_prob,
            z_loss_weight=args.z_loss_weight,
            k_neg=args.k_neg,
            grad_clip=args.grad_clip,
            w_root=args.w_root,
            w_upos=args.w_upos,
            w_ufeat=args.w_ufeat,
            mask_inactive_ufeat=bool(args.mask_inactive_ufeat),
            ufeat_norm=args.ufeat_norm,
            max_sents=args.max_sents,
            max_steps=args.max_steps,
            milestones=milestones,
            wsd_milestones=wsd_milestones,
            log_every=args.log_every,
            seed=args.seed,
            compile_model=bool(args.compile),
            inductor_cache_dir=args.inductor_cache_dir,
            device_str=args.device,
        )
        print(json.dumps(res, indent=2))
        return 0
    except (ValueError, KeyError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ImportError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"ERROR: pretrain failed: {exc}", file=sys.stderr)
        return 1


def _cmd_cooldown(args: argparse.Namespace) -> int:
    import json

    try:
        from .train.pretrain import run_cooldown

        res = run_cooldown(
            from_ckpt=args.from_ckpt,
            out_ckpt=args.out_ckpt,
            data_dir=args.data_dir,
            labse_table_path=args.labse_table,
            mock_labse=bool(args.mock_labse),
            cooldown_sents=args.cooldown_sents,
            cooldown_steps=args.cooldown_steps,
            decay_style=args.decay_style,
            min_lr_ratio=args.min_lr_ratio,
            batch_size=args.batch_size,
            mask_prob=args.mask_prob,
            context_noise_prob=args.context_noise_prob,
            z_loss_weight=args.z_loss_weight,
            k_neg=args.k_neg,
            grad_clip=args.grad_clip,
            w_root=args.w_root,
            w_upos=args.w_upos,
            w_ufeat=args.w_ufeat,
            mask_inactive_ufeat=bool(args.mask_inactive_ufeat),
            ufeat_norm=args.ufeat_norm,
            ffn_weight_decay=args.ffn_weight_decay,
            embed_weight_decay=args.embed_weight_decay,
            attn_weight_decay=args.attn_weight_decay,
            cooldown_wd_scale=args.cooldown_wd_scale,
            log_every=args.log_every,
            compile_model=bool(args.compile),
            inductor_cache_dir=args.inductor_cache_dir,
            device_str=args.device,
        )
        print(json.dumps(res, indent=2))
        return 0
    except (ValueError, KeyError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ImportError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"ERROR: cooldown failed: {exc}", file=sys.stderr)
        return 1


def _cmd_finetune(args: argparse.Namespace) -> int:
    import json

    try:
        from .train.finetune import run_finetune

        res = run_finetune(
            lang=args.lang,
            data_bundle=args.data_bundle,
            arm=args.arm,
            seed=args.seed,
            pretrained_ckpt=args.pretrained_ckpt,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            backbone_lr=args.backbone_lr,
            weight_decay=args.weight_decay,
            freeze_unseen=bool(args.freeze_unseen),
            root_anchor_lambda=args.root_anchor_lambda,
            root_anchor_tau=args.root_anchor_tau,
            morph_anchor_weight=args.morph_anchor_weight,
            lp_ft_warmup_epochs=args.lp_ft_warmup_epochs,
            leipzig_seed=bool(args.leipzig_seed),
            leipzig_overlay=bool(args.leipzig_overlay),
            min_ufeat_count=args.min_ufeat_count,
            affix_compose=args.affix_compose,
            overwrite_gloss_seeds=bool(args.overwrite_gloss_seeds),
            wrap_bos_eos=bool(args.wrap_bos_eos),
            eval_every=args.eval_every,
            export_pgmlm1_path=args.export_pgmlm1,
            grammar_hash_str=args.grammar_hash,
            vocab_hash_str=args.vocab_hash,
            out_jsonl=args.out_jsonl,
            compile_model=bool(args.compile),
            device_str=args.device,
        )
        print(json.dumps(res, indent=2))
        return 0
    except (ValueError, KeyError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ImportError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"ERROR: finetune failed: {exc}", file=sys.stderr)
        return 1


def _cmd_eval_pareto(args: argparse.Namespace) -> int:
    import json

    from .eval.metrics import ParetoRow, format_pareto_markdown

    _allowed_keys = {
        "name",
        "int8_bytes",
        "int8_mib",
        "cpu_latency_ms",
        "held_out_nll",
        "unseen_root_nll",
        "speller_top1",
        "multiblimp",
        "babylm",
        "notes",
    }
    try:
        in_path = Path(args.in_json)
        payload = json.loads(in_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and isinstance(payload.get("rows"), list):
            raw_rows = payload["rows"]
        elif isinstance(payload, list):
            raw_rows = payload
        else:
            raise ValueError(
                f"{in_path}: expected JSON list of row objects or {{\"rows\": [...]}}"
            )
        rows: list[ParetoRow] = []
        for idx, item in enumerate(raw_rows):
            if not isinstance(item, dict):
                raise ValueError(f"row {idx}: expected JSON object")
            extra = sorted(set(item.keys()) - _allowed_keys)
            if extra:
                raise ValueError(f"row {idx}: unexpected keys {extra}")
            rows.append(
                ParetoRow(
                    name=item["name"],
                    int8_bytes=item["int8_bytes"],
                    cpu_latency_ms=item["cpu_latency_ms"],
                    held_out_nll=item.get("held_out_nll"),
                    unseen_root_nll=item.get("unseen_root_nll"),
                    speller_top1=item.get("speller_top1"),
                    multiblimp=item.get("multiblimp"),
                    babylm=item.get("babylm"),
                    notes=item.get("notes", ""),
                )
            )
        markdown = format_pareto_markdown(rows)
        if args.out_md:
            out_path = Path(args.out_md)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(markdown, encoding="utf-8")
            print(f"OK [eval/pareto]: wrote {out_path} ({len(rows)} rows)")
        else:
            sys.stdout.write(markdown)
        return 0
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


def _cmd_eval_blimp(args: argparse.Namespace) -> int:
    import json

    from .eval.blimp import evaluate_minimal_pairs, load_minimal_pairs

    class _TableScorer:
        def __init__(self, table: dict[str, tuple[float, int]]) -> None:
            self._table = table

        def score_sentence(self, text: str) -> tuple[float, int]:
            if text not in self._table:
                raise ValueError(f"missing precomputed score for sentence: {text!r}")
            return self._table[text]

    try:
        pairs = load_minimal_pairs(args.pairs, file_format=args.format)
        scores_path = Path(args.scores)
        table: dict[str, tuple[float, int]] = {}
        with scores_path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if not isinstance(rec, dict):
                    raise ValueError(f"{scores_path}:{line_no}: expected JSON object")
                if "sentence" in rec:
                    sent = rec["sentence"]
                elif "text" in rec:
                    sent = rec["text"]
                else:
                    raise ValueError(
                        f"{scores_path}:{line_no}: missing 'sentence' (or 'text') key"
                    )
                if not isinstance(sent, str) or not sent.strip():
                    raise ValueError(
                        f"{scores_path}:{line_no}: sentence must be a non-empty string"
                    )
                if sent in table:
                    raise ValueError(
                        f"{scores_path}:{line_no}: duplicate score entry for {sent!r}"
                    )
                if "sum_logp" not in rec or "n_words" not in rec:
                    raise ValueError(
                        f"{scores_path}:{line_no}: missing required 'sum_logp' / 'n_words'"
                    )
                table[sent] = (rec["sum_logp"], rec["n_words"])

        result = evaluate_minimal_pairs(
            pairs,
            _TableScorer(table),
            tie_policy=args.tie_policy,
        )
        rendered = json.dumps(result.to_dict(), indent=2, allow_nan=False) + "\n"
        if args.out_json:
            out_path = Path(args.out_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(rendered, encoding="utf-8")
            print(f"OK [eval/blimp]: wrote {out_path} ({result.overall.n_pairs} pairs)")
        else:
            sys.stdout.write(rendered)
        return 0
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, OSError) as exc:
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

    pretrain_parser = subparsers.add_parser(
        "pretrain",
        help="Pretrain UniversalMorphEnhancer on PanGloss-U v2 shards (WSD or cosine).",
    )
    pretrain_parser.add_argument(
        "--data-dir",
        required=True,
        help="Directory with shards and root_vocab.json.",
    )
    pretrain_parser.add_argument(
        "--out-dir",
        required=True,
        help="Output directory for milestone checkpoints.",
    )
    pretrain_parser.add_argument(
        "--labse-table",
        default=None,
        help="Path to labse_table.pt [V, sem_dim].",
    )
    pretrain_parser.add_argument(
        "--mock-labse",
        action="store_true",
        help="Use deterministic mock vectors for synthetic CPU runs.",
    )
    pretrain_parser.add_argument(
        "--resume",
        default=None,
        help="Resume a stable WSD or cosine checkpoint (.pt).",
    )
    pretrain_parser.add_argument(
        "--out-ckpt",
        default=None,
        help="Optional explicit final checkpoint path.",
    )
    pretrain_parser.add_argument("--d-model", type=int, default=192)
    pretrain_parser.add_argument("--n-layers", type=int, default=4)
    pretrain_parser.add_argument("--n-heads", type=int, default=6)
    pretrain_parser.add_argument("--d-ff", type=int, default=512)
    pretrain_parser.add_argument("--sem-dim", type=int, default=768)
    pretrain_parser.add_argument("--sem-bottleneck", type=int, default=64)
    pretrain_parser.add_argument("--max-seq-len", type=int, default=128)
    pretrain_parser.add_argument("--dropout", type=float, default=0.1)
    pretrain_parser.add_argument("--delta-dropout", type=float, default=0.30)
    pretrain_parser.add_argument("--delta-wd", type=float, default=1.0)
    pretrain_parser.add_argument("--max-delta-roots", type=int, default=None)
    pretrain_parser.add_argument("--bundle-flatten-p", type=float, default=0.30)
    pretrain_parser.add_argument("--qk-norm", action="store_true")
    pretrain_parser.add_argument("--lr", type=float, default=3e-4)
    pretrain_parser.add_argument("--weight-decay", type=float, default=0.01)
    pretrain_parser.add_argument(
        "--ffn-weight-decay",
        type=float,
        default=None,
        help=(
            "Optional separate weight decay for 2D SwiGLU FFN weights "
            "(defaults to --weight-decay)."
        ),
    )
    pretrain_parser.add_argument(
        "--embed-weight-decay",
        type=float,
        default=None,
        help=(
            "Optional separate decoupled weight decay for E_mask, E_upos, E_ufeat, "
            "E_uslot, E_uord, E_root_upos, W_sem_64, and W_sem_out."
        ),
    )
    pretrain_parser.add_argument(
        "--attn-weight-decay",
        type=float,
        default=None,
        help=(
            "Optional separate decoupled weight decay for "
            "blocks.*.self_attn.{qkv,out}.weight."
        ),
    )
    pretrain_parser.add_argument("--warmup-steps", type=int, default=2000)
    pretrain_parser.add_argument("--min-lr-ratio", type=float, default=0.08)
    pretrain_parser.add_argument(
        "--schedule",
        choices=("wsd", "cosine"),
        default=None,
        help="LR schedule (default: 'wsd' for fresh runs; inferred from checkpoint on --resume).",
    )
    pretrain_parser.add_argument("--batch-size", type=int, default=64)
    pretrain_parser.add_argument("--mask-prob", type=float, default=0.15)
    pretrain_parser.add_argument("--context-noise-prob", type=float, default=0.0)
    pretrain_parser.add_argument("--z-loss-weight", type=float, default=0.0)
    pretrain_parser.add_argument("--k-neg", type=int, default=4096)
    pretrain_parser.add_argument("--grad-clip", type=float, default=1.0)
    pretrain_parser.add_argument("--w-root", type=float, default=1.0)
    pretrain_parser.add_argument("--w-upos", type=float, default=1.0)
    pretrain_parser.add_argument("--w-ufeat", type=float, default=1.0)
    pretrain_parser.add_argument("--mask-inactive-ufeat", action="store_true")
    pretrain_parser.add_argument("--ufeat-norm", choices=("mean", "sum"), default="mean")
    pretrain_parser.add_argument("--max-sents", type=int, default=None)
    pretrain_parser.add_argument("--max-steps", type=int, default=None)
    pretrain_parser.add_argument("--milestones", type=str, default="250000,1000000,5000000")
    pretrain_parser.add_argument("--wsd-milestones", type=str, default="")
    pretrain_parser.add_argument("--log-every", type=int, default=100)
    pretrain_parser.add_argument("--seed", type=int, default=42)
    pretrain_parser.add_argument("--compile", action="store_true")
    pretrain_parser.add_argument("--inductor-cache-dir", default=None)
    pretrain_parser.add_argument("--device", default=None)

    cooldown_parser = subparsers.add_parser(
        "cooldown",
        help="Branch a non-mutating WSD cooldown from a saved stable checkpoint.",
    )
    cooldown_parser.add_argument(
        "--from-ckpt",
        required=True,
        help="Path to a stable WSD checkpoint (.pt).",
    )
    cooldown_parser.add_argument(
        "--out-ckpt",
        required=True,
        help="Destination checkpoint path (must differ from --from-ckpt).",
    )
    cooldown_parser.add_argument("--data-dir", default=None)
    cooldown_parser.add_argument("--labse-table", default=None)
    cooldown_parser.add_argument("--mock-labse", action="store_true")
    cooldown_parser.add_argument("--cooldown-sents", type=int, default=None)
    cooldown_parser.add_argument("--cooldown-steps", type=int, default=None)
    cooldown_parser.add_argument(
        "--decay-style",
        choices=("linear", "1-sqrt", "cosine"),
        default="1-sqrt",
    )
    cooldown_parser.add_argument("--min-lr-ratio", type=float, default=0.08)
    cooldown_parser.add_argument("--batch-size", type=int, default=64)
    cooldown_parser.add_argument("--mask-prob", type=float, default=0.15)
    cooldown_parser.add_argument("--context-noise-prob", type=float, default=0.0)
    cooldown_parser.add_argument("--z-loss-weight", type=float, default=0.0)
    cooldown_parser.add_argument("--k-neg", type=int, default=4096)
    cooldown_parser.add_argument("--grad-clip", type=float, default=1.0)
    cooldown_parser.add_argument("--w-root", type=float, default=1.0)
    cooldown_parser.add_argument("--w-upos", type=float, default=1.0)
    cooldown_parser.add_argument("--w-ufeat", type=float, default=1.0)
    cooldown_parser.add_argument("--mask-inactive-ufeat", action="store_true")
    cooldown_parser.add_argument("--ufeat-norm", choices=("mean", "sum"), default="mean")
    cooldown_parser.add_argument(
        "--ffn-weight-decay",
        type=float,
        default=None,
        help="Optional separate weight decay for 2D SwiGLU FFN weights.",
    )
    cooldown_parser.add_argument(
        "--embed-weight-decay",
        type=float,
        default=None,
        help="Optional separate decoupled weight decay for embeddings and sem projections.",
    )
    cooldown_parser.add_argument(
        "--attn-weight-decay",
        type=float,
        default=None,
        help="Optional separate decoupled weight decay for attention qkv/out weights.",
    )
    cooldown_parser.add_argument(
        "--cooldown-wd-scale",
        type=float,
        default=1.0,
        help=(
            "Multiplier applied to all param-group weight decays during cooldown "
            "(e.g. 0.0 or 0.1)."
        ),
    )
    cooldown_parser.add_argument("--log-every", type=int, default=50)
    cooldown_parser.add_argument("--compile", action="store_true")
    cooldown_parser.add_argument("--inductor-cache-dir", default=None)
    cooldown_parser.add_argument("--device", default=None)

    finetune_parser = subparsers.add_parser(
        "finetune",
        help="Fine-tune a target-language enhancer from scratch, semantic init, or base.",
    )
    finetune_parser.add_argument("--lang", required=True, help="Target language code.")
    finetune_parser.add_argument(
        "--data-bundle",
        required=True,
        help="Path to PyTorch data bundle (.pt) with train/select/vocab tensors.",
    )
    finetune_parser.add_argument(
        "--arm",
        choices=("scratch", "sem_init_only", "pretrained"),
        default="pretrained",
    )
    finetune_parser.add_argument("--seed", type=int, default=42)
    finetune_parser.add_argument("--pretrained-ckpt", default=None)
    finetune_parser.add_argument("--epochs", type=int, default=10)
    finetune_parser.add_argument("--batch-size", type=int, default=64)
    finetune_parser.add_argument("--lr", type=float, default=1e-3)
    finetune_parser.add_argument("--backbone-lr", type=float, default=None)
    finetune_parser.add_argument("--weight-decay", type=float, default=0.01)
    finetune_parser.add_argument("--freeze-unseen", action="store_true")
    finetune_parser.add_argument("--root-anchor-lambda", type=float, default=0.0)
    finetune_parser.add_argument("--root-anchor-tau", type=float, default=5.0)
    finetune_parser.add_argument("--morph-anchor-weight", type=float, default=0.0)
    finetune_parser.add_argument("--lp-ft-warmup-epochs", type=int, default=0)
    finetune_parser.add_argument("--leipzig-seed", action="store_true")
    finetune_parser.add_argument("--leipzig-overlay", action="store_true")
    finetune_parser.add_argument("--min-ufeat-count", type=int, default=100)
    finetune_parser.add_argument("--affix-compose", default=None)
    finetune_parser.add_argument("--overwrite-gloss-seeds", action="store_true")
    finetune_parser.add_argument(
        "--no-wrap-bos-eos",
        dest="wrap_bos_eos",
        action="store_false",
        default=True,
        help="Disable prepending/appending <BOS>/<EOS> tokens in TargetSentenceDataset.",
    )
    finetune_parser.add_argument("--eval-every", type=int, default=5)
    finetune_parser.add_argument("--export-pgmlm1", default=None)
    finetune_parser.add_argument("--grammar-hash", default=None)
    finetune_parser.add_argument("--vocab-hash", default=None)
    finetune_parser.add_argument("--out-jsonl", default=None)
    finetune_parser.add_argument("--compile", action="store_true")
    finetune_parser.add_argument("--device", default=None)

    eval_parser = subparsers.add_parser(
        "eval",
        help="Torch-free Paper 1 evaluation and reporting utilities.",
    )
    eval_sub = eval_parser.add_subparsers(dest="eval_command")

    eval_pareto_parser = eval_sub.add_parser(
        "pareto",
        help="Format Paper 1 Pareto rows JSON as a GitHub-Flavored Markdown table.",
    )
    eval_pareto_parser.add_argument(
        "--in-json",
        required=True,
        help="Path to JSON file containing a list of row objects or {\"rows\": [...]}.",
    )
    eval_pareto_parser.add_argument(
        "--out-md",
        default=None,
        help="Optional path to write Markdown table (prints to stdout when omitted).",
    )

    eval_blimp_parser = eval_sub.add_parser(
        "blimp",
        help="Evaluate minimal pairs from precomputed (sum_logp, n_words) JSONL scores.",
    )
    eval_blimp_parser.add_argument(
        "--pairs",
        required=True,
        help="Path to minimal-pair file (.jsonl or .tsv).",
    )
    eval_blimp_parser.add_argument(
        "--scores",
        required=True,
        help="Path to JSONL scores with keys sentence (or text), sum_logp, n_words.",
    )
    eval_blimp_parser.add_argument(
        "--format",
        choices=("auto", "jsonl", "tsv"),
        default="auto",
        help="Input minimal-pair file format (default: auto).",
    )
    eval_blimp_parser.add_argument(
        "--tie-policy",
        choices=("half", "strict"),
        default="half",
        help="Tie-breaking policy for equal PLL scores (default: half).",
    )
    eval_blimp_parser.add_argument(
        "--out-json",
        default=None,
        help="Optional path to write JSON metrics (prints to stdout when omitted).",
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
    if args.command == "pretrain":
        return _cmd_pretrain(args)
    if args.command == "cooldown":
        return _cmd_cooldown(args)
    if args.command == "finetune":
        return _cmd_finetune(args)
    if args.command == "eval":
        if args.eval_command == "pareto":
            return _cmd_eval_pareto(args)
        if args.eval_command == "blimp":
            return _cmd_eval_blimp(args)
        parser.parse_args(["eval", "--help"])
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
