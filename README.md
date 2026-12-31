# PanGloss-transformer

Python/PyTorch training, fine-tuning, and binary export pipeline for the
**PanGloss-U v2** universal morphology schema and **UniversalC43** Enhancer
Transformer, producing compact wire artifacts (`PGMLM1` v1 and planned `PGBASE1`)
consumed by pure-Rust [`sillsdev/PanGloss`](https://github.com/sillsdev/PanGloss).

> **Status:** Scaffolding (`v0.1.0`). Module extraction from the upstream
> `linguistic-assistant` research tree is scheduled immediately after Stage 1
> validation completes. See [docs/PROVENANCE.md](docs/PROVENANCE.md).

## Three-Repository Contract

| Repository | Stack | Owns | Hard Boundaries |
| --- | --- | --- | --- |
| [`sillsdev/PanGloss`](https://github.com/sillsdev/PanGloss) | Pure Rust (zero Python; narrow audited `unsafe` SIMD only in `pg-morphlm`) | `pg-morphlm` INT8 SIMD inference, `.pgpack` `MLM1`, `pg-service`, `pg-train` (deploy gate, `attach-mlm`, planned `PGBASE1` fine-tuner) | Zero Python, PyTorch, HuggingFace, `LaBSE`, `spaCy`, or pretraining corpora |
| **`sillsdev/PanGloss-transformer`** | Python 3.11+ / PyTorch / `uv` | `PanGloss-U v2` schema & mappers (UD, SMOR, MorphyNet, Leipzig↔UFeat), permissive corpus sharding, `LaBSE` root seeding, `UniversalC43` WSD pretraining/cooldown/FT, `PGMLM1`/`PGBASE1` export & eval | Zero `.fwdata` XML, FLEx/LCM, Motif grammar rules, LLM prompts, or private corpora/weights |
| `linguistic-assistant` | Python / LLM orchestration | Grammar induction, gloss auditing, FLEx/Motif workflows, historical morphlm research archive | Stops adding universal pretraining/export code post-cutover; consumes this repo as a pinned dependency |

## Planned Package Layout

```text
src/pangloss_transformer/
├── __init__.py
├── cli.py              # pg-transformer {fetch,shards,labse,pretrain,cooldown,finetune,export,eval}
├── schema/             # PanGloss-U v2 vocabularies (UPOS_21, UFEAT_V2, USLOT_12, UORD_11) & MSR v1 reader
├── mappers/            # UD, SMOR, universal Leipzig↔UFeat bridge, opt-in MorphyNet peeler, PanGloss MSR
├── data/               # License/leakage guardrails, Europarl fetcher, shard builder, LaBSE table, target dataset
├── models/             # MorphVocab, slim C43Model, UniversalC43Model + collapse, MuonV2/AdamW
├── train/              # Fast CUDA utilities, WSD pretrain, branch cooldown, anchored fine-tuning
├── export/             # PGMLM1 v1 serializer/quantizer/validator, planned PGBASE1 packager
└── eval/               # Target marginal/unseen/derivational probes, planned MultiBLiMP PLL
```

## Quickstart

Requires Python `>= 3.11` and [`uv`](https://docs.astral.sh/uv/) (recommended).

```bash
# Install core + dev dependencies (creates .venv)
uv sync --extra dev

# Optional extras for pretraining or evaluation
uv sync --extra pretrain --extra eval --extra dev

# Verify installation and run smoke tests
uv run pg-transformer --version
uv run ruff check
uv run pytest
```

No corpora, lexicons, or model checkpoints are checked into git; see
[NOTICE](NOTICE) for runtime-only third-party dataset licenses.

## Documentation

- [Architecture Decision Records (`docs/adr/`)](docs/adr/README.md)
- [Binary Wire Formats (`docs/FORMATS.md`)](docs/FORMATS.md)
- [Extraction Provenance & Cutover Plan (`docs/PROVENANCE.md`)](docs/PROVENANCE.md)
- [Domain Glossary (`docs/GLOSSARY.md`)](docs/GLOSSARY.md)
- [Agent & Contributor Guardrails (`AGENTS.md`)](AGENTS.md)

## License

MIT License — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
