# PanGloss-transformer

This repository holds the Python and PyTorch training, fine-tuning, and binary export
pipeline for the compact masked-morpheme transformer (internally identified as
`C43_192`, a 4-layer, 192-dimension model with rotary position embeddings and SwiGLU
feed-forward layers that takes roughly 2.3 MiB after 8-bit quantization). It trains
on shared grammatical representations called PanGloss-U v2 and writes compact binary
files (`PGMLM1` for a single target language, and planned `PGBASE1` for a reusable
multilingual base model) that pure-Rust
[`sillsdev/PanGloss`](https://github.com/sillsdev/PanGloss) loads at runtime.

> Status: scaffold (`v0.1.0`). Pipeline code will be copied over once the initial
> six-language pretraining run and validation checks finish. See
> [docs/PROVENANCE.md](docs/PROVENANCE.md).

## Three-repository boundary

| Repository | Stack | Owns | Boundaries |
| --- | --- | --- | --- |
| [`sillsdev/PanGloss`](https://github.com/sillsdev/PanGloss) | Pure Rust (zero Python; narrow, audited `unsafe` code only where required, such as SIMD intrinsics in `pg-morphlm`) | `pg-morphlm` 8-bit SIMD inference, `.pgpack` `MLM1` packaging, `pg-service`, `pg-train` (deploy gate, `attach-mlm`, planned `PGBASE1` fine-tuner) | No Python, PyTorch, HuggingFace, LaBSE, spaCy, or pretraining corpora |
| `sillsdev/PanGloss-transformer` | Python 3.11+, PyTorch, `uv` | PanGloss-U v2 schema and mappers (UD, SMOR, opt-in MorphyNet, Leipzig glosses), permissive corpus sharding, LaBSE root seeding, warmup-stable-decay (WSD) pretraining and fine-tuning, `PGMLM1`/`PGBASE1` export and evaluation | No `.fwdata` XML, FLEx/LCM, Motif grammar rules, LLM prompts, or private corpora and weights |
| `linguistic-assistant` | Python and LLM orchestration | Grammar induction, gloss auditing, FLEx/Motif workflows, historical research archive | Consumes this repository as a pinned dependency after cutover |

Here LaBSE (Language-Agnostic BERT Sentence Embedding) provides initial meaning
vectors for word roots, WSD (warmup-stable-decay) is a learning-rate schedule that
holds a steady plateau so short cooldown branches can fork off cheaply, and Leipzig
glosses are standard interlinear morpheme labels such as `PL`, `1SG`, `PAST`, and
`CAUS`.

## Planned package layout

```text
src/pangloss_transformer/
├── __init__.py
├── cli.py              # pg-transformer {fetch,shards,labse,pretrain,cooldown,finetune,export,eval}
├── schema/             # PanGloss-U v2 vocabularies (UPOS_21, UFEAT_V2, USLOT_12, UORD_11) and MSR v1 reader
├── mappers/            # UD, SMOR, Leipzig-to-feature bridge, opt-in MorphyNet peeler, PanGloss MSR
├── data/               # License and leakage checks, Europarl fetcher, shard builder, LaBSE table, target dataset
├── models/             # MorphVocab, compact masked-morpheme transformer, universal wrapper, MuonV2/AdamW
├── train/              # Fast CUDA helpers, WSD pretraining, cooldown branches, anchored fine-tuning
├── export/             # PGMLM1 v1 serializer/quantizer/validator and planned PGBASE1 packager
└── eval/               # Target marginal, unseen-root, and derivational probes; planned MultiBLiMP PLL
```

## Quickstart

Install Python 3.11 or newer and [`uv`](https://docs.astral.sh/uv/).

```bash
# Install core and dev dependencies into .venv
uv sync --extra dev

# Optional extras for pretraining or evaluation
uv sync --extra pretrain --extra eval --extra dev

# Check the CLI and run smoke tests
uv run pg-transformer --version
uv run ruff check
uv run pytest
```

No corpora, lexicons, or model checkpoints are checked into git. See
[NOTICE](NOTICE) for runtime-only dataset licenses.

## Documentation

- [Architecture decision records (`docs/adr/`)](docs/adr/README.md)
- [Plans and roadmap (`docs/plans/`)](docs/plans/universal-pretraining-roadmap.md)
- [Leipzig bridge and MorphyNet plan](docs/plans/leipzig-bridge-and-morphynet.md)
- [Binary wire formats (`docs/FORMATS.md`)](docs/FORMATS.md)
- [Release pack recipe (`docs/release-pack-recipe.md`)](docs/release-pack-recipe.md)
- [Provenance and licensing (`docs/PROVENANCE.md`)](docs/PROVENANCE.md)
- [Domain glossary (`docs/GLOSSARY.md`)](docs/GLOSSARY.md)
- [Contributor and agent rules (`AGENTS.md`)](AGENTS.md)

## License

MIT License. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
