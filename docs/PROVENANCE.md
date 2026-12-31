# Provenance & Licensing

`sillsdev/PanGloss-transformer` is maintained as a standalone, MIT-licensed
repository populated via **clean curated extraction** (rather than
`git subtree split`) from prior research prototypes.

## Why Curated Extraction

1. **Public MIT hygiene:** Starting from a clean git history ensures no internal
   metadata, local workstation paths, private issue references, or unrelated
   tooling enter this public repository.
2. **Focused surface area:** Only the core universal-morphology schema, mappers,
   sharding pipeline, `UniversalC43` model, fine-tuning loop, evaluation probes,
   and binary wire exporters are included here.

## Current State & Cutover Plan

This repository currently provides the package scaffold, CLI stub, CI workflow,
guardrails, domain glossary, and architecture decision records. The Python
pipeline modules (`schema/`, `mappers/`, `data/`, `models/`, `train/`, `export/`,
`eval/`) will be extracted once Stage 1 pretraining and the Leipzig↔UFeat /
unseen-root anchoring validation complete.

Planned extraction criteria:

1. `pytest` passes locally and in GitHub Actions (Python 3.11 & 3.12).
2. `ruff check` passes with zero errors.
3. Byte-equivalent `PGMLM1` v1 export and load/score parity verified against the
   `pg-morphlm` Rust engine in `sillsdev/PanGloss`.
4. Zero imports from external research repositories and zero hardcoded local paths.
5. Complete license attribution for every runtime-only external resource.

## Runtime-Only External Resources

No third-party corpora, lexicons, or pretrained model weights are committed to
this repository. Scripts fetch or read external resources strictly at runtime:

| Resource | License | Role | Default / Opt-In |
| --- | --- | --- | --- |
| Europarl Parallel Corpus | `CC0-1.0` | Universal pretraining text | Default pretraining source |
| `spaCy` & language models | `MIT` | Tokenization, lemmatization, UD tagging | Runtime extra (`[pretrain]`) |
| `LaBSE` | `Apache-2.0` | Semantic root-vector seeding | Runtime extra (`[pretrain]`) |
| MorphyNet v1 | `CC-BY-SA-4.0` | Derivational morphology peeling | **Opt-in only** (explicit CLI flag) |

See [NOTICE](../NOTICE) for full attribution details. Every generated shard
manifest must record the source license identifier and SHA-256 checksum for any
external file consumed during preparation.
