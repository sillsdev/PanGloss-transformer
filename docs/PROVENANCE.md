# Provenance and licensing

`sillsdev/PanGloss-transformer` is a standalone MIT-licensed repository populated
by clean curated extraction from earlier research prototypes. A clean git history
keeps internal metadata, workstation paths, and unrelated tools out of the public
tree, and narrows the repository to the reusable schema, mappers, sharding code,
transformer model, fine-tuning loop, evaluation probes, and binary exporters.

## Current state and cutover plan

This repository currently holds the package scaffold, CLI stub, CI workflow,
contributor rules, glossary, plans, and architecture decision records. The Python
modules (`schema/`, `mappers/`, `data/`, `models/`, `train/`, `export/`, `eval/`)
will move in once the initial six-language pretraining run and validation checks
finish.

Extraction completion criteria:

1. `pytest` passes locally and in GitHub Actions on Python 3.11 and 3.12.
2. `ruff check` passes with zero errors.
3. Exported `PGMLM1` v1 binaries match the byte layout and scoring output of
   `pg-morphlm` inside `sillsdev/PanGloss`.
4. Code has zero imports from external research repositories and zero hardcoded
   local paths.
5. Every runtime-only external dataset and model carries full license attribution.

## Runtime-only external resources

No third-party corpora, lexicons, or pretrained weights are committed here. Scripts
fetch or read external resources strictly at runtime:

| Resource | License | Role | Default or opt-in |
| --- | --- | --- | --- |
| Europarl Parallel Corpus | `CC0-1.0` | Universal pretraining text | Default pretraining source |
| `spaCy` and language models | `MIT` | Tokenization, lemmatization, UD tagging | Runtime extra (`[pretrain]`) |
| LaBSE | `Apache-2.0` | Semantic root-vector seeding | Runtime extra (`[pretrain]`) |
| MorphyNet v1 | `CC-BY-SA-4.0` | Derivational morphology peeling | Opt-in only (explicit CLI flag) |

See [NOTICE](../NOTICE) for attribution text. Every generated shard manifest must
record the source license identifier and SHA-256 checksum for any external file
used during preparation.
