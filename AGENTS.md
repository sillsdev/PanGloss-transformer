# AGENTS.md

Rules for AI agents and human contributors working in `sillsdev/PanGloss-transformer`.
Read [README.md](README.md) and [docs/adr/README.md](docs/adr/README.md) first.

## Scope & Hard Walls

This is a **public, MIT-licensed** Python/PyTorch repository containing the
`PanGloss-U v2` schema, mappers, `UniversalC43` pretraining/fine-tuning pipeline,
evaluation harnesses, and `PGMLM1`/`PGBASE1` exporters.

- **Never** add `.fwdata` XML handling, FLEx/LCM dependencies, Motif grammar rules,
  LLM prompts, or dependencies on `linguistic-assistant`.
- **Never** add Python runtime requirements to `sillsdev/PanGloss`. The cross-repo
  contract is strictly versioned binary wire formats (`PGMLM1` v1, planned `PGBASE1`)
  and MSR v1 JSONL.
- **No duplicate ADRs.** Cross-link `sillsdev/PanGloss` ADR 0038 (`.pgpack` `MLM1`
  packaging and `pg-morphlm` seam) and ADR 0040 (offline/privacy static English gloss
  pack) rather than duplicating or contradicting them here.

## Data Hygiene & Privacy (Non-Negotiable)

- **Zero committed artifacts.** Never commit corpora, lexicons, model weights
  (`*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`), exported binaries (`*.pgmlm1`,
  `*.pgbase1`, `*.pgpack`), FieldWorks databases (`*.fwdata`), `*.conllu`, `*.tsv`,
  or `data/`, `out/`, `reports/`, `sealed/` directories.
- **No private paths or unpublished data.** Never commit local filesystem paths,
  internal scratch references, `sealed/` evaluation data, or unpublished target-language
  words/glosses in code, tests, docs, or commit messages.
- **Strict UUID/GUID rejection.** Schema mappers must reject any raw GUID/UUID string
  before emitting vocabularies, shards, or exported tables.

## Pretraining Guardrails

- **Zero target-family leakage.** Pretraining shard builders must enforce a hard
  blocklist excluding target evaluation languages and their close family relatives
  from universal pretraining corpora.
- **Permissive-license gate.** Every external corpus or lexicon loaded at runtime must
  pass license validation and record its license identifier and SHA-256 checksum in
  the generated shard manifest.
  - Default pretraining sources (Profile A) must be non-ShareAlike permissive licenses
    (`CC0-1.0`, `MIT`, `Apache-2.0`, `CC-BY-2.0-FR`, `CC-BY-4.0`, `Public-Domain`).
  - ShareAlike (`CC-BY-SA`, Profile B) and `MorphyNet` (`CC-BY-SA-4.0`) are strictly
    **opt-in** via explicit profile/CLI selection and must never be enabled silently by
    default.
  - `CC-BY-NC`, `CC-BY-ND`, proprietary/unknown licenses, and unverified web crawls
    are strictly forbidden.

## Compute & Scheduling Policy

- **CPU-only tests & linting:** use standard `uv` commands with explicit thread
  caps when running heavy CPU jobs so interactive work stays responsive:
  ```bash
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2 uv run pytest
  ```
- **GPU training runs:** keep per-process / allocated VRAM `<= 15 GiB`, and **do
  not** set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **Optional host wrappers:** on shared workstations that provide `stile` or a
  `gpu_slot.py` coordinator, run heavy CPU work under
  `stile run --class background` and GPU jobs under `stile run --class gpu`
  (coordinated through `gpu_slot.py`). These wrappers are optional and not
  required for standard contributors or CI.
- **Fast unit tests:** keep default `pytest` runs CPU-only and fast; gate any
  optional Rust `pg-morphlm` parity test or GPU test cleanly behind markers or
  binary checks.

## Verification & Git Hygiene

- Before committing, run `ruff check` and targeted `pytest` tests and confirm
  clean output.
- Confirm zero private paths, corpora, weights, or `sealed/` artifacts are staged.
- Keep commits small and single-purpose (one concern per commit).
- **Review before push:** obtain an independent code review before pushing
  branches or opening PRs to this public repository.
