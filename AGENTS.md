# AGENTS.md

Rules for AI agents and human contributors working in `sillsdev/PanGloss-transformer`.
Read [README.md](README.md) and [docs/adr/README.md](docs/adr/README.md) first.

## Scope & Hard Walls

This is a **public, MIT-licensed** Python/PyTorch repository containing the
`PanGloss-U v2` schema, mappers, universal masked-morpheme pretraining and
fine-tuning pipeline, evaluation harnesses, and `PGMLM1`/`MLV1`/`PGBASE1`
exporters.

## Main Goals (Ordered, ADR 0005)

Work and prioritize in strict order unless the maintainer explicitly reorders:

1. **Goal 1 (Now): Compact offline enhancer for `sillsdev/PanGloss` releases (`#4`).**
   Ship a `~3 MB` INT8 (`base` default) and opt-in `~7 MB` (`large`) universal
   masked-morpheme enhancer (`PGMLM1` v1 + `MLV1` v1, plus `PGBASE1` for local
   `pg-train` fine-tuning) for contextual spell checking and contextual reading
   disambiguation. Distribute canonical pretrained bases as delta-stripped
   `.safetensors` + `.pgbase1` via GitHub Releases and Hugging Face Hub pinned in
   `models/registry.json` (`pg-transformer pull-base`), never Git LFS (`#23`).
2. **Goal 2 (Next): Morpheme-bundle translation head-to-head vs fine-tuning NLLB-200 1.3B (`#7`).**
   Compare factored `PanGloss-U v2` encoders + compact pretrained English decoders
   against 3-seed NLLB-200 1.3B fine-tuned via `machine.py` / `silnlp` on
   FLORES-200 (`swh`, `tur`, `ceb`) and an NLLB-unseen language arm (`sme`),
   after Goal 1's Stage 2 base ships (`#11`, `#19`).
3. **Goal 3 (Ongoing): Public arXiv papers and reproducible benchmarks (`#25`).**
   Split into **Paper 1** (3 MB offline universal enhancer, ready first: 6-language
   CPU speller, pre-registered blind reading disambiguation, MultiBLiMP/BabyLM vs
   size-matched BPE, Stage 2 ablations, honest negative controls) and **Paper 2**
   (morpheme-bundle translation vs NLLB-200 1.3B, after Goal 2).

### Boundaries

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
