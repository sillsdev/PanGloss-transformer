---
status: accepted
---

# 0004: Three-repository boundary and public MIT hygiene

## Context

The universal morphology stack originally grew inside a private research
monorepo alongside experimental scripts, LLM orchestration workflows, and
FieldWorks authoring tools. Continuing to evolve the reusable PyTorch pipeline
there creates coupling with private tooling, complicates licensing for public
reuse, and risks pulling Python or ML dependencies near pure-Rust
`sillsdev/PanGloss`.

## Decision

Enforce a strict three-repository boundary:

1. **`sillsdev/PanGloss` (pure Rust, zero Python):** Owns `pg-morphlm` INT8 SIMD
   inference (using narrow, audited `unsafe` SIMD intrinsics for `wasm32`
   SIMD128 / x86 / ARM INT8 GEMM; the rest of PanGloss forbids `unsafe`),
   `.pgpack` `MLM1` packaging, `pg-service` reranking/hash verification, and
   `pg-train` (deploy gate, `attach-mlm`, planned local `PGBASE1` fine-tuning).
   Never imports Python, PyTorch, HuggingFace, `LaBSE`, `spaCy`, or pretraining
   corpora.
2. **`sillsdev/PanGloss-transformer` (public MIT, Python 3.11+/PyTorch/`uv`):** Owns
   the `PanGloss-U v2` schema and mappers, permissive corpus sharding, `LaBSE` root
   seeding, `UniversalC43` pretraining/cooldown/fine-tuning, evaluation harnesses,
   and `PGMLM1`/`PGBASE1` exporters. Never touches `.fwdata` XML, FLEx/LCM, Motif
   grammar rules, LLM prompts, or `linguistic-assistant` internals.
3. **`linguistic-assistant` (private orchestration & archive):** Owns grammar
   induction, gloss auditing, FLEx/Motif workflows, and frozen historical research
   scripts. Consumes `PanGloss-transformer` as a pinned dependency/CLI post-cutover.

**Extraction & public-repo hygiene rules:**

- Populate this repository by **clean curated extraction**, never `git subtree split`,
  so private git history, internal references, and local paths are never imported.
- Commit **zero** corpora, lexicons, checkpoints, exported binaries, `.fwdata`
  files, `sealed/` evaluation data, or unpublished language data.
- Enforce permissive-license checks and target-family zero-leakage blocklists in the
  shard builder; keep `MorphyNet` (`CC-BY-SA-4.0`) strictly opt-in and document all
  runtime-only resource licenses in [NOTICE](../../NOTICE).
- Require an independent code review before pushing changes to this public
  repository.

## Consequences

- `sillsdev/PanGloss` stays pure Rust and compact for WASM/desktop hosts.
- `sillsdev/PanGloss-transformer` stays small (~20 focused modules post-cutover),
  auditable, and safe for public MIT distribution.
- Cross-repo integration is constrained to versioned binary contracts (`PGMLM1` v1,
  planned `PGBASE1`) and MSR v1 JSONL.
