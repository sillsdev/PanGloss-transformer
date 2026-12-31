---
status: accepted
---

# 0004: Three-repository boundary and public MIT hygiene

## Context

The reusable PyTorch morphology stack originally grew inside a private research
monorepo alongside experimental scripts, LLM orchestration code, and FieldWorks
authoring tools. Keeping it there coupled training code to private tooling,
complicated licensing for public reuse, and made it easier for Python dependencies
to creep near pure-Rust `sillsdev/PanGloss`.

## Decision

Maintain three separate repositories with clear boundaries:

- `sillsdev/PanGloss` (pure Rust, zero Python) owns `pg-morphlm` 8-bit SIMD
  inference, `.pgpack` `MLM1` packaging, `pg-service` reranking and hash
  verification, and `pg-train` (deploy gate, `attach-mlm`, and planned local
  `PGBASE1` fine-tuning). PanGloss uses narrow, audited `unsafe` code only where
  required (such as SIMD intrinsics in `pg-morphlm`). It never imports Python,
  PyTorch, HuggingFace, LaBSE, spaCy, or pretraining corpora.
- `sillsdev/PanGloss-transformer` (public MIT, Python 3.11+, PyTorch, `uv`) owns
  the PanGloss-U v2 schema and mappers, permissive corpus sharding, LaBSE root
  seeding, warmup-stable-decay (WSD) pretraining, cooldown branches, target
  fine-tuning, evaluation probes, and `PGMLM1`/`PGBASE1` exporters. It never
  touches `.fwdata` XML, FLEx/LCM, Motif grammar rules, LLM prompts, or private
  orchestration internals.
- `linguistic-assistant` (private orchestration and archive) owns grammar
  induction, gloss auditing, FLEx/Motif workflows, and frozen historical research
  scripts. After cutover, it consumes `PanGloss-transformer` as a pinned
  dependency or CLI.

Public hygiene rules:

- Populate this repository through clean curated extraction (avoiding
  `git subtree split`), keeping private git history, internal references, and local
  paths out of the public tree.
- Do not commit corpora, lexicons, checkpoints, exported binaries, `.fwdata` files,
  `sealed/` evaluation data, or unpublished language data.
- Validate source licenses and target-family zero-leakage blocklists inside the
  shard builder. Keep MorphyNet (`CC-BY-SA-4.0`) strictly opt-in and document all
  runtime-only resource licenses in [NOTICE](../../NOTICE).
- Require an independent code review before pushing changes to this public
  repository.

## Consequences

`sillsdev/PanGloss` stays pure Rust and compact for WASM and desktop hosts.
`sillsdev/PanGloss-transformer` stays focused (~20 modules after extraction),
auditable, and safe for MIT distribution. Cross-repo integration happens only
through versioned binary contracts (`PGMLM1` v1 and planned `PGBASE1`) and MSR v1
JSONL.
