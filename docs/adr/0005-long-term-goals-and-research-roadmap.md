---
status: accepted
date: 2026-12-31
---

# 0005: Long-term goals, execution order, and publication benchmarks

## Context

`sillsdev/PanGloss-transformer` develops universal morphological pretraining on top
of the `PanGloss-U v2` representation (ADR 0001) and exports compact models for
offline deployment in `sillsdev/PanGloss` (ADR 0002, PanGloss ADR 0038, PanGloss
ADR 0040). As the codebase grows across multilingual data pipelines, model sizes,
lexical semantics, and translation pilots, we need an explicit, ordered statement
of the long-term goals so day-to-day priorities stay anchored and research claims
have clear external baselines.

## Decision

We pursue three long-term goals in strict priority order. Earlier goals ship and
stabilize the shared representation, data pipeline, and evaluation harness that
later goals build on.

### Goal 1 (Now): Compact enhancer model for PanGloss deployments

Deliver a fast, offline, low-resource morphological enhancer that ships inside
`.pgpack` (`MLM1`, PanGloss ADR 0038) and fine-tunes locally from a universal
base (`PGBASE1`, `#5`) on small FieldWorks/PanGloss corpora (500 to 5,000 verses).

- **Target footprint:** `~3 MB` INT8 (`base` default) and opt-in `~7 MB`
  (`large`) universal masked-morpheme enhancer per language pack, CPU inference
  in milliseconds, zero Python at runtime, and zero network or telemetry calls
  (PanGloss ADR 0040).
- **Distribution:** Canonical pretrained bases ship as delta-stripped
  `.safetensors` + `.pgbase1` bundles via GitHub Releases and Hugging Face Hub
  pinned in `models/registry.json` (`pg-transformer pull-base`), never Git LFS
  (`#23`).
- **Primary capabilities:** Contextual candidate disambiguation (homographs,
  senses, and spelling suggestions), unseen-root transfer via `LaBSE` gloss
  anchors (`#3`), and lexical semantics applications (masked-slot gloss error
  signal, missing-sense discovery, thesaurus/antonyms, and ordered
  `gloss.qualifier` ranking, `#10`).
- **Tracked in:** `#1`, `#2`, `#3`, `#4`, `#5`, `#6`, `#8`, `#9`, `#10`, `#12`,
  `#21`, `#22`, `#23`.
- **PanGloss dependencies:** `sillsdev/PanGloss#1785` (contextual morphological
  LM), `#1833` (scored suggestion readings), `#1664` (structured
  `head.qualifier` glosses), `#1853` (word translation), and `#2120` (compound
  readings, paired with future exploration `sillsdev/PanGloss-transformer#13`).

### Goal 2 (Next): Morpheme-bundle translation head-to-head with fine-tuned NLLB-200 1.3B

Once the Goal 1 Stage 2 universal enhancer ships and proves strong cross-lingual
transfer and fast multi-domain pretraining, reuse the pretrained `PanGloss-U v2`
encoder and gloss anchors paired with a compact pretrained English decoder to
compete head-to-head against 3-seed fine-tuning of **NLLB-200 1.3B** on
low-resource parallel corpora (500 to 25,000 sentence pairs).

- **Core hypothesis:** Because PanGloss handles surface phonology, allomorphy,
  infixes, and circumfixes deterministically outside the neural network, a small
  morpheme-bundle transformer (orders of magnitude smaller than 1.3B parameters)
  can match or beat fine-tuned NLLB-200 1.3B on data efficiency, unseen-stem
  generalization, and local hardware cost.
- **Hard evaluation rule:** Comparisons against 3-seed NLLB-200 1.3B fine-tuned
  via `machine.py` / `silnlp` (matching SIL's production fine-tuning pipeline)
  must use identical train/dev/test splits, zero target-family leakage in
  pretraining, and standard external metrics on **FLORES-200** (`swh`, `tur`,
  `ceb`) plus an **NLLB-unseen language arm (`sme`)** (chrF++ / spBLEU, `#7`).
- **Tracked in:** `#7` (FLORES-200 rigor and baselines), `#11` (morpheme-bundle
  `X->en` translator pilot), and `#19` (compact pretrained English decoder and
  NLLB-unseen arm).
- **PanGloss boundary:** Full neural translation stays outside `.pgpack` `MLM1`
  (PanGloss ADR 0038) and ships as a separate optional model/artifact if and when
  it clears its quality gates.

### Goal 3 (Ongoing): Public benchmarks and publishable arXiv papers

Document and evaluate strategies that beat established public benchmarks on
size, data efficiency, or low-resource morphological transfer, and package strong
results as two reproducible papers and open checkpoints (`#25`).

- **Paper 1 (ready first, after Goal 1):** `~3 MB` offline universal
  masked-morpheme enhancer:
  - 6-language CPU contextual speller evaluation.
  - Pre-registered blind contextual reading disambiguation benchmark.
  - **MultiBLiMP 1.0** and **BabyLM `strict-small` 10M-word** comparisons against
    size-matched BPE controls (plus **CLAMS-DE** where applicable).
  - Stage 2 ablations (`#12`, `#22` MIT derivational peeler, `#21` English-gloss
    root seeding, unseen-root freeze/anchoring `#3`/`#6`) and honest negative
    controls.
- **Paper 2 (after Goal 2):** Grammar-factored morpheme-bundle translation
  head-to-head against 3-seed fine-tuned **NLLB-200 1.3B** on **FLORES-200**
  (`swh`, `tur`, `ceb`) and the NLLB-unseen **`sme`** arm (`#7`, `#11`, `#19`).
- **Supporting tracks:**
  - Ultra-fast license-clean morphological corpus sharding: exact GPU
    re-implementation of lightweight tagger/morphologizer weights (`#12`) plus
    in-repo MIT derivational peeling (`#22`) for reproducible 1M to 10M
    multilingual pretraining on a single consumer GPU.
  - Offline lexical semantics and gloss auditing for field linguistics using
    masked-slot prediction error and static gloss-vector packs (`#10`, PanGloss
    ADR 0040).
- **Tracked in:** `#7`, `#10`, `#12`, `#19`, `#25`.
- **Reproducibility requirement:** Every published claim must link to committed
  corpus configs (`configs/corpora/`), immutable SHA-256 manifests (`manifests/`),
  exact seeds, and permissive-license inputs with zero target-family leakage.

## Consequences

- **Positive:** Prevents premature work on full translation (`#7`, `#11`) or
  paper polishing from starving the shipping PanGloss enhancer (`#4`, `#5`, `#6`),
  while ensuring data splits, zero-leakage guardrails, and logging are
  publication-grade from day one.
- **Negative:** Requires maintaining clean external baselines (MultiBLiMP,
  BabyLM-scale controls, and NLLB-200 1.3B fine-tuning runs) in addition to
  internal PanGloss metrics.
- **Neutral:** Future architecture ideas (`#13` compositional compounds, `#15`
  multi-sentence discourse packing) stay parked behind Goal 1 baselines and can
  feed into both Goal 2 and Goal 3 once measured.
