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

- **Target footprint:** `1.2` to `6.0 MiB` INT8 per language pack, CPU inference
  in milliseconds, zero Python at runtime, and zero network or telemetry calls
  (PanGloss ADR 0040).
- **Primary capabilities:** Contextual candidate disambiguation (homographs,
  senses, and spelling suggestions), unseen-root transfer via `LaBSE` gloss
  anchors (`#3`), and lexical semantics applications (masked-slot gloss error
  signal, missing-sense discovery, thesaurus/antonyms, and ordered
  `gloss.qualifier` ranking, `#10`).
- **Tracked in:** `#1`, `#2`, `#3`, `#4`, `#5`, `#6`, `#8`, `#9`, `#10`, `#12`.
- **PanGloss dependencies:** `sillsdev/PanGloss#1785` (contextual morphological
  LM), `#1833` (scored suggestion readings), `#1664` (structured
  `head.qualifier` glosses), `#1853` (word translation), and `#2120` (compound
  readings, paired with future exploration `sillsdev/PanGloss-transformer#13`).

### Goal 2 (Next): Morpheme-bundle translation head-to-head with fine-tuned NLLB-200 1.3B

Once the universal enhancer proves strong cross-lingual transfer and fast
multi-domain pretraining, reuse the pretrained `PanGloss-U v2` encoder and gloss
anchors to train a compact morpheme-bundle translation model (`X->en`, and later
`en->X`) that competes head-to-head against fine-tuning **NLLB-200 1.3B** on
low-resource parallel corpora (500 to 25,000 sentence pairs).

- **Core hypothesis:** Because PanGloss handles surface phonology, allomorphy,
  infixes, and circumfixes deterministically outside the neural network, a small
  morpheme-bundle transformer (orders of magnitude smaller than 1.3B parameters)
  can match or beat fine-tuned NLLB-200 1.3B on data efficiency, unseen-stem
  generalization, and local hardware cost.
- **Hard evaluation rule:** Comparisons against NLLB-200 1.3B must use identical
  train/dev/test splits, zero target-family leakage in pretraining, and standard
  external metrics (FLORES-200 / chrF++ / spBLEU, `#7`).
- **Tracked in:** `#7` (FLORES-200 rigor and baselines) and `#11` (morpheme-bundle
  `X->en` translator pilot).
- **PanGloss boundary:** Full neural translation stays outside `.pgpack` `MLM1`
  (PanGloss ADR 0038) and ships as a separate optional model/artifact if and when
  it clears its quality gates.

### Goal 3 (Ongoing): Public benchmarks and publishable arXiv papers

Document and evaluate strategies that beat established public benchmarks on
size, data efficiency, or low-resource morphological transfer, and package strong
results as reproducible papers and open checkpoints.

- **Candidate benchmark tracks and paper angles:**
  1. **Low-resource morphological pretraining & zero-drift unseen-root transfer:**
     `PanGloss-U v2` + `LaBSE` gloss bottleneck + unseen-root freeze/anchoring
     (`#3`, `#6`), evaluated on held-out unseen families (`swh`, `tur`, `ceb`) and
     public syntactic/morphological probes (**BabyLM `strict-small` 10M-word**
     regime, **MultiBLiMP 1.0**, **CLAMS-DE**).
  2. **Grammar-factored neural translation vs. fine-tuned NLLB-200 1.3B:**
     Data-efficiency curves (500 to 25k pairs) comparing a small morpheme-bundle
     transformer against fine-tuned NLLB-200 1.3B on **FLORES-200** (`#7`, `#11`).
  3. **Ultra-fast license-clean morphological corpus sharding:** Exact GPU
     re-implementation of lightweight tagger/morphologizer weights (`#12`) for
     reproducible 1M to 10M multilingual pretraining on a single consumer GPU.
  4. **Offline lexical semantics and gloss auditing for field linguistics:**
     Using masked-slot prediction error and static gloss-vector packs to flag
     mistranslations, missing senses, and qualifier refinements without cloud
     inference (`#10`, PanGloss ADR 0040).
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
