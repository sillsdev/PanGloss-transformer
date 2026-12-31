# Glossary

Domain terminology used across `PanGloss-transformer` code, ADRs, and evaluation
reports.

## Readings and Choices

**Reading**:
One analysis of a written word, giving its root, its affixes in layers, and their
grammatical features.
_Avoid_: parse (for one result), analysis (as a count noun)

**Homograph**:
A written word with **Readings** that differ in lexeme or in sense.
_Avoid_: ambiguous word (too broad)

**Homograph choice**:
Picking the lexeme, then the sense, of a **Homograph** from its context.
_Avoid_: disambiguation (unqualified), word-sense disambiguation

**Reading choice**:
Picking among **Readings** of one lexeme and sense that differ only in their affixes.
_Avoid_: homograph choice

**Undecided**:
The explicit outcome of a choice whose best option is not clearly ahead, reported with
each option's probability (for example 60% and 40%).
_Avoid_: tie, unknown

## Meaning and Evidence

**Structured gloss**:
A gloss written as a head plus qualifiers under a per-language convention, so that
related senses can be found from the gloss itself.
_Avoid_: complex gloss, concept id

**Semantic group**:
The senses of one language whose **Structured glosses** share a head. A sense with
several glosses belongs to the group of each head.
_Avoid_: concept, synset, universal domain

**Related words**:
The words whose senses share a **Semantic group** with a given sense.
_Avoid_: synonyms (too narrow), thesaurus entry

**Source verse**:
The parallel English (or original-language) verse aligned to a target verse.
_Avoid_: translation, back-translation

**Source agreement**:
Whether a chosen sense's gloss, or its part of speech, matches a word of the
**Source verse**.
_Avoid_: gold, accuracy (it is evidence, not truth)

**Pseudo-homograph**:
A test item made by giving an unambiguous word the **Readings** of another word, so
the right choice is known.
_Avoid_: synthetic ambiguity

## Universal Pretraining and Transfer

**PanGloss-U v2**:
The canonical, GUID-free universal morphology representation shared across UD, SMOR,
MorphyNet, and PanGloss MSR inputs (`UPOS_21`, `UFEAT_V2`, `USLOT_12`, `UORD_11`).

**Active UFeat**:
A `UFEAT_V2` atom whose pretraining occurrence count meets the collapse threshold
(default `>= 100`). Atoms below threshold are masked out during target collapse to
avoid copying untrained anti-hidden vectors.

**Algebraic collapse**:
Deterministic transformation that folds a trained `UniversalC43Model` plus a target
language inventory and `LaBSE` root vectors into a standard target `C43` model ready
for fine-tuning and `PGMLM1` export.

**Leipzig↔UFeat bridge (`leipzig-uv2-v1`)**:
Two-tier deterministic mapper converting Leipzig gloss tokens (Tier 1, universal) plus
optional language overlays (Tier 2) into canonical `UFEAT_V2` atoms and `USLOT_12`
slot classes.

**MorphyNet peel**:
Optional recursive, length-decreasing derivational segmentation using MorphyNet
(`CC-BY-SA-4.0`) that pulls derived lemmas back to base roots with ordered
`UORD_11` buckets and shared `UFEAT_V2` atoms.

**Unseen-root anchor**:
Fine-tuning stabilization combining a 0-count freeze (`grad = 0`, `wd = 0` on unseen
`E_root`, `root_bias`, and `E_morph` rows) with a frequency-adaptive L2 anchor toward
the step-0 `LaBSE`-projected embedding.

**`PGMLM1`**:
The compact, little-endian, per-row `i8` binary wire format for target-language
Enhancer weights consumed by `sillsdev/PanGloss` (`pg-morphlm`).

**`PGBASE1`**:
The planned universal base package exported by `PanGloss-transformer` for local
target collapse and fine-tuning inside `pg-train` without Python or `LaBSE`.
