---
status: accepted
---

# 0001: PanGloss-U v2 universal morphology schema

## Context

Universal pretraining must ingest heterogeneous morphological annotations from
multiple sources without leaking target-specific identifiers:

1. **Universal Dependencies / CoNLL-U** corpora (unordered feature bundles).
2. **SMOR / Zmorge** FST analyses (ordered German prefixes, circumfixes, compounds,
   and derivational chains).
3. **MorphyNet** (`CC-BY-SA-4.0`, opt-in) recursive derivational decompositions
   sharing the same canonical feature space.
4. **PanGloss MSR v1** target inventories and analyses (layered roots and affixes
   whose raw entries may contain FieldWorks UUIDs/GUIDs).

## Decision

Standardize all universal pretraining, mapping, and collapse interfaces on
**PanGloss-U v2**, a fixed, GUID-free vocabulary:

- **`UPOS_21`** (`21` IDs): 4 specials (`PAD`, `UNK`, `BOS`, `EOS`) plus the 17 UD
  part-of-speech tags.
- **`UFEAT_V2`** (`83` canonical UniMorph/UD atoms; optional `v2.1` extension up to
  `84` via `DERIV_AGT`): covers Number, Person/Clusivity, Case, Gender/Animacy
  (`MASC`, `FEM`, `NEUT`, `ANIM`, `INAN`, `HUM`), Definiteness, Tense, Aspect,
  Mood/VerbForm, Polarity, Degree, Evidentiality/Politeness/Modality, Possession,
  Voice/Valency/Austronesian Focus (`AV_FOC`, `PV_FOC`, `LV_FOC`, `BV_FOC`), and
  Derivation/Compound/Discourse atoms (`DERIV_NMLZ`, `DERIV_ADJZ`, `DERIV_VBZ`,
  `DERIV_ADVZ`, `DERIV_DIM`, `DERIV_AUG`, `DERIV_PRIV`, `DERIV_REV`, `FEAT_REL`,
  `FEAT_INTERR`, `FEAT_COMP`, `FEAT_REDUP`).
- **`USLOT_12`** (`13` IDs): `PAD` plus 12 functional slot classes (`AGR_SUBJ`,
  `AGR_OBJ`, `TAM`, `CASE`, `NUM_GEN`, `POSS`, `POL`, `VALENCY`, `CAT_DERIV`,
  `MOD_DERIV`, `COMP_MOD`, `CLITIC`).
- **`UORD_11`** (`11` IDs): root-relative order buckets (`0=UNORDERED`,
  `1..4=PRE_*`, `5..8=SUF_*`, `9=INFIX_CIRCUMFIX`, `10=COMP_LEFT`).

Strict invariants locked at import time:

1. No raw UUID/GUID strings may appear in any vocabulary element, mapped token, or
   exported table (`has_guid` check).
2. `UPOS_VOCAB_SIZE == 21`, `80 <= UFEAT_V2_DIM <= 84`, `USLOT_VOCAB_SIZE == 13`,
   `UORD_VOCAB_SIZE == 11`.
3. Optional derivational peeling (MorphyNet) maps onto existing `DERIV_*` / `POL_NEG`
   / `VOICE_*` atoms rather than inventing a parallel feature namespace, keeping
   `UFEAT_V2_DIM = 83` checkpoint compatibility intact for ablation runs.

## Consequences

- UD, SMOR, MorphyNet, and PanGloss MSR inputs train a single shared embedding and
  prediction space with zero target-language IDs.
- Adding `DERIV_AGT` in a future `v2.1` pretraining run remains inside the
  `80 <= UFEAT_V2_DIM <= 84` schema window.
- Any mapper encountering a raw GUID drops/rejects it before emitting tokens or
  manifest records.
