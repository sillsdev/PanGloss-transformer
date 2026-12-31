---
status: accepted
---

# 0001: PanGloss-U v2 universal morphology schema

## Context

Multilingual pretraining has to read morphological annotations from several
different formats without carrying target-specific identifiers across languages:

- Universal Dependencies (UD) and CoNLL-U corpora supply unordered grammatical
  feature bundles.
- SMOR and Zmorge finite-state analyses supply ordered German prefixes,
  circumfixes, compounds, and derivational chains.
- MorphyNet (`CC-BY-SA-4.0`, opt-in) supplies recursive derivational splits.
- PanGloss MSR v1 target inventories supply layered roots and affixes whose raw
  entries may contain FieldWorks UUIDs/GUIDs.

## Decision

Every pretraining input, mapper, and collapse step shares **PanGloss-U v2**, a
fixed, UUID-free vocabulary with four tables:

- `UPOS_21` (`21` IDs): four specials (`PAD`, `UNK`, `BOS`, `EOS`) plus the 17 UD
  part-of-speech tags.
- `UFEAT_V2` (`83` canonical UniMorph/UD features, with an optional `v2.1` slot at
  `84` for `DERIV_AGT`): number, person and clusivity, case, gender and animacy
  (`MASC`, `FEM`, `NEUT`, `ANIM`, `INAN`, `HUM`), definiteness, tense, aspect, mood
  and verb form, polarity, degree, evidentiality/politeness/modality, possession,
  voice/valency/Austronesian focus (`AV_FOC`, `PV_FOC`, `LV_FOC`, `BV_FOC`), and
  derivation/compound/discourse tags (`DERIV_NMLZ`, `DERIV_ADJZ`, `DERIV_VBZ`,
  `DERIV_ADVZ`, `DERIV_DIM`, `DERIV_AUG`, `DERIV_PRIV`, `DERIV_REV`, `FEAT_REL`,
  `FEAT_INTERR`, `FEAT_COMP`, `FEAT_REDUP`).
- `USLOT_12` (`13` IDs): `PAD` plus 12 functional slot classes (`AGR_SUBJ`,
  `AGR_OBJ`, `TAM`, `CASE`, `NUM_GEN`, `POSS`, `POL`, `VALENCY`, `CAT_DERIV`,
  `MOD_DERIV`, `COMP_MOD`, `CLITIC`).
- `UORD_11` (`11` IDs): root-relative affix position buckets (`0=UNORDERED`,
  `1..4=PRE_*`, `5..8=SUF_*`, `9=INFIX_CIRCUMFIX`, `10=COMP_LEFT`).

Three invariants are checked at import time:

1. Raw UUID/GUID strings are rejected from every vocabulary entry, mapped token,
   and exported table.
2. Sizes stay locked at `UPOS_VOCAB_SIZE == 21`, `80 <= UFEAT_V2_DIM <= 84`,
   `USLOT_VOCAB_SIZE == 13`, and `UORD_VOCAB_SIZE == 11`.
3. Optional MorphyNet derivational splits map onto existing `DERIV_*`, `POL_NEG`,
   and `VOICE_*` atoms, keeping `UFEAT_V2_DIM = 83` checkpoint shapes compatible
   across ablation runs.

## Consequences

UD, SMOR, MorphyNet, and PanGloss MSR inputs all train one shared embedding and
prediction space with zero target-language IDs. Adding `DERIV_AGT` in a later
`v2.1` run stays inside the 80 to 84 feature window. Any mapper that encounters a
raw GUID drops it before writing tokens or manifest entries.
