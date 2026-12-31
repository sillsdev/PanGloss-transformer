# Glossary

Plain-language definitions for terms used across `PanGloss-transformer` code, ADRs,
plans, and evaluation reports.

## Readings and choices

**Reading**:
One analysis of a written word, giving its root, its affixes in layers, and their
grammatical features.
_Avoid_: parse (for one result), analysis (as a count noun).

**Homograph**:
A written word with readings that differ in lexeme or in sense.
_Avoid_: ambiguous word (too broad).

**Homograph choice**:
Picking the lexeme, then the sense, of a homograph from its surrounding sentence.
_Avoid_: disambiguation (unqualified), word-sense disambiguation.

**Reading choice**:
Picking among readings of one lexeme and sense that differ only in their affixes.
_Avoid_: homograph choice.

**Undecided**:
The explicit outcome when the top choice is not clearly ahead, reported with each
option's probability (for example 60% and 40%).
_Avoid_: tie, unknown.

## Meaning and evidence

**Structured gloss**:
A gloss written as a head word plus qualifiers under a per-language convention, so
related senses can be grouped from the gloss text itself.
_Avoid_: complex gloss, concept id.

**Semantic group**:
The senses of one language whose structured glosses share a head. A sense with
multiple glosses belongs to each head's group.
_Avoid_: concept, synset, universal domain.

**Related words**:
Words whose senses share a semantic group with a given sense.
_Avoid_: synonyms (too narrow), thesaurus entry.

**Source verse**:
The parallel English (or original-language) verse aligned to a target verse.
_Avoid_: translation, back-translation.

**Source agreement**:
Whether a chosen sense's gloss, or its part of speech, matches a word of the source
verse.
_Avoid_: gold, accuracy (it is evidence, not truth).

**Pseudo-homograph**:
A test item created by giving an unambiguous word the readings of another word, so
the right choice is known.
_Avoid_: synthetic ambiguity.

## Models and binary formats

**Compact masked-morpheme transformer**:
A 4-layer, 192-dimension bidirectional transformer with rotary position embeddings
and SwiGLU feed-forward layers (legacy code ID `C43_192`, roughly 2.3 MiB after
8-bit quantization). It predicts masked word roots, parts of speech, and affixes
from surrounding morphemes in context.

**`PGMLM1`**:
The compact, little-endian, per-row 8-bit integer wire format storing one target
language's trained masked-morpheme transformer. Pure-Rust `pg-morphlm` inside
`sillsdev/PanGloss` reads it directly without Python.

**`PGBASE1`**:
The planned wire format storing a pretrained multilingual base model, feature
occurrence counts, and the Leipzig mapping table. Rust `pg-train` will collapse and
fine-tune it locally for a target language without Python or LaBSE.

## Universal pretraining and transfer

**PanGloss-U v2**:
A fixed, UUID-free vocabulary shared across Universal Dependencies (UD), SMOR,
MorphyNet, and PanGloss MSR inputs. It defines 21 part-of-speech tags (`UPOS_21`),
83 canonical grammatical features (`UFEAT_V2`, expandable to 84), 13 functional affix
slot classes (`USLOT_12`), and 11 root-relative affix position buckets (`UORD_11`).

**LaBSE**:
Language-Agnostic BERT Sentence Embedding, a pretrained multilingual encoder run
offline during training to give each word root a starting 768-dimension meaning
vector, projected down to a 64-dimension bottleneck inside the model.

**WSD (warmup-stable-decay)**:
A learning-rate schedule with a linear warmup, a flat plateau, and short branch
cooldowns. Branching cooldowns from saved plateau checkpoints avoids restarting
pretraining for each experiment.

**Leipzig glosses**:
Standard interlinear morpheme abbreviations (such as `PL`, `1SG`, `PAST`, `CAUS`,
and `NMLZ`) defined by the Leipzig Glossing Rules.

**Leipzig-to-feature bridge (`leipzig-uv2-v1`)**:
A two-tier deterministic mapper that turns Leipzig gloss tokens (universal tier)
plus optional language overlays (additive tier) into PanGloss-U v2 features and
slot classes.

**Active feature**:
A `UFEAT_V2` feature seen at least 100 times during pretraining (configurable).
Features below that threshold are masked out during target collapse so untrained
weights do not poison target affix scores.

**Algebraic collapse**:
The deterministic conversion that folds a pretrained multilingual model, a target
language's inventory, and target LaBSE root vectors into a single-language compact
masked-morpheme transformer ready for fine-tuning and `PGMLM1` export.

**MorphyNet peel**:
Optional recursive, length-decreasing derivational splitting using MorphyNet
(`CC-BY-SA-4.0`) that maps derived lemmas back to base roots with ordered affix
positions and shared PanGloss-U v2 features.

**Unseen-root anchor**:
Fine-tuning stabilization that freezes rows of the root table, root bias, and affix
table that have zero occurrences in the target training split, while pulling rare
seen rows gently toward their starting vectors with a frequency-adaptive L2 penalty.
