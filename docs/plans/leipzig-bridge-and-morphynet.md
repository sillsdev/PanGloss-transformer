# Leipzig gloss bridge, unseen-root anchoring, and MorphyNet peeling

This plan covers three targeted upgrades that improve how a pretrained compact
masked-morpheme transformer (`C43_192`, 4 layers, 192 dimensions, roughly 2.3 MiB
after 8-bit quantization) transfers to low-resource target languages. None of the
three changes the `PGMLM1` v1 wire format read by `pg-morphlm`.

## 1. Leipzig gloss to PanGloss-U v2 bridge (`leipzig-uv2-v1`)

During algebraic collapse, each target affix must map to zero or more canonical
PanGloss-U v2 features (`UFEAT_V2`) and one functional slot class (`USLOT_12`).
Hardcoded per-language mappers fail as soon as a new language arrives. Real
target inventories also mix standard Leipzig glosses (such as `PL`, `1SG`, `PAST`,
`CAUS`, and `NMLZ`) with dotted compounds (`ACT.DUR.FUT.RED`), fused tags
(`P1SG`, `IMP2PL`, `NEGAOR`), parenthetical notes, semicolon prose, and syncretic
slash labels (`AC.9/10`, `SM.2SG/3/11/14`).

The replacement mapper (`leipzig-uv2-v1`) runs in two tiers:

- Tier 1 (universal, works on any language at step zero): apply NFKC
  normalization, reject raw GUIDs, strip trailing parenthetical notes, split
  semicolon clauses, split syncretic `/` branches before delimiters, decompose
  fused person-number-gender and whitelisted tense-aspect-mood portmanteaus, look
  up canonical Leipzig atoms (~115 entries), and treat role markers (`SM`, `OM`,
  noun-class numbers, clitics) as slot-only tags that emit `slot_class` with no
  spurious features. When a `/` split produces conflicting values on a mutually
  exclusive axis (number, person, polarity, or tense), drop the conflicting axis
  while keeping shared features.
- Tier 2 (optional additive overlay): handles non-Leipzig inventory conventions for
  known languages and toggles off via `lang_overlay=False` to test pure Tier 1
  transfer. Unknown languages run Tier 1 without raising an error.

### Active-feature masking and composition

Audits of the 250k English-and-German pilot showed that 51 of 83 `UFEAT_V2`
features had zero training occurrences. Their rows in `ufeat_head.weight` collapsed
onto a single rank-1 vector pointing away from hidden states (pairwise cosine
`0.995` to `0.996`, norm `3.66` versus `1.27` for `NUM_SG`, bias `-0.625`). Even
UD-only six-language pretraining leaves roughly 29 of 83 features at zero count.
Copying those rows into target `excl_head` or `rep_head` injects large spurious
negative logits.

Fix during collapse:

- Record `ufeat_counts` in pretraining checkpoints and `PGBASE1`. Mask out any
  feature with `pretrain_count < min_ufeat_count` (default `100`).
- Let `k` be the count of active mapped features for an affix. When `k >= 1`,
  compose embeddings and head rows with `1 / sqrt(k)` scaling (keeping `"sum"`
  configurable for parity checks), matching the model's variance-preserving affix
  scaling. When two distinct affixes share the exact same active feature set, add
  deterministic `N(0, 0.005^2)` jitter so gradients break symmetry cleanly.
- Zero `excl_head` bias on mapped rows so they match the absent-slot row (`b = 0`)
  instead of summing negative BCE biases. Keep `rep_head` bias as the mean of
  active feature biases.
- When `k == 0` (unmapped or language-specific tag), initialize `E_morph` and head
  weights from `N(0, 0.02^2)` rather than exact zeros, while still transferring
  `E_uslot` and `E_uord`.

## 2. Zero-count unseen-root freeze and frequency-adaptive L2 anchor

Fine-tuning audits explained why unseen-root negative log-likelihood degraded from
`12.05` to `14.26` over 25 epochs. Inserting zero-count target roots into trainable
`E_root` and `root_bias` exposes them to a negative-only softmax gradient on every
step. AdamW's `m_t / sqrt(v_t)` normalizer turns that constant-sign push into
full-step drift: by epoch 15, unseen roots moved `2.4x` farther than seen roots
(`L2 = 0.425` versus `0.177`, cosine `0.749` versus `0.942`), with `96.7%` of the
shift aligned along one vector pointing opposite `mean(root_proj(h))`. Restoring
only `E_root[unseen]` to its step-0 LaBSE-projected vector and setting
`root_bias[unseen]` to `median(seen)` drops `unseen_root_nll` from `12.05` to
`6.58` (median rank `1,133 / 1,454` to `134 / 1,454`) with zero retraining.

Two candidate fixes are tested head to head:

| Option | Mechanism | Portable to Rust `pg-train`? |
| --- | --- | --- |
| Freeze plus frequency-adaptive L2 anchor (recommended) | Set `grad = 0` and `wd = 0` on zero-count rows of `E_root`, `root_bias`, and `E_morph`; set unseen `root_bias` to `median(seen)` at eval and export; pull seen roots toward step-0 embeddings with `lambda_root / (1 + c_r / tau)` and feature-seeded seen affixes with `lambda_morph / (1 + c_m)` | Yes: no LaBSE vectors or `W_sem` needed during target fine-tuning |
| Collapse after fine-tuning | Replace `E_root` with `W_sem(labse) + delta_root` (`delta_dropout = 0.30`, `delta_wd = 1.0`), excluding zero-count roots from `delta_root` | Harder: `pg-train` would need `[V, 768]` LaBSE tables and `W_sem` on every step |

Unmapped random-init affixes receive zero anchor penalty, and frequent seeded
affixes (`c_m >= 100`) see almost zero pull so distinct noun classes sharing a
starting feature can specialize freely.

### Five-arm A/B gate (zero re-pretraining)

Run five fine-tuning arms on an already-trained six-language checkpoint across
three typologically distinct target languages (500 verses, 25 epochs):

1. Baseline: legacy per-language mapper, raw sum, zero-filled unmapped rows,
   trainable unseen roots.
2. Bridge only: `leipzig-uv2-v1`, active-feature mask, `1 / sqrt(k)`, random
   unmapped init, zeroed `excl_head` bias.
3. Bridge plus freeze and anchor (Option 1).
4. Bridge plus collapse after fine-tuning (Option 2).
5. Pure Tier 1 ablation (`lang_overlay=False`) paired with the winning stabilizer.

Acceptance gates:

- Adopt the bridge if Arm 2 matches or improves validation marginal NLL or
  homograph choice on at least 2 of 3 languages with no regression above `0.03`
  nats.
- Option 1 must cut epoch-25 `unseen_root_nll` by at least `3.0` nats against the
  baseline with at most `0.03` nats cost on `select_marg_nll`. Prefer Option 2
  only if it clears Option 1 by at least `0.15` nats on `unseen_root_nll` or `0.08`
  nats on `select_marg_nll`.
- Pure Tier 1 must stay within `0.10` nats of Tier 1 plus Tier 2 to confirm
  readiness for unseen languages.

## 3. Opt-in MorphyNet derivational peeling (`CC-BY-SA-4.0`)

Inspecting UD-only six-language `spaCy` shards shows `54 / 83` active `UFEAT_V2`
features, with 6 of 8 `DERIV_*` atoms (`DERIV_ADJZ`, `DERIV_VBZ`, `DERIV_ADVZ`,
`DERIV_DIM`, `DERIV_AUG`, `DERIV_REV`) and `VOICE_CAUS` completely absent. On
UD-only shards, `root_upos` always equals `upos` and affix order buckets stay
unused.

MorphyNet v1 (`CC-BY-SA-4.0`, Batsuren et al. 2021) covers 5 of the 6 Europarl
pretraining languages (`en`, `de`, `fi`, `pl`, `es`) and zero target-family
languages. Running a recursive peeler inside the shard builder (after `spaCy`
tagging has already produced CoNLL-U files) keeps re-sharding fast (~60 seconds on
CPU) and gives a sentence-identical ablation.

### Peeling rules and safety checks

- Only peel `NOUN`, `VERB`, `ADJ`, and `ADV` lemmas of length `>= 5` when a TSV
  exists for that language.
- At load time, drop edges whose source length is `< 3` or not strictly shorter
  than the target (guaranteeing termination), drop edges with invalid POS tags or
  GUIDs, and require at least `0.60` longest-common-substring stem overlap on
  NFKD accent-stripped forms.
- When multiple candidate edges survive, prefer the longest source word (peeling
  outermost productive affixes first), then edges carrying a specific derivational
  feature, then corpus base-lemma frequency if available, then suffixes over
  prefixes, then lexicographic order.
- Recurse up to `max_depth = 3` with a visited set, emit morphemes innermost-first
  with root-relative `PRE_1..3` / `SUF_1..3` buckets, and skip tokens that already
  have an ordered SMOR parse.
- Map MorphyNet pairs onto existing `UFEAT_V2` atoms (`DERIV_NMLZ`, `DERIV_ADJZ`,
  `DERIV_VBZ`, `DERIV_ADVZ`, `DERIV_DIM`, `DERIV_AUG`, `DERIV_PRIV`, `DERIV_REV`,
  `POL_NEG`, `VOICE_CAUS`, `VOICE_PASS`), lifting active features from `54/83` to
  `62/83` with zero checkpoint shape change. A later `v2.1` run may add `DERIV_AGT`
  at index `83` (within the 80 to 84 window).
- For Greek (`el`, no MorphyNet TSV) and any out-of-vocabulary lemma, pass tokens
  through untouched. Record per-language peel rate, depth histogram, feature
  counts, and unique root reduction in the shard manifest; target a `8%` to `20%`
  peel rate on running Europarl content words.

### Controlled ablation and license gate

Train two identical six-language models from the exact same CoNLL-U sentences,
one without MorphyNet and one with MorphyNet, and fine-tune both across 3 seeds
on the target languages. Measure overall marginal and unseen-root NLL plus a
targeted derivational slice (affix-slot NLL on derived target tokens and
zero-shot step-0 AUROC predicting target derivational affixes from context). Adopt
MorphyNet only if derivational affix NLL improves by at least `0.05` nats (or
step-0 AUROC rises by at least `5` percentage points) with at most `0.02` nats
regression on overall test marginal NLL.

Legal check: Europarl is `CC0-1.0`, whereas MorphyNet is `CC-BY-SA-4.0`
(ShareAlike). Keep MorphyNet strictly opt-in behind an explicit CLI flag until
ShareAlike obligations for derived model weights are cleared for the intended
distribution channel.
