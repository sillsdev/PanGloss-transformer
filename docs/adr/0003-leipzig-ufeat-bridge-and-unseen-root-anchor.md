---
status: accepted
---

# 0003: Leipzig-to-feature bridge, active-feature masking, and unseen-root anchoring

## Context

Audits of the 250k English-and-German pilot run and its target fine-tuning curves
turned up three transfer problems during collapse and adaptation:

1. Features with zero pretraining occurrences (`51/83` in the 250k pilot; roughly
   `29/83` in UD-only six-language runs) collapse in `ufeat_head.weight` onto a
   single rank-1 vector pointing away from hidden states, with norm roughly `2.9x`
   larger than frequent features and negative bias. Copying those rows into target
   `excl_head` or `rep_head` injects large spurious negative logits.
2. Per-language hardcoded mappers break on unseen languages. Syncretic `/` tags can
   emit conflicting values on the same grammatical axis (for example both `NUM_SG`
   and `NUM_PL`), unmapped affixes start at exact `0.0` instead of small zero-mean
   noise, and raw summation over 4 to 6 portmanteau features inflates `E_morph`
   norms and negative BCE biases.
3. Putting zero-count target roots into trainable `E_root` and `root_bias` exposes
   them to constant-sign negative softmax gradients on every AdamW step. AdamW's
   `m_t / sqrt(v_t)` normalization amplifies those into full-step drift (`2.4x`
   larger L2 movement than seen roots by epoch 15), adding about `5.5 nats` to
   unseen-root negative log-likelihood (`unseen_root_nll`).

## Decision

Accepted default design, implemented in `c9b3aff` and `77b84dc` and verified on
the Stage 1 six-language Europarl run:

1. Two-tier deterministic Leipzig-to-feature bridge (`leipzig-uv2-v1`): Tier 1
   handles any language using standard Leipzig glosses (NFKC normalization, GUID
   rejection, parenthetical and semicolon handling, syncretic `/` splitting with
   conflict dropping on mutually exclusive axes, fused person-number-gender and
   tense-aspect-mood decomposition, canonical feature lookup, and slot-only tags
   such as `SM`, `OM`, noun-class prefixes, and clitics). Tier 2 adds optional
   language overlays for non-Leipzig inventory conventions and can be turned off
   (`lang_overlay=False`) to verify zero-overlay transfer. Unrecognized languages
   run Tier 1 without raising.
2. Active-feature masking and variance-preserving composition: record
   `ufeat_counts` in pretraining checkpoints and `PGBASE1`, and mask out features
   with `pretrain_count < min_ufeat_count` (default `100`) during collapse. Combine
   active features with `1 / sqrt(k)` scaling (keeping `"sum"` configurable for
   parity tests), add tiny deterministic jitter only on exact feature collisions,
   zero `excl_head` bias on mapped rows to match the absent row (`b = 0`), and
   initialize unmapped (`k == 0`) affixes from `N(0, 0.02^2)`.
3. Zero-count freeze and frequency-adaptive L2 anchor: during fine-tuning, freeze
   (`grad = 0`, `wd = 0`) all zero-count rows of `E_root`, `root_bias`, and
   `E_morph`, setting unseen `root_bias` to `median(seen)` at eval and export.
   Apply a frequency-adaptive L2 penalty toward step-0 embeddings on seen roots
   (`lambda_root / (1 + c_r / tau)`) and on feature-seeded seen affixes
   (`lambda_morph / (1 + c_m)`), while leaving random-init unmapped affixes
   unanchored so frequent noun classes can specialize freely. Compare this directly
   against a collapse-after-fine-tuning arm (`W_sem + delta_root`), keeping freeze
   plus anchor unless collapse-after-fine-tuning wins by a clear margin, because
   freeze plus anchor translates directly to pure-Rust `pg-train` without carrying
   LaBSE vectors or `W_sem` through target fine-tuning.

## Consequences

Unseen roots stop drifting and untrained anti-hidden weights stop poisoning target
affix heads, with no changes to `PGMLM1` v1. New languages get sensible starting
affix vectors from Tier 1 Leipzig glosses alone, and future Rust `pg-train` runs
have an exact fine-tuning contract to match. Verified outcome: the Leipzig bridge
and unseen-root stabilization landed in `c9b3aff` and `77b84dc`, passed unit tests,
and cleared the Stage 1 A/B gate with a `-5.9` to `-8.4` nat reduction in
`unseen_root_nll`. Follow-up empirical retests on clean gloss inventories are
tracked in issue `#17`.
