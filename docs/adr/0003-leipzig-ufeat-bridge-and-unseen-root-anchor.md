---
status: proposed
---

# 0003: Leipzig↔UFeat bridge, active-UFeat masking, and unseen-root anchoring

## Context

Empirical audits of the 250k EN+DE pilot pretraining and fine-tuning exposed
three transfer defects during algebraic collapse and target adaptation:

1. **Untrained `UFEAT_V2` row poisoning:** Features with zero pretraining occurrences
   (`51/83` in the 250k EN+DE pilot; `~29/83` in UD-only 6-language runs) collapse
   in `ufeat_head.weight` onto a rank-1 anti-hidden vector (`~2.9×` larger norm than
   frequent atoms, negative bias). Copying those rows verbatim into target
   `excl_head` / `rep_head` injects large spurious negative logits.
2. **Hardcoded per-language mappers & portmanteau issues:** Per-language mappers fail
   on unseen languages, syncretic `/` tags can emit contradictory atoms on the same
   axis (e.g., `NUM_SG` + `NUM_PL`), unmapped morphs receive exact `0.0` instead of
   small zero-mean init, and raw summation across `k = 4..6` portmanteau atoms
   inflates `||E_morph||` and negative BCE biases.
3. **Unseen-root drift during AdamW fine-tuning:** Registering 0-count roots into
   trainable `E_root` and `root_bias` subjects them to constant-sign negative softmax
   gradients. AdamW's `m_t / sqrt(v_t)` normalization amplifies those into coherent
   full-step anti-manifold drift (`2.4×` larger L2 movement than seen roots by epoch
   15), adding `~5.5 nats` to `unseen_root_nll`.

## Decision

Proposed default design, gated on the 1M 6-language Europarl corpus A/B test
prior to cutover:

1. **Two-tier deterministic Leipzig↔UFeat bridge (`leipzig-uv2-v1`):**
   - **Tier 1 (universal, any language):** NFKC normalization, GUID rejection,
     parenthetical/semicolon handling, syncretic `/` splitting with mutually
     exclusive axis conflict dropping, fused PNG/TAM decomposition, canonical atom
     lookup, and slot-only tags (`SM`, `OM`, noun-class prefixes, clitics) that emit
     `slot_class` without spurious UFeats.
   - **Tier 2 (optional additive overlay):** language-specific non-Leipzig
     conventions, toggleable via `lang_overlay=False` to measure zero-overlay
     portability. Unrecognized languages run Tier 1 without raising.
2. **Active-UFeat masking & variance-preserving composition:**
   - Record `ufeat_counts` in pretraining checkpoints and `PGBASE1`; mask out atoms
     with `pretrain_count < min_ufeat_count` (default `100`) during collapse.
   - Compose active atoms with `1 / sqrt(k)` scaling (configurable `"inv_sqrt"` vs
     `"sum"` for backwards-compatible parity tests), add tiny deterministic jitter
     only on exact feature collisions, zero `excl_head` bias on mapped rows (matching
     absent row `b = 0`), and initialize `k == 0` unmapped morphs with
     `N(0, 0.02^2)`.
3. **0-count freeze + frequency-adaptive L2 anchor (recommended over collapse-after-FT):**
   - Freeze (`grad = 0`, `wd = 0`) all 0-count rows of `E_root`, `root_bias`, and
     `E_morph` during fine-tuning (setting unseen `root_bias` to `median(seen)` at
     export/eval).
   - Apply frequency-adaptive L2 anchoring toward step-0 embeddings on seen roots
     (`λ_root / (1 + c_r / τ)`) and on UFeat-seeded seen morphs (`λ_morph / (1 + c_m)`),
     while leaving unmapped random-init morphs unanchored and allowing high-count
     morphs to specialize freely.
   - Benchmark against an explicit collapse-after-FT (`W_sem + delta_root`) arm;
     prefer 0-count freeze + L2 anchor unless collapse-after-FT clears a meaningful
     margin, because freeze + anchor maps trivially to pure-Rust `pg-train` without
     carrying `LaBSE` vectors or `W_sem` through target fine-tuning.

## Consequences

- Eliminates untrained anti-hidden logit poisoning and 0-count root drift with zero
  changes to `PGMLM1` v1.
- Works out of the box on new languages using Tier 1 Leipzig glosses alone.
- Establishes an explicit fine-tuning contract for future Rust `pg-train` parity.
- Remains `status: proposed` until the controlled A/B test on Stage 1 confirms the
  quantitative gates (`unseen_root_nll` drop `>= 3.0 nats` at epoch 25 with no
  material `select_marg_nll` regression).
