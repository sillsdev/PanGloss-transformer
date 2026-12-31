---
status: accepted
---

# 0002: Compact masked-morpheme transformer and algebraic `PGMLM1` collapse

## Context

`sillsdev/PanGloss` ships a pure-Rust, zero-Python inference engine (`pg-morphlm`)
that loads target-language weights in the `PGMLM1` v1 binary format (see
[PanGloss ADR 0038](https://github.com/sillsdev/PanGloss/blob/main/docs/adr/0038-enhancer-morphlm-pgpack-and-service-seam.md)).
Multilingual pretraining needs to learn from languages with incompatible affix
inventories and still convert cleanly into that exact single-language runtime model
with no changes to the Rust decoder.

## Decision

We train a multilingual wrapper around the compact masked-morpheme transformer (a
4-layer, 192-dimension bidirectional transformer with rotary position embeddings,
RMSNorm, SwiGLU feed-forward layers, and tied root output; legacy code ID `C43_192`,
roughly 2.3 MiB after 8-bit quantization).

1. Embeddings are factorized into universal tables. Each word root starts from
   `W_sem_out(W_sem_64(labse_vec)) + delta_root[root_id]`, where LaBSE
   (Language-Agnostic BERT Sentence Embedding) supplies offline 768-dimension root
   vectors, `W_sem_64 -> W_sem_out` compresses them through a 64-dimension
   bottleneck (also usable for offline new-stem seeding per
   [PanGloss ADR 0040](https://github.com/sillsdev/PanGloss/blob/main/docs/adr/0040-offline-privacy-and-static-gloss-pack.md)),
   and `delta_dropout` keeps the context layers calibrated on the projected
   vectors alone. Word POS and root POS use `E_upos` and `E_root_upos`. Each affix
   element sums its feature vectors from `E_ufeat` plus `E_uslot[slot_k]` and
   `E_uord[ord_k]`, scaled by `1 / sqrt(max(1, n_aff))` before `emb_norm`.
2. During pretraining, `bundle_flatten_p = 0.30` randomly resets affix order
   buckets to unordered so ordered SMOR and derivational analyses stay compatible
   with unordered UD bundles.
3. Training optimizes sampled-negative root softmax (with exact zero gradient on
   excluded root IDs), part-of-speech cross-entropy, and multi-label grammatical
   feature binary cross-entropy.
4. Algebraic collapse (`collapse_to_target_c43`) converts the pretrained model, a
   target MSR inventory, and target LaBSE vectors directly into a single-language
   transformer (`use_en=False`, `tie_root_out=True`, `factored_cond=True`). It
   projects `E_root`, slices `E_pos`, `E_root_pos`, `E_slot`, `E_ord`, and
   `pos_head`, and composes mapped `E_ufeat` and `ufeat_head` rows into `E_morph`,
   `excl_head`, and `rep_head`. The exporter then quantizes linear rows to
   symmetric 8-bit integers and writes `PGMLM1` v1.

## Consequences

`pg-morphlm` and the `.pgpack` `MLM1` section need zero format changes to run
universally pretrained models. Target fine-tuning works over a small target lexicon
without bundling LaBSE weights or pretraining corpora at runtime. Improvements to
active-feature masking, portmanteau scaling, and unseen-root stabilization live
under [ADR 0003](0003-leipzig-ufeat-bridge-and-unseen-root-anchor.md) without
changing the `PGMLM1` v1 wire contract.
