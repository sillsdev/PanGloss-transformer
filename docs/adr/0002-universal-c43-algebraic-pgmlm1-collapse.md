---
status: accepted
---

# 0002: UniversalC43 architecture and algebraic `PGMLM1` v1 collapse

## Context

`sillsdev/PanGloss` ships a pure-Rust, zero-ML-dependency `pg-morphlm` inference
engine implementing the `C43` Transformer wire format (`PGMLM1` v1; see
[PanGloss ADR 0038](https://github.com/sillsdev/PanGloss/blob/main/docs/adr/0038-enhancer-morphlm-pgpack-and-service-seam.md)).
Universal pretraining needs a representation that transfers across languages with
incompatible affix inventories while collapsing **without architecture changes** into
an unmodified target `C43` model exportable to `PGMLM1` v1.

## Decision

1. **Shared `C43` backbone (`UniversalC43Model`):** Reuse the exact `C43_192`
   Transformer block (`RMSNorm`, `RotaryEmbedding`, `SwiGLUFFN`, tied root output)
   during universal pretraining.
2. **Factorized universal embeddings:**
   - Root vector: `W_sem_out(W_sem_64(labse_vec)) + delta_root[root_id]`, where
     `W_sem_64 -> W_sem_out` anchors roots in a compact `64`-d `LaBSE` bottleneck
     (also supporting offline client-side stem preseeding per
     [PanGloss ADR 0040](https://github.com/sillsdev/PanGloss/blob/main/docs/adr/0040-offline-privacy-and-static-gloss-pack.md))
     and `delta_dropout` forces context heads to stay calibrated on pure semantic
     projections.
   - Word POS & root POS: `E_upos[upos_id]` and `E_root_upos[root_upos_id]`.
   - Affix element `k`: feature composition over `E_ufeat[f]` plus `E_uslot[slot_k]`
     and `E_uord[ord_k]`, scaled by `1 / sqrt(max(1, n_aff))` before `emb_norm`.
   - Apply `bundle_flatten_p = 0.30` during pretraining so ordered derivational /
     SMOR affix buckets stay aligned with unordered UD bundles.
3. **Sampled-negative root softmax + universal heads:** Pretrain with
   `SampledRootSoftmax` (exact zero gradient on excluded IDs), `UPOS` cross-entropy,
   and multi-label `UFEAT` BCE.
4. **Exact algebraic collapse (`collapse_to_target_c43`):** Map a trained
   `UniversalC43Model` plus a target MSR inventory and target `LaBSE` root vectors
   directly into a standard target `C43` model (`use_en=False`, `tie_root_out=True`,
   `factored_cond=True`) by projecting `E_root`, indexing `E_pos` / `E_root_pos` /
   `E_slot` / `E_ord` / `pos_head`, and composing mapped `E_ufeat` / `ufeat_head`
   rows into `E_morph`, `excl_head`, and `rep_head`. Export the collapsed model via
   `PGMLM1` v1 with symmetric per-row `i8` quantization.

## Consequences

- Zero changes are required to `pg-morphlm`'s `PGMLM1` v1 decoder or `.pgpack` `MLM1`
  section to consume universally pretrained models.
- Target fine-tuning runs over a compact target lexicon without carrying `LaBSE`
  weights or universal pretraining corpora at deployment time.
- Collapse details (active-UFeat filtering, portmanteau scaling, and unseen-root
  stabilization) evolve cleanly under [ADR 0003](0003-leipzig-ufeat-bridge-and-unseen-root-anchor.md)
  without altering the `PGMLM1` v1 wire contract.
