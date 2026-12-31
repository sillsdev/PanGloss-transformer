# Binary Wire Formats

`sillsdev/PanGloss-transformer` communicates with pure-Rust
[`sillsdev/PanGloss`](https://github.com/sillsdev/PanGloss) exclusively through
versioned, little-endian, zero-Python binary wire formats.

## `PGMLM1` v1 — Target-Language Enhancer Weights

**Status:** Stable / Implemented (consumed by `pg-morphlm` and wrapped inside the
unsigned `.pgpack` v2 `MLM1` section).

Authoritative Rust specification in `sillsdev/PanGloss`:

- Container & service seam: [ADR 0038 (`MLM1`, `pg-morphlm`, and service seam)](https://github.com/sillsdev/PanGloss/blob/main/docs/adr/0038-enhancer-morphlm-pgpack-and-service-seam.md)
- Wire header, flags, bounds, and tensor records:
  `rust/crates/pg-morphlm/src/format.rs` in `sillsdev/PanGloss`
- Tensor names, shapes, and `cond_pos` variants:
  `rust/crates/pg-morphlm/src/model_load.rs` in `sillsdev/PanGloss`
- Symmetric per-row `i8` quantization (`[-127, 127]` + per-row `f32` scales):
  `rust/crates/pg-morphlm/src/gemm.rs` in `sillsdev/PanGloss`
- `grammar_hash` / `vocab_hash` verification rules:
  `rust/crates/pg-service/src/ranking/morphlm.rs` in `sillsdev/PanGloss`

Summary of format properties:

- Magic bytes: `b"PGMLM1"`, version `1`, little-endian.
- Supported dtypes: `DTYPE_F32 = 0`, `DTYPE_I8_PER_ROW = 1`.
- Feature flags: `FLAG_QK_NORM`, `FLAG_ATTN_GATE`, `FLAG_DIFF_ATTN`,
  `FLAG_TIE_ROOT_OUT`.
- Safety bounds: explicit caps on sequence length, layers, model/FFN dims, vocab
  sizes, tensor count, weight bytes (`128 MiB`), and workspace bytes (`128 MiB`).
- Stale-weight guard: binds `grammar_hash` and `vocab_hash` (32-byte digests) so
  mismatched `MLM1` sections are ignored rather than silently mis-scored.

Planned Python exporter module: `src/pangloss_transformer/export/pgmlm1.py`.

## `PGBASE1` v1 — Universal Pretrained Base Package (Planned)

**Status:** Planned (post-cutover Issue 4).

Purpose: distribute a compact (`~3.5–5 MB` FP16) universal `UniversalC43` base
checkpoint that pure-Rust `pg-train` can collapse and fine-tune locally for a target
grammar without Python, PyTorch, or `LaBSE` runtime dependencies.

Planned contents:

- Universal backbone weights (`C43_192` architecture, matching `PGMLM1` v1 layers).
- Universal embedding & head tables (`E_upos`, `E_root_upos`, `E_ufeat`, `E_uslot`,
  `E_uord`, `upos_head`, `ufeat_head`, `root_proj`).
- `pretrain_ufeat_counts` vector so target collapse masks untrained/rare UFeat rows.
- Versioned `leipzig-uv2-v1` affix-seeding mapping table.
- Optional `W_sem_out` projection weight of shape `(d_model, 64)`
  (`nn.Linear(64, d_model)`) supporting offline zero-retraining new-stem
  preseeding alongside the static English gloss-vector pack defined in
  [`sillsdev/PanGloss` ADR 0040](https://github.com/sillsdev/PanGloss/blob/main/docs/adr/0040-offline-privacy-and-static-gloss-pack.md).

Fine-tuning parity requirement: `pg-train` must mirror the Python pipeline's
0-count root/morph freeze and frequency-adaptive L2 anchor (see
[ADR 0003](adr/0003-leipzig-ufeat-bridge-and-unseen-root-anchor.md)).
