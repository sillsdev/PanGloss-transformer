# Binary wire formats

`sillsdev/PanGloss-transformer` communicates with pure-Rust
[`sillsdev/PanGloss`](https://github.com/sillsdev/PanGloss) only through versioned,
little-endian, zero-Python binary wire formats.

## `PGMLM1` v1: target-language transformer weights

Status: implemented and consumed by `pg-morphlm`, stored inside the unsigned
`.pgpack` v2 `MLM1` section.

`PGMLM1` holds the weights for one target language's compact masked-morpheme
transformer (4 layers, 192 dimensions, roughly 2.3 MiB quantized). Authoritative
Rust files live in `sillsdev/PanGloss`:

- Container and service seam: [PanGloss ADR 0038 (`MLM1`, `pg-morphlm`, and service seam)](https://github.com/sillsdev/PanGloss/blob/main/docs/adr/0038-enhancer-morphlm-pgpack-and-service-seam.md)
- Wire header, flags, bounds, and tensor records: `rust/crates/pg-morphlm/src/format.rs`
- Tensor names, shapes, and conditioning variants: `rust/crates/pg-morphlm/src/model_load.rs`
- Symmetric per-row 8-bit integer quantization (`[-127, 127]` plus per-row `f32` scales): `rust/crates/pg-morphlm/src/gemm.rs`
- `grammar_hash` and `vocab_hash` verification rules: `rust/crates/pg-service/src/ranking/morphlm.rs`

Format properties:

- Magic bytes are `b"PGMLM1"`, version `1`, little-endian.
- Supported dtypes are `DTYPE_F32 = 0` and `DTYPE_I8_PER_ROW = 1`.
- Feature flags cover `FLAG_QK_NORM`, `FLAG_ATTN_GATE`, `FLAG_DIFF_ATTN`, and
  `FLAG_TIE_ROOT_OUT`.
- Hard bounds cap sequence length, layers, model and FFN dimensions, vocabulary
  sizes, tensor count, weight bytes (`128 MiB`), and workspace bytes (`128 MiB`).
- Two 32-byte digests (`grammar_hash` and `vocab_hash`) detect stale weights so
  mismatched `MLM1` sections are skipped instead of mis-scoring words.

The planned Python exporter module is `src/pangloss_transformer/export/pgmlm1.py`.

## `PGBASE1` v1: universal pretrained base package (planned)

Status: planned after extraction.

`PGBASE1` is a compact (`3.5 to 5 MB` FP16) binary bundle holding a pretrained
multilingual masked-morpheme transformer. Pure-Rust `pg-train` will collapse and
fine-tune it locally for a target grammar without Python, PyTorch, or LaBSE
(Language-Agnostic BERT Sentence Embedding) installed.

Planned contents:

- Multilingual backbone weights matching the `PGMLM1` v1 layer layout (legacy
  architecture ID `C43_192`).
- Universal embedding and prediction tables (`E_upos`, `E_root_upos`, `E_ufeat`,
  `E_uslot`, `E_uord`, `upos_head`, `ufeat_head`, `root_proj`).
- A `pretrain_ufeat_counts` vector so target collapse masks out untrained or rare
  grammatical features.
- The versioned `leipzig-uv2-v1` affix-seeding mapping table.
- Optional `W_sem_out` projection weight of shape `(d_model, 64)`
  (`nn.Linear(64, d_model)`) so clients can seed newly added stems locally from the
  static English gloss-vector pack described in
  [`sillsdev/PanGloss` ADR 0040](https://github.com/sillsdev/PanGloss/blob/main/docs/adr/0040-offline-privacy-and-static-gloss-pack.md).

`pg-train` needs to mirror the Python fine-tuning rules: freeze zero-count root and
affix rows and apply the frequency-adaptive L2 anchor described in
[ADR 0003](adr/0003-leipzig-ufeat-bridge-and-unseen-root-anchor.md).
