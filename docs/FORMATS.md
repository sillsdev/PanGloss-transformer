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

## `PGBASE1` v1: universal pretrained base package

Status: frozen v1 wire format implemented in
`src/pangloss_transformer/export/pgbase1.py` (CLI: `pg-transformer export-base --pgbase1`).

`PGBASE1` is a compact (`3.5 to 5 MB` FP16), self-contained, little-endian
binary bundle holding a pretrained universal masked-morpheme transformer.
Pure-Rust `pg-train` collapses and fine-tunes it locally for a target grammar
without Python, PyTorch, or LaBSE installed.

### Binary layout

All integers and floats are little-endian and tightly packed (no padding bytes).

1. **Fixed header (92 bytes):**

   | Offset | Size | Type | Field | Notes |
   | --- | --- | --- | --- | --- |
   | 0 | 8 | `[u8; 8]` | `magic` | Exact ASCII `b"PGBASE1\x00"` |
   | 8 | 4 | `u32` | `version` | `1` |
   | 12 | 4 | `u32` | `flags` | Bit 0 = `FLAG_QK_NORM` (`1 << 0`), matching `PGMLM1` v1 |
   | 16 | 32 | `[u8; 32]` | `schema_digest` | Raw SHA-256 bytes of `SCHEMA_DIGEST` |
   | 48 | 4 | `u32` | `d_model` | Transformer hidden dimension |
   | 52 | 4 | `u32` | `n_layers` | Number of encoder layers |
   | 56 | 4 | `u32` | `n_heads` | Attention heads (`d_model % n_heads == 0`, even `head_dim`) |
   | 60 | 4 | `u32` | `d_ff` | SwiGLU feed-forward hidden dimension |
   | 64 | 4 | `u32` | `n_upos` | Universal POS table size (`21`) |
   | 68 | 4 | `u32` | `n_ufeat` | Universal feature vocabulary size (`83`) |
   | 72 | 4 | `u32` | `n_uslot` | Universal slot class vocabulary size (`13`) |
   | 76 | 4 | `u32` | `n_uord` | Universal order bucket vocabulary size (`11`) |
   | 80 | 4 | `u32` | `sem_dim` | Semantic projection input dim (`64` for `W_sem_out`) |
   | 84 | 4 | `u32` | `dtype` | `0 = fp32`, `1 = fp16` (for 2D matrices) |
   | 88 | 4 | `u32` | `n_tensors` | Count of records in the tensor table |

2. **Metadata JSON chunk:**
   - `meta_len`: `u32` (bounded by `MAX_META_BYTES = 16 MiB`).
   - `meta_bytes`: canonical UTF-8 JSON object (`sort_keys=True`, compact
     separators, ASCII-safe) with keys:
     - `schema_version` (`"pangloss-u-v2.0"`)
     - `schema_digest` (`"sha256:<64-hex>"`)
     - `rope_base` (`f32`/`float`, finite and `>= 1.0`)
     - `norm_eps` (`f32`/`float`, finite and `> 0.0`)
     - `ufeat_counts` (`list[int] | null`, length `n_ufeat`)
     - `uslot_counts` (`list[int] | null`, length `n_uslot`)
     - `uord_counts` (`list[int] | null`, length `n_uord`)
     - `leipzig_uv2`: deterministic, GUID-free `leipzig-uv2-v1` affix mapping
       table (`version`, `upos_vocab`, `ufeat_vocab`, `uslot_vocab`,
       `uord_vocab`, `atoms`, `mutex_axes`, `role_subj_tags`, `role_obj_tags`,
       `role_nc_prefixes`, `role_clitic_tags`, `fusion_token_map`).

3. **Universal tensor table (`n_tensors` records, sorted by UTF-8 name):**
   Uses the same per-tensor record framing as `PGMLM1` v1:
   - `name_len: u16`, `name: [u8; name_len]`, `dtype: u8` (`0 = F32`, `1 = F16`),
     `ndim: u8` (`1` or `2`), `rows: u32`, `cols: u32` (`1` for 1D), followed by
     little-endian raw data (`4 * rows * cols` bytes for `F32`,
     `2 * rows * cols` bytes for `F16`).
   - 1D tensors (norms, biases, `emb.mask`) are always stored as `F32` even when
     the archive header declares `dtype = 1` (`fp16`).
   - Pretraining-only `delta_root` parameters and LaBSE-only `W_sem_64` weights
     are stripped before serialization.

   Required tensor names and shapes:
   - Embeddings: `emb.w_sem_out` `(d_model, sem_dim)`, `emb.upos` `(n_upos, d_model)`,
     `emb.root_upos` `(n_upos, d_model)`, `emb.ufeat` `(n_ufeat, d_model)`,
     `emb.uslot` `(n_uslot, d_model)`, `emb.uord` `(n_uord, d_model)`,
     `emb.mask` `(d_model,)`, `emb.norm` `(d_model,)`.
   - Per layer `i` in `0..n_layers`: `layer.{i}.norm1` `(d_model,)`,
     `layer.{i}.qkv` `(3 * d_model, d_model)`, `layer.{i}.o_proj` `(d_model, d_model)`,
     `layer.{i}.norm2` `(d_model,)`, `layer.{i}.w_gate_up` `(2 * d_ff, d_model)`,
     `layer.{i}.w_down` `(d_model, d_ff)`. When `FLAG_QK_NORM` is set, also
     `layer.{i}.q_norm` `(head_dim,)` and `layer.{i}.k_norm` `(head_dim,)`.
   - Output norm and heads: `final_norm` `(d_model,)`,
     `head.root_proj_w` `(d_model, d_model)`, `head.upos_w` `(n_upos, d_model)`,
     `head.upos_b` `(n_upos,)`, `head.ufeat_w` `(n_ufeat, d_model)`,
     `head.ufeat_b` `(n_ufeat,)`.

4. **Integrity trailer (32 bytes):**
   - `sha256`: raw SHA-256 digest over every byte preceding the final 32 bytes.

### Validation rules and parity fixture

`validate_pgbase1(path)` verifies the trailing SHA-256 digest, magic, version,
known flag bits, `schema_digest`, hard bounds (`MAX_META_BYTES = 16 MiB`,
`MAX_WEIGHT_BYTES = 128 MiB`, `MAX_TENSORS = 4096`), metadata schema/counts and
`leipzig_uv2` table, absence of `delta_root` tensors, required tensor names and
shapes (including `q_norm`/`k_norm` iff `FLAG_QK_NORM`), finiteness of every
stored float, and exact EOF.

`generate_pgbase1_parity_fixture(out_dir, *, qk_norm=True)` emits a tiny
deterministic `tiny_base.pgbase1` (`d_model=32, n_layers=1, n_heads=2, d_ff=64,
sem_dim=64`) plus `parity_expected.json` containing exact input IDs, 64-d
`sem_vecs`, and expected `hidden`, `upos_logits`, `ufeat_logits`, and `root_h`
outputs for cross-language verification in `pg-morphlm` / `pg-train`.

`pg-train` needs to mirror the Python fine-tuning rules: freeze zero-count root and
affix rows and apply the frequency-adaptive L2 anchor described in
[ADR 0003](adr/0003-leipzig-ufeat-bridge-and-unseen-root-anchor.md).
