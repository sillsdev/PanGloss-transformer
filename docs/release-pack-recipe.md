# Release pack recipe

This guide walks through fine-tuning a target-language enhancer, exporting its
`PGMLM1` weights and `MLV1` vocabulary index against a `.pgpack` v2 file, and
attaching both sections with `pangloss pack`.

## Choosing a model size

Pick `base` (about 2.7 to 3.4 MB quantized with `i8`) for the first release and
any deployment with a tight CPU latency budget. Pick `large` (about 7 MB
quantized) only when you have measured CPU headroom and want the extra capacity.

## 1. Fine-tune the target grammar

Run `run_finetune` on the target data bundle prepared from your grammar. Keep
`freeze_unseen=True` and a positive `root_anchor_lambda` so infrequent roots do
not drift during adaptation. If you have raw sense glosses and a static English
gloss vector lookup, pass `root_glosses` and `gloss_lookup`; the seeder prefers
`en-x-unique` over cleaned `en`, rejects raw UUIDs and bare form echoes, and
encodes ordered `head.q1.q2` qualifiers before falling back to any existing
root vectors.

```python
from pangloss_transformer.train.finetune import run_finetune

result = run_finetune(
    lang="swh",
    data_bundle="path/to/swh_bundle.pt",
    arm="pretrained",
    pretrained_ckpt="path/to/universal_base.pt",
    epochs=10,
    freeze_unseen=True,
    root_anchor_lambda=0.05,
    leipzig_seed=True,
    root_glosses=root_glosses,   # optional
    gloss_lookup=gloss_lookup,   # optional
)
```

Save the fine-tuned checkpoint with `cfg`, `state_dict`, and `vocab` (plus
optional `ema_shadow`) so `pg-transformer export` can validate table sizes and
write the matching `MLV1` index in one pass.

## 2. Export a release bundle against `.pgpack` v2

Pass `--pgpack` instead of typing hashes by hand. `pg-transformer export` reads
`META.semanticHash` directly from the `.pgpack` v2 container, which matches
`Snapshot::grammar_hash()` in `sillsdev/PanGloss` and avoids the common mistake
of stamping `grammar_digest()` instead.

Use `--out-dir` with `--lang` and `--variant` to write the full release bundle:

```bash
pg-transformer export \
  --ckpt path/to/swh_base.pt \
  --pgpack in.pgpack \
  --vocab-hash <64-hex-inventory-digest> \
  --dtype i8 \
  --lang swh \
  --variant base \
  --out-dir dist/swh_release
```

This writes three files to `dist/swh_release`:

- `swh_base.i8.pgmlm1`: quantized weights stamped with `in.pgpack`'s `META.semanticHash`
- `swh_base.mlv1.json`: vocabulary index validated against the exported `PGMLM1` config
- `manifest.json`: records `lang`, `variant`, `semanticHash`, `vocabHash`, `mlmFile`, `mlvFile`, `mlmBytes`, `mlvBytes`, and `modelVersion`

If your checkpoint does not embed `vocab`, pass `--vocab path/to/vocab.json`. If
you only want single files without a manifest, pass `--out swh_base.i8.pgmlm1`
(which defaults `--mlv1-out` to `swh_base.i8.mlv1.json`).

## 3. Attach the enhancer to the `.pgpack`

Attach both sections with `pangloss pack`. Passing an existing `.pgpack` repacks
in roughly 1 to 4 seconds while inheriting the existing `SCRN` section. It
verifies `semanticHash` and `vocab_hash` on `MLM1` and validates `MLV1` as v1
JSON before writing the output file:

```bash
pangloss pack in.pgpack -o out.pgpack \
  --attach-mlm dist/swh_release/swh_base.i8.pgmlm1 \
  --attach-mlv dist/swh_release/swh_base.mlv1.json
```

## Restamping an existing `.pgmlm1` without retraining

When a grammar pack changes in a way that updates `META.semanticHash` without
changing the vocabulary or weights, restamp the header in place or to a new
file:

```bash
pg-transformer export \
  --restamp dist/swh_release/swh_base.i8.pgmlm1 \
  --pgpack updated.pgpack \
  --out dist/swh_release/swh_base.restamped.i8.pgmlm1
```

Restamping validates the header and tensor payload both before and after
patching, and requires no PyTorch installation.
