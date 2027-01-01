# PanGloss-transformer

This repository holds the Python and PyTorch training, fine-tuning, and binary export
pipeline for the compact masked-morpheme transformer (a 4-layer, 192-dimension model
with rotary position embeddings and SwiGLU feed-forward layers that takes roughly
2.3 MiB after 8-bit quantization). It trains on shared grammatical representations
called PanGloss-U v2 and writes compact binary files (`PGMLM1` v1 and `MLV1` v1 for a
single target language, plus planned `PGBASE1` for a reusable multilingual base model)
that pure-Rust [`sillsdev/PanGloss`](https://github.com/sillsdev/PanGloss) loads at
runtime.

Active implementation status: core schema, universal enhancer, pretraining, cooldown,
fine-tuning, Leipzig gloss bridge, Rust-accelerated `pg-fast-shard` sharding,
`pg-transformer export --pgpack` (`PGMLM1` v1 + `MLV1` v1 release bundles and header
restamping), `pg-transformer pull-base` / `export-base` (`models/registry.json`,
delta-stripped `.safetensors`, zero Git LFS), batched `MuonV2` optimizer,
programmatic spaCy license gating, and English-gloss root seeding (`#21`,
`en-x-unique` resolver and qualifier codec) are landed on `main` and covered by CPU
unit tests. See [docs/PROVENANCE.md](docs/PROVENANCE.md) for extraction criteria and
runtime-only dataset licensing.

## Main goals

Long-term work is ordered into three milestones (see [ADR 0005](docs/adr/0005-long-term-goals-and-research-roadmap.md)):

1. **Compact offline enhancer for PanGloss releases (`#4`, active):** ship a
   `~3 MB` INT8 (`base` default) and opt-in `~7 MB` (`large`) universal
   masked-morpheme enhancer for contextual spell checking and reading
   disambiguation in pure-Rust `sillsdev/PanGloss`, backed by canonical
   delta-stripped `.safetensors` / `PGBASE1` base models distributed through
   GitHub Releases and Hugging Face Hub (`models/registry.json`, zero Git LFS).
2. **Morpheme-bundle translation vs fine-tuning NLLB-200 1.3B (`#7`, next):**
   evaluate factored `PanGloss-U v2` encoders paired with compact pretrained
   English decoders head-to-head against NLLB-200 1.3B fine-tuned via
   `machine.py` / `silnlp` on FLORES-200 and NLLB-unseen languages once Goal 1's
   Stage 2 base ships.
3. **Public arXiv papers and reproducible benchmarks (`#25`, ongoing):**
   publish Paper 1 on the 3 MB offline universal enhancer (speller lifts, blind
   reading disambiguation, MultiBLiMP/BabyLM against size-matched BPE, and honest
   negative controls) followed by Paper 2 on morpheme-bundle translation.

## Three-repository boundary

| Repository | Stack | Owns | Boundaries |
| --- | --- | --- | --- |
| [`sillsdev/PanGloss`](https://github.com/sillsdev/PanGloss) | Pure Rust (zero Python; narrow, audited `unsafe` code only where required, such as SIMD intrinsics in `pg-morphlm`) | `pg-morphlm` 8-bit SIMD inference, `.pgpack` `MLM1` packaging, `pg-service`, `pg-train` (deploy gate, `attach-mlm`, planned `PGBASE1` fine-tuner) | No Python, PyTorch, HuggingFace, LaBSE, spaCy, or pretraining corpora |
| `sillsdev/PanGloss-transformer` | Python 3.11+, PyTorch, `uv`, optional Rust `pg-fast-shard` | PanGloss-U v2 schema and Leipzig bridge, permissive corpus sharding (`pg-fast-shard`), English-gloss root seeding, warmup-stable-decay (WSD) pretraining and anchored fine-tuning, `PGMLM1`/`MLV1` export (planned `PGBASE1`) | No `.fwdata` XML, FLEx/LCM, Motif grammar rules, LLM prompts, or private corpora and weights |
| `linguistic-assistant` | Python and LLM orchestration | Grammar induction, gloss auditing, FLEx/Motif workflows, historical research archive | Consumes this repository as a pinned dependency after cutover |

Here LaBSE (Language-Agnostic BERT Sentence Embedding) provides initial meaning
vectors for word roots, WSD (warmup-stable-decay) is a learning-rate schedule that
holds a steady plateau so short cooldown branches can fork off cheaply, and Leipzig
glosses are standard interlinear morpheme labels such as `PL`, `1SG`, `PAST`, and
`CAUS`.

## Package layout

```text
src/pangloss_transformer/
├── __init__.py
├── cli.py              # pg-transformer {corpus,fast-shard,export,export-base,pull-base}
├── corpus/             # Profile configs, license/leakage guardrails, manifest schema, fetcher
├── export/             # PGMLM1 v1 serializer/restamper, .pgpack META hash reader, MLV1 v1 JSON, base bundles
├── fast_parse/         # PanGloss-U v2 sharding pipeline, spaCy license gate, Rust frontend bridge, spaCy GPU port
├── models/             # MorphVocab, compact masked-morpheme transformer, universal enhancer
├── schema/             # PanGloss-U v2 vocabularies (UPOS_21, UFEAT_V2, USLOT_12, UORD_11) and Leipzig bridge
├── semantics/          # Torch-free en-x-unique gloss resolver, qualifier codec, gloss seeding
└── train/              # WSD pretraining, cooldown, anchored fine-tuning, batched MuonV2
rust/pg-fast-shard/     # Zero-dependency Rust tokenizer/hasher/safetensors shard front-end
```

## Quickstart

Install Python 3.11 or newer and [`uv`](https://docs.astral.sh/uv/).

```bash
# Install core and dev dependencies into .venv
uv sync --extra dev

# Optional extras for pretraining or evaluation
uv sync --extra pretrain --extra eval --extra dev

# Check the CLI (torch-free) and run tests and linting
uv run pg-transformer --version
uv run pg-transformer export --help
uv run ruff check src tests
uv run pytest -q
```

Example release export against a `.pgpack` v2 file (reads `META.semanticHash` directly
and writes `<lang>_<variant>.<dtype>.pgmlm1`, `<lang>_<variant>.mlv1.json`, and
`manifest.json`):

```bash
uv run pg-transformer export --ckpt model.pt --pgpack lang.pgpack --out-dir dist/ --lang swh
```

No corpora, lexicons, or model checkpoints are checked into git. See
[NOTICE](NOTICE) for runtime-only dataset licenses.

## Documentation

- [Architecture decision records (`docs/adr/`)](docs/adr/README.md)
- [Plans and roadmap (`docs/plans/`)](docs/plans/universal-pretraining-roadmap.md)
- [Leipzig bridge and MorphyNet plan](docs/plans/leipzig-bridge-and-morphynet.md)
- [Binary wire formats (`docs/FORMATS.md`)](docs/FORMATS.md)
- [Release pack recipe (`docs/release-pack-recipe.md`)](docs/release-pack-recipe.md)
- [Provenance and licensing (`docs/PROVENANCE.md`)](docs/PROVENANCE.md)
- [Domain glossary (`docs/GLOSSARY.md`)](docs/GLOSSARY.md)
- [Contributor and agent rules (`AGENTS.md`)](AGENTS.md)

## License

MIT License. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
