# Universal pretraining roadmap

This roadmap lays out how `PanGloss-transformer` builds, measures, and scales a
compact multilingual masked-morpheme transformer on permissively licensed text,
without leaking target-language families into pretraining.

## Guiding sequence

We validate the smallest useful model end to end before spending compute on larger
runs:

1. Build and verify the compact enhancer first: a 4-layer, 192-dimension
   bidirectional masked-morpheme transformer (rotary position embeddings, RMSNorm,
   SwiGLU feed-forward layers, tied root output; legacy code ID `C43_192`, roughly
   2.3 MiB after 8-bit integer quantization). It uses PanGloss-U v2 shared
   grammatical representations and exports directly to `PGMLM1` v1 for pure-Rust
   `pg-morphlm`.
2. Lock down transfer hygiene before scaling: add the universal Leipzig-to-feature
   bridge, active-feature masking, and unseen-root anchoring described in
   [leipzig-bridge-and-morphynet.md](leipzig-bridge-and-morphynet.md).
3. Run a compact model-size sweep covering roughly `1.2` to `5 MiB` after 8-bit
   quantization. Compare held-out transfer loss, unseen-root negative log-likelihood,
   homograph choice accuracy, and runtime footprint so deployment hosts pick the
   smallest model that meets accuracy targets.
4. Anchor progress on public external minimal-pair benchmarks (BLiMP, MultiBLiMP,
   and CLAMS) alongside a size-matched byte-pair encoding (BPE) baseline trained on
   the same Europarl text split.
5. Scale the winning configuration to a larger warmup-stable-decay (WSD) run across
   the six-language Europarl corpus (with opt-in MorphyNet if its ablation clears
   the gate) and emit a `PGBASE1` package for local fine-tuning inside `pg-train`.
6. Explore source-to-English (`X->en`) translation only after the compact enhancer
   pipeline and its external anchors are complete. Translation stays outside
   `.pgpack` enhancer packages.

## External benchmarks and fair comparison

Because the compact masked-morpheme transformer reads root-and-affix PanGloss-U v2
streams instead of raw subword text, comparing it to published language models
needs care:

| Benchmark | Coverage | What it tests | Role in this roadmap |
| --- | --- | --- | --- |
| BabyLM `strict-small` (10M words) / BLiMP | English, 67 phenomena x 1,000 minimal pairs | Grammatical acceptability | Published upper-capacity anchor (RoBERTa-base ~69.47%, GPT-2 ~65.23% official pipeline, OPT-125M ~62.63%) |
| BabyLM EWoK | English | World knowledge | Reference check (small baselines sit near 50% chance) |
| MultiBLiMP 1.0 | 101 languages (~125k to 128k minimal pairs from UD and UniMorph) | 6 subject-verb agreement phenomena across number, person, and gender | Primary multilingual anchor (`en`, `de`, `fi`, `hu`, `pl`, `cs`, `es`, `el`, `sw`, `tr`) |
| CLAMS | `de`, `en`, `fr`, `he`, `ru` | Expert-authored subject-verb agreement | German and English companion to MultiBLiMP |

MorphPiece (Jabbar; Rodriguez et al. 2026) provides a direct precedent for
splitting words along productive morpheme boundaries (using MorphyNet) instead of
frequency-based BPE at the 10M-word BabyLM scale.

Evaluation rules to keep comparisons honest:

- Score minimal pairs with pseudo-log-likelihood (PLL) by passing each sentence
  through the exact same `spaCy`-to-PanGloss-U v2 pipeline used at pretraining.
- Report word-normalized PLL (or mean token log-prob) alongside raw summed
  log-prob so longer morpheme decompositions are not penalized against shorter BPE
  sequences.
- Confirm no gold grammatical labels enter the parser during scoring; morphological
  features must come strictly from surface forms.
- Pair published 10M-word BabyLM numbers with a size-matched (~2M-parameter) BPE
  baseline trained on the exact same Europarl split.

Sources: [BabyLM 2023 findings](https://aclanthology.org/2023.conll-babylm.1/),
[BabyLM 2024 findings](https://aclanthology.org/2024.babylm-1.1/),
[MultiBLiMP 1.0](https://arxiv.org/abs/2504.06040),
[CLAMS](https://aclanthology.org/2020.acl-main.490/).

## Pretraining languages and licensing

Hard leakage exclusions block Bantu/Niger-Congo, Turkic, Dravidian, and
Austronesian languages from universal pretraining corpora. Within Europarl v7
(`CC0-1.0`), six languages cover diverse families and morphologies with
permissive CPU-only parsers:

| Language | Family and typology | Approx. Europarl v7 pairs (vs `en`) | Parser (license) | Notes |
| --- | --- | --- | --- | --- |
| English (`en`) | Germanic, analytic | Baseline | `spaCy en_core_web_sm` (`MIT`) | High resource anchor |
| German (`de`) | Germanic, fusional, compounds | ~1.9M pairs | `spaCy de_core_news_sm` (`MIT`) | Optional SMOR ordered analyses |
| Finnish (`fi`) | Uralic, agglutinative, 15 cases | ~1.93M pairs | `spaCy fi_core_news_sm` (`MIT`) | Avoids `omorfi` (`GPL-3.0`) |
| Polish (`pl`) | Slavic, fusional, 7 cases, aspect, gender | ~614k pairs | `spaCy pl_core_news_sm` (`MIT`) | Rich agreement and gender |
| Greek (`el`) | Hellenic, fusional, distinct script | ~1.27M pairs | `spaCy el_core_news_sm` (`MIT`) | Tests script transfer; no MorphyNet TSV |
| Spanish (`es`) | Romance, fusional verbs, clitics | ~1.97M pairs | `spaCy es_core_news_sm` (`MIT`) | Broad Romance control |

Hungarian (`hu`, Uralic agglutinative, ~608k pairs) is a candidate addition via
HuSpaCy (`Apache-2.0` code, `CC-BY-SA-4.0` models; avoiding non-commercial
`emMorph`).

Sources: [Europarl v7](https://www.statmt.org/europarl/),
[spaCy models](https://spacy.io/models), [HuSpaCy](https://huspacy.org/).

## Training schedule and packaging handoff

Pretraining uses a warmup-stable-decay (WSD) schedule: a linear warmup followed by
a flat plateau checkpointed periodically. Experiments fork short cooldown branches
from a plateau checkpoint instead of paying for a fresh pretraining run each time.
Once the winning run clears internal transfer and external minimal-pair checks, the
exporter emits a `PGBASE1` v1 bundle (`3.5 to 5 MB` FP16) containing backbone
weights, universal embedding tables, `pretrain_ufeat_counts`, the `leipzig-uv2-v1`
mapping table, and optional `W_sem_out` for offline new-stem seeding inside
`sillsdev/PanGloss`.

## Open questions

1. Should word-normalized PLL or summed log-prob serve as the primary MultiBLiMP
   comparison metric against the size-matched BPE baseline?
2. Which size inside the `1.2` to `5 MiB` sweep becomes the default shipping
   configuration for desktop and WebAssembly hosts?
