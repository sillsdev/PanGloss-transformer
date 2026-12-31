# Corpus Manifests

This directory stores immutable JSON manifest files emitted by
`pg-transformer corpus fetch` (or `python scripts/fetch_corpus.py`).

## Why manifests are committed while raw corpora are gitignored

- Raw downloaded corpora, CoNLL-U files, TSV lexicons, and split outputs live under
  `data/` and stay strictly gitignored. This keeps third-party datasets out of the
  public MIT repository and avoids bloating git history.
- Manifest files (`manifests/<corpus_id>.json`) are small metadata records that let
  anyone audit the license, excluded target language families, revision, sampling
  seed, sentence counts, and SHA-256 digest of each snapshot used to prepare shards.

## Manifest Schema

Each file is canonical JSON with sorted keys:

```json
{
  "command": "pg-transformer corpus fetch --config profile-a-cc0-ccby.yaml --seed 42",
  "corpus_id": "europarl-v7",
  "created_utc": "2026-01-01T00:00:00Z",
  "domain": "parliamentary",
  "dry_run": false,
  "excluded_families": [
    "bantu",
    "niger-congo",
    "turkic",
    "dravidian",
    "austronesian"
  ],
  "languages": ["en", "de", "fi", "hu", "pl", "lt", "el", "es", "ro"],
  "license": "CC0-1.0",
  "profile": "profile-a-cc0-ccby",
  "revision": "refs/heads/main",
  "seed": 42,
  "sentence_counts": {"en": 1000000},
  "sha256": "<64-char hex digest>",
  "share_alike": false,
  "source": "Helsinki-NLP/europarl",
  "split_counts": {"en": {"test": 50000, "train": 900000, "val": 50000}}
}
```

## Field Reference

- `corpus_id`: Stable identifier for the corpus entry in the YAML profile.
- `profile`: Profile name that produced the manifest (`profile-a-cc0-ccby` or `profile-b-ccbysa`).
- `source`: Upstream dataset identifier (for example `Helsinki-NLP/europarl`).
- `revision`: Upstream branch, tag, release, or dump date.
- `license`: SPDX or canonical permissive license identifier verified by the registry gate.
- `share_alike`: `true` for ShareAlike (`CC-BY-SA`) sources, `false` otherwise.
- `languages`: Languages included in this snapshot (guaranteed disjoint from `excluded_families`).
- `excluded_families`: Hard-blocked language families enforced during fetch.
- `sentence_counts`: Normalized, deduplicated, capped sentence counts per language.
- `split_counts`: Per-language counts across `train`, `val`, and `test` splits.
- `sha256`: Deterministic SHA-256 digest over the sorted relative paths and contents of the fetched output directory (or the resolved dry-run plan when `dry_run` is `true`).
- `seed`: Integer RNG seed used for deterministic sampling and splitting.
- `command`: Command used to produce the manifest.
- `created_utc`: UTC ISO-8601 creation timestamp.
- `domain`: Domain tag (for example `parliamentary`, `conversational`, `news`, `literary`, `gold-ud`).
- `dry_run`: `true` when emitted without downloading data.

## Common Commands

Validate all shipped corpus configs offline:

```bash
pg-transformer corpus validate
```

Emit dry-run manifests offline without downloading data:

```bash
pg-transformer corpus fetch \
  --config configs/corpora/profile-a-cc0-ccby.yaml \
  --seed 42 \
  --dry-run \
  --manifest-dir /tmp/dry-run-manifests
```

Verify a local corpus directory against its manifest:

```python
from pathlib import Path
from pangloss_transformer.corpus import verify_manifest

assert verify_manifest(
    Path("manifests/europarl-v7.json"),
    Path("data/corpora/europarl-v7"),
)
```
