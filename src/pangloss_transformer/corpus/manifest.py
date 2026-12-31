"""Immutable corpus manifest schema and deterministic SHA-256 hashing."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_CHUNK_SIZE = 1024 * 1024

_REQUIRED_FIELDS = (
    "corpus_id",
    "profile",
    "source",
    "revision",
    "license",
    "share_alike",
    "languages",
    "excluded_families",
    "sentence_counts",
    "sha256",
    "seed",
    "command",
    "created_utc",
)


def utc_now_iso() -> str:
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_text_sha256(text: str) -> str:
    """Compute the hex SHA-256 digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_file_sha256(path: Path) -> str:
    """Compute the hex SHA-256 digest of a single file."""
    if not path.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def compute_dir_sha256(
    path: Path,
    *,
    ignore_names: frozenset[str] = frozenset(),
) -> str:
    """Compute a deterministic SHA-256 digest over all files in a directory tree."""
    if not path.is_dir():
        raise NotADirectoryError(f"Cannot hash missing directory: {path}")
    files = sorted(
        (p for p in path.rglob("*") if p.is_file() and p.name not in ignore_names),
        key=lambda p: p.relative_to(path).as_posix(),
    )
    master = hashlib.sha256()
    for file_path in files:
        rel = file_path.relative_to(path).as_posix()
        file_hash = compute_file_sha256(file_path)
        master.update(rel.encode("utf-8"))
        master.update(b"\0")
        master.update(file_hash.encode("ascii"))
        master.update(b"\n")
    return master.hexdigest()


def compute_sha256(path: Path) -> str:
    """Compute a deterministic SHA-256 digest for a file or directory."""
    if path.is_dir():
        return compute_dir_sha256(path)
    if path.is_file():
        return compute_file_sha256(path)
    raise FileNotFoundError(f"Path does not exist for hashing: {path}")


def _parse_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Manifest field {field_name!r} must be a boolean, got {value!r}.")
    return value


@dataclass(frozen=True)
class CorpusManifest:
    """Reproducible metadata record for a fetched corpus snapshot."""

    corpus_id: str
    profile: str
    source: str
    revision: str
    license: str
    share_alike: bool
    languages: list[str]
    excluded_families: list[str]
    sentence_counts: dict[str, int]
    sha256: str
    seed: int
    command: str
    created_utc: str = field(default_factory=utc_now_iso)
    domain: str = ""
    split_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize the manifest to a deterministic JSON-compatible dictionary."""
        return {
            "command": self.command,
            "corpus_id": self.corpus_id,
            "created_utc": self.created_utc,
            "domain": self.domain,
            "dry_run": self.dry_run,
            "excluded_families": list(self.excluded_families),
            "languages": list(self.languages),
            "license": self.license,
            "profile": self.profile,
            "revision": self.revision,
            "seed": self.seed,
            "sentence_counts": dict(sorted(self.sentence_counts.items())),
            "sha256": self.sha256,
            "share_alike": self.share_alike,
            "source": self.source,
            "split_counts": {
                lang: dict(sorted(splits.items()))
                for lang, splits in sorted(self.split_counts.items())
            },
        }

    def to_json(self) -> str:
        """Render the manifest as canonical formatted JSON."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CorpusManifest:
        """Construct a ``CorpusManifest`` from a parsed JSON dictionary."""
        missing = [key for key in _REQUIRED_FIELDS if key not in data]
        if missing:
            raise ValueError(f"Manifest is missing required fields: {', '.join(missing)}")
        return cls(
            corpus_id=str(data["corpus_id"]),
            profile=str(data["profile"]),
            source=str(data["source"]),
            revision=str(data["revision"]),
            license=str(data["license"]),
            share_alike=_parse_bool(data["share_alike"], "share_alike"),
            languages=[str(lang) for lang in data["languages"]],
            excluded_families=[str(fam) for fam in data["excluded_families"]],
            sentence_counts={str(k): int(v) for k, v in data["sentence_counts"].items()},
            sha256=str(data["sha256"]),
            seed=int(data["seed"]),
            command=str(data["command"]),
            created_utc=str(data["created_utc"]),
            domain=str(data.get("domain", "")),
            split_counts={
                str(lang): {str(sk): int(sv) for sk, sv in splits.items()}
                for lang, splits in (data.get("split_counts") or {}).items()
            },
            dry_run=_parse_bool(data.get("dry_run", False), "dry_run"),
        )


def write_manifest(manifest: CorpusManifest, path: Path) -> Path:
    """Write a ``CorpusManifest`` to ``path`` as canonical JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest.to_json(), encoding="utf-8")
    return path


def read_manifest(path: Path) -> CorpusManifest:
    """Read and validate a ``CorpusManifest`` JSON file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in manifest file: {path}")
    return CorpusManifest.from_dict(data)


def verify_manifest(manifest_path: Path, data_path: Path) -> bool:
    """Verify that ``data_path`` matches the SHA-256 checksum recorded in ``manifest_path``."""
    manifest = read_manifest(manifest_path)
    actual = compute_sha256(data_path)
    return actual == manifest.sha256
