"""Unit tests for the declarative corpus registry, manifest schema, and fetcher."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
import yaml

from pangloss_transformer import cli
from pangloss_transformer.corpus import (
    CorpusConfigError,
    CorpusManifest,
    CorpusSource,
    ExcludePolicy,
    FetchOptions,
    compute_dir_sha256,
    compute_file_sha256,
    deduplicate_lines,
    deterministic_sample,
    deterministic_split,
    fetch_profile,
    is_license_allowed,
    is_license_share_alike,
    load_exclude_policy,
    load_profile,
    normalize_text,
    read_manifest,
    validate_source,
    verify_manifest,
)
from pangloss_transformer.corpus import fetch as fetch_mod

REPO_ROOT = Path(__file__).resolve().parent.parent
CORPORA_DIR = REPO_ROOT / "configs" / "corpora"
EXCLUDE_YAML = CORPORA_DIR / "exclude-families.yaml"
PROFILE_A_YAML = CORPORA_DIR / "profile-a-cc0-ccby.yaml"
PROFILE_B_YAML = CORPORA_DIR / "profile-b-ccbysa.yaml"


def _make_valid_source(**overrides: object) -> CorpusSource:
    data: dict[str, object] = {
        "corpus_id": "sample-corpus",
        "handler": "europarl",
        "source": "example/sample-corpus",
        "revision": "main",
        "domain": "parliamentary",
        "license": "CC0-1.0",
        "share_alike": False,
        "weight": 1.0,
        "languages": ("en", "de", "fi"),
        "max_sentences_per_lang": 1000,
    }
    data.update(overrides)
    return CorpusSource(**data)  # type: ignore[arg-type]


def _write_yaml(path: Path, payload: dict[str, object]) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_shipped_exclude_policy_validates() -> None:
    policy = load_exclude_policy(EXCLUDE_YAML)
    for fam in ("bantu", "niger-congo", "turkic", "dravidian", "austronesian"):
        assert policy.is_family_excluded(fam), f"Missing excluded family: {fam}"

    required_langs = (
        "swh",
        "swa",
        "swc",
        "sw",
        "tur",
        "tr",
        "tam",
        "ta",
        "ceb",
        "fil",
        "aze",
        "uzb",
        "kaz",
        "tel",
        "kan",
        "mal",
        "ind",
        "tgl",
        "zul",
        "xho",
        "kin",
        "lug",
        "nya",
    )
    for code in required_langs:
        assert policy.is_language_excluded(code), f"Missing excluded lang: {code}"

    for blocked in ("QED", "News-Commentary", "OpenSubtitles", "OSCAR", "CCMatrix", "FineWeb-2"):
        assert policy.is_corpus_blocked(blocked) is not None, f"Missing blocked corpus: {blocked}"


def test_shipped_profile_a_validates() -> None:
    profile = load_profile(PROFILE_A_YAML)
    assert profile.profile == "profile-a-cc0-ccby"
    assert profile.share_alike is False
    assert profile.default_languages == (
        "en",
        "de",
        "fi",
        "hu",
        "pl",
        "hr",
        "lt",
        "el",
        "es",
        "ro",
    )
    ids = {src.corpus_id for src in profile.sources}
    assert ids == {
        "europarl-v7",
        "tatoeba-mt",
        "global-voices",
        "project-gutenberg",
        "ud-finnish-ftb",
    }
    for src in profile.sources:
        assert src.share_alike is False
        assert not is_license_share_alike(src.license)
    assert sum(profile.normalized_weights().values()) == pytest.approx(1.0)


def test_shipped_profile_b_extends_profile_a() -> None:
    profile = load_profile(PROFILE_B_YAML)
    assert profile.profile == "profile-b-ccbysa"
    assert profile.share_alike is True
    assert "profile-a-cc0-ccby.yaml" in profile.extends
    ids = {src.corpus_id for src in profile.sources}
    expected_subset = {
        "europarl-v7",
        "tatoeba-mt",
        "global-voices",
        "project-gutenberg",
        "ud-finnish-ftb",
        "wikimedia-wikipedia",
        "wikimedia-wikisource",
        "wikimedia-wikiquote",
        "ud-icelandic-icepahc",
        "ud-finnish-tdt",
        "ud-romanian-rrt",
        "ud-croatian-set",
        "morphynet",
    }
    assert expected_subset.issubset(ids)
    morphynet = next(src for src in profile.sources if src.corpus_id == "morphynet")
    assert morphynet.opt_in is True
    assert morphynet.license == "CC-BY-SA-4.0"
    assert set(morphynet.languages) == {"en", "de", "fi", "hu", "pl", "es"}
    assert "tur" in morphynet.exclude_languages
    assert "tr" in morphynet.exclude_languages
    assert sum(profile.normalized_weights().values()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "lang",
    [
        "swh",
        "swa",
        "swc",
        "swh-KE",
        "sw",
        "sw_TZ",
        "tur",
        "tur-TR",
        "tr",
        "tam",
        "tam-IN",
        "ta",
        "ceb",
        "ceb-PH",
        "fil",
        "aze",
        "uzb",
        "kaz",
        "zul",
        "tgl",
    ],
)
def test_guardrail_rejects_excluded_languages(lang: str) -> None:
    policy = load_exclude_policy(EXCLUDE_YAML)
    src = _make_valid_source(languages=("en", lang))
    with pytest.raises(CorpusConfigError, match="excluded target language"):
        validate_source(src, policy, allow_share_alike=True)


@pytest.mark.parametrize(
    "family",
    ["bantu", "niger-congo", "turkic", "dravidian", "austronesian"],
)
def test_guardrail_rejects_excluded_families(family: str) -> None:
    policy = load_exclude_policy(EXCLUDE_YAML)
    src = _make_valid_source(families=(family,))
    with pytest.raises(CorpusConfigError, match="excluded language family"):
        validate_source(src, policy, allow_share_alike=True)


@pytest.mark.parametrize(
    "license_id",
    [
        "CC-BY-NC",
        "CC-BY-NC-4.0",
        "CC-BY-NC-SA",
        "CC-BY-NC-SA-4.0",
        "CC-BY-NC-ND-4.0",
        "CC-BY-ND-4.0",
        "research-only",
        "proprietary",
        "unknown",
        "all-rights-reserved",
    ],
)
def test_guardrail_rejects_blocked_licenses(license_id: str) -> None:
    policy = load_exclude_policy(EXCLUDE_YAML)
    ok, reason = is_license_allowed(license_id, policy, allow_share_alike=True)
    assert ok is False
    assert reason
    src = _make_valid_source(license=license_id)
    with pytest.raises(CorpusConfigError):
        validate_source(src, policy, allow_share_alike=True)


@pytest.mark.parametrize(
    "corpus_id,upstream",
    [
        ("OpenSubtitles", "Helsinki-NLP/open_subtitles"),
        ("benign-id", "Helsinki-NLP/open_subtitles"),
        ("benign-id", "Helsinki-NLP/opus_opensubtitles"),
        ("benign-id", "OpenSubtitles2018"),
        ("QED", "Helsinki-NLP/qed"),
        ("benign-id", "Helsinki-NLP/qed_amara"),
        ("News-Commentary", "Helsinki-NLP/news_commentary"),
        ("benign-id", "Helsinki-NLP/news_commentary_v16"),
        ("custom-id", "Helsinki-NLP/QED"),
        ("custom-id", "HuggingFaceFW/fineweb-2"),
        ("custom-id", "HuggingFaceFW/fineweb2"),
        (
            "custom-id",
            "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/main/data",
        ),
        ("my-oscar", "OSCAR"),
        ("benign-id", "oscar-corpus/OSCAR-2301"),
        ("ccmatrix-en", "CCMatrix"),
        ("benign-id", "allenai/ccmatrix-v2"),
        ("UD_Polish-PDB", "UniversalDependencies/UD_Polish-PDB"),
    ],
)
def test_guardrail_rejects_blocked_corpora(corpus_id: str, upstream: str) -> None:
    policy = load_exclude_policy(EXCLUDE_YAML)
    src = _make_valid_source(corpus_id=corpus_id, source=upstream)
    with pytest.raises(CorpusConfigError, match="blocked"):
        validate_source(src, policy, allow_share_alike=True)


def test_guardrail_scans_source_options_and_avoids_short_false_positives() -> None:
    policy = load_exclude_policy(EXCLUDE_YAML)
    blocked_opt = _make_valid_source(
        corpus_id="benign-ud",
        source="example/benign",
        options={
            "urls": {
                "pl": (
                    "https://raw.githubusercontent.com/UniversalDependencies/"
                    "UD_Polish-PDB/r2.15/pl_pdb-ud-train.conllu"
                )
            }
        },
    )
    with pytest.raises(CorpusConfigError, match="blocked option"):
        validate_source(blocked_opt, policy, allow_share_alike=True)

    # Short acronym QED must not falsely match unrelated words like "required".
    assert policy.is_corpus_blocked("example/required-reading") is None

    # Short 5-char rule "oscar" matches whole tokens/separators, not substrings.
    for blocked in ("oscar", "oscar-2301", "oscar_corpus", "oscar-corpus/OSCAR-2301"):
        assert policy.is_corpus_blocked(blocked) is not None, f"Should block: {blocked}"
    for benign in (
        "example/madagascar-news",
        "example/lascars-corpus",
        "example/oscarwilde-works",
        "example/bioscar-notes",
        "example/oscars-2024",
    ):
        assert policy.is_corpus_blocked(benign) is None, f"False positive: {benign}"


def test_guardrail_rejects_share_alike_in_profile_a() -> None:
    policy = load_exclude_policy(EXCLUDE_YAML)
    sa_src = _make_valid_source(license="CC-BY-SA-4.0", share_alike=True)
    with pytest.raises(CorpusConfigError, match="ShareAlike"):
        validate_source(sa_src, policy, allow_share_alike=False)

    mislabeled_src = _make_valid_source(license="CC-BY-SA-4.0", share_alike=False)
    with pytest.raises(CorpusConfigError, match="cannot be false"):
        validate_source(mislabeled_src, policy, allow_share_alike=True)


def test_guardrail_rejects_non_sa_extending_sa_profile(tmp_path: Path) -> None:
    parent = _write_yaml(
        tmp_path / "parent.yaml",
        {
            "profile": "parent-sa",
            "share_alike": True,
            "exclude_file": str(EXCLUDE_YAML),
            "default_languages": ["en"],
            "sources": {
                "wiki-test": {
                    "handler": "wikipedia",
                    "source": "wikimedia/wikipedia",
                    "revision": "20231101",
                    "domain": "encyclopedic",
                    "license": "CC-BY-SA-3.0",
                    "share_alike": True,
                    "weight": 1.0,
                    "languages": ["en"],
                    "max_sentences_per_lang": 100,
                }
            },
        },
    )
    child = _write_yaml(
        tmp_path / "child.yaml",
        {
            "profile": "child-non-sa",
            "extends": parent.name,
            "share_alike": False,
            "default_languages": ["en"],
            "sources": {},
        },
    )
    with pytest.raises(CorpusConfigError, match="ShareAlike"):
        load_profile(child)


def test_dry_run_manifest_is_deterministic(tmp_path: Path) -> None:
    profile = load_profile(PROFILE_A_YAML)
    fixed_ts = "2026-01-01T00:00:00Z"

    run1 = fetch_profile(
        profile,
        FetchOptions(
            output_dir=tmp_path / "out1",
            manifest_dir=tmp_path / "m1",
            seed=42,
            dry_run=True,
            created_utc=fixed_ts,
        ),
    )
    run2 = fetch_profile(
        profile,
        FetchOptions(
            output_dir=tmp_path / "out2",
            manifest_dir=tmp_path / "m2",
            seed=42,
            dry_run=True,
            created_utc=fixed_ts,
        ),
    )

    assert len(run1) == len(run2) == 5
    assert not (tmp_path / "out1").exists()
    for r1, r2 in zip(run1, run2, strict=True):
        raw1 = r1.manifest_path.read_text(encoding="utf-8")
        raw2 = r2.manifest_path.read_text(encoding="utf-8")
        assert raw1 == raw2
        parsed = json.loads(raw1)
        for key in (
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
        ):
            assert key in parsed
        assert parsed["dry_run"] is True
        assert parsed["share_alike"] is False
        assert len(parsed["sha256"]) == 64


def test_local_fixture_fetch_and_sha256_verification(tmp_path: Path) -> None:
    fixtures = tmp_path / "fixtures"
    europarl_dir = fixtures / "europarl-v7"
    europarl_dir.mkdir(parents=True)
    (europarl_dir / "en.txt").write_text(
        "\n".join(
            [
                "  Hello   world.  ",
                "Hello world.",
                "Parliament opens today.",
                "",
                "The budget proposal passed.\x00",
                "Members voted unanimously.",
                "Additional sentence one.",
                "Additional sentence two.",
                "Additional sentence three.",
                "Additional sentence four.",
                "Additional sentence five.",
                "Additional sentence six.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (europarl_dir / "fi.txt").write_text(
        "\n".join(
            [
                "Hyvaa huomenta.",
                "Parlamentti avaa istunnon.",
                "Hyvaa huomenta.",
                "Esitys hyvaksyttiin.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    ud_dir = fixtures / "ud-finnish-ftb"
    ud_dir.mkdir(parents=True)
    (ud_dir / "fi.conllu").write_text(
        "\n".join(
            [
                "# sent_id = 1",
                "# text = Koira juoksee.",
                "1\tKoira\tkoira\tNOUN\t_\t_\t2\tnsubj\t_\t_",
                "2\tjuoksee\tjuosta\tVERB\t_\t_\t0\troot\t_\t_",
                "",
                "# sent_id = 2",
                "# text = Kissa nukkuu.",
                "1\tKissa\tkissa\tNOUN\t_\t_\t2\tnsubj\t_\t_",
                "2\tnukkuu\tnukkua\tVERB\t_\t_\t0\troot\t_\t_",
                "",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    profile = load_profile(PROFILE_A_YAML)
    out_dir = tmp_path / "data"
    manifest_dir = tmp_path / "manifests"

    results = fetch_profile(
        profile,
        FetchOptions(
            output_dir=out_dir,
            manifest_dir=manifest_dir,
            seed=7,
            sources=("europarl-v7", "ud-finnish-ftb"),
            languages=("en", "fi"),
            max_sentences_per_lang=8,
            local_fixtures_dir=fixtures,
            created_utc="2026-01-01T00:00:00Z",
        ),
    )
    by_id = {res.corpus_id: res for res in results}
    assert set(by_id) == {"europarl-v7", "ud-finnish-ftb"}

    ep = by_id["europarl-v7"]
    assert ep.output_path is not None
    assert ep.manifest.sentence_counts == {"en": 8, "fi": 3}
    assert sum(ep.manifest.split_counts["en"].values()) == 8
    assert sum(ep.manifest.split_counts["fi"].values()) == 3
    assert verify_manifest(ep.manifest_path, ep.output_path) is True
    assert read_manifest(ep.manifest_path) == ep.manifest

    # Tampering with an output file must fail SHA-256 verification.
    train_file = ep.output_path / "en" / "train.txt"
    original = train_file.read_text(encoding="utf-8")
    train_file.write_text(original + "tampered\n", encoding="utf-8")
    assert verify_manifest(ep.manifest_path, ep.output_path) is False
    assert compute_file_sha256(train_file) != compute_dir_sha256(ep.output_path)

    ud = by_id["ud-finnish-ftb"]
    assert ud.output_path is not None
    assert ud.manifest.sentence_counts == {"fi": 2}
    assert verify_manifest(ud.manifest_path, ud.output_path) is True


def test_morphynet_fixture_filters_turkish(tmp_path: Path) -> None:
    fixtures = tmp_path / "fixtures"
    mn_dir = fixtures / "morphynet"
    mn_dir.mkdir(parents=True)
    (mn_dir / "en.tsv").write_text("walk\twalked\tV;PST\nrun\tran\tV;PST\n", encoding="utf-8")
    (mn_dir / "tur.tsv").write_text("ev\tevler\tN;PL\n", encoding="utf-8")

    profile = load_profile(PROFILE_B_YAML)
    with pytest.raises(CorpusConfigError, match="excluded"):
        fetch_profile(
            profile,
            FetchOptions(
                output_dir=tmp_path / "data",
                manifest_dir=tmp_path / "manifests",
                sources=("morphynet",),
                languages=("en", "tur"),
                local_fixtures_dir=fixtures,
            ),
        )

    results = fetch_profile(
        profile,
        FetchOptions(
            output_dir=tmp_path / "data2",
            manifest_dir=tmp_path / "manifests2",
            sources=("morphynet",),
            languages=("en",),
            local_fixtures_dir=fixtures,
        ),
    )
    assert len(results) == 1
    assert results[0].manifest.sentence_counts == {"en": 2}


def test_normalization_dedup_sample_and_split() -> None:
    assert normalize_text("  cafe\u0301\t  world\x07\n") == "caf\u00e9 world"
    assert deduplicate_lines(["a", " a ", "", "b", "a"]) == ["a", "b"]
    items = [f"s{i}" for i in range(50)]
    assert deterministic_sample(items, 10, seed=42) == deterministic_sample(items, 10, seed=42)
    assert len(deterministic_sample(items, 10, seed=42)) == 10
    split_a = deterministic_split(items, val_ratio=0.1, test_ratio=0.1, seed=99)
    split_b = deterministic_split(items, val_ratio=0.1, test_ratio=0.1, seed=99)
    assert split_a == split_b
    assert len(split_a["train"]) == 40
    assert len(split_a["val"]) == 5
    assert len(split_a["test"]) == 5
    assert set(split_a["train"]) | set(split_a["val"]) | set(split_a["test"]) == set(items)


def test_cli_validate_and_fetch_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(REPO_ROOT)

    assert cli.main(["corpus", "validate"]) == 0
    assert "OK:" in capsys.readouterr().out

    assert cli.main(["corpus", "validate", "--exclude", str(EXCLUDE_YAML)]) == 0
    assert "families" in capsys.readouterr().out

    bad_yaml = _write_yaml(
        tmp_path / "bad.yaml",
        {
            "profile": "bad-profile",
            "share_alike": False,
            "exclude_file": str(EXCLUDE_YAML),
            "default_languages": ["en", "swh"],
            "sources": {},
        },
    )
    assert cli.main(["corpus", "validate", "--config", str(bad_yaml)]) == 2
    assert "ERROR:" in capsys.readouterr().err

    assert (
        cli.main(
            [
                "corpus",
                "fetch",
                "--config",
                str(PROFILE_A_YAML),
                "--validate-only",
            ]
        )
        == 0
    )
    assert "profile-a-cc0-ccby" in capsys.readouterr().out

    dry_manifests = tmp_path / "dry-manifests"
    assert (
        cli.main(
            [
                "corpus",
                "fetch",
                "--config",
                str(PROFILE_A_YAML),
                "--seed",
                "42",
                "--dry-run",
                "--manifest-dir",
                str(dry_manifests),
            ]
        )
        == 0
    )
    assert (dry_manifests / "europarl-v7.json").is_file()

    assert (
        cli.main(
            [
                "corpus",
                "fetch",
                "--config",
                str(PROFILE_A_YAML),
                "--languages",
                "swh",
                "--dry-run",
                "--manifest-dir",
                str(tmp_path / "blocked-manifests"),
            ]
        )
        == 2
    )
    assert "excluded" in capsys.readouterr().err

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "fetch_corpus.py"),
            "--config",
            str(PROFILE_A_YAML),
            "--validate-only",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        env=dict(os.environ),
    )
    assert proc.returncode == 0
    assert "OK:" in proc.stdout

    # Profile B skips opt-in sources by default and prints SKIP message.
    b_manifests = tmp_path / "b-dry"
    assert (
        cli.main(
            [
                "corpus",
                "fetch",
                "--config",
                str(PROFILE_B_YAML),
                "--dry-run",
                "--manifest-dir",
                str(b_manifests),
            ]
        )
        == 0
    )
    b_out = capsys.readouterr().out
    assert "SKIP [opt-in]: morphynet" in b_out
    assert not (b_manifests / "morphynet.json").exists()

    # Passing --include-opt-in includes MorphyNet.
    b_opt_manifests = tmp_path / "b-opt-dry"
    assert (
        cli.main(
            [
                "corpus",
                "fetch",
                "--config",
                str(PROFILE_B_YAML),
                "--dry-run",
                "--include-opt-in",
                "--manifest-dir",
                str(b_opt_manifests),
            ]
        )
        == 0
    )
    assert (b_opt_manifests / "morphynet.json").is_file()

    # Non-positive --max-sentences-per-lang must fail with exit code 2.
    assert (
        cli.main(
            [
                "corpus",
                "fetch",
                "--config",
                str(PROFILE_A_YAML),
                "--dry-run",
                "--max-sentences-per-lang",
                "0",
                "--manifest-dir",
                str(tmp_path / "bad-cap"),
            ]
        )
        == 2
    )
    assert "max_sentences_per_lang" in capsys.readouterr().err


def test_unknown_handler_and_invalid_weights() -> None:
    policy = load_exclude_policy(EXCLUDE_YAML)
    assert isinstance(policy, ExcludePolicy)
    with pytest.raises(CorpusConfigError, match="unknown handler"):
        validate_source(_make_valid_source(handler="nonexistent"), policy, allow_share_alike=True)
    for bad_weight in (0.0, -1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(CorpusConfigError, match="weight"):
            validate_source(
                _make_valid_source(weight=bad_weight),
                policy,
                allow_share_alike=True,
            )
    with pytest.raises(CorpusConfigError, match="max_sentences_per_lang"):
        validate_source(
            _make_valid_source(max_sentences_per_lang=0),
            policy,
            allow_share_alike=True,
        )


def test_opt_in_skipped_by_default_and_policy_union(tmp_path: Path) -> None:
    profile_b = load_profile(PROFILE_B_YAML)
    default_res = fetch_profile(
        profile_b,
        FetchOptions(
            output_dir=tmp_path / "out",
            manifest_dir=tmp_path / "m-default",
            dry_run=True,
        ),
    )
    assert "morphynet" not in {r.corpus_id for r in default_res}

    explicit_res = fetch_profile(
        profile_b,
        FetchOptions(
            output_dir=tmp_path / "out",
            manifest_dir=tmp_path / "m-explicit",
            sources=("morphynet",),
            dry_run=True,
        ),
    )
    assert [r.corpus_id for r in explicit_res] == ["morphynet"]

    # Union of parent and child exclude_file policies (plus multi-parent extends).
    p1_exc = _write_yaml(
        tmp_path / "exc1.yaml",
        {
            "excluded_families": {"bantu": ["swh"]},
            "blocked_licenses": ["CC-BY-NC"],
            "blocked_corpus_ids": ["QED"],
        },
    )
    p2_exc = _write_yaml(
        tmp_path / "exc2.yaml",
        {
            "excluded_families": {"turkic": ["tur"]},
            "blocked_licenses": ["proprietary"],
            "blocked_corpus_ids": ["OSCAR"],
        },
    )
    c_exc = _write_yaml(
        tmp_path / "exc_child.yaml",
        {
            "excluded_families": {"dravidian": ["tam"]},
            "blocked_licenses": ["research-only"],
            "blocked_corpus_ids": ["CCMatrix"],
        },
    )
    p1 = _write_yaml(
        tmp_path / "p1.yaml",
        {
            "profile": "p1",
            "share_alike": False,
            "exclude_file": p1_exc.name,
            "default_languages": ["en"],
            "sources": {
                "s1": {
                    "handler": "europarl",
                    "source": "example/s1",
                    "revision": "main",
                    "domain": "formal",
                    "license": "CC0-1.0",
                    "share_alike": False,
                    "weight": 1.0,
                    "languages": ["en"],
                    "max_sentences_per_lang": 10,
                }
            },
        },
    )
    p2 = _write_yaml(
        tmp_path / "p2.yaml",
        {
            "profile": "p2",
            "share_alike": False,
            "exclude_file": p2_exc.name,
            "default_languages": ["en"],
            "sources": {},
        },
    )
    child = _write_yaml(
        tmp_path / "child_union.yaml",
        {
            "profile": "child-union",
            "extends": [p1.name, p2.name],
            "share_alike": False,
            "exclude_file": c_exc.name,
            "default_languages": ["en"],
            "sources": {},
        },
    )
    merged = load_profile(child)
    assert merged.exclude_policy.is_language_excluded("swh")
    assert merged.exclude_policy.is_language_excluded("tur")
    assert merged.exclude_policy.is_language_excluded("tam")
    assert merged.exclude_policy.is_corpus_blocked("QED") is not None
    assert merged.exclude_policy.is_corpus_blocked("OSCAR") is not None
    assert merged.exclude_policy.is_corpus_blocked("CCMatrix") is not None


def test_refetch_cleans_stale_language_files(tmp_path: Path) -> None:
    fixtures = tmp_path / "fixtures"
    ep_dir = fixtures / "europarl-v7"
    ep_dir.mkdir(parents=True)
    (ep_dir / "en.txt").write_text("English one.\nEnglish two.\n", encoding="utf-8")
    (ep_dir / "fi.txt").write_text("Finnish one.\nFinnish two.\n", encoding="utf-8")

    profile = load_profile(PROFILE_A_YAML)
    out_dir = tmp_path / "data"
    manifest_dir = tmp_path / "manifests"

    fetch_profile(
        profile,
        FetchOptions(
            output_dir=out_dir,
            manifest_dir=manifest_dir,
            sources=("europarl-v7",),
            languages=("en", "fi"),
            local_fixtures_dir=fixtures,
            created_utc="2026-01-01T00:00:00Z",
        ),
    )
    assert (out_dir / "europarl-v7" / "fi").is_dir()

    narrow = fetch_profile(
        profile,
        FetchOptions(
            output_dir=out_dir,
            manifest_dir=manifest_dir,
            sources=("europarl-v7",),
            languages=("en",),
            local_fixtures_dir=fixtures,
            created_utc="2026-01-01T00:00:00Z",
        ),
    )
    assert not (out_dir / "europarl-v7" / "fi").exists()
    assert verify_manifest(narrow[0].manifest_path, out_dir / "europarl-v7") is True


def test_mocked_remote_handlers_and_oversampling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, object, object]] = []

    def fake_load_dataset(
        source: str,
        name: str | None = None,
        split: str | None = None,
        **_: object,
    ) -> list[dict[str, object]]:
        calls.append((source, name, split))
        if source == "Helsinki-NLP/tatoeba_mt" and split == "train":
            raise ValueError("no train split")
        if source == "Helsinki-NLP/tatoeba_mt":
            assert name is not None
            return [
                {"sourceString": f"src-{i}", "targetString": f"tgt-{i}"}
                for i in range(40)
            ]
        lang_key = "en"
        if name and "-" in name:
            parts = name.split("-")
            lang_key = parts[0] if parts[0] != "en" else parts[1]
        return [
            {"translation": {lang_key: f"sentence-{i // 2}"}, "text": f"wiki-{i}"}
            for i in range(40)
        ]

    fake_datasets = types.SimpleNamespace(load_dataset=fake_load_dataset)
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

    # Sorted pairs for Europarl & Global Voices.
    ep_src = _make_valid_source(corpus_id="ep", source="Helsinki-NLP/europarl")
    list(fetch_mod._fetch_europarl(ep_src, "de", 5, None))
    list(fetch_mod._fetch_europarl(ep_src, "el", 5, None))
    list(fetch_mod._fetch_europarl(ep_src, "fi", 5, None))
    assert calls[:3] == [
        ("Helsinki-NLP/europarl", "de-en", "train"),
        ("Helsinki-NLP/europarl", "el-en", "train"),
        ("Helsinki-NLP/europarl", "en-fi", "train"),
    ]

    # Tatoeba uses ISO-639-3 sorted pairs, falls back to validation, picks correct side.
    tat_src = _make_valid_source(
        corpus_id="tat",
        handler="tatoeba",
        source="Helsinki-NLP/tatoeba_mt",
    )
    de_rows = list(fetch_mod._fetch_tatoeba(tat_src, "de", 3, None))
    fi_rows = list(fetch_mod._fetch_tatoeba(tat_src, "fi", 3, None))
    assert de_rows == ["src-0", "src-1", "src-2"]
    assert fi_rows == ["tgt-0", "tgt-1", "tgt-2"]
    assert ("Helsinki-NLP/tatoeba_mt", "deu-eng", "validation") in calls
    assert ("Helsinki-NLP/tatoeba_mt", "eng-fin", "validation") in calls

    # Oversampling lets deterministic_sample pick distinct subsets per seed.
    profile_a = load_profile(PROFILE_A_YAML)
    r_seed1 = fetch_profile(
        profile_a,
        FetchOptions(
            output_dir=tmp_path / "ov1",
            manifest_dir=tmp_path / "ovm1",
            sources=("europarl-v7",),
            languages=("fi",),
            max_sentences_per_lang=6,
            oversample_factor=5,
            seed=1,
            created_utc="2026-01-01T00:00:00Z",
        ),
    )
    r_seed2 = fetch_profile(
        profile_a,
        FetchOptions(
            output_dir=tmp_path / "ov2",
            manifest_dir=tmp_path / "ovm2",
            sources=("europarl-v7",),
            languages=("fi",),
            max_sentences_per_lang=6,
            oversample_factor=5,
            seed=2,
            created_utc="2026-01-01T00:00:00Z",
        ),
    )
    assert r_seed1[0].manifest.sentence_counts == {"fi": 6}
    assert r_seed2[0].manifest.sentence_counts == {"fi": 6}
    assert r_seed1[0].manifest.sha256 != r_seed2[0].manifest.sha256

    # Mocked HTTP handlers: UD CoNLL-U real filenames, MorphyNet ISO-639-3 subsets, Gutenberg.
    fetched_urls: list[str] = []

    def fake_http_get_lines(url: str) -> list[str]:
        fetched_urls.append(url)
        if url.endswith(".conllu"):
            return ["# text = Test sentence.", "1\tTest\ttest\tNOUN\t_\t_\t0\troot\t_\t_"]
        if "gutendex.com" in url:
            return [
                json.dumps(
                    {
                        "results": [
                            {
                                "formats": {
                                    "text/plain; charset=utf-8": (
                                        "https://www.gutenberg.org/test.txt"
                                    )
                                }
                            }
                        ]
                    }
                )
            ]
        if url.endswith("test.txt"):
            return ["Chapter One", "It was a bright day."]
        return ["walk\twalked\tV;PST"]

    monkeypatch.setattr(fetch_mod, "_http_get_lines", fake_http_get_lines)

    profile_b = load_profile(PROFILE_B_YAML)
    ud_expected = {
        "ud-finnish-ftb": ("fi", "fi_ftb-ud-train.conllu"),
        "ud-icelandic-icepahc": ("is", "is_icepahc-ud-train.conllu"),
        "ud-finnish-tdt": ("fi", "fi_tdt-ud-train.conllu"),
        "ud-romanian-rrt": ("ro", "ro_rrt-ud-train.conllu"),
        "ud-croatian-set": ("hr", "hr_set-ud-train.conllu"),
    }
    for cid, (lang, filename) in ud_expected.items():
        src = next(s for s in profile_b.sources if s.corpus_id == cid)
        rows = list(fetch_mod._fetch_ud_conllu(src, lang, 5, None))
        assert rows == ["Test sentence."]
        assert any(u.endswith(f"/{filename}") for u in fetched_urls)

    # UD source without filename/URL fails loudly instead of guessing.
    with pytest.raises(CorpusConfigError, match="options.files"):
        fetch_mod._resolve_ud_conllu_url(
            _make_valid_source(corpus_id="bad-ud", handler="ud_conllu"),
            "fi",
        )

    # Gutenberg catalog resolution works when options.urls is omitted.
    gut_src = next(s for s in profile_a.sources if s.corpus_id == "project-gutenberg")
    gut_rows = list(fetch_mod._fetch_gutenberg(gut_src, "en", 10, None))
    assert gut_rows == ["Chapter One", "It was a bright day."]

    # MorphyNet uses ISO-639-3 codes and fetches both inflectional and derivational TSVs.
    mn_src = next(s for s in profile_b.sources if s.corpus_id == "morphynet")
    fetched_urls.clear()
    mn_rows = list(fetch_mod._fetch_morphynet(mn_src, "en", 10, None))
    assert len(mn_rows) == 2
    assert any(u.endswith("/eng/eng.inflectional.v1.tsv") for u in fetched_urls)
    assert any(u.endswith("/eng/eng.derivational.v1.tsv") for u in fetched_urls)
    with pytest.raises(CorpusConfigError, match="excluded"):
        fetch_mod._fetch_morphynet(mn_src, "tur-TR", 10, None)


def test_p3_license_and_scheme_and_manifest_strictness(tmp_path: Path) -> None:
    policy = load_exclude_policy(EXCLUDE_YAML)
    assert is_license_allowed("CC-BY-SA-3.0 and GFDL", policy, allow_share_alike=True) == (
        True,
        "ok",
    )
    assert is_license_allowed("CC-BY-SA-3.0 + GFDL", policy, allow_share_alike=True) == (
        True,
        "ok",
    )

    with pytest.raises(ValueError, match="unsupported scheme"):
        fetch_mod._http_get_lines("file:///etc/passwd")

    bad_data = {
        "corpus_id": "x",
        "profile": "p",
        "source": "s",
        "revision": "main",
        "license": "CC0-1.0",
        "share_alike": "false",
        "languages": ["en"],
        "excluded_families": ["bantu"],
        "sentence_counts": {"en": 1},
        "sha256": "0" * 64,
        "seed": 42,
        "command": "cmd",
        "created_utc": "2026-01-01T00:00:00Z",
    }
    with pytest.raises(ValueError, match="must be a boolean"):
        CorpusManifest.from_dict(bad_data)

    # Plan hash reacts to split ratios, options, and exclude_languages.
    profile = load_profile(PROFILE_A_YAML)
    src = profile.sources[0]
    base_opts = FetchOptions(output_dir=tmp_path / "o", manifest_dir=tmp_path / "m")
    ratio_opts = FetchOptions(
        output_dir=tmp_path / "o",
        manifest_dir=tmp_path / "m",
        val_ratio=0.1,
    )
    h1 = fetch_mod._plan_sha256(profile, src, ("en",), base_opts, 100)
    h2 = fetch_mod._plan_sha256(profile, src, ("en",), ratio_opts, 100)
    assert h1 != h2


def test_morphynet_splits_budget_across_subsets(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_http_get_lines(url: str) -> list[str]:
        if ".inflectional." in url:
            return [f"lemma{i}\tform{i}\tN;PL" for i in range(20)]
        if ".derivational." in url:
            return [f"base{i}\tderived{i}\tN;DER" for i in range(20)]
        return []

    monkeypatch.setattr(fetch_mod, "_http_get_lines", fake_http_get_lines)
    profile_b = load_profile(PROFILE_B_YAML)
    mn_src = next(s for s in profile_b.sources if s.corpus_id == "morphynet")

    rows = list(fetch_mod._fetch_morphynet(mn_src, "en", 10, None))
    assert len(rows) == 10
    inf_rows = [r for r in rows if "\tN;PL" in r]
    der_rows = [r for r in rows if "\tN;DER" in r]
    assert len(inf_rows) == 5
    assert len(der_rows) == 5

    # When one subset is smaller than half the cap, remaining budget goes to the other.
    def fake_unbalanced(url: str) -> list[str]:
        if ".inflectional." in url:
            return [f"lemma{i}\tform{i}\tN;PL" for i in range(20)]
        if ".derivational." in url:
            return [f"base{i}\tderived{i}\tN;DER" for i in range(2)]
        return []

    monkeypatch.setattr(fetch_mod, "_http_get_lines", fake_unbalanced)
    rows_unbalanced = list(fetch_mod._fetch_morphynet(mn_src, "en", 10, None))
    assert len(rows_unbalanced) == 10
    assert sum(1 for r in rows_unbalanced if "\tN;DER" in r) == 2
    assert sum(1 for r in rows_unbalanced if "\tN;PL" in r) == 8


def test_gutenberg_pagination_and_boilerplate_stripping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages_requested: list[str] = []

    def fake_http_get_lines(url: str) -> list[str]:
        if "gutendex.com/books/" in url:
            pages_requested.append(url)
            if "page=2" in url:
                return [
                    json.dumps(
                        {
                            "next": None,
                            "results": [
                                {
                                    "formats": {
                                        "text/plain; charset=utf-8": (
                                            "https://www.gutenberg.org/book2.txt"
                                        )
                                    }
                                }
                            ],
                        }
                    )
                ]
            return [
                json.dumps(
                    {
                        "next": "https://gutendex.com/books/?languages=en&copyright=false&page=2",
                        "results": [
                            {
                                "formats": {
                                    "text/plain; charset=utf-8": (
                                        "https://www.gutenberg.org/book1.txt"
                                    )
                                }
                            }
                        ],
                    }
                )
            ]
        if url.endswith("book1.txt"):
            return [
                "The Project Gutenberg eBook of Book One",
                "Release date: January 1, 2000",
                "*** START OF THE PROJECT GUTENBERG EBOOK BOOK ONE ***",
                "First line of book one.",
                "*** END OF THE PROJECT GUTENBERG EBOOK BOOK ONE ***",
                "Full license text for book one.",
            ]
        if url.endswith("book2.txt"):
            return [
                "Header for book two",
                "*** START OF THIS PROJECT GUTENBERG EBOOK BOOK TWO ***",
                "First line of book two.",
                "Second line of book two.",
                "*** END OF THIS PROJECT GUTENBERG EBOOK BOOK TWO ***",
                "Footer for book two.",
            ]
        return []

    monkeypatch.setattr(fetch_mod, "_http_get_lines", fake_http_get_lines)
    profile_a = load_profile(PROFILE_A_YAML)
    gut_src = next(s for s in profile_a.sources if s.corpus_id == "project-gutenberg")

    rows = list(fetch_mod._fetch_gutenberg(gut_src, "en", 10, None))
    assert len(pages_requested) == 2
    assert rows == [
        "First line of book one.",
        "First line of book two.",
        "Second line of book two.",
    ]

    # Cyclic or endless pagination stops at the page cap.
    seen_pages = 0

    def fake_endless(url: str) -> list[str]:
        nonlocal seen_pages
        if "gutendex.com/books/" in url:
            seen_pages += 1
            return [
                json.dumps(
                    {
                        "next": (
                            "https://gutendex.com/books/"
                            f"?languages=en&copyright=false&page={seen_pages + 1}"
                        ),
                        "results": [
                            {
                                "formats": {
                                    "text/plain": f"https://www.gutenberg.org/b{seen_pages}.txt"
                                }
                            }
                        ],
                    }
                )
            ]
        return []

    monkeypatch.setattr(fetch_mod, "_http_get_lines", fake_endless)
    urls = fetch_mod._gutenberg_urls_from_catalog("https://gutendex.com/books/", "en")
    assert seen_pages == fetch_mod._MAX_GUTENDEX_PAGES
    assert len(urls) == fetch_mod._MAX_GUTENDEX_PAGES


def test_subtag_languages_normalize_consistently_in_manifest(tmp_path: Path) -> None:
    fixtures = tmp_path / "fixtures"
    ep_dir = fixtures / "europarl-v7"
    ep_dir.mkdir(parents=True)
    (ep_dir / "en.txt").write_text("One.\nTwo.\nThree.\n", encoding="utf-8")
    (ep_dir / "fi.txt").write_text("Yksi.\nKaksi.\n", encoding="utf-8")

    profile = load_profile(PROFILE_A_YAML)
    results = fetch_profile(
        profile,
        FetchOptions(
            output_dir=tmp_path / "data",
            manifest_dir=tmp_path / "manifests",
            sources=("europarl-v7",),
            languages=("en-US", "en_GB", "fi-FI"),
            local_fixtures_dir=fixtures,
            created_utc="2026-01-01T00:00:00Z",
        ),
    )
    assert len(results) == 1
    manifest = results[0].manifest
    assert manifest.languages == ["en", "fi"]
    assert manifest.sentence_counts == {"en": 3, "fi": 2}
    assert set(manifest.split_counts) == {"en", "fi"}
    assert results[0].output_path is not None
    assert (results[0].output_path / "en").is_dir()
    assert (results[0].output_path / "fi").is_dir()
    assert not (results[0].output_path / "en-us").exists()
    assert not (results[0].output_path / "fi-fi").exists()
    assert verify_manifest(results[0].manifest_path, results[0].output_path) is True

    # Excluded subtags are still rejected.
    with pytest.raises(CorpusConfigError, match="excluded"):
        fetch_profile(
            profile,
            FetchOptions(
                output_dir=tmp_path / "data2",
                manifest_dir=tmp_path / "manifests2",
                sources=("europarl-v7",),
                languages=("swh-KE",),
                dry_run=True,
            ),
        )
