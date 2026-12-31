"""Unit tests for the declarative corpus registry, manifest schema, and fetcher."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from pangloss_transformer import cli
from pangloss_transformer.corpus import (
    CorpusConfigError,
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
        "sw",
        "tur",
        "tr",
        "tam",
        "ta",
        "ceb",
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
    assert "tur" in morphynet.exclude_languages
    assert "tr" in morphynet.exclude_languages
    assert sum(profile.normalized_weights().values()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "lang",
    ["swh", "sw", "tur", "tr", "tam", "ta", "ceb", "aze", "uzb", "kaz", "zul", "tgl"],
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
        ("QED", "Helsinki-NLP/qed"),
        ("News-Commentary", "Helsinki-NLP/news_commentary"),
        ("custom-id", "Helsinki-NLP/QED"),
        ("custom-id", "HuggingFaceFW/fineweb-2"),
        ("my-oscar", "OSCAR"),
        ("ccmatrix-en", "CCMatrix"),
        ("UD_Polish-PDB", "UniversalDependencies/UD_Polish-PDB"),
    ],
)
def test_guardrail_rejects_blocked_corpora(corpus_id: str, upstream: str) -> None:
    policy = load_exclude_policy(EXCLUDE_YAML)
    src = _make_valid_source(corpus_id=corpus_id, source=upstream)
    with pytest.raises(CorpusConfigError, match="blocked"):
        validate_source(src, policy, allow_share_alike=True)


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
        env={"PYTHONPATH": str(REPO_ROOT / "src")},
    )
    assert proc.returncode == 0
    assert "OK:" in proc.stdout


def test_unknown_handler_and_invalid_weights() -> None:
    policy = load_exclude_policy(EXCLUDE_YAML)
    assert isinstance(policy, ExcludePolicy)
    with pytest.raises(CorpusConfigError, match="unknown handler"):
        validate_source(_make_valid_source(handler="nonexistent"), policy, allow_share_alike=True)
    with pytest.raises(CorpusConfigError, match="weight"):
        validate_source(_make_valid_source(weight=0.0), policy, allow_share_alike=True)
    with pytest.raises(CorpusConfigError, match="max_sentences_per_lang"):
        validate_source(
            _make_valid_source(max_sentences_per_lang=0),
            policy,
            allow_share_alike=True,
        )
