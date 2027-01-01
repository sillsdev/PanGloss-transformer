"""Unit tests for the programmatic spaCy model license gate."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import pytest

from pangloss_transformer.fast_parse import pipeline as fp_pipeline
from pangloss_transformer.fast_parse.spacy_license import (
    check_spacy_license,
    normalize_license_profile,
)


@pytest.mark.parametrize(
    ("meta", "expected"),
    [
        ({"name": "en_core_web_sm", "license": "MIT"}, "MIT"),
        ({"name": "sl_core_news_sm", "license": "  mit  "}, "MIT"),
        ({"name": "xx_apache", "license": "Apache-2.0"}, "Apache-2.0"),
        ({"name": "xx_bsd2", "license": "BSD-2-Clause"}, "BSD-2-Clause"),
        ({"name": "xx_bsd3", "license": "BSD-3-Clause"}, "BSD-3-Clause"),
        ({"name": "xx_cc0", "license": "CC0-1.0"}, "CC0-1.0"),
        ({"name": "xx_ccby3", "license": "CC BY 3.0"}, "CC-BY-3.0"),
        ({"name": "xx_ccby4", "license": "CC-BY-4.0"}, "CC-BY-4.0"),
        ({"name": "xx_pd", "license": "  Public   Domain "}, "Public Domain"),
    ],
)
def test_profile_a_and_b_allow_permissive_licenses(
    meta: dict[str, str],
    expected: str,
) -> None:
    assert check_spacy_license(meta, profile="A") == expected
    assert check_spacy_license(meta, profile="b") == expected


@pytest.mark.parametrize(
    ("license_str", "expected"),
    [
        ("CC-BY-SA-3.0", "CC-BY-SA-3.0"),
        ("CC BY-SA 3.0", "CC-BY-SA-3.0"),
        ("cc_by_sa_4.0", "CC-BY-SA-4.0"),
        ("CC-BY-SA-4.0", "CC-BY-SA-4.0"),
    ],
)
def test_cc_by_sa_rejected_in_profile_a_allowed_in_profile_b(
    license_str: str,
    expected: str,
) -> None:
    meta = {"name": "xx_sa_sm", "license": license_str}
    with pytest.raises(ValueError, match="Profile A"):
        check_spacy_license(meta, profile="A")
    assert check_spacy_license(meta, profile="B") == expected


@pytest.mark.parametrize(
    "meta",
    [
        {"name": "ru_core_news_sm", "license": "CC BY-NC-SA 3.0"},
        {"name": "ru_core_news_sm", "license": "CC-BY-NC-SA-3.0"},
        {"name": "xx_nc", "license": "CC-BY-NC-4.0"},
        {"name": "xx_nd", "license": "CC-BY-ND-4.0"},
        {"name": "xx_gpl", "license": "GPL-3.0"},
        {"name": "xx_gplv2", "license": "GPLv2"},
        {"name": "xx_agpl", "license": "AGPL-3.0"},
        {"name": "xx_lgpl", "license": "LGPL-2.1"},
        {"name": "xx_sa_old", "license": "CC-BY-SA-2.0"},
    ],
)
def test_blocked_and_restricted_licenses_rejected_in_both_profiles(
    meta: dict[str, str],
) -> None:
    with pytest.raises(ValueError):
        check_spacy_license(meta, profile="A")
    with pytest.raises(ValueError):
        check_spacy_license(meta, profile="B")


@pytest.mark.parametrize(
    "meta",
    [
        {"name": "xx_empty", "license": ""},
        {"name": "xx_ws", "license": "   "},
        {"name": "xx_missing"},
        {"name": "xx_none", "license": None},
        {"name": "xx_unknown", "license": "Custom-Proprietary-1.0"},
        {"name": "xx_unknown_word", "license": "unknown"},
    ],
)
def test_empty_missing_and_unknown_licenses_rejected(meta: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        check_spacy_license(meta, profile="A")
    with pytest.raises(ValueError):
        check_spacy_license(meta, profile="B")


def test_invalid_profile_rejected() -> None:
    assert normalize_license_profile("a") == "A"
    assert normalize_license_profile(" B ") == "B"
    with pytest.raises(ValueError, match="unknown license profile"):
        check_spacy_license({"name": "en_core_web_sm", "license": "MIT"}, profile="C")


def test_resolves_meta_json_from_path_dir_object_and_package_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. File path and directory path.
    model_dir = tmp_path / "en_core_web_sm"
    model_dir.mkdir()
    meta_file = model_dir / "meta.json"
    meta_file.write_text(
        json.dumps({"name": "en_core_web_sm", "license": "MIT"}),
        encoding="utf-8",
    )
    assert check_spacy_license(meta_file) == "MIT"
    assert check_spacy_license(model_dir) == "MIT"
    assert check_spacy_license(str(meta_file)) == "MIT"

    # 2. Loaded spaCy-like object with .meta attribute.
    fake_nlp = types.SimpleNamespace(meta={"name": "sl_core_news_sm", "license": "MIT"})
    assert check_spacy_license(fake_nlp) == "MIT"

    # 3. Standard wheel layout <pkg>/<pkg>-<ver>/meta.json via find_spec.
    wheel_pkg = tmp_path / "ru_core_news_sm"
    version_dir = wheel_pkg / "ru_core_news_sm-3.8.0"
    version_dir.mkdir(parents=True)
    (version_dir / "meta.json").write_text(
        json.dumps({"name": "ru_core_news_sm", "license": "CC BY-NC-SA 3.0"}),
        encoding="utf-8",
    )
    fake_spec = types.SimpleNamespace(submodule_search_locations=[str(wheel_pkg)])
    monkeypatch.setattr(
        "pangloss_transformer.fast_parse.spacy_license.importlib.util.find_spec",
        lambda name: fake_spec if name == "ru_core_news_sm" else None,
    )
    with pytest.raises(ValueError, match="forbidden"):
        check_spacy_license("ru_core_news_sm", profile="A")
    with pytest.raises(ValueError, match="forbidden"):
        check_spacy_license("ru_core_news_sm", profile="B")

    with pytest.raises(ValueError, match="cannot locate meta.json"):
        check_spacy_license("missing_fake_model_sm")


def test_pipeline_load_spacy_gpu_model_enforces_license_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate_calls: list[tuple[Any, str]] = []
    from_spacy_calls: list[str] = []

    def fake_gate(model_name: Any, *, profile: str = "A") -> str:
        gate_calls.append((model_name, profile))
        if model_name == "ru_core_news_sm":
            raise ValueError("CC-BY-NC-SA blocked")
        if model_name == "de_core_news_sm" and profile == "A":
            raise ValueError("CC-BY-SA rejected in Profile A")
        return "MIT" if model_name == "en_core_web_sm" else "CC-BY-SA-4.0"

    monkeypatch.setattr(fp_pipeline, "check_spacy_license", fake_gate)
    monkeypatch.setattr(
        "pangloss_transformer.fast_parse.spacy_exact_gpu.FastSpacyExactGPU.from_spacy",
        classmethod(
            lambda cls, name, **kwargs: (from_spacy_calls.append(name) or {"model": name})
        ),
    )

    with pytest.raises(ValueError, match="CC-BY-NC-SA blocked"):
        fp_pipeline._load_spacy_gpu_model("ru_core_news_sm", "cpu")
    assert from_spacy_calls == []

    with pytest.raises(ValueError, match="Profile A"):
        fp_pipeline._load_spacy_gpu_model("de_core_news_sm", "cpu")
    assert from_spacy_calls == []
    assert gate_calls == [
        ("ru_core_news_sm", "A"),
        ("de_core_news_sm", "A"),
    ]

    pytest.importorskip("torch")
    loaded = fp_pipeline._load_spacy_gpu_model("de_core_news_sm", "cpu", license_profile="B")
    assert loaded == {"model": "de_core_news_sm"}
    assert from_spacy_calls == ["de_core_news_sm"]
    assert gate_calls == [
        ("ru_core_news_sm", "A"),
        ("de_core_news_sm", "A"),
        ("de_core_news_sm", "B"),
    ]


def test_build_uv2_shards_validates_and_records_license_profile(tmp_path: Path) -> None:
    en_file = tmp_path / "en.txt"
    en_file.write_text("The cat sleeps.\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unknown license profile"):
        fp_pipeline.build_uv2_shards(
            {"en": en_file},
            tmp_path / "out",
            dry_run=True,
            license_profile="Z",
        )

    res = fp_pipeline.build_uv2_shards(
        {"en": en_file},
        tmp_path / "out",
        dry_run=True,
    )
    assert res.manifest["config"]["license_profile"] == "A"
    assert res.manifest["config"]["allow_share_alike"] is False

    # license_profile="B" implies allow_share_alike=True and permits CC-BY-SA-4.0.
    res_b = fp_pipeline.build_uv2_shards(
        {"en": en_file},
        tmp_path / "out_b",
        dry_run=True,
        license_profile="B",
        licenses={"en": "CC-BY-SA-4.0"},
    )
    assert res_b.manifest["config"]["license_profile"] == "B"
    assert res_b.manifest["config"]["allow_share_alike"] is True

    # allow_share_alike=True alone resolves license_profile to "B".
    res_sa = fp_pipeline.build_uv2_shards(
        {"en": en_file},
        tmp_path / "out_sa",
        dry_run=True,
        allow_share_alike=True,
        licenses={"en": "CC-BY-SA-4.0"},
    )
    assert res_sa.manifest["config"]["license_profile"] == "B"
    assert res_sa.manifest["config"]["allow_share_alike"] is True

    # Conflicting explicit pairs fail fast.
    with pytest.raises(ValueError, match="conflicts with license_profile='A'"):
        fp_pipeline.build_uv2_shards(
            {"en": en_file},
            tmp_path / "out_bad_ab",
            dry_run=True,
            license_profile="A",
            allow_share_alike=True,
        )
    with pytest.raises(ValueError, match="conflicts with license_profile='B'"):
        fp_pipeline.build_uv2_shards(
            {"en": en_file},
            tmp_path / "out_bad_ba",
            dry_run=True,
            license_profile="B",
            allow_share_alike=False,
        )


def test_fast_shard_cli_license_profile_flag(tmp_path: Path) -> None:
    from pangloss_transformer import cli

    en_file = tmp_path / "en.txt"
    en_file.write_text("The cat sleeps.\n", encoding="utf-8")

    rc_a = cli.main(
        [
            "fast-shard",
            "--input",
            f"en={en_file}",
            "--out-dir",
            str(tmp_path / "out_a"),
            "--dry-run",
            "--no-rust",
            "--license-profile",
            "A",
        ]
    )
    assert rc_a == 0

    rc_b = cli.main(
        [
            "fast-shard",
            "--input",
            f"en={en_file}",
            "--out-dir",
            str(tmp_path / "out_b"),
            "--dry-run",
            "--no-rust",
            "--license-profile",
            "B",
        ]
    )
    assert rc_b == 0

    with pytest.raises(SystemExit) as exc_info:
        cli.main(
            [
                "fast-shard",
                "--input",
                f"en={en_file}",
                "--out-dir",
                str(tmp_path / "out_c"),
                "--dry-run",
                "--license-profile",
                "C",
            ]
        )
    assert exc_info.value.code == 2
