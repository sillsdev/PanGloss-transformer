"""Smoke tests for the scaffolded ``pangloss_transformer`` package."""

from __future__ import annotations

import pytest

import pangloss_transformer
from pangloss_transformer import cli


def test_package_version() -> None:
    assert pangloss_transformer.__version__ == "0.1.0"


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "pg-transformer 0.1.0" in out


def test_cli_help(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main([])
    assert rc == 0
    out = capsys.readouterr().out
    assert "pg-transformer" in out
