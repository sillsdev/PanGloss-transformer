"""Torch-free unit tests for pg-transformer pretrain/cooldown/finetune/eval CLI wiring."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from pangloss_transformer import cli
from pangloss_transformer.eval.metrics import ParetoRow, write_pareto_json


def test_cli_import_is_strictly_torch_free() -> None:
    code = (
        "import sys; "
        "sys.modules['torch'] = None; "
        "import pangloss_transformer.cli as cli; "
        "assert cli.main([]) == 0"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"


@pytest.mark.parametrize(
    "argv",
    [
        ["pretrain", "--help"],
        ["cooldown", "--help"],
        ["finetune", "--help"],
        ["eval", "--help"],
        ["eval", "pareto", "--help"],
        ["eval", "blimp", "--help"],
    ],
)
def test_subcommand_help_works_without_torch(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(argv)
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert "usage:" in captured.out
    if argv[0] in ("pretrain", "cooldown"):
        assert "--ffn-weight-decay" in captured.out
        assert "--embed-weight-decay" in captured.out
        assert "--attn-weight-decay" in captured.out
    if argv[0] == "cooldown":
        assert "--cooldown-wd-scale" in captured.out
    if argv[0] == "finetune":
        assert "--no-wrap-bos-eos" in captured.out


def test_eval_pareto_formats_wrapped_and_list_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [
        ParetoRow(
            name="pg-base",
            int8_bytes=3 * 1024 * 1024,
            cpu_latency_ms=1.25,
            held_out_nll=1.2345,
            unseen_root_nll=2.5,
            speller_top1=0.8123,
            multiblimp=0.67,
            babylm=0.62,
        ),
        ParetoRow(
            name="bpe-matched",
            int8_bytes=3 * 1024 * 1024,
            cpu_latency_ms=1.80,
            held_out_nll=1.4000,
        ),
    ]
    wrapped_json = tmp_path / "pareto_wrapped.json"
    write_pareto_json(rows, wrapped_json)
    out_md = tmp_path / "table.md"

    rc = cli.main(["eval", "pareto", "--in-json", str(wrapped_json), "--out-md", str(out_md)])
    assert rc == 0
    assert out_md.is_file()
    md = out_md.read_text(encoding="utf-8")
    expected_row = (
        "| pg-base | 3.00 | 3,145,728 | 1.25 | 1.2345 | 2.5000 | 81.23% | 67.00% | 62.00% |"
    )
    assert expected_row in md
    assert "| bpe-matched | 3.00 | 3,145,728 | 1.80 | 1.4000 | - | - | - | - |" in md
    assert "OK [eval/pareto]:" in capsys.readouterr().out

    # Raw JSON list input writes directly to stdout when --out-md is omitted.
    raw_list_json = tmp_path / "pareto_list.json"
    raw_list_json.write_text(
        json.dumps([{"name": "mini", "int8_bytes": 1024, "cpu_latency_ms": 0.5}]),
        encoding="utf-8",
    )
    rc2 = cli.main(["eval", "pareto", "--in-json", str(raw_list_json)])
    assert rc2 == 0
    stdout = capsys.readouterr().out
    assert "| mini |" in stdout


def test_eval_pareto_rejects_unexpected_keys(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_json = tmp_path / "bad.json"
    bad_json.write_text(
        json.dumps([{"name": "x", "int8_bytes": 10, "cpu_latency_ms": 0.1, "bogus": 1}]),
        encoding="utf-8",
    )
    rc = cli.main(["eval", "pareto", "--in-json", str(bad_json)])
    assert rc == 2
    assert "unexpected keys" in capsys.readouterr().err


def test_eval_blimp_jsonl_and_tsv(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pairs_jsonl = tmp_path / "pairs.jsonl"
    pairs_jsonl.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "sentence_good": "The dog runs fast.",
                        "sentence_bad": "The dog run fast.",
                        "phenomenon": "agr",
                        "language": "eng",
                    }
                ),
                json.dumps(
                    {
                        "sentence_good": "Cats sleep quietly.",
                        "sentence_bad": "Cats sleeps quietly.",
                        "phenomenon": "agr",
                        "language": "eng",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    scores_jsonl = tmp_path / "scores.jsonl"
    scores_jsonl.write_text(
        "\n".join(
            [
                json.dumps({"sentence": "The dog runs fast.", "sum_logp": -4.0, "n_words": 4}),
                json.dumps({"sentence": "The dog run fast.", "sum_logp": -6.0, "n_words": 4}),
                json.dumps({"sentence": "Cats sleep quietly.", "sum_logp": -5.0, "n_words": 3}),
                json.dumps({"sentence": "Cats sleeps quietly.", "sum_logp": -5.0, "n_words": 3}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "blimp_out.json"
    rc = cli.main(
        [
            "eval",
            "blimp",
            "--pairs",
            str(pairs_jsonl),
            "--scores",
            str(scores_jsonl),
            "--tie-policy",
            "half",
            "--out-json",
            str(out_json),
        ]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["tie_policy"] == "half"
    assert payload["overall"]["n_pairs"] == 2
    assert payload["overall"]["raw_accuracy"] == pytest.approx(0.75)
    assert payload["overall"]["raw_n_ties"] == 1
    assert payload["by_phenomenon"]["agr"]["n_pairs"] == 2
    assert "OK [eval/blimp]:" in capsys.readouterr().out

    # TSV with strict tie policy prints JSON to stdout.
    pairs_tsv = tmp_path / "pairs.tsv"
    pairs_tsv.write_text(
        "sentence_good\tsentence_bad\tphenomenon\tlanguage\n"
        "The dog runs fast.\tThe dog run fast.\tagr\teng\n"
        "Cats sleep quietly.\tCats sleeps quietly.\tagr\teng\n",
        encoding="utf-8",
    )
    rc2 = cli.main(
        [
            "eval",
            "blimp",
            "--pairs",
            str(pairs_tsv),
            "--scores",
            str(scores_jsonl),
            "--tie-policy",
            "strict",
        ]
    )
    assert rc2 == 0
    strict_payload = json.loads(capsys.readouterr().out)
    assert strict_payload["tie_policy"] == "strict"
    assert strict_payload["overall"]["raw_accuracy"] == pytest.approx(0.5)


def test_eval_blimp_rejects_missing_and_duplicate_scores(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text(
        json.dumps({"sentence_good": "a b", "sentence_bad": "a c"}) + "\n",
        encoding="utf-8",
    )
    missing_scores = tmp_path / "missing.jsonl"
    missing_scores.write_text(
        json.dumps({"sentence": "a b", "sum_logp": -1.0, "n_words": 2}) + "\n",
        encoding="utf-8",
    )
    rc = cli.main(["eval", "blimp", "--pairs", str(pairs), "--scores", str(missing_scores)])
    assert rc == 2
    assert "missing precomputed score" in capsys.readouterr().err

    dup_scores = tmp_path / "dup.jsonl"
    dup_scores.write_text(
        json.dumps({"sentence": "a b", "sum_logp": -1.0, "n_words": 2})
        + "\n"
        + json.dumps({"sentence": "a b", "sum_logp": -2.0, "n_words": 2})
        + "\n",
        encoding="utf-8",
    )
    rc2 = cli.main(["eval", "blimp", "--pairs", str(pairs), "--scores", str(dup_scores)])
    assert rc2 == 2
    assert "duplicate score entry" in capsys.readouterr().err


def test_cli_eval_subcommand_no_args_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["eval"])
    assert exc_info.value.code == 0
    assert "pareto" in capsys.readouterr().out
