from pathlib import Path
from unittest.mock import Mock

import pytest

from triage_kit import byo

ACCOUNTS = "account_id,created_at,country,email_domain\nu1,1767225600,DE,mail.example\n"
EVENT = '{"account_id":"u1","ts":1767229200,"type":"login","ip":"ip1","device_id":"d1"}'


@pytest.mark.parametrize(
    "filename,contents,line,message",
    [
        (
            "events.csv",
            "account_id,ts,type,ip,device_id\nu1,1767229200,login,ip1,d1,surplus\n",
            2,
            "unexpected extra column",
        ),
        ("events.jsonl", EVENT + "\n\n[]\n", 3, "expected object"),
        ("events.jsonl", EVENT + "\n\nnull\n", 3, "expected object"),
    ],
    ids=["csv-surplus", "jsonl-array", "jsonl-null"],
)
def test_malformed_record_is_cli_input_error_before_training_or_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    filename: str,
    contents: str,
    line: int,
    message: str,
) -> None:
    accounts = tmp_path / "accounts.csv"
    accounts.write_text(ACCOUNTS)
    events = tmp_path / filename
    events.write_text(contents)
    out = tmp_path / "scores.csv"
    training = Mock(side_effect=AssertionError("training must not run for malformed input"))
    monkeypatch.setattr(byo, "train_synthetic_model", training)

    rc = byo.main(["--accounts", str(accounts), "--events", str(events), "--out", str(out)])

    assert rc == 2
    captured = capsys.readouterr()
    assert f"input error: {filename} line {line}: " in captured.out
    assert message in captured.out
    assert "Traceback" not in captured.out + captured.err
    training.assert_not_called()
    assert not out.exists()


@pytest.mark.parametrize(
    "filename,contents",
    [
        ("events.csv", "account_id,ts,type,ip,device_id\nu1,1767229200,login,ip1,d1\n"),
        ("events.jsonl", EVENT + "\n"),
    ],
)
def test_valid_event_records_still_load(tmp_path: Path, filename: str, contents: str) -> None:
    accounts = tmp_path / "accounts.csv"
    accounts.write_text(ACCOUNTS)
    events = tmp_path / filename
    events.write_text(contents)

    data = byo.load(accounts, events)

    assert len(data) == 1
    assert data[0].account_id == "u1"
    assert len(data[0].events) == 1
    assert data[0].events[0].type == "login"
