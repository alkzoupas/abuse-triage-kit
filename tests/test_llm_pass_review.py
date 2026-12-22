"""Story 42, after the code review: no money wasted and no score mislabelled. Fake client only."""

from __future__ import annotations

import hashlib
import io
import signal
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from tests.test_llm_pass_resume import (
    KEY,
    APIStatusError,
    Client,
    _fake_anthropic,  # noqa: F401  (autouse: the fake SDK)
    args,
    calls,
    data_root,  # noqa: F401  (fixture)
    reply,
    run,
    start_child,
)
from triage_kit import report
from triage_kit.eval import llm_pass
from triage_kit.generator import FAMILIES

# -- stopping, limits, the estimate -------------------------------------------------------


def test_twenty_replies_without_a_score_stop_the_pass(
    data_root: Path,  # noqa: F811
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bad = [reply(stop="refusal"), reply(stop="max_tokens"), reply(text="no json")]
    client = Client(lambda i, p: bad[i % 3])
    assert run(data_root, tmp_path, client, "--workers", "1", limit=30) == 1
    assert client.n == 20 and len(calls(tmp_path)) == 20
    assert "20 replies in a row without a score" in capsys.readouterr().out


def test_one_score_starts_the_count_again(data_root: Path, tmp_path: Path) -> None:  # noqa: F811
    client = Client(lambda i, p: reply() if i == 20 else reply(stop="refusal"))
    assert run(data_root, tmp_path, client, "--workers", "1", limit=39) == 0
    assert client.n == 39


def test_a_negative_limit_is_refused(
    data_root: Path,  # noqa: F811
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as stop:
        run(data_root, tmp_path, None, limit=-20)
    assert stop.value.code == 2 and "0 or more" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        llm_pass.main(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "0 means all" in text and "thinking counts" in text


def test_the_estimate_says_what_it_is_for(
    data_root: Path,  # noqa: F811
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    extra = ["--prompt-version", "v2", "--no-fallbacks", "--max-tokens", "16000"]
    llm_pass.main(args(data_root, tmp_path, *extra), env={"ANTHROPIC_API_KEY": KEY})
    out = capsys.readouterr().out
    line = next(x for x in out.splitlines() if x.startswith("Estimated cost"))
    for part in (
        "about",
        "PLACEHOLDER",
        "prompt v2",
        "fallbacks off",
        "max tokens 16000",
        "full token limit",
        "retries are not counted",
    ):
        assert part in line, part
    assert "up to" not in out


# -- save first ---------------------------------------------------------------------------


class Closed(io.StringIO):
    """Standard output that is gone as soon as `gone` is set."""

    gone = False

    def write(self, s: str) -> int:
        if self.gone:
            raise BrokenPipeError
        return super().write(s)


def test_a_closed_standard_output_loses_no_reply(
    data_root: Path,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = Closed()
    monkeypatch.setattr(sys, "stdout", out)

    def act(i: int, prompt: str) -> Any:
        out.gone = True
        return APIStatusError(529) if i == 1 else reply()

    with pytest.raises(BrokenPipeError):
        run(data_root, tmp_path, Client(act), "--workers", "1")
    assert len(calls(tmp_path)) == 6


def test_an_error_line_names_the_account(
    data_root: Path,  # noqa: F811
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = Client(lambda i, p: APIStatusError(529) if i == 1 else reply())
    run(data_root, tmp_path, client, "--workers", "1")
    account = calls(tmp_path)[0]["account_id"]
    assert f"APIStatusError (status 529) on account {account}\n" in capsys.readouterr().out


def test_a_second_ctrl_c_ends_the_process_at_once(
    data_root: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    child = start_child(data_root, tmp_path)  # calls 4 and 5 will never return
    try:
        time.sleep(0.2)
        child.send_signal(signal.SIGINT)
        assert child.stderr is not None
        first = child.stderr.readline()
        assert "again" in first and "lose" in first
        child.send_signal(signal.SIGINT)
        assert child.wait(timeout=10) == 130
    finally:
        child.kill()
        child.communicate()
    assert len(calls(tmp_path)) == 3


def test_ctrl_c_with_standard_error_closed_still_saves(
    data_root: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    child = start_child(data_root, tmp_path)
    try:
        time.sleep(0.2)
        assert child.stderr is not None
        child.stderr.close()
        child.send_signal(signal.SIGINT)
        time.sleep(0.2)
        (tmp_path / "gate").touch()
        assert child.wait(timeout=30) == 130
    finally:
        child.kill()
        child.wait()
    assert len(calls(tmp_path)) == 5


# -- report -------------------------------------------------------------------------------

# Recorded by running `test_report_without_an_api_bundle_is_byte_identical` on report.py as it
# was before these changes (commit 2f84fbe).
REPORT_SHA256 = "554bce235c1d16ac8cb274167a27d6f060c40670c7d3758c34f009a510f16425"


def _primary() -> dict[str, Any]:
    cells = [
        {"split": "in_family", "family": f, "detector": d, "ap": 0.5}
        for f in FAMILIES
        for d in ("rules", "gb+sim")
    ]
    cost = {
        "llm_prices_placeholder": True,
        "rules_cost_per_1000": 0.0,
        "feature_model_cost_per_1000": 0.0,
        "llm_price_model": "example-llm",
        "llm_tokens_in_per_call": 1.0,
        "llm_tokens_out_per_call": 1.0,
        "llm_cost_per_1000": 1.0,
    }
    return {"cells": cells, "cost": cost}


METRICS = {f: {"ap": i / 10, "ap_random": 0.1, "n_pos": 3} for i, f in enumerate(FAMILIES)}


def _html(bundles: list[dict[str, Any]]) -> str:
    return report._cost(_primary(), bundles) + report._bundles(bundles, _primary())


def _api(**over: Any) -> dict[str, Any]:
    b: dict[str, Any] = {
        "provider": "anthropic",
        "model": "m",
        "prompt_version": "v2",
        "n_test": 577,
        "n_asked": 500,
        "n_scored": 400,
        "complete": False,
        "unscored": {
            f"a{i}": s
            for i, s in enumerate(["refused"] * 70 + ["truncated"] * 20 + ["malformed"] * 8)
        }
        | {"e1": "error", "e2": "error"},
        "n_fell_back": 12,
        "tokens_in_total": 1_000_000,
        "tokens_out_total": 50_000,
        "metrics": METRICS,
    }
    return {**b, **over}


def test_report_without_an_api_bundle_is_byte_identical() -> None:
    subagent = {
        "provider": "claude-code-subagent",
        "model": "opus",
        "prompt_version": "v2+batched48",
        "n_scored": 577,
        "n_unparsed_scored_0.5": 1,
        "tokens_in_total": None,
        "tokens_out_total": None,
        "metrics": METRICS,
    }
    got = _html([]) + _html([subagent])
    assert hashlib.sha256(got.encode()).hexdigest() == REPORT_SHA256


def test_report_says_which_accounts_an_api_pass_covers() -> None:
    page = _html([_api()])
    assert "2000 / 100" in page and "(500 accounts asked)" in page  # tokens / accounts asked
    for part in (
        "500 of the run's 577 test accounts",
        "partial",
        "400 have a score",
        "70 refused, 20 truncated, 8 malformed, 2 error",
        "12 answers came from a fallback model",
        "that model's",
        "left out of this table",
        "rank last in the second stage",
    ):
        assert part in page, part
    assert "no token counts in this pass" not in page
    whole = _html([_api(complete=True)])
    assert "partial" not in whole


def test_report_takes_a_pass_with_nothing_asked_or_scored() -> None:
    none = {f: {"n": 0, "n_pos": 0, "ap": None} for f in FAMILIES}
    empty = _api(n_asked=0, n_scored=0, unscored={}, metrics=none)
    assert "real LLM" not in _html([empty])
    refused = _api(n_scored=0, metrics=none)
    assert "2000 / 100" in _html([refused])
