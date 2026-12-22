"""Story 42: `second_stage --reviewer`. A made-up first stage and made-up bundles only.

`SUBAGENT_SHA256` was recorded by running the first test against the code before this story
(commit e53fc56): the subagent path must still write those bytes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from triage_kit.eval import second_stage
from triage_kit.eval.run_eval import RunConfig
from triage_kit.generator import FAMILIES

RUN = "seed7_s0.50_n400"
SUBAGENT_SHA256 = "3c0ba04f5f117a914075161c41116564a4c02bba38266041007b12edd3aa7f7c"
IDS = [f"a{i:03d}" for i in range(120)]
EVENTS = b"made-up events\n"


class FakeRules:
    def __init__(self, **kw: Any) -> None:
        pass

    def score_many(self, data: list[Any], X: Any) -> list[float]:
        return [(i * 7 % 11) / 11 for i in range(len(data))]


@pytest.fixture(autouse=True)
def _made_up_stage_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fams = list(FAMILIES)
    labels = {
        a: {"family": fams[i % len(fams)] if i < 60 else "benign", "group_id": None, "unit": a}
        for i, a in enumerate(IDS)
    }
    for v in labels.values():
        v["is_abuse"] = v["family"] != "benign"
    names = ["in_family", *sorted(set(second_stage.heldout_split_of().values()))]
    splits = {n: SimpleNamespace(name=n) for n in names}
    scores = {n: {a: (i * 13 % 120) / 120 for i, a in enumerate(IDS)} for n in names}

    def fit(seed: int, s: float, n: int, n_boot: int = 1000) -> second_stage.Stage1:
        cfg = RunConfig(seed=seed, s=s, n_accounts=n, n_boot=n_boot, k=10)
        data = [SimpleNamespace(account_id=a) for a in IDS]
        X = np.zeros((len(IDS), 200))
        te = np.arange(len(IDS))
        return second_stage.Stage1(cfg, data, labels, splits, IDS, scores, X, te)  # type: ignore[arg-type]

    monkeypatch.setattr(second_stage, "fit_stage1", fit)
    monkeypatch.setattr(second_stage, "RulesDetector", FakeRules)
    monkeypatch.setattr(second_stage, "cell_ids", lambda sp, fam, lab: IDS)
    monkeypatch.setattr(second_stage, "unit_of", lambda lab: lab["unit"])
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results" / RUN).mkdir(parents=True)
    (tmp_path / "data" / RUN).mkdir(parents=True)
    (tmp_path / "data" / RUN / "events.jsonl").write_bytes(EVENTS)


def _scores(step: int) -> dict[str, float]:
    return {a: (i * step % 17) / 16 for i, a in enumerate(IDS) if i % 9}


def _write(name: str, **bundle: Any) -> None:
    (Path("results") / RUN / name).write_text(json.dumps(bundle))


def _api(version: str = "", **over: Any) -> None:
    good: dict[str, Any] = {
        "scores": _scores(3),
        "unscored": {a: "refused" for i, a in enumerate(IDS) if not i % 9},
        "complete": True,
        "events_sha256": hashlib.sha256(EVENTS).hexdigest(),
        "n_fell_back": 2,
    }
    _write(f"llm_bundle_org_m{version}.json", **{**good, **over})


def _main(*extra: str) -> int:
    return second_stage.main(
        ["--seed", "7", "--n", "400", "--model", "org/m", "--boot", "20", *extra]
    )


def test_subagent_output_is_byte_identical_to_the_old_code() -> None:
    # every score is under 0.5, so an account with none (0.5 in this path) is flagged first
    for name, step in (("org_m", 3), ("org_m_v2", 5)):
        low = {a: 0.4 * v for a, v in _scores(step).items()}
        _write(f"llm_bundle_subagent_{name}.json", scores=low)
    _api(complete=False)  # an API bundle beside them changes nothing
    path = Path("results") / RUN / "second_stage.json"
    assert _main() == 0
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SUBAGENT_SHA256
    first = path.read_bytes()
    assert _main("--reviewer", "subagent") == 0 and path.read_bytes() == first


def test_bundle_path_takes_the_reviewer() -> None:
    d = Path("r")
    assert second_stage.bundle_path(d, "a/b", "v2").name == "llm_bundle_subagent_a_b_v2.json"
    assert second_stage.bundle_path(d, "a/b", "v1", "api").name == "llm_bundle_a_b.json"
    assert second_stage.bundle_path(d, "a/b", "v2", "api").name == "llm_bundle_a_b_v2.json"


def test_api_ranks_unscored_below_every_scored_account(monkeypatch: pytest.MonkeyPatch) -> None:
    _api()
    _api("_v2", n_fell_back=0)
    seen: list[dict[str, Any]] = []
    real = second_stage.cell_second_stage

    def spy(y: Any, s1: Any, second: Any, *a: Any) -> Any:
        seen.append(dict(second))
        return real(y, s1, second, *a)

    monkeypatch.setattr(second_stage, "cell_second_stage", spy)
    assert _main("--reviewer", "api") == 0
    v1 = seen[0]["llm:v1"]
    scored = np.array([a in _scores(3) for a in IDS])
    assert v1[~scored].max() < v1[scored].min() == 0.0
    d = json.loads((Path("results") / RUN / "second_stage_api_org_m.json").read_text())
    assert d["reviewer"] == "api" and d["llm_present"] == ["llm:v1", "llm:v2"]
    assert d["unscored"] == {"llm:v1": {"refused": 14}, "llm:v2": {"refused": 14}}
    assert d["n_fell_back"] == {"llm:v1": 2, "llm:v2": 0}
    assert not (Path("results") / RUN / "second_stage.json").exists()


@pytest.mark.parametrize(
    "setup,named",
    [
        (lambda: None, "no API bundle"),
        (lambda: _api(complete=False), "not complete"),
        (lambda: (_api(), _api("_v2", complete=False)), "not complete"),
        (lambda: _api(events_sha256="0" * 64), "events"),
        (lambda: _write("llm_bundle_org_m.json", scores={}), "not complete"),  # an old bundle
    ],
)
def test_api_refuses_and_writes_nothing(
    setup: Any, named: str, capsys: pytest.CaptureFixture[str]
) -> None:
    setup()
    before = sorted(Path(".").rglob("*"))
    with pytest.raises(SystemExit) as stop:
        _main("--reviewer", "api")
    assert stop.value.code == 2 and named in capsys.readouterr().out
    assert sorted(Path(".").rglob("*")) == before


SETTINGS = {"max_tokens": 16000, "effort": None, "fallbacks": False}


def test_api_result_records_the_settings_of_the_pass() -> None:
    _api(**SETTINGS)
    _api("_v2", **SETTINGS)
    assert _main("--reviewer", "api") == 0
    d = json.loads((Path("results") / RUN / "second_stage_api_org_m.json").read_text())
    assert {k: d[k] for k in SETTINGS} == SETTINGS


@pytest.mark.parametrize("key,other", [("max_tokens", 900), ("effort", "low"), ("fallbacks", True)])
def test_api_refuses_bundles_with_different_settings(
    key: str, other: object, capsys: pytest.CaptureFixture[str]
) -> None:
    _api(**SETTINGS)
    _api("_v2", **{**SETTINGS, key: other})
    before = sorted(Path(".").rglob("*"))
    with pytest.raises(SystemExit) as stop:
        _main("--reviewer", "api")
    assert stop.value.code == 2 and key in capsys.readouterr().out
    assert sorted(Path(".").rglob("*")) == before
