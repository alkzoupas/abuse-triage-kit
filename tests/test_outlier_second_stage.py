"""Story 36: the code for the outlier second-stage comparison (PREREGISTRATION.md, 2026-12-22).

Small dev data (seed 101) and hand-made arrays only. Nothing here computes on an eval seed: the
guard tests replace `compute` with a fake.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.ensemble import IsolationForest

from tests.conftest import make_dataset
from triage_kit.detectors.features import FEATURE_NAMES, feature_matrix
from triage_kit.eval import outlier_second_stage as oss
from triage_kit.eval import second_stage
from triage_kit.eval.splits import cell_ids, make_splits
from triage_kit.generator import FAMILIES

N = 800
BOOT = 5


def _test_ids() -> list[str]:
    ds = make_dataset(101, 0.5, N)
    labels = {r["account_id"]: r for r in ds.labels}
    return sorted(make_splits([ae.account for ae in ds.data], labels)[0].test_ids)


def _fake_llm() -> dict[str, dict[str, float]]:
    ids = _test_ids()
    rng = np.random.default_rng(3)
    return {
        v: dict(zip(ids, rng.integers(0, 5, len(ids)).astype(float) / 4, strict=True))
        for v in ("llm:v2", "llm:v1")
    }


def _no_compute(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("compute must not be reached")


@pytest.fixture(scope="module")
def run_with_llm(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    """One small run in a folder that already holds a corrupt data file for the run."""
    cwd = tmp_path_factory.mktemp("cwd")
    stale = cwd / "data" / f"seed101_s0.50_n{N}" / "events.jsonl"
    stale.parent.mkdir(parents=True)
    stale.write_text("not json\n")
    llm = _fake_llm()
    llm["llm:v1"].pop(_test_ids()[0])
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(cwd)
        result = oss.compute(101, n=N, n_boot=BOOT, llm=llm)
    return result, cwd


# 1. fresh data


def test_a_stale_data_file_is_not_used(run_with_llm: tuple[dict[str, Any], Path]) -> None:
    result, cwd = run_with_llm
    assert result["run"] == f"seed101_s0.50_n{N}"
    files = [p for p in cwd.rglob("*") if p.is_file()]
    assert [p.name for p in files] == ["events.jsonl"]
    assert files[0].read_text() == "not json\n"


# 2. missing scores


def test_one_missing_v2_score_stops_the_run() -> None:
    llm = _fake_llm()
    llm["llm:v2"].pop(_test_ids()[3])
    with pytest.raises(ValueError, match="llm:v2"):
        oss.compute(101, n=N, n_boot=2, llm=llm)


def test_a_missing_v1_score_is_filled_and_counted(
    run_with_llm: tuple[dict[str, Any], Path],
) -> None:
    assert run_with_llm[0]["llm_v1_filled"] == 1


def test_result_shape(run_with_llm: tuple[dict[str, Any], Path]) -> None:
    r = run_with_llm[0]
    assert (r["stage1"], r["k"], r["n_boot"], r["seed"]) == ("gb+sim", 50, BOOT, 101)
    assert len(r["cells"]) == 12
    names = {"llm:v2", "llm:v1", "iforest_mean", "squared_z", "rules:all", "more-stage-1"}
    names |= {"random"} | {f"iforest:{i}" for i in range(5)}
    for c in r["cells"]:
        assert set(c["budgets"]) == {"50", "100"}
        for b in c["budgets"].values():
            assert set(b["stage2"]) == names
            assert set(b["pairs"]) == {
                "llm:v2 - iforest_mean",
                "llm:v2 - squared_z",
                "iforest_mean - rules:all",
                "squared_z - rules:all",
            }
            for name, pair in b["pairs"].items():
                assert ("overlap" in pair) == name.startswith("llm:")
    assert set(r["primary"]) == {"ato", "card_testing", "outcome"}
    ato = r["primary"]["ato"]
    cell = next(c for c in r["cells"] if c["family"] == "ato" and c["condition"] == "heldout")
    pair = cell["budgets"]["50"]["pairs"]["llm:v2 - squared_z"]
    assert ato["diffs"]["squared_z"] == {"diff": pair["diff"], "ci95": pair["ci95"]}
    assert ato["counts"]["squared_z"] == {
        "llm_only": pair["overlap"]["first_only"],
        "score_only": pair["overlap"]["second_only"],
    }
    assert ato["llm_missed"] == pytest.approx(
        pair["overlap"]["second_only"] + pair["overlap"]["neither"], abs=1e-5
    )


# 3. the saved LLM files


def test_a_missing_or_changed_llm_file_stops_the_run(tmp_path: Path) -> None:
    p = tmp_path / "bundle.json"
    p.write_text(json.dumps({"scores": {"a": 0.25}}))
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    assert oss.load_llm_scores(p, digest) == {"a": 0.25}
    p.write_text(json.dumps({"scores": {"a": 0.5}}))
    with pytest.raises(ValueError, match="SHA-256"):
        oss.load_llm_scores(p, digest)
    with pytest.raises(FileNotFoundError):
        oss.load_llm_scores(tmp_path / "gone.json", digest)


# 4. the two scores


def test_squared_z_by_hand_with_a_zero_spread_column() -> None:
    # column 0: mean 1, population sd 1 -> z = -1, 1, -1, 1.  column 1 is constant (0.1 has no
    # exact binary mean, so a plain sd test would not see it as zero).  column 2: mean 1,
    # sd sqrt(3) -> z^2 = 1/3, 1/3, 1/3, 3
    B = np.array([[0, 0.1, 0], [2, 0.1, 0], [0, 0.1, 0], [2, 0.1, 4]], dtype=float)
    got = oss.outlier_scores(B)["squared_z"]
    assert got == pytest.approx([4 / 3, 4 / 3, 4 / 3, 4.0])


def test_iforest_scores_and_their_mean() -> None:
    B = np.random.default_rng(0).normal(size=(60, 4))
    B[7] = 9.0
    B[:, 2] = 1.0
    got = oss.outlier_scores(B)
    assert set(got) == {f"iforest:{i}" for i in range(5)} | {"iforest_mean", "squared_z"}
    one = -IsolationForest(n_estimators=200, random_state=3).fit(B).score_samples(B)
    assert got["iforest:3"] == pytest.approx(one)
    assert got["iforest_mean"] == pytest.approx(np.mean([got[f"iforest:{i}"] for i in range(5)], 0))
    assert int(np.argmax(got["iforest_mean"])) == 7  # higher means more unusual


# 5. paired differences


def test_paired_difference_by_hand() -> None:
    # replicate by replicate: .2, .2, .2, so the interval of the difference has no width even
    # though each side varies; the sign is first minus second
    a, b = np.array([0.4, 0.6, 0.8]), np.array([0.2, 0.4, 0.6])
    got = oss.paired_difference(0.6, 0.4, a, b, n_units=1000)
    assert got == {"diff": 0.2, "ci95_plain": [0.2, 0.2], "ci95": [0.2, 0.2]}
    assert oss.paired_difference(0.4, 0.6, b, a, n_units=1000)["diff"] == -0.2


def _toy() -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(0)
    n, n_pos = 200, 30
    y = np.r_[np.ones(n_pos), np.zeros(n - n_pos)].astype(int)
    s1 = np.round(rng.random(n), 1)  # ties at the budget
    good = y + rng.normal(0, 0.5, n)
    second = {"llm:v2": good, "iforest_mean": rng.random(n), "more-stage-1": s1}
    second["squared_z"] = good.copy()
    units = np.array([f"u{i // 2}" if i < 10 else f"a{i}" for i in range(n)])
    return y, s1, second, units


def test_both_sides_of_a_difference_use_the_same_replicate() -> None:
    y, s1, second, units = _toy()
    cell = oss.outlier_cell(y, s1, second, units, k=20, budgets=(20,), n_boot=50, seed=5)
    b = cell["budgets"]["20"]
    lo, hi = b["stage2"]["llm:v2"]["added_recall_ci95_plain"]
    assert hi > lo
    pair = b["pairs"]["llm:v2 - squared_z"]  # identical scores
    assert (pair["diff"], pair["ci95_plain"], pair["ci95"]) == (0.0, [0.0, 0.0], [0.0, 0.0])
    other = b["pairs"]["llm:v2 - iforest_mean"]
    assert other["diff"] == pytest.approx(
        b["stage2"]["llm:v2"]["added_recall"] - b["stage2"]["iforest_mean"]["added_recall"],
        abs=2e-6,
    )
    assert other["diff"] > 0


# 6. overlap


def test_overlap_by_hand_with_a_stage_one_tie() -> None:
    # stage 1 (budget 2) takes account 0 and half of accounts 1 and 2: t = 1, .5, .5, 0, 0, 0.
    # The LLM takes 1 (all that is left) and 3, then a fifth of the 0-scored rest: p = 1, .2, 1
    # on abuse accounts 1, 2, 3.  The score takes 1 and 4, then a fifth of the rest: q = 1, .2, .2
    y = np.array([1, 1, 1, 1, 0, 0])
    s1 = np.array([0.9, 0.5, 0.5, 0.1, 0.1, 0.1])
    second = {
        "llm:v2": np.array([0, 1, 0, 1, 0, 0.0]),
        "iforest_mean": np.array([0, 1, 0, 0, 1, 0.0]),
    }
    units = np.array(list("abcdef"))
    cell = oss.outlier_cell(y, s1, second, units, k=2, budgets=(2,), n_boot=3, seed=1)
    pair = cell["budgets"]["2"]["pairs"]["llm:v2 - iforest_mean"]
    assert pair["overlap"] == {
        "stage1": 2.0,
        "both": 0.72,
        "first_only": 0.88,
        "second_only": 0.08,
        "neither": 0.32,
    }
    assert sum(pair["overlap"].values()) == pytest.approx(cell["n_pos"])
    assert pair["diff"] * cell["n_pos"] == pytest.approx(0.88 - 0.08)


# 7. budget 100 for stage 2 only


def test_a_larger_second_budget_leaves_stage_one_alone() -> None:
    y, s1, second, units = _toy()
    cell = oss.outlier_cell(y, s1, second, units, k=20, budgets=(20, 40), n_boot=20, seed=2)
    small, big = cell["budgets"]["20"], cell["budgets"]["40"]
    ones = np.ones(len(y))
    at20 = second_stage.two_stage(y, s1, second["llm:v2"], ones, 20)
    at40 = second_stage.two_stage(y, s1, second["llm:v2"], ones, 20, k2=40)
    assert at40["stage1_recall"] == at20["stage1_recall"]
    assert at40["added_recall"] > at20["added_recall"]
    assert cell["stage1_recall"] == round(at20["stage1_recall"], 6)
    assert big["stage2"]["llm:v2"]["added_recall"] == round(at40["added_recall"], 6)
    o20 = small["pairs"]["llm:v2 - iforest_mean"]["overlap"]
    o40 = big["pairs"]["llm:v2 - iforest_mean"]["overlap"]
    assert o20["stage1"] == o40["stage1"]


# 8. verdict


BELOW, ABOVE, ACROSS = [-0.3, -0.1], [0.1, 0.3], [-0.1, 0.1]


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (ABOVE, ABOVE, "llm_ahead"),
        (ABOVE, ACROSS, "not_shown"),
        (ACROSS, ABOVE, "not_shown"),
        (ACROSS, ACROSS, "not_shown"),
        (BELOW, BELOW, "outlier_ahead"),
        (BELOW, ACROSS, "outlier_ahead"),
        (ACROSS, BELOW, "outlier_ahead"),
        (BELOW, ABOVE, "outlier_ahead"),
        (ABOVE, BELOW, "outlier_ahead"),
        ([0.0, 0.3], ABOVE, "not_shown"),
        ([-0.3, 0.0], ACROSS, "not_shown"),
        ([1e-12, 0.3], ABOVE, "not_shown"),
        ([-0.3, -1e-12], ACROSS, "not_shown"),
        ([0.000001, 0.3], ABOVE, "llm_ahead"),
    ],
)
def test_verdict(first: list[float], second: list[float], expected: str) -> None:
    assert oss.verdict(first, second) == expected


# 9. README sentences and outcomes


A_ATO = (
    "With 50 extra flags each, the LLM caught more account takeover than IsolationForest and "
    "than the sum of squared z-scores."
)
A_CARD = (
    "With 50 extra flags each, the LLM caught more card testing than IsolationForest and than "
    "the sum of squared z-scores."
)
N_ATO = (
    "With 50 extra flags each, this comparison did not show that the LLM caught more account "
    "takeover than both IsolationForest and the sum of squared z-scores. That does not mean the "
    "methods are equal."
)
N_CARD = (
    "With 50 extra flags each, this comparison did not show that the LLM caught more card "
    "testing than both IsolationForest and the sum of squared z-scores. That does not mean the "
    "methods are equal."
)
O_ATO = "With 50 extra flags each, IsolationForest caught more account takeover than the LLM."
O_CARD = (
    "With 50 extra flags each, the sum of squared z-scores caught more card testing than the LLM."
)
FEW_ATO = (
    "For account takeover, the LLM missed fewer than 4 of the accounts that reached this step. "
    "So this test could hardly have shown an outlier score ahead."
)


def _say(family: str, letter: str, missed: float = 10.0) -> list[str]:
    result = {"A": "llm_ahead", "N": "not_shown", "O": "outlier_ahead"}[letter]
    below = [] if letter != "O" else ["iforest_mean" if family == "ato" else "squared_z"]
    return oss.readme_sentences(family, result, below, missed)


@pytest.mark.parametrize(
    ("ato", "card", "outcome", "sentences"),
    [
        ("A", "A", "LLM catches more than both outlier scores", [A_ATO, A_CARD]),
        ("A", "N", "For one type only", [A_ATO, N_CARD]),
        ("N", "A", "For one type only", [N_ATO, A_CARD]),
        ("N", "N", "Not shown", [N_ATO, N_CARD]),
        ("O", "O", "Outlier score catches more than the LLM", [O_ATO, O_CARD]),
        ("O", "N", "Outlier score catches more, one type only", [O_ATO, N_CARD]),
        ("N", "O", "Outlier score catches more, one type only", [N_ATO, O_CARD]),
        ("A", "O", "Split", [A_ATO, O_CARD]),
        ("O", "A", "Split", [O_ATO, A_CARD]),
    ],
)
def test_all_nine_outcome_rows(ato: str, card: str, outcome: str, sentences: list[str]) -> None:
    names = {"A": "llm_ahead", "N": "not_shown", "O": "outlier_ahead"}
    assert oss.outcome_of(names[ato], names[card]) == outcome
    assert _say("ato", ato) + _say("card_testing", card) == sentences


def test_method_names_both_scores_when_both_intervals_are_below_zero() -> None:
    got = oss.readme_sentences("ato", "outlier_ahead", ["iforest_mean", "squared_z"], 10.0)
    assert got == [
        "With 50 extra flags each, IsolationForest and the sum of squared z-scores each caught "
        "more account takeover than the LLM."
    ]


def test_fewer_than_four_sentence() -> None:
    assert _say("ato", "A", 3.999) == [A_ATO, FEW_ATO]
    assert _say("ato", "N", 0.1) == [N_ATO, FEW_ATO]
    assert _say("ato", "A", 4.0) == [A_ATO]
    assert _say("ato", "A", 3.9999999999) == [A_ATO]  # float noise below 4
    assert _say("ato", "O", 0.1) == [O_ATO]  # left out when an outlier score is ahead


# 10. guards


def _fake_repo(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repo stand-in: the real preregistration, fake LLM files, a clean tree."""
    (root / "PREREGISTRATION.md").write_text((oss.ROOT / "PREREGISTRATION.md").read_text())
    evidence = root / "evidence" / "seed9001_s0.50_n5000"
    evidence.mkdir(parents=True)
    files = {}
    for version in ("llm:v2", "llm:v1"):
        p = evidence / oss.LLM_FILES[version][0]
        p.write_text(json.dumps({"scores": {"x": 0.5}, "v": version}))
        files[version] = (p.name, hashlib.sha256(p.read_bytes()).hexdigest())
    monkeypatch.setattr(oss, "ROOT", root)
    monkeypatch.setattr(oss, "LLM_FILES", files)
    monkeypatch.setattr(oss, "tree_changes", lambda: "")
    monkeypatch.setattr(oss, "git_commit", lambda: "abc123")
    monkeypatch.setattr(oss, "compute", _no_compute)
    (evidence / "second_stage.json").write_text('{"cells": []}')
    return evidence


def test_the_recorded_hashes_are_the_amendment_s() -> None:
    text = (oss.ROOT / "PREREGISTRATION.md").read_text()
    for name, digest in oss.LLM_FILES.values():
        assert digest in text
        assert name.startswith("llm_bundle_subagent_claude-opus-5-5")
    assert f"v2 is `{oss.LLM_FILES['llm:v2'][1]}`" in text
    assert oss.LLM_FILES["llm:v2"][0].endswith("_v2.json")


@pytest.mark.parametrize(
    "args",
    [
        ["--seed", "9002"],
        ["--seed", "9009"],
        ["--seed", "9001", "--s", "0.25"],
        ["--seed", "9001", "--n", "800"],
        ["--seed", "9001", "--boot", "10"],
        ["--seed", "9001", "--out", "elsewhere.json"],
    ],
)
def test_other_eval_parameters_are_refused(
    args: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_repo(tmp_path, monkeypatch)
    with pytest.raises(oss.Refused):
        oss.main(args)


def test_parameters_that_disagree_with_the_prereg_entry_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_repo(tmp_path, monkeypatch)
    p = tmp_path / "PREREGISTRATION.md"
    p.write_text(p.read_text().replace("n_estimators: 200", "n_estimators: 100"))
    with pytest.raises(oss.Refused, match="n_estimators"):
        oss.main(["--seed", "9001"])


def test_a_dirty_tree_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_repo(tmp_path, monkeypatch)
    monkeypatch.setattr(oss, "tree_changes", lambda: "?? scratch.txt")
    with pytest.raises(oss.Refused, match="clean"):
        oss.main(["--seed", "9001"])


def test_an_untracked_file_makes_the_tree_dirty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    monkeypatch.setattr(oss, "ROOT", tmp_path)
    assert oss.tree_changes() == ""
    (tmp_path / "new.txt").write_text("x")
    assert "new.txt" in oss.tree_changes()


def test_an_existing_output_file_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evidence = _fake_repo(tmp_path, monkeypatch)
    (evidence / "outlier_second_stage.json").write_text("{}\n")
    with pytest.raises(oss.Refused, match="exists"):
        oss.main(["--seed", "9001"])
    assert (evidence / "outlier_second_stage.json").read_text() == "{}\n"


def test_a_changed_llm_file_stops_main_before_compute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evidence = _fake_repo(tmp_path, monkeypatch)
    (evidence / oss.LLM_FILES["llm:v1"][0]).write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        oss.main(["--seed", "9001"])


def test_eval_output_path_and_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    evidence = _fake_repo(tmp_path, monkeypatch)
    seen: dict[str, Any] = {}

    def fake(seed: int, **kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs, seed=seed)
        return {"run": "seed9001_s0.50_n5000"}

    monkeypatch.setattr(oss, "compute", fake)
    assert oss.main(["--seed", "9001"]) == 0
    path = evidence / "outlier_second_stage.json"
    assert capsys.readouterr().out == f"{path}\n"
    got = json.loads(path.read_text())
    assert got["commit"] == "abc123"
    assert set(got["versions"]) == {"python", "numpy", "scipy", "scikit-learn"}
    assert (seen["seed"], seen["s"], seen["n"], seen["n_boot"]) == (9001, 0.5, 5000, 1000)
    assert set(seen["llm"]) == {"llm:v2", "llm:v1"}
    assert not list(evidence.glob("*.tmp"))


def test_a_failure_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(oss, "compute", lambda seed, **kw: {"run": "x", "bad": float("nan")})
    out = tmp_path / "out.json"
    with pytest.raises(ValueError):
        oss.main(["--seed", "101", "--out", str(out)])

    def fail(*args: Any) -> None:
        raise OSError("disk")

    monkeypatch.setattr(oss, "compute", lambda seed, **kw: {"run": "x"})
    monkeypatch.setattr(oss.os, "replace", fail)
    with pytest.raises(OSError):
        oss.main(["--seed", "101", "--out", str(out)])
    assert list(tmp_path.iterdir()) == []
    assert capsys.readouterr().out == ""


def test_old_values_are_put_beside_the_new(tmp_path: Path) -> None:
    old = {
        "cells": [
            {
                "family": "ato",
                "condition": "heldout",
                "stage1_recall": 0.1,
                "stage2": {"llm:v2": {"added_recall": 0.8}},
            }
        ]
    }
    p = tmp_path / "second_stage.json"
    p.write_text(json.dumps(old))
    cells: list[dict[str, Any]] = [{"family": "ato", "condition": "heldout"}]
    oss.add_old(cells, p)
    assert cells[0]["old"] == {"stage1_recall": 0.1, "added_recall": {"llm:v2": 0.8}}


# 11. shared second stages equal the published code exactly


def test_cell_equals_cell_second_stage() -> None:
    y, s1, second, units = _toy()
    old = second_stage.cell_second_stage(y, s1, second, units, k=20, n_boot=60, seed=9)
    new = oss.outlier_cell(y, s1, second, units, k=20, budgets=(20, 40), n_boot=60, seed=9)
    for key in ("stage1_recall", "stage1_recall_ci95", "stage1_boundary_tie"):
        assert new[key] == old[key]
    assert new["stage1_boundary_tie"] is True  # the toy stage-1 scores tie at the budget
    # every field of the published code, at the published budget
    assert new["budgets"]["20"]["stage2"].keys() >= old["stage2"].keys()
    for name, st in old["stage2"].items():
        assert new["budgets"]["20"]["stage2"][name] == st


def test_compute_equals_the_published_run(
    run_with_llm: tuple[dict[str, Any], Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = _fake_llm()
    llm["llm:v1"].pop(_test_ids()[0])
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "results" / f"seed101_s0.50_n{N}"
    out.mkdir(parents=True)
    for version, scores in llm.items():
        p = second_stage.bundle_path(out, "fake", version.removeprefix("llm:"))
        p.write_text(json.dumps({"scores": scores}))
    old = json.loads(second_stage.run(101, 0.5, N, "fake", BOOT).read_text())
    for a, b in zip(old["cells"], run_with_llm[0]["cells"], strict=True):
        assert (a["family"], a["condition"]) == (b["family"], b["condition"])
        assert a["stage1_recall"] == b["stage1_recall"]
        for name, st in a["stage2"].items():
            got = b["budgets"]["50"]["stage2"][name]
            assert got == {key: st[key] for key in got}


# What `compute` hands on, and what `_primary` reads back


class _Seen(Exception):
    """Stops `compute` at the call under test."""


def test_a_missing_v1_score_is_filled_with_a_half(monkeypatch: pytest.MonkeyPatch) -> None:
    def spy(y: Any, s1: Any, second: dict[str, Any], *args: Any) -> Any:
        raise _Seen(second["llm:v1"])

    monkeypatch.setattr(oss, "outlier_cell", spy)
    with pytest.raises(_Seen) as seen:
        oss.compute(101, n=N, n_boot=2, llm={"llm:v2": _fake_llm()["llm:v2"], "llm:v1": {}})
    assert np.all(seen.value.args[0] == 0.5)


def test_outlier_scores_get_only_the_feature_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    def spy(B: Any) -> Any:
        raise _Seen(B.shape[1])

    monkeypatch.setattr(oss, "outlier_scores", spy)
    with pytest.raises(_Seen) as seen:
        oss.compute(101, n=N, n_boot=2)
    assert seen.value.args[0] == len(FEATURE_NAMES) == 34


def test_llm_missed_counts_the_accounts_neither_caught() -> None:
    # 1 only the score caught + 3.5 neither caught = 4.5 the LLM missed: not fewer than 4
    pair = {
        "diff": 0.1,
        "ci95": [0.05, 0.2],
        "overlap": {"first_only": 5.0, "second_only": 1.0, "neither": 3.5},
    }
    pairs = {f"llm:v2 - {score}": pair for score in ("iforest_mean", "squared_z")}
    cells = [
        {"family": f, "condition": "heldout", "budgets": {"50": {"pairs": pairs}}}
        for f in ("ato", "card_testing")
    ]
    got = oss._primary(cells)
    assert got["ato"]["llm_missed"] == 4.5
    assert got["ato"]["sentences"] == [A_ATO]


# Round 4 review: how the scores reach the cells, what `_primary` reads, the old values


def test_scores_are_fitted_on_all_accounts_and_reach_the_right_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds = make_dataset(101, 0.5, N)
    X = feature_matrix(ds.data)
    forests = [IsolationForest(n_estimators=200, random_state=r).fit(X) for r in range(5)]
    varying = X[:, np.ptp(X, axis=0) > 0]
    z = (varying - varying.mean(axis=0)) / varying.std(axis=0)
    ids = [ae.account_id for ae in ds.data]
    want = {
        "iforest_mean": dict(
            zip(ids, -np.mean([f.score_samples(X) for f in forests], axis=0), strict=True)
        ),
        "squared_z": dict(zip(ids, (z**2).sum(axis=1), strict=True)),
    }
    labels = {r["account_id"]: r for r in ds.labels}
    in_family = make_splits([ae.account for ae in ds.data], labels)[0]

    seen: list[dict[str, Any]] = []
    real = oss.outlier_cell

    def spy(y: Any, s1: Any, second: dict[str, Any], *args: Any) -> Any:
        seen.append(second)
        return real(y, s1, second, *args)

    monkeypatch.setattr(oss, "outlier_cell", spy)
    oss.compute(101, n=N, n_boot=2)
    families = [fam for _ in ("heldout", "in_family") for fam in FAMILIES]
    for fam, second in zip(families, seen, strict=True):
        cell = cell_ids(in_family, fam, labels)
        for name, by_id in want.items():
            assert second[name] == pytest.approx([by_id[a] for a in cell]), (fam, name)


def _primary_cells(iforest: dict[str, Any], squared_z: dict[str, Any]) -> list[dict[str, Any]]:
    """Held-out cells for the two primary types, with the given LLM-minus-score intervals."""
    overlap = {"first_only": 5.0, "second_only": 1.0, "neither": 9.0}
    pairs = {
        f"llm:v2 - {score}": {"diff": 0.0, "overlap": overlap, **ci}
        for score, ci in (("iforest_mean", iforest), ("squared_z", squared_z))
    }
    return [
        {"family": f, "condition": "heldout", "budgets": {"50": {"pairs": pairs}}}
        for f in ("ato", "card_testing")
    ]


def test_the_widened_interval_decides() -> None:
    ci = {"ci95_plain": [0.05, 0.2], "ci95": [-0.01, 0.25]}
    assert oss._primary(_primary_cells(ci, ci))["ato"]["result"] == "not_shown"


def test_only_the_score_wholly_below_zero_is_named() -> None:
    across = {"ci95_plain": [-0.1, 0.1], "ci95": [-0.1, 0.1]}
    below = {"ci95_plain": [-0.3, -0.1], "ci95": [-0.3, -0.1]}
    got = oss._primary(_primary_cells(across, below))["ato"]
    assert got["result"] == "outlier_ahead"
    assert got["sentences"] == [
        "With 50 extra flags each, the sum of squared z-scores caught more account takeover "
        "than the LLM."
    ]


def test_no_interval_means_no_result() -> None:
    ok = {"ci95": [0.1, 0.2]}
    with pytest.raises(ValueError, match="no valid result"):
        oss._primary(_primary_cells(ok, {"ci95": [None, None]}))


def _as_eval_run(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Make the small dev run count as the eval run, with a stand-in repo for its old file."""
    run = f"seed101_s0.50_n{N}"
    monkeypatch.setattr(oss, "EVAL_RUN", run)
    monkeypatch.setattr(oss, "ROOT", root)
    return root / "evidence" / run / "second_stage.json"


def test_compute_adds_the_old_values_on_the_eval_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _as_eval_run(tmp_path, monkeypatch)
    path.parent.mkdir(parents=True)
    old = [
        {"family": f, "condition": c, "stage1_recall": 0.25, "stage2": {}}
        for c in ("heldout", "in_family")
        for f in FAMILIES
    ]
    path.write_text(json.dumps({"cells": old}))
    got = oss.compute(101, n=N, n_boot=2)
    assert [c["old"] for c in got["cells"]] == [{"stage1_recall": 0.25, "added_recall": {}}] * 12


def test_compute_does_not_skip_missing_old_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _as_eval_run(tmp_path, monkeypatch)
    with pytest.raises(FileNotFoundError):
        oss.compute(101, n=N, n_boot=2)


def test_missing_old_values_are_refused_before_compute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evidence = _fake_repo(tmp_path, monkeypatch)
    (evidence / "second_stage.json").unlink()
    with pytest.raises(oss.Refused, match="second_stage.json"):
        oss.main(["--seed", "9001"])
