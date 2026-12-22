"""Check B (PREREGISTRATION.md, "harder data", section B): pass and fail logic on made-up
values, and plumbing on a stub or on standard data. No check value of messy data is read here."""

from __future__ import annotations

import copy
import json
import math
import shutil
from pathlib import Path
from typing import Any

import pytest

from triage_kit.generator import FAMILIES

SEEDS = (101, 102, 103)
HABITS = {  # habit: (rule, holders, fired) comfortably inside the range
    "forgotten_password": ("failed_login_burst", 100, 50),
    "expired_card": ("declined_payment_burst", 100, 71),
    "power_browser": ("page_velocity", 100, 97),
    "bought_elsewhere": ("reviews_without_purchase", 100, 100),
    "coupon_hunter": ("promo_codes_at_signup", 100, 100),
    "bulk_seller": ("machine_steady_pace", 100, 80),
}


def _cb() -> Any:
    from triage_kit.eval import check_b

    return check_b


def _values() -> dict[str, Any]:
    def table(v: float) -> dict[str, Any]:
        return {str(sd): {f: {"c1": v, "c2": v} for f in FAMILIES} for sd in SEEDS}

    return {
        "oracle": {str(sd): {f: 0.99 for f in FAMILIES} for sd in SEEDS},
        "half_messy": table(0.5),
        "half_standard": table(0.99),  # standard is published, never judged
        "zero": table(0.5),
        "habits": {h: {"rule": r, "holders": n, "fired": k} for h, (r, n, k) in HABITS.items()},
    }


def test_good_values_pass_all_four() -> None:
    assert _cb().judge(_values()) == {"1": True, "2": True, "3": True, "4": True}


def _only_fails(v: dict[str, Any], check: str) -> None:
    got = _cb().judge(v)
    assert got == {k: k != check for k in "1234"}


@pytest.mark.parametrize("x,ok", [(0.90, True), (0.8999999, False), (math.nan, False)])
def test_check_1_threshold(x: float, ok: bool) -> None:
    v = _values()
    v["oracle"]["103"]["ato"] = x
    assert _cb().judge(v)["1"] is ok
    if not ok:
        _only_fails(v, "1")


@pytest.mark.parametrize("x,ok", [(0.95, False), (0.9499999, True), (math.nan, False)])
def test_check_2_threshold(x: float, ok: bool) -> None:
    v = _values()
    v["half_messy"]["102"]["scraping"]["c2"] = x
    assert _cb().judge(v)["2"] is ok
    if not ok:
        _only_fails(v, "2")


@pytest.mark.parametrize(
    "x,ok",
    [(0.35, True), (0.65, True), (0.3499999, False), (0.6500001, False), (math.nan, False)],
)
def test_check_3_threshold(x: float, ok: bool) -> None:
    v = _values()
    v["zero"]["101"]["card_testing"]["c1"] = x
    assert _cb().judge(v)["3"] is ok
    if not ok:
        _only_fails(v, "3")


@pytest.mark.parametrize(
    "habit,fired,ok",
    [
        ("forgotten_password", 40, True),
        ("forgotten_password", 39, False),
        ("forgotten_password", 60, True),
        ("forgotten_password", 61, False),
        ("expired_card", 61, True),
        ("expired_card", 60, False),
        ("expired_card", 81, True),
        ("expired_card", 82, False),
        ("power_browser", 90, True),
        ("power_browser", 89, False),
        ("bought_elsewhere", 95, True),
        ("bought_elsewhere", 94, False),
        ("coupon_hunter", 95, True),
        ("coupon_hunter", 94, False),
        ("bulk_seller", 60, True),
        ("bulk_seller", 59, False),
    ],
)
def test_check_4_thresholds(habit: str, fired: int, ok: bool) -> None:
    v = _values()
    v["habits"][habit]["fired"] = fired
    assert _cb().judge(v)["4"] is ok


def test_a_habit_nobody_holds_fails_check_4() -> None:
    v = _values()
    v["habits"]["bulk_seller"].update(holders=0, fired=0)
    _only_fails(v, "4")


@pytest.mark.parametrize("key,check", [("oracle", "1"), ("half_messy", "2"), ("zero", "3")])
def test_missing_values_fail(key: str, check: str) -> None:
    v = _values()
    v[key] = {}
    assert _cb().judge(v)[check] is False


def test_the_rules_named_for_the_habits_are_in_the_rules_file() -> None:
    from triage_kit.detectors.rules import load_rules

    cb = _cb()
    assert {h: r for h, (r, _, _) in cb.HABIT_RULES.items()} == {
        h: r for h, (r, _, _) in HABITS.items()
    }
    assert {r for r, _, _ in cb.HABIT_RULES.values()} <= {r.id for r in load_rules()}


# ------------------------------------------------------------------ one data set, standard mode


@pytest.mark.parametrize("s", [0.0, 0.5, 1.0])
def test_collect_on_standard_data(s: float) -> None:
    got = _cb().collect(101, s, "standard", n=600)
    if s == 1.0:
        assert set(got["oracle"]) == set(FAMILIES)
        assert set(got["habits"]) == set(HABITS)
        for h in got["habits"].values():
            assert 0 <= h["fired"] <= h["holders"]
    else:
        assert set(got["columns"]) == set(FAMILIES)
        for cols in got["columns"].values():
            assert len(cols) == 35 and "template_sim" in cols
            assert not {"template_sim_v2", "template_sim_v3"} & set(cols)
            assert all(0 <= x <= 1 for x in cols.values())
    json.dumps(got)


def test_a_column_is_ranked_either_way() -> None:
    import numpy as np

    y = np.array([1, 1, 0, 0, 0, 0])
    x = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    assert _cb().either_way(y, x) == 1.0
    assert _cb().either_way(y, -x) == 1.0


def test_jobs_cover_every_seed_at_every_needed_level() -> None:
    assert sorted(_cb().jobs(SEEDS)) == sorted(
        (sd, s, mode)
        for sd in SEEDS
        for s, mode in [(1.0, "messy"), (0.5, "messy"), (0.5, "standard"), (0.0, "messy")]
    )


# ------------------------------------------------------------------ whole run on a stub


def stub(seed: int, s: float, mode: str, n: int = 5000) -> dict[str, Any]:
    if s == 1.0:
        return {
            "oracle": {f: 0.99 for f in FAMILIES},
            "habits": {
                h: {"rule": r, "holders": k_n, "fired": k} for h, (r, k_n, k) in HABITS.items()
            },
        }
    return {"columns": {f: {"c1": 0.4, "c2": 0.5} for f in FAMILIES}}


def bad_stub(seed: int, s: float, mode: str, n: int = 5000) -> dict[str, Any]:
    out = copy.deepcopy(stub(seed, s, mode, n))
    if s == 1.0:
        out["oracle"]["ato"] = 0.1
    return out


@pytest.mark.parametrize("workers", [1, 3])
def test_run_writes_every_value_and_passes(tmp_path: Path, workers: int) -> None:
    out = tmp_path / "check_b.json"
    assert _cb().main([], collector=stub, out=out, workers=workers) == 0
    d = json.loads(out.read_text())
    assert d["passed"] is True and d["checks"] == {k: True for k in "1234"}
    assert d["seeds"] == list(SEEDS)
    assert d["values"]["habits"]["bulk_seller"] == {
        "rule": "machine_steady_pace",
        "holders": 300,
        "fired": 240,
    }  # pooled over the three seeds
    assert set(d["values"]) == {"oracle", "half_messy", "half_standard", "zero", "habits"}
    assert d["best_column"]["messy"]["101"]["ato"] == {"column": "c2", "pr_auc": 0.5}
    assert d["best_column"]["standard"]["103"]["scraping"]["column"] == "c2"
    assert len(d["commit"]) == 40 and isinstance(d["tree_clean"], bool)
    assert d["code_hash"] == _cb().code_hash()


def test_run_exits_1_on_a_failed_check(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "check_b.json"
    assert _cb().main([], collector=bad_stub, out=out, workers=1) == 1
    d = json.loads(out.read_text())
    assert d["passed"] is False and d["checks"]["1"] is False
    assert "FAIL" in capsys.readouterr().out


def test_each_check_reads_its_own_data_set() -> None:
    level = {(0.5, "messy"): 0.11, (0.5, "standard"): 0.22, (0.0, "messy"): 0.33}
    got = {
        (sd, s, mode): stub(sd, s, mode)
        if s == 1.0
        else {"columns": {f: {"c1": level[(s, mode)] + sd} for f in FAMILIES}}
        for sd, s, mode in _cb().jobs(SEEDS)
    }
    v = _cb().assemble(SEEDS, got)
    for key, x in (("half_messy", 0.11), ("half_standard", 0.22), ("zero", 0.33)):
        assert v[key] == {str(sd): {f: {"c1": x + sd} for f in FAMILIES} for sd in SEEDS}


def test_check_4_counts_ordinary_holders_only() -> None:
    """Holder counts only: how often they fire their rule is not looked at here."""
    from triage_kit.generator import GeneratorConfig, generate
    from triage_kit.generator.habits import held_habits

    g = generate(GeneratorConfig(seed=101, s=1.0, n_accounts=2000, benign_mode="messy"))
    want = dict.fromkeys(HABITS, 0)
    abusive = dict(want)
    for r in g.labels:
        for h in held_habits(101, r["account_id"]):
            (abusive if r["is_abuse"] else want)[h] += 1
    assert sum(abusive.values()) > 0  # otherwise this test could not tell the two apart
    got = _cb().collect(101, 1.0, "messy", n=2000)["habits"]
    assert {h: c["holders"] for h, c in got.items()} == want


def test_cli_takes_no_arguments(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        _cb().main(["--seed", "9101"], collector=stub, out=tmp_path / "x.json")


@pytest.mark.parametrize(
    "name",
    [
        "generator/benign.py",
        "generator/habits.py",
        "eval/oracle.py",
        "eval/metrics.py",
        "eval/check_b.py",
        "detectors/features.py",
        "detectors/similarity.py",
        "detectors/rules.yaml",
    ],
)
def test_code_hash_changes_with_each_hashed_file(name: str, tmp_path: Path) -> None:
    src = Path(__file__).resolve().parents[1] / "src" / "triage_kit"
    copied = tmp_path / "triage_kit"
    shutil.copytree(src, copied, ignore=shutil.ignore_patterns("__pycache__"))
    before = _cb().code_hash(copied)
    assert before == _cb().code_hash()
    with (copied / name).open("a") as f:
        f.write("\n# changed\n")
    assert _cb().code_hash(copied) != before
