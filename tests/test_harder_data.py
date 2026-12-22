"""The evaluation of "harder data" (PREREGISTRATION.md, 2026-12-22, sections C to I).

Nothing here generates an eval seed: real generation is on dev seeds only, and every test of
the approved run replaces the per-data-set function with made-up numbers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import stats

from triage_kit.detectors.features import FEATURE_NAMES
from triage_kit.eval import harder_data as hd
from triage_kit.eval.splits import make_relative_free_splits, make_splits
from triage_kit.generator import FAMILIES, benign
from triage_kit.schema import group_events

ROOT = Path(__file__).resolve().parents[1]
TYPES = list(FAMILIES)
FREE = ["rules:all", "iforest_mean", "squared_z", "more-stage-1"]
SECOND = [*FREE, "random"]
NULL_CELLS = ["gb+sim in-family", "gb+sim relative-free", "rules:all", "iforest_mean", "squared_z"]
SMALL = 2500  # accounts: enough for 400 flags a stage in the test part
REAL_GENERATE = hd.generate


@pytest.fixture(autouse=True)
def _no_eval_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    def guarded(cfg: Any) -> Any:
        assert not 9000 <= cfg.seed < 9200, f"a test tried to generate seed {cfg.seed}"
        return REAL_GENERATE(cfg)

    monkeypatch.setattr(hd, "generate", guarded)


# --- the per-data-set numbers --------------------------------------------------------------


def test_type_numbers_by_hand() -> None:
    # 6 test accounts; the other abuse type outranks T in the shared queue
    of = np.array(["promo_abuse", "promo_abuse", "ato", "ato", "benign", "benign"])
    s1 = np.array([0.9, 0.8, 0.7, 0.2, 0.3, 0.1])
    rules = np.array([0.0, 0.0, 0.0, 1.0, 0.5, 0.0])
    got = hd.type_numbers(of == "ato", of == "benign", s1, {"rules:all": rules}, k=2)
    assert got["stage1_recall"] == 0.0  # both flags go to promo abuse
    assert got["solo_stage1_recall"] == 0.5  # the same scores, ato and benign only
    assert got["k_share"] == pytest.approx(2 / 6)
    assert got["added"]["rules:all"] == 0.5  # ato 0.2 (rule 1.0), then the 0.5 benign
    # random: 2 of the 4 accounts left, 2 of them ato
    assert got["added"]["random"] == pytest.approx(0.5)


@pytest.fixture(scope="module")
def small() -> dict[str, Any]:
    return hd.data_set(101, 0.5, 1.0, n=SMALL)


def test_queue_is_every_test_account_and_each_stage_flags_exactly_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from triage_kit.eval.outlier_second_stage import flag_shares

    seen: list[tuple[int, int, float, float]] = []
    real = hd.two_stage

    def spy(y: Any, s1: Any, s2: Any, w: Any, k: int, k2: int | None = None) -> Any:
        assert k2 is None
        t1, t2 = flag_shares(np.asarray(s1), np.asarray(s2), k, k)
        seen.append((len(s1), k, t1.sum(), t2.sum()))
        return real(y, s1, s2, w, k)

    monkeypatch.setattr(hd, "two_stage", spy)
    got = hd.data_set(101, 0.5, 1.0, n=SMALL)

    g = REAL_GENERATE(hd.config(101, 0.5, 1.0, SMALL))
    labels = {r["account_id"]: r for r in g.labels}
    test = make_splits(g.accounts, labels)[0].test_ids
    assert got["n_test"] == len(test)
    queues = [c for c in seen if c[0] == len(test)]
    # 3 budgets x (6 types + all abuse) x 5 second stages, all on the whole queue
    assert len(queues) == len(seen) == 3 * 7 * 5
    assert {c[1] for c in seen} == {100, 200, 400}
    for _, k, one, two in seen:
        assert one == pytest.approx(k) and two == pytest.approx(k)
    for fam in TYPES:
        cell = got["types"][fam]
        assert cell["count"] == sum(labels[a]["family"] == fam for a in test)
        assert set(cell["K"]) == {"100", "200", "400"}
        for k, v in cell["K"].items():
            assert v["k_share"] == pytest.approx(int(k) / len(test))
            assert set(v["added"]) == set(SECOND)


def test_each_type_is_ranked_by_its_relative_free_model(monkeypatch: pytest.MonkeyPatch) -> None:
    sizes: list[int] = []
    real = hd.FeatureModel.fit_table

    def spy(self: Any, X: Any, y: Any, names: Any, reference: Any = None) -> Any:
        sizes.append(len(y))
        return real(self, X, y, names, reference)

    monkeypatch.setattr(hd.FeatureModel, "fit_table", spy)
    hd.data_set(101, 0.5, 1.0, n=SMALL)
    g = REAL_GENERATE(hd.config(101, 0.5, 1.0, SMALL))
    labels = {r["account_id"]: r for r in g.labels}
    data = group_events(g.accounts, g.events)
    accounts = [ae.account for ae in data]
    folds = make_relative_free_splits(accounts, labels)
    all_types = make_splits(accounts, labels)[0]
    assert sorted(sizes) == sorted(
        [len(all_types.train_ids), *(len(folds[f].train_ids) for f in TYPES)]
    )


def test_the_right_model_s_scores_reach_each_ranking(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every model is replaced by one that scores everybody with the sum of its training
    table, so that the score seen in a ranking says which model made it."""
    g = REAL_GENERATE(hd.config(101, 0.5, 1.0, SMALL))
    labels = {r["account_id"]: r for r in g.labels}
    data = group_events(g.accounts, g.events)
    accounts = [ae.account for ae in data]
    folds = make_relative_free_splits(accounts, labels)
    _, table, _ = hd.feature_table(data, reference=data)
    pos = {ae.account_id: i for i, ae in enumerate(data)}

    def mark(split: Any) -> float:
        return float(table[[pos[a] for a in sorted(split.train_ids)]].sum())

    own = [mark(folds[f]) for f in TYPES]
    full = mark(make_splits(accounts, labels)[0])
    assert len({full, *own}) == 7

    def fit(self: Any, X: Any, y: Any, names: Any, reference: Any = None) -> Any:
        self.mark = float(X.sum())
        return self

    monkeypatch.setattr(hd.FeatureModel, "fit_table", fit)
    monkeypatch.setattr(
        hd.FeatureModel, "predict_table", lambda self, X: np.full(len(X), self.mark)
    )
    ranked: list[tuple[int, float]] = []
    real = hd.type_numbers

    def numbers(positive: Any, benign_: Any, s1: Any, second: Any, k: int) -> Any:
        ranked.append((k, s1[0]))
        return real(positive, benign_, s1, second, k)

    monkeypatch.setattr(hd, "type_numbers", numbers)
    hd.data_set(101, 0.5, 1.0, n=SMALL)
    by_type = [(k, n) for n in own for k in (100, 200, 400)]
    assert ranked == by_type + [(k, full) for k in (100, 200, 400)]

    # at s = 0 the two gb+sim cells of a type take the all-types and the relative-free scores
    seen: list[float] = []

    def auc(y: Any, s: Any) -> float:
        seen.append(s[0])
        return 0.5

    monkeypatch.setattr(hd, "roc_auc", auc)
    monkeypatch.setattr(hd, "generate", lambda cfg: g)
    hd.data_set(101, 0.0, 1.0, n=SMALL)
    assert seen[0::5] == [full] * 6 and seen[1::5] == own


def test_outlier_scores_are_fitted_on_all_accounts(monkeypatch: pytest.MonkeyPatch) -> None:
    g = REAL_GENERATE(hd.config(101, 0.5, 1.0, SMALL))
    labels = {r["account_id"]: r for r in g.labels}
    data = group_events(g.accounts, g.events)
    _, table, _ = hd.feature_table(data, reference=data)
    everyone = hd.outlier_scores(table[:, : len(FEATURE_NAMES)])
    pos = {ae.account_id: i for i, ae in enumerate(data)}
    test = sorted(make_splits([ae.account for ae in data], labels)[0].test_ids)
    te = [pos[a] for a in test]

    ranked: list[Any] = []
    real = hd.type_numbers

    def numbers(positive: Any, benign_: Any, s1: Any, second: Any, k: int) -> Any:
        ranked.append(second)
        return real(positive, benign_, s1, second, k)

    monkeypatch.setattr(hd, "type_numbers", numbers)
    monkeypatch.setattr(hd, "generate", lambda cfg: g)
    hd.data_set(101, 0.5, 1.0, n=SMALL)
    assert ranked
    for second in ranked:
        for name in ("iforest_mean", "squared_z"):
            np.testing.assert_allclose(second[name], everyone[name][te])


def test_data_is_messy_with_the_habit_scale_and_stays_in_memory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Stop(Exception):
        pass

    seen: list[Any] = []

    def stop(cfg: Any) -> Any:
        seen.append(cfg)
        raise Stop

    monkeypatch.setattr(hd, "generate", stop)
    with pytest.raises(Stop):
        hd.data_set(102, 0.5, 2.0)
    assert (seen[0].seed, seen[0].s, seen[0].habit_scale) == (102, 0.5, 2.0)
    assert (seen[0].benign_mode, seen[0].n_accounts) == ("messy", 5000)
    monkeypatch.setattr(hd, "generate", REAL_GENERATE)
    monkeypatch.chdir(tmp_path)
    hd.data_set(101, 0.0, 1.0, n=SMALL)
    assert not list(tmp_path.iterdir())


def test_null_data_set_has_thirty_cells() -> None:
    got = hd.data_set(101, 0.0, 1.0, n=SMALL)
    assert list(got["auc"]) == TYPES
    assert all(list(cells) == NULL_CELLS for cells in got["auc"].values())
    assert all(0.0 <= v <= 1.0 for cells in got["auc"].values() for v in cells.values())


def test_two_runs_of_one_data_set_give_equal_numbers(small: dict[str, Any]) -> None:
    assert hd.data_set(101, 0.5, 1.0, n=SMALL) == small
    json.dumps(small, allow_nan=False)  # plain numbers only
    assert hd.data_set(101, 0.0, 1.0, n=SMALL) == hd.data_set(101, 0.0, 1.0, n=SMALL)


# --- intervals -----------------------------------------------------------------------------


def test_t_interval_by_hand() -> None:
    # mean 2.5, sd 1.2909944, sem 0.6454972, t(3, .975) = 3.1824463, half width 2.0542603
    assert hd.interval([1, 2, 3, 4]) == {"mean": 2.5, "lo": 0.44574, "hi": 4.55426}


def test_t_interval_of_equal_values_is_the_point() -> None:
    assert hd.interval([0.1] * 40) == {"mean": 0.1, "lo": 0.1, "hi": 0.1}


@pytest.mark.parametrize("alpha", [0.05, 0.05 / 30])
def test_t_interval_agrees_with_scipy(alpha: float) -> None:
    x = np.random.default_rng(7).normal(0.3, 0.1, 40)
    lo, hi = stats.t.interval(1 - alpha, 39, loc=x.mean(), scale=stats.sem(x))
    got = hd.interval(list(x), alpha)
    assert got == {"mean": round(float(x.mean()), 6), "lo": round(lo, 6), "hi": round(hi, 6)}


@pytest.mark.parametrize("bad", [[0.1, float("nan")], [0.1]])
def test_no_interval_is_an_error_not_a_verdict(bad: list[float]) -> None:
    with pytest.raises(ValueError, match="no valid result"):
        hd.interval(bad)


# --- question 1 ----------------------------------------------------------------------------


def _q1(rules: Any, iforest: Any, squared: Any, more: Any, random: Any) -> dict[str, Any]:
    return hd.question1(dict(zip(SECOND, (rules, iforest, squared, more, random), strict=True)))


def test_one_method_in_the_bar() -> None:
    got = _q1([0.8] * 3, [0.6] * 3, [0.5] * 3, [0.1] * 3, [0.05] * 3)
    assert got["leader"] == "rules:all" and got["bar"] == ["rules:all"]


def test_several_methods_in_the_bar_are_listed_by_mean() -> None:
    got = _q1([0.6, 0.8, 0.7], [0.8, 0.7, 0.72], [0.1] * 3, [0.1] * 3, [0.05] * 3)
    assert got["leader"] == "iforest_mean" and got["bar"] == ["iforest_mean", "rules:all"]


def test_no_method_beats_random_so_the_bar_is_random() -> None:
    wobble = [0.9, 0.0, 0.0]
    got = _q1(wobble, wobble, [0.1, 0.3, 0.0], [0.2] * 3, [0.2] * 3)
    assert got["bar"] == ["random"]


def test_leader_may_fail_against_random_while_another_method_passes() -> None:
    close = [0.9, 0.1, 0.5]  # always 0.1 behind the leader, so clearly behind it
    got = _q1([1.0, 0.2, 0.6], [0.4] * 3, close, close, [0.1] * 3)
    assert got["leader"] == "rules:all"
    assert got["vs_random"]["rules:all"]["lo"] <= 0 < got["vs_random"]["iforest_mean"]["lo"]
    assert got["bar"] == ["rules:all", "iforest_mean"]


@pytest.mark.parametrize("gap", [0.0, 1e-7])
def test_an_interval_end_at_zero_is_not_above_zero(gap: float) -> None:
    got = _q1([0.5 + gap] * 3, [0.5] * 3, [0.1] * 3, [0.1] * 3, [0.05] * 3)
    assert got["leader_minus"]["iforest_mean"]["lo"] == 0.0
    assert got["bar"] == ["rules:all", "iforest_mean"]
    # the same end against random: not shown to beat it
    none = _q1([0.2 + gap] * 3, [0.2] * 3, [0.1] * 3, [0.1] * 3, [0.2] * 3)
    assert none["bar"] == ["random"]


@pytest.mark.parametrize("first", range(3))
def test_an_exact_tie_for_leader_goes_to_the_first_in_order(first: int) -> None:
    values = [[0.0] * 3] * first + [[0.7, 0.5, 0.6]] + [[0.6, 0.7, 0.5]] * (3 - first)
    got = _q1(*values, [0.05] * 3)
    assert got["leader"] == FREE[first]


def test_random_is_never_the_leader() -> None:
    got = _q1([0.1] * 3, [0.1] * 3, [0.1] * 3, [0.1] * 3, [0.9] * 3)
    assert got["leader"] == "rules:all" and got["bar"] == ["random"]


# --- question 2 and the null control -------------------------------------------------------


@pytest.mark.parametrize(
    "diffs,better", [([0.0] * 3, False), ([1e-7] * 3, False), ([2e-6] * 3, True)]
)
def test_question2_needs_the_whole_interval_above_zero(diffs: list[float], better: bool) -> None:
    assert hd.question2({"ato": diffs})["ato"]["better"] is better


def _auc(misses: list[float]) -> dict[str, dict[str, list[float]]]:
    out = {t: {c: [0.45, 0.55, 0.5] for c in NULL_CELLS} for t in TYPES}
    for t, value in zip(TYPES, misses, strict=False):
        out[t]["rules:all"] = [value] * 3
    return out


@pytest.mark.parametrize("misses,ok", [([], True), ([0.6], True), ([0.6, 0.4], False)])
def test_null_control_voids_the_run_at_two_misses(misses: list[float], ok: bool) -> None:
    got = hd.null_control(_auc(misses))
    assert sum(len(v) for v in got["cells"].values()) == 30
    assert got["n_misses"] == len(misses) and got["passed"] is ok
    assert got["misses"] == [f"{t}: rules:all" for t in TYPES[: len(misses)]]


def test_null_control_uses_the_wider_level() -> None:
    x = [0.52, 0.53, 0.54]  # excludes 0.5 at 95%, not at 0.05/30
    assert hd.interval([v - 0.5 for v in x])["lo"] > 0
    out = _auc([])
    out["ato"]["rules:all"] = x
    assert hd.null_control(out)["n_misses"] == 0


# --- answers and README text ---------------------------------------------------------------


def _check_b(*simple: str, edge: float = 0.80) -> dict[str, Any]:
    cols = {f: {"column": "x", "pr_auc": edge if f in simple else 0.7999} for f in TYPES}
    return {"best_column": {"messy": {str(s): cols for s in (101, 102, 103)}}}


def _fake(
    seed: int,
    s: float,
    scale: float,
    added: tuple[float, float, float, float] = (0.7, 0.6, 0.5, 0.1),
    recall: dict[str, float] | None = None,
    misses: int = 0,
) -> dict[str, Any]:
    """A made-up data set in the shape `data_set` returns."""
    base = {"seed": seed, "s": s, "habit_scale": scale}
    if s == 0.0:
        auc = {t: {c: 0.5 + 0.01 * ((seed % 3) - 1) for c in NULL_CELLS} for t in TYPES}
        for t in TYPES[:misses]:
            auc[t]["squared_z"] = 0.7
        return {**base, "auc": auc}
    second = dict(zip(SECOND, (*added, 0.1), strict=True))
    types = {}
    for t in TYPES:
        r = (recall or {}).get(t, 0.3)
        types[t] = {
            "count": 35,
            "K": {
                k: {
                    "stage1_recall": r,
                    "k_share": int(k) / 2000,
                    "added": second,
                    "solo_stage1_recall": 0.9,
                }
                for k in ("100", "200", "400")
            },
        }
    every = {k: {"stage1_recall": 0.5, "added": second} for k in ("100", "200", "400")}
    return {**base, "n_test": 2000, "types": types, "all_abuse": every}


def _sets(misses: int = 0, **kw: Any) -> list[dict[str, Any]]:
    halves = {0.5: (0.2, 0.6, 0.5, 0.1), 2.0: (0.2, 0.3, 0.8, 0.1)}
    out = []
    for seed, s, scale in hd.jobs((1, 2, 3, 4)):
        extra = {"added": halves[scale]} if scale != 1.0 else kw
        out.append(_fake(seed, s, scale, misses=misses, **extra))
    return out


def test_jobs_are_forty_seeds_by_four_data_sets() -> None:
    got = hd.jobs(range(9101, 9141))
    assert len(got) == len(set(got)) == 160
    assert {(s, h) for _, s, h in got} == {(0.5, 1.0), (0.5, 0.5), (0.5, 2.0), (0.0, 1.0)}
    assert list(hd.EVAL_SEEDS) == list(range(9101, 9141))


def test_answers_hold_every_reported_number_without_a_verdict() -> None:
    got = hd.answers(_sets(), _check_b())
    assert got["valid"] is True
    assert got["question1"]["leader"] == "rules:all"
    assert got["question2"]["ato"]["random"] == 0.1
    assert got["question2"]["ato"]["diff"]["mean"] == 0.2
    rep = got["reported"]
    for name, top in (("half_habits", "iforest_mean"), ("double_habits", "squared_z")):
        assert rep[name]["highest"] == top
        assert set(rep[name]["methods"]) == set(SECOND)
        assert not {"leader", "bar"} & set(rep[name])
    assert set(rep["budgets"]) == {"100", "400"}
    assert rep["all_abuse"]["stage1_recall"]["mean"] == 0.5
    row = got["table"]["ato"]
    assert row["stage1_recall"]["mean"] == 0.3 and row["solo_stage1_recall"]["mean"] == 0.9
    assert set(row["added"]) == set(FREE)


def test_the_questions_and_the_table_are_read_at_200_flags() -> None:
    # every budget has its own numbers: added recall by method, stage-1 recall, solo recall
    by_k = {
        "100": ((0.1, 0.2, 0.9, 0.05), 0.01, 0.11),
        "200": ((0.7, 0.6, 0.5, 0.1), 0.30, 0.90),
        "400": ((0.2, 0.95, 0.3, 0.05), 0.60, 0.99),
    }
    sets = _sets()
    for d in sets:
        if d["s"] != 0.5 or d["habit_scale"] != 1.0:
            continue
        for k, (added, recall, solo) in by_k.items():
            second = dict(zip(SECOND, (*added, 0.1), strict=True))
            for t in TYPES:
                d["types"][t]["K"][k].update(
                    stage1_recall=recall, solo_stage1_recall=solo, added=second
                )
            d["all_abuse"][k] = {"stage1_recall": recall, "added": second}
    got = hd.answers(sets, _check_b())

    q1 = got["question1"]
    assert q1["leader"] == "rules:all" and q1["bar"] == ["rules:all"]
    assert [q1["methods"][m]["mean"] for m in FREE] == [0.7, 0.6, 0.5, 0.1]
    for t in TYPES:
        assert got["question2"][t]["diff"]["mean"] == 0.2  # 0.30 - 200 / 2000
        assert got["question2"][t]["random"] == 0.1
        row = got["table"][t]
        assert row["stage1_recall"]["mean"] == 0.3
        assert row["solo_stage1_recall"]["mean"] == 0.9
        assert [row["added"][m]["mean"] for m in FREE] == [0.7, 0.6, 0.5, 0.1]
    assert got["reported"]["all_abuse"]["stage1_recall"]["mean"] == 0.3
    assert got["reported"]["budgets"]["100"]["highest"] == "squared_z"
    assert got["reported"]["budgets"]["400"]["highest"] == "iforest_mean"


@pytest.mark.parametrize(
    "by_seed,simple",
    [
        ((0.95, 0.70, 0.70), False),  # the best seed passes, the mean 0.783 does not
        ((0.70, 0.95, 0.70), False),
        ((0.70, 0.70, 0.95), False),
        ((0.79, 0.82, 0.82), True),  # one seed is below, the mean 0.81 is not
        ((0.82, 0.79, 0.82), True),
        ((0.82, 0.82, 0.79), True),
    ],
)
def test_the_simple_measure_is_judged_on_the_mean_of_the_three_seeds(
    by_seed: tuple[float, float, float], simple: bool
) -> None:
    check = _check_b()
    check["best_column"]["messy"] = {
        str(seed): {f: {"column": "x", "pr_auc": value if f == "scraping" else 0.5} for f in TYPES}
        for seed, value in zip((101, 102, 103), by_seed, strict=True)
    }
    assert hd.simple_measure_types(check) == (["scraping"] if simple else [])


def test_readme_for_a_clear_leader_with_both_question2_sentences() -> None:
    recall = {"ato": 0.004, "review_ring": 0.085}
    answers = hd.answers(_sets(recall=recall), _check_b("card_testing", "ato"))
    text = hd.readme_text(answers)
    assert text.startswith("## Harder data\n\nWe made our synthetic data harder")
    assert (
        "Averaged over the six abuse types, the hand-written rules added the most abuse the model "
        "had not trained on. Any later language-model reviewer has to beat the hand-written rules."
    ) in text
    assert (
        "With half as many odd accounts the highest-scoring second method was IsolationForest, "
        "and with twice as many it was the sum of squared z-scores."
    ) in text
    assert "Picking 200 accounts at random would catch about 10% of any type." in text
    assert (
        "In the shared queue, the model did better than random picks on promo abuse (30%), "
        "scraping (30%), card testing (30%) and template operator (30%)."
    ) in text
    assert (
        "In the shared queue, this test did not show the model doing better than random picks on "
        "account takeover (under 1%) and review ring (9%)."
    ) in text
    assert "One simple measure still separates account takeover and card testing well." in text
    assert "| account takeover | 0.004 (0.004 to 0.004) | 0.900 (0.900 to 0.900) |" in text
    assert len([x for x in text.splitlines() if x.startswith("| ")]) == 7  # header and types


@pytest.mark.parametrize("better", [TYPES, [], TYPES[:1]])
def test_readme_question2_sentences_appear_only_with_a_type(better: list[str]) -> None:
    recall = {t: (0.3 if t in better else 0.05) for t in TYPES}
    text = hd.readme_text(hd.answers(_sets(recall=recall), _check_b()))
    assert ("the model did better than random picks on" in text) is bool(better)
    assert ("did not show the model doing better" in text) is (len(better) < 6)
    assert "One simple measure" not in text


def test_readme_for_one_simple_type_and_for_several_methods() -> None:
    same = (0.7, 0.7, 0.1, 0.1)
    text = hd.readme_text(hd.answers(_sets(added=same), _check_b("scraping")))
    assert (
        "The hand-written rules and IsolationForest were the strongest second methods. This test "
        "did not show that the hand-written rules, which scored highest, added more than the other "
        "methods named here. Any later language-model reviewer has to beat each of them."
    ) in text
    assert "One simple measure still separates scraping well." in text


def test_readme_when_no_method_beats_random() -> None:
    text = hd.readme_text(hd.answers(_sets(added=(0.1, 0.1, 0.05, 0.1)), _check_b()))
    assert "None of the free methods was shown to add more than picking accounts at random." in text
    assert "has to beat" not in text
    assert "With half as many odd accounts" in text


@pytest.mark.parametrize("added", [(0.7, 0.6, 0.5, 0.1), (0.7, 0.7, 0.1, 0.1), (0.1,) * 4])
def test_two_null_misses_give_no_valid_result_whatever_the_rest_says(
    added: tuple[float, float, float, float],
) -> None:
    got = hd.answers(_sets(misses=2, added=added), _check_b("ato"))
    assert got["valid"] is False
    assert hd.readme_text(got) == (
        "## Harder data\n\nA planned test on harder synthetic data gave no valid result. "
        "See docs/FINDINGS.md.\n"
    )
    assert hd.answers(_sets(misses=1, added=added), _check_b())["valid"] is True


@pytest.mark.parametrize(
    "value,text",
    [
        (0.0, "under 1%"),
        (0.0049, "under 1%"),
        (0.005, "1%"),
        (0.125, "13%"),
        (0.135, "14%"),
        (0.1249, "12%"),
        (1.0, "100%"),
    ],
)
def test_percentages_are_whole_numbers_halves_up(value: float, text: str) -> None:
    assert hd.percent(value) == text


def test_lists_join_with_commas_and_and() -> None:
    assert [hd.join(list("abc"[:n])) for n in (1, 2, 3)] == ["a", "a and b", "a, b and c"]


def test_type_names() -> None:
    assert [hd.TYPE_NAMES[t] for t in TYPES] == [
        "account takeover",
        "review ring",
        "promo abuse",
        "scraping",
        "card testing",
        "template operator",
    ]


def test_every_fixed_sentence_is_the_entry_s_word_for_word() -> None:
    entry = (ROOT / "PREREGISTRATION.md").read_text().split("### 2026-12-22: harder data")[1]
    section = entry.split("#### G. README text")[1].split("#### H.")[0]
    plain = re.sub(r"\s+", " ", section)
    for sentence in hd.SENTENCES.values():
        assert sentence in plain, sentence
    for name in hd.METHOD_NAMES.values():
        assert f'"{name}"' in plain, name
    for heading in ("Harder data", "stage-1 recall", "recall with only ordinary competitors"):
        assert heading in plain
    assert "added recall" in plain


# --- the approved run and the dev run ------------------------------------------------------


@pytest.fixture
def approved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, float, float]]:
    """A repo state in which the approved run is allowed, in a temporary folder. The data sets
    are made up and `calls` records each one; real generation stops."""
    calls: list[tuple[int, float, float]] = []

    def fake(seed: int, s: float, scale: float) -> dict[str, Any]:
        calls.append((seed, s, scale))
        return _fake(seed, s, scale)

    def no_world(*a: Any, **k: Any) -> Any:
        raise AssertionError("generation was started")

    evidence = tmp_path / "evidence"
    (evidence / "harder_data").mkdir(parents=True)
    check = {"passed": True, "tree_clean": True, "code_hash": hd.check_b.code_hash(), **_check_b()}
    (evidence / "harder_data" / "check_b.json").write_text(json.dumps(check))
    monkeypatch.setattr(benign, "make_world", no_world)
    monkeypatch.setattr(hd, "data_set", fake)
    monkeypatch.setattr(hd, "EVIDENCE", evidence)
    monkeypatch.setattr(hd, "tree_changes", lambda: "")
    monkeypatch.setattr(hd, "git_commit", lambda: "c0ffee")
    return calls


def _out(tmp: Path) -> Path:
    return tmp / "evidence" / "harder_data" / "results.json"


def test_approved_run_writes_once_then_prints(
    approved: list[Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert hd.main([], workers=1) == 0
    assert approved == hd.jobs(range(9101, 9141))
    out = capsys.readouterr().out
    assert "1 of 160 data sets done" in out and "160 of 160 data sets done" in out
    r = json.loads(_out(tmp_path).read_text())
    assert len(r["data_sets"]) == 160
    assert r["answers"]["valid"] is True and r["readme"] == hd.readme_text(r["answers"])
    assert r["readme"] in out
    assert r["commit"] == "c0ffee"
    assert set(r["versions"]) == {"python", "numpy", "scipy", "scikit-learn"}
    assert r["settings"]["k"] == 200 and r["settings"]["eval_seeds"] == [9101, 9140]
    assert r["check_b_code_hash"] == hd.check_b.code_hash()
    assert r["started"] <= r["ended"]
    assert "note" not in r
    assert not list(_out(tmp_path).parent.glob("*.tmp"))
    approved.clear()
    assert hd.main([], workers=1) == 2 and approved == []  # never twice


def _edit_check(tmp: Path, **change: Any) -> None:
    p = tmp / "evidence" / "harder_data" / "check_b.json"
    p.write_text(json.dumps({**json.loads(p.read_text()), **change}))


def _prereg(change: tuple[str, str]) -> Any:
    def apply(tmp: Path, mp: pytest.MonkeyPatch) -> None:
        text = (ROOT / "PREREGISTRATION.md").read_text()
        assert change[0] in text
        (tmp / "PREREG.md").write_text(text.replace(*change))
        mp.setattr(hd, "PREREG", tmp / "PREREG.md")

    return apply


BROKEN: dict[str, tuple[Any, str]] = {
    "dirty tree": (
        lambda t, mp: mp.setattr(hd, "tree_changes", lambda: "?? x"),
        "not clean",
    ),
    "results exist": (lambda t, mp: _out(t).write_text("{}"), "made once"),
    "no check B": (
        lambda t, mp: (t / "evidence" / "harder_data" / "check_b.json").unlink(),
        "check B",
    ),
    "check B failed": (lambda t, mp: _edit_check(t, passed=False), "did not pass"),
    "check B unclean": (lambda t, mp: _edit_check(t, tree_clean=False), "clean tree"),
    "code changed": (lambda t, mp: _edit_check(t, code_hash="0" * 64), "changed"),
    "yaml seeds": (_prereg(("last: 9140}", "last: 9139}")), "eval_seeds"),
    "yaml s": (_prereg(("s: 0.5, k: 200}", "s: 0.4, k: 200}")), "disagrees on: s"),
    "yaml k": (_prereg(("s: 0.5, k: 200}", "s: 0.5, k: 50}")), "disagrees on: k"),
    "no yaml": (_prereg(("harder_data: {eval", "other: {eval")), "eval_seeds, k, s"),
}


def test_the_dirty_tree_check_counts_untracked_files() -> None:
    from triage_kit.eval.outlier_second_stage import tree_changes

    assert hd.tree_changes is tree_changes


@pytest.mark.parametrize("case", sorted(BROKEN))
def test_every_refusal_comes_before_any_generation(
    case: str,
    approved: list[Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    broken, message = BROKEN[case]
    broken(tmp_path, monkeypatch)
    before = sorted(p for p in tmp_path.rglob("*"))
    assert hd.main([], workers=1) == 2
    assert approved == []
    assert message in capsys.readouterr().err
    assert sorted(p for p in tmp_path.rglob("*")) == before


@pytest.mark.parametrize("argv", [["--out", "x.json"], ["--dev"], ["--seed", "9101"]])
def test_other_arguments_start_nothing(argv: list[str], approved: list[Any]) -> None:
    with pytest.raises(SystemExit) as e:
        hd.main(argv, workers=1)
    assert e.value.code == 2 and approved == []


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt, SystemExit])
def test_a_failing_worker_leaves_no_file_and_prints_no_number(
    error: type[BaseException],
    approved: list[Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def boom(seed: int, s: float, scale: float) -> dict[str, Any]:
        if (seed, s, scale) == (9102, 0.5, 2.0):
            raise error("recall was 0.987654")
        return _fake(seed, s, scale)

    monkeypatch.setattr(hd, "data_set", boom)
    before = sorted(tmp_path.rglob("*"))
    assert hd.main([], workers=1) == 1
    text = "".join(capsys.readouterr())
    assert f"failed: {error.__name__} at seed 9102, s 0.5, habit scale 2.0" in text
    assert "0.987654" not in text and "leader" not in text
    assert sorted(tmp_path.rglob("*")) == before


def test_a_failure_after_the_workers_leaves_no_file_and_prints_no_number(
    approved: list[Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def boom(*a: Any) -> Any:
        raise ValueError("leader had 0.987654")

    monkeypatch.setattr(hd, "answers", boom)
    assert hd.main([], workers=1) == 1
    text = "".join(capsys.readouterr())
    assert "failed: ValueError" in text and "0.987654" not in text
    assert not _out(tmp_path).exists()


def _pool_fn(seed: int, s: float, scale: float) -> int:
    if seed == 3:
        raise RuntimeError("0.987654")
    return seed * 10


def test_parallel_workers_keep_order_and_hide_the_message(
    capsys: pytest.CaptureFixture[str],
) -> None:
    jobs = [(i, 0.5, 1.0) for i in (1, 2)]
    assert hd.run_jobs(jobs, _pool_fn, 2) == [10, 20]
    with pytest.raises(hd.WorkerFailed) as e:
        hd.run_jobs([*jobs, (3, 0.0, 1.0)], _pool_fn, 2)
    assert str(e.value) == "RuntimeError at seed 3, s 0.0, habit scale 1.0"
    assert "0.987654" not in "".join(capsys.readouterr())


def test_the_eval_worker_opens_the_sealed_seeds_and_the_dev_path_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Generating(Exception):
        pass

    def stop(*a: Any, **k: Any) -> Any:
        raise Generating

    monkeypatch.setattr(benign, "make_world", stop)  # the first step of generation
    monkeypatch.setattr(hd, "generate", REAL_GENERATE)
    with pytest.raises(Generating):
        hd._eval_data_set(9101, 0.5, 1.0)
    from triage_kit.generator import SealedSeedError

    with pytest.raises(SealedSeedError):
        hd.data_set(9101, 0.5, 1.0)


def test_dev_run_uses_dev_seeds_and_is_marked(approved: list[Any], tmp_path: Path) -> None:
    out = tmp_path / "dev.json"
    assert hd.main(["--dev", "--out", str(out)], workers=1) == 0
    assert approved == hd.jobs((101, 102, 103))
    r = json.loads(out.read_text())
    assert r["note"] == "dev, not a result"
    assert r["readme"].startswith("dev, not a result\n")
    assert not _out(tmp_path).exists()


@pytest.mark.parametrize(
    "where", ["x.json", "harder_data/results.json", "new/deep/x.json", "../evidence/x.json"]
)
def test_dev_run_cannot_write_into_evidence(
    where: str, approved: list[Any], tmp_path: Path
) -> None:
    evidence = tmp_path / "evidence"
    (tmp_path / "link").symlink_to(evidence)
    paths = [evidence / where, tmp_path / "link" / Path(where).name]
    if (tmp_path / "EVIDENCE").exists():  # a case-insensitive file system
        paths.append(tmp_path / "EVIDENCE" / "x.json")
    before = sorted(evidence.rglob("*"))
    for path in paths:
        assert hd.main(["--dev", "--out", str(path)], workers=1) == 2, path
    assert approved == [] and sorted(evidence.rglob("*")) == before
