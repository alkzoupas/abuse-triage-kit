"""The evaluation of "harder data" (PREREGISTRATION.md, 2026-12-22, sections C to I).
Exploratory. No LLM is called.

    python -m triage_kit.eval.harder_data --dev --out results/dev.json   # dev seeds, not a result
    python -m triage_kit.eval.harder_data                                # the one approved run

The approved run uses the sealed seeds 9101 to 9140, once, from a clean tree, with a check B
pass for this code. It creates evidence/harder_data/results.json at the end, never over an
existing file, and then prints the answers. Until then it prints only how many data sets are
done. A failure prints the exception's type and where it was raised, never its message.

Nothing here reads or writes data/. This file is not part of check B's hash.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import traceback
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import scipy
import sklearn
from scipy import stats

from triage_kit.detectors.feature_model import FeatureModel
from triage_kit.detectors.features import FEATURE_NAMES, feature_table
from triage_kit.detectors.rules import RulesDetector
from triage_kit.eval import check_b
from triage_kit.eval.metrics import roc_auc
from triage_kit.eval.outlier_second_stage import (
    flag_shares,
    git_commit,
    outlier_scores,
    tree_changes,
)
from triage_kit.eval.run_eval import ROOT
from triage_kit.eval.second_stage import STAGE1, Arr, take_top_k, two_stage
from triage_kit.eval.splits import make_relative_free_splits, make_splits
from triage_kit.generator import (
    FAMILIES,
    SEALED_SEEDS,
    GeneratorConfig,
    generate,
    sealed_seeds_allowed,
)
from triage_kit.generator.habits import held_habits
from triage_kit.report import load_prereg
from triage_kit.schema import Account, Event, group_events

EVAL_SEEDS = SEALED_SEEDS
DEV_SEEDS = (101, 102, 103)
S = 0.5
NULL_S = 0.0
K = 200  # flags per stage
BUDGETS = (100, 200, 400)
HABIT_SCALES = (1.0, 0.5, 2.0)  # the first is the main run
N_ACCOUNTS = 5000
WORKERS = 8
NULL_ALPHA = 0.05 / 30
SIMPLE_MEASURE = 0.80  # a type's best single column in check B, mean over the dev seeds
PREREG_ENTRY: dict[str, Any] = {
    "eval_seeds": {"first": EVAL_SEEDS[0], "last": EVAL_SEEDS[-1]},
    "s": S,
    "k": K,
}

EVIDENCE = ROOT / "evidence"
PREREG = ROOT / "PREREGISTRATION.md"
DEV_NOTE = "dev, not a result"
TABLE_NOTE = "Each number: mean (95% interval)."
# Check B depends on these too, but its hash leaves them out.
UNHASHED = ("detectors/rules.py", "schema.py")

# The second stages that compete, in the order that breaks an exact tie for leader.
METHODS = ("rules:all", "iforest_mean", "squared_z", "more-stage-1")
RANDOM = "random"
STAGES = ("stage1", *METHODS, RANDOM)
# Who a flag went to: each abuse type, and ordinary accounts with and without an odd habit.
GROUPS = (*FAMILIES, "ordinary_habit", "ordinary_no_habit")
NULL_CELLS = ("gb+sim in-family", "gb+sim relative-free", "rules:all", "iforest_mean", "squared_z")
METHOD_NAMES = {
    "rules:all": "the hand-written rules",
    "iforest_mean": "IsolationForest",
    "squared_z": "the sum of squared z-scores",
    "more-stage-1": "letting the model flag more",
}
TYPE_NAMES = {
    "ato": "account takeover",
    "review_ring": "review ring",
    "promo_abuse": "promo abuse",
    "scraping": "scraping",
    "card_testing": "card testing",
    "template_operator": "template operator",
}
# Section G, word for word; [...] marks what gets filled in.
SENTENCES = {
    "intro": (
        "We made our synthetic data harder and tested on it. A data set here is one freshly "
        "generated marketplace of 5,000 made-up accounts. We used 40, all from one generator, so "
        "they share its assumptions. We gave some ordinary accounts odd habits, such as browsing "
        "very fast. We chose these habits so that each one can trip one of our hand-written "
        "rules, so this data is harder on the rules than on the other methods. All abuse types "
        "compete for one review queue. A model flags 200 accounts, then a free second method "
        "flags 200 of the rest. To test a type of abuse, we left it and similar types out of the "
        "model's training. No language model has been run on this data."
    ),
    "one": (
        "Averaged over the six abuse types, [method] added the most abuse the model had not "
        "trained on. Any later language-model reviewer has to beat [method]."
    ),
    "several": (
        "[Methods] were the strongest second methods. This test did not show that [leader], "
        "which scored highest, added more than the other methods named here. Any later "
        "language-model reviewer has to beat each of them."
    ),
    "none": "None of the free methods was shown to add more than picking accounts at random.",
    "scales": (
        "With half as many odd accounts the highest-scoring second method was [X], and with "
        "twice as many it was [Y]."
    ),
    "random": (
        "Picking 200 accounts at random would catch about [R]% of any type. A low figure can "
        "also mean that other abuse took the flags."
    ),
    "better": (
        "In the shared queue, the model did better than random picks on [types with percentages]."
    ),
    "not_better": (
        "In the shared queue, this test did not show the model doing better than random picks on "
        "[types with percentages]."
    ),
    "simple": "One simple measure still separates [types] well.",
    "invalid": (
        "A planned test on harder synthetic data gave no valid result. See docs/FINDINGS.md."
    ),
}

Job = tuple[int, float, float]  # seed, s, habit scale
DataSet = dict[str, Any]


# --- one data set --------------------------------------------------------------------------


def config(seed: int, s: float, habit_scale: float, n: int = N_ACCOUNTS) -> GeneratorConfig:
    return GeneratorConfig(
        seed=seed, s=s, n_accounts=n, benign_mode="messy", habit_scale=habit_scale
    )


def _scorers(s1: Arr, second: Mapping[str, Arr]) -> dict[str, Arr]:
    """Every second stage. Random is one tie block, so its expectation is exact."""
    return {**second, "more-stage-1": s1, RANDOM: np.zeros(len(s1))}


def flag_weights(
    group: npt.NDArray[np.str_], s1: Arr, second: Mapping[str, Arr], k: int
) -> dict[str, dict[str, float]]:
    """For stage 1 and each second stage: how many of its k flags went to each of GROUPS."""

    def by_group(taken: Arr) -> dict[str, float]:
        return {g: float(np.sum(taken[group == g])) for g in GROUPS}

    out: dict[str, dict[str, float]] = {}
    for name, s2 in _scorers(s1, second).items():
        first, then = flag_shares(s1, s2, k, k)
        out.setdefault("stage1", by_group(first))  # the same for every second stage
        out[name] = by_group(then)
    return out


def data_digest(
    accounts: Sequence[Account], events: Sequence[Event], labels: Sequence[Mapping[str, Any]]
) -> str:
    """SHA-256 of a data set's records. Each kind's lines are sorted, so that the order the
    records come in does not count."""

    def rows(records: Sequence[Any], kind: type) -> list[list[Any]]:
        names = [f.name for f in fields(kind)]
        return [[getattr(r, n) for n in names] for r in records]

    h = hashlib.sha256()
    for name, records in (
        ("accounts", rows(accounts, Account)),
        ("events", rows(events, Event)),
        ("labels", [dict(r) for r in labels]),
    ):
        h.update(f"{name}\0{len(records)}\0".encode())
        for line in sorted(json.dumps(r, sort_keys=True, separators=(",", ":")) for r in records):
            h.update(line.encode() + b"\n")
    return h.hexdigest()


def type_numbers(
    positive: npt.NDArray[np.bool_],
    benign: npt.NDArray[np.bool_],
    s1: Arr,
    second: Mapping[str, Arr],
    k: int,
) -> dict[str, Any]:
    """What stage 1 and each second stage catch of the `positive` accounts when the whole queue
    is ranked, and what stage 1 alone catches when only they and the benign accounts are."""
    y = positive.astype(int)
    scorers = _scorers(s1, second)
    ones = np.ones(len(y))
    got = {name: two_stage(y, s1, s2, ones, k) for name, s2 in scorers.items()}
    alone = positive | benign
    taken = take_top_k(s1[alone], np.ones(int(alone.sum())), k)
    n_pos = int(y.sum())
    return {
        "stage1_recall": got[RANDOM]["stage1_recall"],
        "k_share": k / len(y),
        "added": {name: v["added_recall"] for name, v in got.items()},
        "solo_stage1_recall": float(np.sum(taken * y[alone])) / n_pos if n_pos else float("nan"),
    }


def data_set(seed: int, s: float, habit_scale: float, n: int = N_ACCOUNTS) -> DataSet:
    """Every number one data set contributes, computed in memory. s = 0.5: recalls at each
    budget. s = 0: the null control's ROC-AUCs. A sealed seed is refused unless the caller has
    opened it."""
    if s not in (S, NULL_S):
        raise ValueError(f"harder data has no use for s = {s}")
    g = generate(config(seed, s, habit_scale, n))
    data = group_events(g.accounts, g.events)
    labels = {r["account_id"]: r for r in g.labels}
    accounts = [ae.account for ae in data]
    all_types = make_splits(accounts, labels)[0]
    hidden = make_relative_free_splits(accounts, labels)
    _, X, names = feature_table(data, reference=data)

    pos = {ae.account_id: i for i, ae in enumerate(data)}
    test_ids = sorted(all_types.test_ids)  # the queue: every test account
    te = np.array([pos[a] for a in test_ids])

    def fit(train_ids: Iterable[str]) -> Arr:
        ids = sorted(train_ids)
        y = np.array([int(labels[a]["is_abuse"]) for a in ids])
        model = FeatureModel(STAGE1).fit_table(X[[pos[a] for a in ids]], y, names)
        return np.asarray(model.predict_table(X[te]), dtype=float)

    in_family = fit(all_types.train_ids)
    relative_free = {fam: fit(hidden[fam].train_ids) for fam in FAMILIES}

    base = X[:, : len(FEATURE_NAMES)]
    outliers = outlier_scores(base)  # fitted on all accounts
    rules = RulesDetector(seen_families=FAMILIES)  # every rule on, whatever the fold
    second: dict[str, Arr] = {
        "rules:all": np.asarray(rules.score_many([data[i] for i in te], base[te]), dtype=float),
        "iforest_mean": outliers["iforest_mean"][te],
        "squared_z": outliers["squared_z"][te],
    }
    family = np.array([labels[a]["family"] for a in test_ids])
    benign = family == "benign"
    group = np.array(
        [
            f
            if f != "benign"
            else ("ordinary_habit" if held_habits(seed, a, habit_scale) else "ordinary_no_habit")
            for a, f in zip(test_ids, family, strict=True)
        ]
    )

    def trained(ids: Iterable[str]) -> dict[str, int]:
        n_of = Counter(labels[a]["family"] for a in ids)
        return {**{f: n_of[f] for f in FAMILIES}, "ordinary": n_of["benign"]}

    out: DataSet = {
        "seed": seed,
        "s": s,
        "habit_scale": habit_scale,
        "data_sha256": data_digest(g.accounts, g.events, g.labels),
        "train_counts": {
            "all_types": trained(all_types.train_ids),
            **{f"relative_free_{f}": trained(hidden[f].train_ids) for f in FAMILIES},
        },
        "test_counts": {name: int(np.sum(group == name)) for name in GROUPS},
    }

    if s == NULL_S:
        auc: dict[str, dict[str, float]] = {}
        for fam in FAMILIES:
            idx = np.flatnonzero(benign | (family == fam))
            y = (family[idx] == fam).astype(int)
            scores = (in_family, relative_free[fam], *second.values())
            auc[fam] = {
                cell: roc_auc(y, sc[idx]) for cell, sc in zip(NULL_CELLS, scores, strict=True)
            }
        return {**out, "auc": auc}

    types: dict[str, Any] = {}
    for fam in FAMILIES:
        positive = family == fam
        types[fam] = {
            "count": int(positive.sum()),
            "K": {
                str(k): {
                    **type_numbers(positive, benign, relative_free[fam], second, k),
                    "flags": flag_weights(group, relative_free[fam], second, k),
                }
                for k in BUDGETS
            },
        }
    every: dict[str, Any] = {}
    for k in BUDGETS:
        v = type_numbers(~benign, benign, in_family, second, k)
        every[str(k)] = {
            "stage1_recall": v["stage1_recall"],
            "added": v["added"],
            "flags": flag_weights(group, in_family, second, k),
        }
    return {**out, "n_test": len(test_ids), "types": types, "all_abuse": every}


# --- the answers ---------------------------------------------------------------------------


def interval(values: Sequence[float], alpha: float = 0.05) -> dict[str, float]:
    """Mean and t-interval (n - 1 degrees of freedom), rounded to 6 decimals, not clipped.
    Equal values give the point."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n < 2 or not np.all(np.isfinite(x)):
        raise ValueError("a missing or non-finite value: no valid result")
    if np.ptp(x) == 0:
        mean, half = float(x[0]), 0.0
    else:
        mean = math.fsum(x) / n
        half = float(stats.t.ppf(1 - alpha / 2, n - 1) * x.std(ddof=1) / math.sqrt(n))
    return {"mean": round(mean, 6), "lo": round(mean - half, 6), "hi": round(mean + half, 6)}


def _ranked(values: Mapping[str, Sequence[float]]) -> list[str]:
    """The methods, random excluded, highest mean first. An exact tie keeps METHODS' order.
    Means are compared to 12 decimals, so that float noise does not break a tie."""
    return sorted(METHODS, key=lambda m: -round(math.fsum(values[m]) / len(values[m]), 12))


def _difference(a: Sequence[float], b: Sequence[float]) -> dict[str, float]:
    return interval(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))


def question1(values: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    """`values[method]`: per data set, the added recall averaged over the six types."""
    order = _ranked(values)
    leader = order[0]
    vs_random = {m: _difference(values[m], values[RANDOM]) for m in METHODS}
    leader_minus = {m: _difference(values[leader], values[m]) for m in METHODS if m != leader}
    if any(d["lo"] > 0 for d in vs_random.values()):
        bar = [m for m in order if m == leader or not leader_minus[m]["lo"] > 0]
    else:
        bar = [RANDOM]
    return {
        "methods": {m: interval(values[m]) for m in (*METHODS, RANDOM)},
        "vs_random": vs_random,
        "leader": leader,
        "leader_minus": leader_minus,
        "bar": bar,
    }


def question2(diffs: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    """`diffs[type]`: per data set, stage-1 recall minus random."""
    out: dict[str, Any] = {}
    for fam, values in diffs.items():
        ci = interval(values)
        out[fam] = {"diff": ci, "better": ci["lo"] > 0}
    return out


def null_control(aucs: Mapping[str, Mapping[str, Sequence[float]]]) -> dict[str, Any]:
    """ROC-AUC minus 0.5 in each of the 30 cells, at 0.05/30. Two or more misses void the run."""
    cells: dict[str, Any] = {}
    misses: list[str] = []
    for fam, by_cell in aucs.items():
        cells[fam] = {}
        for cell, values in by_cell.items():
            ci = interval([v - 0.5 for v in values], NULL_ALPHA)
            miss = ci["lo"] > 0 or ci["hi"] < 0
            cells[fam][cell] = {**ci, "miss": miss}
            if miss:
                misses.append(f"{fam}: {cell}")
    return {
        "cells": cells,
        "misses": misses,
        "n_misses": len(misses),
        "passed": len(misses) < 2,
    }


def _by_type(sets: Sequence[DataSet], k: int) -> dict[str, Any]:
    """Per type at budget `k`: the table's means and intervals."""
    out: dict[str, Any] = {}
    for fam in FAMILIES:
        got = [d["types"][fam]["K"][str(k)] for d in sets]
        out[fam] = {
            "stage1_recall": interval([v["stage1_recall"] for v in got]),
            "solo_stage1_recall": interval([v["solo_stage1_recall"] for v in got]),
            "added": {m: interval([v["added"][m] for v in got]) for m in METHODS},
        }
    return out


def _averaged(sets: Sequence[DataSet], k: int) -> dict[str, list[float]]:
    """Per method, per data set: added recall at `k`, averaged over the six types."""
    return {
        m: [
            math.fsum(d["types"][f]["K"][str(k)]["added"][m] for f in FAMILIES) / len(FAMILIES)
            for d in sets
        ]
        for m in (*METHODS, RANDOM)
    }


def _without_verdict(sets: Sequence[DataSet], k: int) -> dict[str, Any]:
    values = _averaged(sets, k)
    every = [d["all_abuse"][str(k)] for d in sets]
    return {
        "methods": {m: interval(v) for m, v in values.items()},
        "highest": _ranked(values)[0],
        "types": _by_type(sets, k),
        "all_abuse": {
            "stage1_recall": interval([v["stage1_recall"] for v in every]),
            "added": {m: interval([v["added"][m] for v in every]) for m in (*METHODS, RANDOM)},
        },
    }


def _mean_flags(sets: Sequence[DataSet]) -> dict[str, Any]:
    """Mean flag weights at each budget. Reported only: no verdict and no README sentence."""

    def mean(cells: list[Any]) -> dict[str, Any]:
        return {
            stage: {g: round(math.fsum(c[stage][g] for c in cells) / len(cells), 6) for g in GROUPS}
            for stage in STAGES
        }

    return {
        str(k): {
            "types": {
                f: mean([d["types"][f]["K"][str(k)]["flags"] for d in sets]) for f in FAMILIES
            },
            "all_abuse": mean([d["all_abuse"][str(k)]["flags"] for d in sets]),
        }
        for k in BUDGETS
    }


def simple_measure_types(check: Mapping[str, Any]) -> list[str]:
    """Types whose best messy column in check 2, averaged over the dev seeds, is 0.80 or more."""
    seeds = check["best_column"]["messy"]
    return [
        fam
        for fam in FAMILIES
        if round(math.fsum(v[fam]["pr_auc"] for v in seeds.values()) / len(seeds), 6)
        >= SIMPLE_MEASURE
    ]


def answers(data_sets: Sequence[DataSet], check: Mapping[str, Any]) -> dict[str, Any]:
    """The per-data-set numbers turned into the entry's answers."""
    groups: dict[tuple[float, float], list[DataSet]] = {}
    for d in sorted(data_sets, key=lambda d: d["seed"]):
        groups.setdefault((d["s"], d["habit_scale"]), []).append(d)
    main_sets, half, double = (groups[(S, h)] for h in HABIT_SCALES)
    null = groups[(NULL_S, 1.0)]

    control = null_control(
        {f: {c: [d["auc"][f][c] for d in null] for c in NULL_CELLS} for f in FAMILIES}
    )
    at_k = {f: [d["types"][f]["K"][str(K)] for d in main_sets] for f in FAMILIES}
    second = question2(
        {f: [v["stage1_recall"] - v["k_share"] for v in got] for f, got in at_k.items()}
    )
    for fam, got in at_k.items():
        second[fam]["random"] = round(math.fsum(v["k_share"] for v in got) / len(got), 6)
    main_numbers = _without_verdict(main_sets, K)
    return {
        "valid": control["passed"],
        "null_control": control,
        "question1": question1(_averaged(main_sets, K)),
        "question2": second,
        "table": main_numbers["types"],
        "reported": {
            "half_habits": _without_verdict(half, K),
            "double_habits": _without_verdict(double, K),
            "budgets": {str(k): _without_verdict(main_sets, k) for k in BUDGETS if k != K},
            "all_abuse": main_numbers["all_abuse"],
            "flags": _mean_flags(main_sets),
        },
        "simple_measure_types": simple_measure_types(check),
    }


# --- the README text -----------------------------------------------------------------------


def percent(value: float) -> str:
    """A share as a whole percentage, halves up, and "under 1%" below 0.5."""
    p = round(value * 100, 6)
    return "under 1%" if p < 0.5 else f"{math.floor(p + 0.5)}%"


def join(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _fill(key: str, **values: str) -> str:
    text = SENTENCES[key]
    for placeholder, value in values.items():
        text = text.replace(f"[{placeholder}]", value)
    return text


def _cell(ci: Mapping[str, float]) -> str:
    return f"{ci['mean']:.3f} ({ci['lo']:.3f} to {ci['hi']:.3f})"


def _table(rows: Mapping[str, Any]) -> str:
    head = [
        "type",
        "stage-1 recall",
        "recall with only ordinary competitors",
        *(f"added recall: {METHOD_NAMES[m]}" for m in METHODS),
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for fam in FAMILIES:  # not the dict's order, which a saved file does not keep
        row = rows[fam]
        cells = [
            TYPE_NAMES[fam],
            _cell(row["stage1_recall"]),
            _cell(row["solo_stage1_recall"]),
            *(_cell(row["added"][m]) for m in METHODS),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def readme_text(got: Mapping[str, Any]) -> str:
    """The README's "Harder data" section, from `answers`."""
    if not got["valid"]:
        return f"## Harder data\n\n{SENTENCES['invalid']}\n"
    q1, q2 = got["question1"], got["question2"]
    bar = q1["bar"]
    if bar == [RANDOM]:
        first = SENTENCES["none"]
    elif len(bar) == 1:
        first = _fill("one", method=METHOD_NAMES[bar[0]])
    else:
        methods = join([METHOD_NAMES[m] for m in bar])
        first = _fill(
            "several",
            Methods=methods[0].upper() + methods[1:],
            leader=METHOD_NAMES[q1["leader"]],
        )
    reported = got["reported"]
    random_share = math.fsum(v["random"] for v in q2.values()) / len(q2)
    third = [_fill("random", R=percent(random_share).removesuffix("%"))]
    for key, better in (("better", True), ("not_better", False)):
        named = [
            f"{TYPE_NAMES[f]} ({percent(got['table'][f]['stage1_recall']['mean'])})"
            for f in FAMILIES
            if q2[f]["better"] is better
        ]
        if named:
            third.append(_fill(key, **{"types with percentages": join(named)}))
    paragraphs = [
        "## Harder data",
        SENTENCES["intro"],
        first,
        _fill(
            "scales",
            X=METHOD_NAMES[reported["half_habits"]["highest"]],
            Y=METHOD_NAMES[reported["double_habits"]["highest"]],
        ),
        " ".join(third),
    ]
    if got["simple_measure_types"]:
        types = join([TYPE_NAMES[f] for f in got["simple_measure_types"]])
        paragraphs.append(_fill("simple", types=types))
    paragraphs += [TABLE_NOTE, _table(got["table"])]
    return "\n\n".join(paragraphs) + "\n"


# --- running -------------------------------------------------------------------------------


def jobs(seeds: Sequence[int]) -> list[Job]:
    """Per seed: s = 0.5 at each habit scale, and s = 0."""
    levels = (*((S, h) for h in HABIT_SCALES), (NULL_S, 1.0))
    return [(seed, s, h) for seed in seeds for s, h in levels]


class Refused(RuntimeError):
    """A guard stopped the run before anything was generated."""


class WorkerFailed(RuntimeError):
    """A data set failed. The message names the exception's type and the job only; `frames`
    says where."""

    def __init__(self, message: str, frames: str) -> None:
        super().__init__(message)
        self.frames = frames


class ResultExists(RuntimeError):
    """Another run's result appeared while this one was running."""


def _frames(e: BaseException) -> str:
    """Where `e` was raised: file, line and function of each frame. No message, source line or
    local value, any of which may hold a number from the data."""
    return "".join(
        f'  File "{f.f_code.co_filename}", line {line}, in {f.f_code.co_name}\n'
        for f, line in traceback.walk_tb(e.__traceback__)
    )


def _eval_data_set(seed: int, s: float, habit_scale: float) -> DataSet:
    """The approved run's worker: opens the sealed seeds in its own process."""
    with sealed_seeds_allowed():
        return data_set(seed, s, habit_scale)


def _dev_data_set(seed: int, s: float, habit_scale: float) -> DataSet:
    return data_set(seed, s, habit_scale)


def _guarded(fn: Callable[..., Any], job: Job) -> tuple[bool, Any]:
    try:
        return True, fn(*job)
    except BaseException as e:  # the message may hold a number from the data: drop it
        return False, (type(e).__name__, _frames(e))


def run_jobs(todo: Sequence[Job], fn: Callable[..., Any], workers: int) -> list[Any]:
    """`fn` over the jobs, in their order, printing only how many are done. The first failure
    raises WorkerFailed."""
    done: dict[int, Any] = {}

    def take(i: int, result: tuple[bool, Any]) -> None:
        ok, value = result
        if not ok:
            seed, s, h = todo[i]
            name, frames = value
            raise WorkerFailed(f"{name} at seed {seed}, s {s}, habit scale {h}", frames)
        done[i] = value
        print(f"{len(done)} of {len(todo)} data sets done", flush=True)

    if workers == 1:
        for i, job in enumerate(todo):
            take(i, _guarded(fn, job))
    else:
        threads = os.environ.get("OMP_NUM_THREADS")
        os.environ["OMP_NUM_THREADS"] = "1"  # one core per worker process
        ex = ProcessPoolExecutor(workers)
        try:
            futures = {ex.submit(_guarded, fn, job): i for i, job in enumerate(todo)}
            for future in as_completed(futures):
                i = futures[future]
                try:
                    result = future.result()
                except Exception as e:  # the process itself died
                    result = (False, (type(e).__name__, _frames(e)))
                take(i, result)
        finally:
            ex.shutdown(cancel_futures=True)
            if threads is None:
                del os.environ["OMP_NUM_THREADS"]
            else:
                os.environ["OMP_NUM_THREADS"] = threads
    return [done[i] for i in range(len(todo))]


def _results_path() -> Path:
    return EVIDENCE / "harder_data" / "results.json"


def _check_b() -> dict[str, Any]:
    path = EVIDENCE / "harder_data" / "check_b.json"
    if not path.is_file():
        raise Refused(f"{path} is missing: check B has not run")
    check: dict[str, Any] = json.loads(path.read_text())
    return check


def changed_since(commit: str) -> list[str]:
    """Which of UNHASHED differ between `commit` and HEAD."""
    got = subprocess.run(
        ["git", "-C", str(ROOT), "diff", "--name-only", "--no-renames", commit, "HEAD", "--"]
        + [f"src/triage_kit/{name}" for name in UNHASHED],
        capture_output=True,
        text=True,
    )
    if got.returncode:
        raise Refused("cannot compare with check B's commit")
    return [line.removeprefix("src/triage_kit/") for line in got.stdout.splitlines()]


def refuse_unless_allowed() -> dict[str, Any]:
    """Every guard of the approved run, before anything is generated. Returns check B's result."""
    if tree_changes():
        raise Refused("the git tree is not clean (untracked files count)")
    if _results_path().exists():
        raise Refused(f"{_results_path()} exists: the eval run is made once")
    check = _check_b()
    if check.get("passed") is not True:
        raise Refused("check B did not pass")
    if check.get("tree_clean") is not True:
        raise Refused("check B did not run from a clean tree")
    if check.get("code_hash") != check_b.code_hash():
        raise Refused("the code has changed since check B passed")
    changed = changed_since(str(check.get("commit")))
    if changed:
        raise Refused(f"changed since check B's commit: {', '.join(changed)}")
    entry = load_prereg(PREREG).get("harder_data") or {}
    wrong = sorted(key for key, value in PREREG_ENTRY.items() if entry.get(key) != value)
    if wrong:
        raise Refused(f"the prereg harder_data entry disagrees on: {', '.join(wrong)}")
    return check


def _inside_evidence(path: Path) -> bool:
    """By file identity, so that a link or another spelling of the name does not get past."""
    path = path.resolve()
    evidence = EVIDENCE.resolve()
    return any(
        p == evidence or (p.exists() and evidence.exists() and os.path.samefile(p, evidence))
        for p in (path, *path.parents)
    )


def _write(path: Path, record: Mapping[str, Any], once: bool) -> None:
    """Whole or not at all. With `once`, creating the file fails if it already exists."""
    text = json.dumps(record, sort_keys=True, indent=1, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text)
        if once:
            try:
                os.link(tmp, path)  # unlike a rename, never replaces a file
            except FileExistsError:
                raise ResultExists(f"a result already exists at {path}") from None
        else:
            os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _run(path: Path, check: Mapping[str, Any], dev: bool, workers: int) -> str:
    """Generates, computes and writes the file once. Returns what to print."""
    seeds: Sequence[int] = DEV_SEEDS if dev else EVAL_SEEDS
    record: dict[str, Any] = {
        "commit": git_commit(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
        },
        "settings": {
            "eval_seeds": [EVAL_SEEDS[0], EVAL_SEEDS[-1]],
            "seeds": list(seeds),
            "s": S,
            "null_s": NULL_S,
            "habit_scales": list(HABIT_SCALES),
            "k": K,
            "budgets": list(BUDGETS),
            "n_accounts": N_ACCOUNTS,
            "stage1": STAGE1,
            "workers": workers,
        },
        "platform": {"system": platform.system(), "machine": platform.machine()},
        "check_b_code_hash": check["code_hash"],
        "started": _now(),
    }
    data_sets = run_jobs(jobs(seeds), _dev_data_set if dev else _eval_data_set, workers)
    got = answers(data_sets, check)
    text = readme_text(got)
    if dev:
        record["note"] = DEV_NOTE
        text = f"{DEV_NOTE}\n{text}"
    record.update(data_sets=data_sets, answers=got, readme=text, ended=_now())
    _write(path, record, once=not dev)
    shown = [DEV_NOTE] if dev else []
    return "\n".join([*shown, json.dumps(got, sort_keys=True, indent=1), text, f"wrote {path}"])


def main(argv: list[str] | None = None, workers: int = WORKERS) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    ap.add_argument("--dev", action="store_true", help=f"seeds {DEV_SEEDS}: {DEV_NOTE}")
    ap.add_argument("--out", type=Path, help="with --dev only; outside evidence/")
    a = ap.parse_args(argv)
    if a.dev != (a.out is not None):
        ap.error("--dev and --out go together; the approved run takes no arguments")
    try:
        if a.dev:
            if _inside_evidence(a.out):
                raise Refused("a dev run cannot write into evidence/")
            path, check = a.out.resolve(), _check_b()
        else:
            check = refuse_unless_allowed()
            path = _results_path()
        shown = _run(path, check, a.dev, workers)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    except ResultExists as e:
        print(f"{e}. This run wrote nothing.", file=sys.stderr)
        return 1
    except WorkerFailed as e:
        print(f"failed: {e}. Nothing was written.\n{e.frames}", end="", file=sys.stderr)
        return 1
    except BaseException as e:  # the message may hold a number from the data
        name = type(e).__name__
        print(f"failed: {name}. Nothing was written.\n{_frames(e)}", end="", file=sys.stderr)
        return 1
    print(shown)  # outside the guard above: by now the file is written
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
