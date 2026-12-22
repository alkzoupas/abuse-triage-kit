"""Two label-free outlier scores as second stages, compared with the saved LLM reviewer.

See PREREGISTRATION.md, the amendment of 2026-12-22 "takeover feature fix, and two outlier
scores as second stages". Exploratory.

    python -m triage_kit.eval.outlier_second_stage --seed 101 --out results/check.json
    python -m triage_kit.eval.outlier_second_stage --seed 9001        # once, from a clean tree

Stage 1 (`gb+sim`) flags its top 50 in each cell. Every second stage then takes 50 (and, not
part of the criterion, 100) of the accounts stage 1 did not flag. The bootstrap and its per-cell
seeds are those of `second_stage`, so the second stages the two share give equal numbers.
The eval run writes evidence/<run>/outlier_second_stage.json; second_stage.json is only read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import scipy
import sklearn
from sklearn.ensemble import IsolationForest

from triage_kit.detectors.features import FEATURE_NAMES
from triage_kit.detectors.rules import RulesDetector
from triage_kit.eval.run_eval import ROOT, RunConfig
from triage_kit.eval.second_stage import (
    STAGE1,
    Arr,
    _r,
    _widened,
    fit_stage1,
    heldout_split_of,
    take_top_k,
    two_stage,
)
from triage_kit.eval.splits import cell_ids, unit_of
from triage_kit.generator import FAMILIES
from triage_kit.report import load_prereg

K = 50
BUDGETS = (50, 100)  # stage 2 only; stage 1 stays at K
N_ESTIMATORS = 200
RANDOM_STATES = (0, 1, 2, 3, 4)
EVAL_SEEDS = range(9001, 9010)
EVAL = {"seed": 9001, "s": 0.5, "n": 5000, "n_boot": 1000}
EVAL_RUN = "seed9001_s0.50_n5000"
PREREG_ENTRY: dict[str, Any] = {
    "k": K,
    "stage1": STAGE1,
    "primary_scores": ["isolation_forest_mean", "sum_squared_z"],
    "n_estimators": N_ESTIMATORS,
    "random_states": list(RANDOM_STATES),
    "fit": "all_accounts",
    "families": ["ato", "card_testing"],
}
LLM_FILES: dict[str, tuple[str, str]] = {
    "llm:v2": (
        "llm_bundle_subagent_claude-opus-5-5_v2.json",
        "8ab7bb2603128f31d5baf42d963b7f120df08776d4067b99a6d705c95ace2e8a",
    ),
    "llm:v1": (
        "llm_bundle_subagent_claude-opus-5-5.json",
        "a8c67358ba30ac20fa9052b68c363aacb3d17543a29e0514c8c1272320c06978",
    ),
}
OUTPUT_NAME = "outlier_second_stage.json"

PRIMARY_LLM = "llm:v2"
PRIMARY_SCORES = ("iforest_mean", "squared_z")
PRIMARY_FAMILIES = ("ato", "card_testing")
LLM_PAIRS = tuple((PRIMARY_LLM, score) for score in PRIMARY_SCORES)
RULE_PAIRS = tuple((score, "rules:all") for score in PRIMARY_SCORES)

TYPE_NAMES = {"ato": "account takeover", "card_testing": "card testing"}
METHOD_NAMES = {
    "iforest_mean": "IsolationForest",
    "squared_z": "the sum of squared z-scores",
}
# (account takeover, card testing) -> the outcome column of the amendment's table
OUTCOMES = {
    ("llm_ahead", "llm_ahead"): "LLM catches more than both outlier scores",
    ("llm_ahead", "not_shown"): "For one type only",
    ("not_shown", "llm_ahead"): "For one type only",
    ("not_shown", "not_shown"): "Not shown",
    ("outlier_ahead", "outlier_ahead"): "Outlier score catches more than the LLM",
    ("outlier_ahead", "not_shown"): "Outlier score catches more, one type only",
    ("not_shown", "outlier_ahead"): "Outlier score catches more, one type only",
    ("llm_ahead", "outlier_ahead"): "Split",
    ("outlier_ahead", "llm_ahead"): "Split",
}


class Refused(RuntimeError):
    """A guard stopped the run before anything was computed."""


def outlier_scores(B: npt.ArrayLike) -> dict[str, Arr]:
    """Label-free scores for every row of `B`, fitted on all rows; higher = more unusual."""
    X = np.asarray(B, dtype=float)
    out: dict[str, Arr] = {}
    for state in RANDOM_STATES:
        forest = IsolationForest(n_estimators=N_ESTIMATORS, random_state=state).fit(X)
        out[f"iforest:{state}"] = -forest.score_samples(X)
    out["iforest_mean"] = np.mean([out[f"iforest:{s}"] for s in RANDOM_STATES], axis=0)
    # zero spread is tested on the values: the sd of a constant column can come out as 1e-17
    spread = np.ptp(X, axis=0) > 0
    z = (X[:, spread] - X[:, spread].mean(axis=0)) / X[:, spread].std(axis=0)
    out["squared_z"] = np.sum(z**2, axis=1)
    return out


def load_llm_scores(path: Path, sha256: str) -> dict[str, float]:
    """Account id -> score from a saved reviewer bundle with exactly this hash."""
    raw = Path(path).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != sha256:
        raise ValueError(f"{path}: SHA-256 is {got}, expected {sha256}")
    return {str(a): float(v) for a, v in json.loads(raw)["scores"].items()}


def paired_difference(
    est_a: float, est_b: float, samples_a: Arr, samples_b: Arr, n_units: int
) -> dict[str, Any]:
    """`a - b`, taken inside each replicate, then widened for few clusters (not clipped)."""
    diff = est_a - est_b
    plain, wide = _widened(diff, samples_a - samples_b, n_units)
    return {"diff": _r(diff), "ci95_plain": plain, "ci95": wide}


def flag_shares(s1: Arr, s2: Arr, k: int, k2: int) -> tuple[Arr, Arr]:
    """Per account: the share stage 1 takes, and the share of the account stage 2 takes."""
    ones = np.ones(len(s1))
    t = take_top_k(s1, ones, k)
    left = ones - t
    return t, left * take_top_k(s2, left, k2)


def overlap(y: npt.ArrayLike, t: Arr, a: Arr, b: Arr) -> dict[str, float | None]:
    """Expected account counts among the abuse accounts `y`, taking the two second stages'
    shares `a` and `b` of what stage 1 left as independent."""
    pos = np.asarray(y) == 1
    t, a, b = t[pos], a[pos], b[pos]
    r = 1.0 - t
    open_ = r > 0
    p = np.divide(a, r, out=np.zeros_like(r), where=open_)
    q = np.divide(b, r, out=np.zeros_like(r), where=open_)
    parts = {
        "stage1": t,
        "both": r * p * q,
        "first_only": r * p * (1 - q),
        "second_only": r * (1 - p) * q,
        "neither": r * (1 - p) * (1 - q),
    }
    return {name: _r(float(np.sum(v))) for name, v in parts.items()}


def outlier_cell(
    y: npt.ArrayLike,
    s1: npt.ArrayLike,
    second: Mapping[str, npt.ArrayLike],
    units: Sequence[str] | npt.NDArray[Any],
    k: int,
    budgets: Sequence[int],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """One cell: every second stage in `second` plus `random`, at each stage-2 budget.

    Resampling and draw order are those of `second_stage.cell_second_stage`. Every second stage
    and budget is computed on the same replicate weights, so differences are paired."""
    ya = np.asarray(y, dtype=int)
    s1a = np.asarray(s1, dtype=float)
    scorers = {name: np.asarray(v, dtype=float) for name, v in second.items()}
    scorers["random"] = np.zeros(len(ya))
    ones = np.ones(len(ya))
    keys = [(budget, name) for budget in budgets for name in scorers]
    point = {
        (budget, name): two_stage(ya, s1a, scorers[name], ones, k, k2=budget)
        for budget, name in keys
    }

    uniq, inv = np.unique(np.asarray(units).astype(str), return_inverse=True)
    unit_pos = np.zeros(len(uniq), dtype=bool)
    unit_pos[inv[ya == 1]] = True
    pos_u, neg_u = np.nonzero(unit_pos)[0], np.nonzero(~unit_pos)[0]
    rng = np.random.default_rng(seed)
    added = {key: np.empty(n_boot) for key in keys}
    stage1 = np.empty(n_boot)
    for i in range(n_boot):
        uw = np.bincount(rng.choice(pos_u, size=len(pos_u)), minlength=len(uniq)).astype(float)
        uw += np.bincount(rng.choice(neg_u, size=len(neg_u)), minlength=len(uniq))
        w = uw[inv]
        for budget, name in keys:
            res = two_stage(ya, s1a, scorers[name], w, k, k2=budget)
            added[budget, name][i] = res["added_recall"]
        stage1[i] = res["stage1_recall"]  # the same for every second stage

    n_units = min(len(pos_u), len(neg_u))
    s1_point = point[budgets[0], "random"]["stage1_recall"]
    t1 = take_top_k(s1a, ones, k)
    out: dict[str, Any] = {
        "n": len(ya),
        "n_pos": int(ya.sum()),
        "n_pos_units": len(pos_u),
        "stage1_recall": _r(s1_point),
        "stage1_recall_ci95": _widened(s1_point, stage1, n_units)[1],
        "stage1_boundary_tie": bool(np.any((t1 > 0.0) & (t1 < 1.0))),  # point estimate only
        "budgets": {},
    }
    for budget in budgets:
        stage2: dict[str, Any] = {}
        for name in scorers:
            est = point[budget, name]["added_recall"]
            plain, wide = _widened(est, added[budget, name], n_units)
            diff = est - point[budget, "random"]["added_recall"]
            vs_random = added[budget, name] - added[budget, "random"]
            stage2[name] = {
                "added_recall": _r(est),
                "added_recall_ci95_plain": plain,
                "added_recall_ci95": wide,
                "stage2_precision": _r(point[budget, name]["stage2_precision"]),
                "diff_vs_random": _r(diff),
                "diff_vs_random_ci95": _widened(diff, vs_random, n_units)[1],
            }
        pairs: dict[str, Any] = {}
        for first, other in LLM_PAIRS + RULE_PAIRS:
            if first not in scorers or other not in scorers:
                continue
            pair = paired_difference(
                point[budget, first]["added_recall"],
                point[budget, other]["added_recall"],
                added[budget, first],
                added[budget, other],
                n_units,
            )
            if (first, other) in LLM_PAIRS:
                t, a = flag_shares(s1a, scorers[first], k, budget)
                _, b = flag_shares(s1a, scorers[other], k, budget)
                pair["overlap"] = overlap(ya, t, a, b)
            pairs[f"{first} - {other}"] = pair
        out["budgets"][str(budget)] = {"stage2": stage2, "pairs": pairs}
    return out


def verdict(ci_iforest: Sequence[float], ci_squared_z: Sequence[float]) -> str:
    """One type's result from the widened intervals of LLM minus each score."""
    ends = [(round(lo, 6), round(hi, 6)) for lo, hi in (ci_iforest, ci_squared_z)]
    if any(hi < 0 for _, hi in ends):
        return "outlier_ahead"
    if all(lo > 0 for lo, _ in ends):
        return "llm_ahead"
    return "not_shown"


def outcome_of(ato: str, card_testing: str) -> str:
    return OUTCOMES[ato, card_testing]


def readme_sentences(
    family: str, result: str, below: Sequence[str], llm_missed: float
) -> list[str]:
    """The README's fixed sentences for one type. `below` names the scores whose interval is
    below 0; `llm_missed` is the number of accounts that reached stage 2 and the LLM missed."""
    kind = TYPE_NAMES[family]
    if result == "outlier_ahead":
        names = [METHOD_NAMES[s] for s in PRIMARY_SCORES if s in below]
        if not names:
            raise ValueError("outlier_ahead needs a score whose interval is below 0")
        method = names[0] if len(names) == 1 else f"{names[0]} and {names[1]} each"
        return [f"With 50 extra flags each, {method} caught more {kind} than the LLM."]
    if result == "llm_ahead":
        sentence = (
            f"With 50 extra flags each, the LLM caught more {kind} than IsolationForest and "
            "than the sum of squared z-scores."
        )
    elif result == "not_shown":
        sentence = (
            "With 50 extra flags each, this comparison did not show that the LLM caught more "
            f"{kind} than both IsolationForest and the sum of squared z-scores. That does not "
            "mean the methods are equal."
        )
    else:
        raise ValueError(f"unknown result {result!r}")
    out = [sentence]
    if round(llm_missed, 6) < 4:
        out.append(
            f"For {kind}, the LLM missed fewer than 4 of the accounts that reached this step. "
            "So this test could hardly have shown an outlier score ahead."
        )
    return out


def _primary(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for family in PRIMARY_FAMILIES:
        cell = next(c for c in cells if c["family"] == family and c["condition"] == "heldout")
        pairs = cell["budgets"][str(K)]["pairs"]
        by_score = {s: pairs[f"{PRIMARY_LLM} - {s}"] for s in PRIMARY_SCORES}
        cis = [by_score[s]["ci95"] for s in PRIMARY_SCORES]
        if any(end is None for ci in cis for end in ci):
            raise ValueError(f"{family}: no interval, so no valid result")
        result = verdict(*cis)
        # stage 2's misses among what reached it; the same whichever score it is paired with
        parts = by_score[PRIMARY_SCORES[0]]["overlap"]
        missed = round(parts["second_only"] + parts["neither"], 6)
        below = [s for s in PRIMARY_SCORES if by_score[s]["ci95"][1] < 0]
        out[family] = {
            "result": result,
            "sentences": readme_sentences(family, result, below, missed),
            "diffs": {s: {"diff": p["diff"], "ci95": p["ci95"]} for s, p in by_score.items()},
            "llm_missed": missed,
            "counts": {
                s: {
                    "llm_only": p["overlap"]["first_only"],
                    "score_only": p["overlap"]["second_only"],
                }
                for s, p in by_score.items()
            },
        }
    out["outcome"] = outcome_of(out["ato"]["result"], out["card_testing"]["result"])
    return out


def add_old(cells: Sequence[dict[str, Any]], path: Path) -> None:
    """Put the published second_stage.json values beside each cell's new ones."""
    old = {(c["family"], c["condition"]): c for c in json.loads(path.read_text())["cells"]}
    for cell in cells:
        was = old[cell["family"], cell["condition"]]
        cell["old"] = {
            "stage1_recall": was["stage1_recall"],
            "added_recall": {name: st["added_recall"] for name, st in was["stage2"].items()},
        }


def compute(
    seed: int,
    s: float = 0.5,
    n: int = 5000,
    n_boot: int = 1000,
    llm: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, Any]:
    """Every cell of one run, on data generated fresh. Without `llm`, the LLM parts are left
    out. Writes nothing outside a temporary folder."""
    if llm is not None and set(llm) != set(LLM_FILES):
        raise ValueError(f"llm must hold {sorted(LLM_FILES)}, got {sorted(llm)}")
    with tempfile.TemporaryDirectory() as tmp:
        st = fit_stage1(seed, s, n, n_boot, data_root=Path(tmp))
    pos = {ae.account_id: i for i, ae in enumerate(st.data)}

    per_account: dict[str, Mapping[str, float]] = {}
    v1_filled: int | None = None
    if llm is not None:
        missing = [a for a in st.test_ids if a not in llm[PRIMARY_LLM]]
        if missing:
            raise ValueError(f"{len(missing)} test accounts have no {PRIMARY_LLM} score")
        v1_filled = sum(a not in llm["llm:v1"] for a in st.test_ids)
        per_account[PRIMARY_LLM] = llm[PRIMARY_LLM]
        per_account["llm:v1"] = {a: llm["llm:v1"].get(a, 0.5) for a in st.test_ids}

    base = st.X[:, : len(FEATURE_NAMES)]
    for name, values in outlier_scores(base).items():
        per_account[name] = {a: float(values[pos[a]]) for a in st.test_ids}
    rules = RulesDetector(seen_families=FAMILIES)  # every rule on, whatever the fold
    rule_scores = rules.score_many([st.data[pos[a]] for a in st.test_ids], base[st.te_idx])
    per_account["rules:all"] = dict(zip(st.test_ids, map(float, rule_scores), strict=True))

    heldout_of = heldout_split_of()
    cells: list[dict[str, Any]] = []
    for cond in ("heldout", "in_family"):
        for fi, fam in enumerate(FAMILIES):
            sp = st.splits["in_family" if cond == "in_family" else heldout_of[fam]]
            ids = cell_ids(sp, fam, st.labels)
            y = np.array([int(st.labels[a]["family"] == fam) for a in ids])
            s1 = np.array([st.scores[sp.name][a] for a in ids])
            second: dict[str, npt.ArrayLike] = {
                name: np.array([sc[a] for a in ids]) for name, sc in per_account.items()
            }
            second["more-stage-1"] = s1
            units = np.array([unit_of(st.labels[a]) for a in ids])
            bseed = seed * 100_000 + 70_000 + (0 if cond == "heldout" else 100) + fi
            c = outlier_cell(y, s1, second, units, K, BUDGETS, n_boot, bseed)
            cells.append({"family": fam, "condition": cond, "split": sp.name, **c})

    result: dict[str, Any] = {
        "run": st.cfg.name,
        "stage1": STAGE1,
        "k": K,
        "n_boot": n_boot,
        "seed": seed,
        "llm_v1_filled": v1_filled,
        "cells": cells,
    }
    if llm is not None:
        result["primary"] = _primary(cells)
    old = ROOT / "evidence" / st.cfg.name / "second_stage.json"
    if st.cfg.name == EVAL_RUN:
        add_old(cells, old)  # raises if the file is gone: the eval run never skips it
    return result


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def tree_changes() -> str:
    """`git status` of the repo, untracked files included; empty when the tree is clean."""
    return _git("status", "--porcelain", "--untracked-files=all")


def git_commit() -> str:
    try:
        return _git("rev-parse", "HEAD") + ("-dirty" if tree_changes() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _check_eval(a: argparse.Namespace) -> tuple[Path, dict[str, dict[str, float]]]:
    """All guards of the eval run; returns the output path and the verified LLM scores."""
    asked = {"seed": a.seed, "s": a.s, "n": a.n, "n_boot": a.boot}
    if asked != EVAL:
        raise Refused(f"the only eval run is {EVAL}, not {asked}")
    if a.out is not None:
        raise Refused("--out is not accepted on an eval seed: the output path is fixed")
    entry = load_prereg(ROOT / "PREREGISTRATION.md").get("outlier_second_stage") or {}
    want = {"seed": a.seed, "s": a.s, **PREREG_ENTRY}
    wrong = sorted(key for key, value in want.items() if entry.get(key) != value)
    if wrong:
        raise Refused(f"the prereg outlier_second_stage entry disagrees on: {', '.join(wrong)}")
    if tree_changes():
        raise Refused("the git tree is not clean (untracked files count)")
    folder = ROOT / "evidence" / EVAL_RUN
    path = folder / OUTPUT_NAME
    if path.exists():
        raise Refused(f"{path} exists: the eval run is made once")
    if not (folder / "second_stage.json").is_file():
        raise Refused(f"{folder / 'second_stage.json'} is missing: no old values to compare")
    llm = {v: load_llm_scores(folder / name, digest) for v, (name, digest) in LLM_FILES.items()}
    return path, llm


def _write_once(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--s", type=float, default=0.5)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)

    llm = None
    if a.seed in EVAL_SEEDS:
        path, llm = _check_eval(a)
    else:
        name = RunConfig(seed=a.seed, s=a.s, n_accounts=a.n).name
        path = a.out or Path("results") / name / OUTPUT_NAME
    record = {
        "commit": git_commit(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }
    result = compute(a.seed, s=a.s, n=a.n, n_boot=a.boot, llm=llm)
    text = json.dumps({**result, **record}, sort_keys=True, indent=1, allow_nan=False) + "\n"
    _write_once(path, text)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
