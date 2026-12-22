"""Check B of "harder data" (PREREGISTRATION.md, section B), run before any detector does.

    python -m triage_kit.eval.check_b

Messy data, dev seeds 101 to 103, all accounts. Checks 1 to 3 pass on every seed, check 4
pooled. Writes evidence/harder_data/check_b.json and exits 0 on a pass, 1 on a fail. A later
run can refuse a stale pass by comparing `code_hash` with `code_hash()`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from triage_kit.detectors.features import FEATURE_NAMES, account_features, feature_matrix
from triage_kit.detectors.rules import load_rules
from triage_kit.detectors.similarity import SimilarityIndex
from triage_kit.eval.metrics import average_precision, roc_auc
from triage_kit.eval.oracle import oracle_scores
from triage_kit.generator import FAMILIES, GeneratorConfig, generate
from triage_kit.generator.habits import held_habits
from triage_kit.schema import group_events

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence" / "harder_data" / "check_b.json"
SEEDS = (101, 102, 103)
ORACLE_MIN = 0.90  # check 1: every oracle reaches it at s = 1
COLUMN_LIMIT = 0.95  # check 2: no column reaches it at s = 0.5
NULL_RANGE = (0.35, 0.65)  # check 3: every column's ROC-AUC at s = 0, bounds included
HABIT_RULES = {  # check 4: habit -> (rule, lowest and highest share of holders firing it)
    "forgotten_password": ("failed_login_burst", 0.40, 0.60),
    "expired_card": ("declined_payment_burst", 0.61, 0.81),
    "power_browser": ("page_velocity", 0.90, 1.0),
    "bought_elsewhere": ("reviews_without_purchase", 0.95, 1.0),
    "coupon_hunter": ("promo_codes_at_signup", 0.95, 1.0),
    "bulk_seller": ("machine_steady_pace", 0.60, 1.0),
}

Collector = Callable[..., dict[str, Any]]


def either_way(y: npt.ArrayLike, x: npt.ArrayLike) -> float:
    """PR-AUC of a column ranked high-to-low or low-to-high, whichever is better."""
    ya, xa = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    return max(average_precision(ya, xa), average_precision(ya, -xa))


def jobs(seeds: Sequence[int]) -> list[tuple[int, float, str]]:
    """Every data set the checks need."""
    levels = ((1.0, "messy"), (0.5, "messy"), (0.5, "standard"), (0.0, "messy"))
    return [(seed, s, mode) for seed in seeds for s, mode in levels]


def collect(seed: int, s: float, mode: str, n: int = 5000) -> dict[str, Any]:
    """The values one data set contributes. s = 1: oracle PR-AUC and habit holders firing
    their rule. s = 0.5: each column's PR-AUC. s = 0: each column's ROC-AUC."""
    if s not in (0.0, 0.5, 1.0):
        raise ValueError(f"check B has no use for s = {s}")
    g = generate(GeneratorConfig(seed=seed, s=s, n_accounts=n, benign_mode=mode))
    data = group_events(g.accounts, g.events)
    family = {r["account_id"]: r["family"] for r in g.labels}
    of = np.array([family[ae.account_id] for ae in data])
    rows = {fam: np.flatnonzero((of == "benign") | (of == fam)) for fam in FAMILIES}
    truth = {fam: (of[idx] == fam).astype(float) for fam, idx in rows.items()}

    if s == 1.0:
        oracle = {
            fam: average_precision(truth[fam], oracle_scores(fam, [data[i] for i in idx], g.meta))
            for fam, idx in rows.items()
        }
        rules = {r.id: r for r in load_rules()}
        habits: dict[str, dict[str, Any]] = {
            h: {"rule": r, "holders": 0, "fired": 0} for h, (r, _, _) in HABIT_RULES.items()
        }
        for ae in (data[i] for i in np.flatnonzero(of == "benign")):
            held = held_habits(seed, ae.account_id)
            if held:
                f = account_features(ae)
                for h in held:
                    habits[h]["holders"] += 1
                    habits[h]["fired"] += int(rules[HABIT_RULES[h][0]].fires(f))
        return {"oracle": oracle, "habits": habits}

    index = SimilarityIndex(data)
    sim = np.array([index.value(ae) for ae in data])
    X = np.column_stack([feature_matrix(data), sim])
    names = [*FEATURE_NAMES, "template_sim"]
    measure = either_way if s == 0.5 else roc_auc
    return {
        "columns": {
            fam: {name: measure(truth[fam], X[idx, j]) for j, name in enumerate(names)}
            for fam, idx in rows.items()
        }
    }


def assemble(
    seeds: Sequence[int], got: dict[tuple[int, float, str], dict[str, Any]]
) -> dict[str, Any]:
    """Every value behind the checks, habit counts pooled over the seeds."""
    habits: dict[str, dict[str, Any]] = {}
    for seed in seeds:
        for h, c in got[(seed, 1.0, "messy")]["habits"].items():
            total = habits.setdefault(h, {"rule": c["rule"], "holders": 0, "fired": 0})
            total["holders"] += c["holders"]
            total["fired"] += c["fired"]

    def columns(s: float, mode: str) -> dict[str, Any]:
        return {str(seed): got[(seed, s, mode)]["columns"] for seed in seeds}

    return {
        "oracle": {str(seed): got[(seed, 1.0, "messy")]["oracle"] for seed in seeds},
        "half_messy": columns(0.5, "messy"),
        "half_standard": columns(0.5, "standard"),
        "zero": columns(0.0, "messy"),
        "habits": habits,
    }


def judge(values: dict[str, Any]) -> dict[str, bool]:
    """Pass or fail per check. A missing or NaN value fails."""
    oracle = [list(fams.values()) for fams in values["oracle"].values()]
    half, zero = (
        [list(cols.values()) for fams in values[key].values() for cols in fams.values()]
        for key in ("half_messy", "zero")
    )

    def every(groups: list[list[float]], ok: Callable[[float], bool]) -> bool:
        return bool(groups) and all(g and all(ok(x) for x in g) for g in groups)

    def habit(name: str) -> bool:
        _, lo, hi = HABIT_RULES[name]
        c = values["habits"].get(name)
        return bool(c and c["holders"]) and lo <= c["fired"] / c["holders"] <= hi

    return {
        "1": every(oracle, lambda x: x >= ORACLE_MIN),
        "2": every(half, lambda x: x < COLUMN_LIMIT),
        "3": every(zero, lambda x: NULL_RANGE[0] <= x <= NULL_RANGE[1]),
        "4": all([habit(name) for name in HABIT_RULES]),
    }


def best_columns(values: dict[str, Any]) -> dict[str, Any]:
    """Each type's best single column at s = 0.5, per mode and seed."""

    def best(cols: dict[str, float]) -> dict[str, Any]:
        name = max(cols, key=lambda c: -1.0 if np.isnan(cols[c]) else cols[c])
        return {"column": name, "pr_auc": cols[name]}

    return {
        mode: {
            seed: {fam: best(cols) for fam, cols in fams.items()}
            for seed, fams in values[f"half_{mode}"].items()
        }
        for mode in ("standard", "messy")
    }


def code_hash(package: Path = PACKAGE) -> str:
    """Hash of the code the checks depend on: generator, oracle, columns, rules, and this file."""
    files = sorted((package / "generator").glob("*.py")) + [
        package / "eval" / "oracle.py",
        package / "eval" / "metrics.py",
        package / "eval" / "check_b.py",
        package / "detectors" / "features.py",
        package / "detectors" / "similarity.py",
        package / "detectors" / "rules.yaml",
    ]
    h = hashlib.sha256()
    for f in files:
        body = f.read_bytes()
        h.update(f"{f.relative_to(package).as_posix()}\0{len(body)}\0".encode() + body)
    return h.hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def _table(result: dict[str, Any]) -> str:
    v = result["values"]
    oracle = [x for fams in v["oracle"].values() for x in fams.values()]
    half, zero = (
        [x for fams in v[k].values() for cols in fams.values() for x in cols.values()]
        for k in ("half_messy", "zero")
    )
    lines = [
        f"1 oracle PR-AUC at s=1:   lowest {min(oracle):.4f} (needs >= {ORACLE_MIN})",
        f"2 best column at s=0.5:   highest {max(half):.4f} (needs < {COLUMN_LIMIT})",
        f"3 column ROC-AUC at s=0:  {min(zero):.4f} to {max(zero):.4f} (needs {NULL_RANGE})",
        "4 habit holders firing the rule, pooled:",
    ]
    for name, c in v["habits"].items():
        _, lo, hi = HABIT_RULES[name]
        share = c["fired"] / c["holders"] if c["holders"] else float("nan")
        lines.append(
            f"    {name:20s} {c['fired']:4d}/{c['holders']:<4d} = {share:.3f} ({lo} to {hi})"
        )
    verdict = " ".join(f"{k}:{'pass' if ok else 'FAIL'}" for k, ok in result["checks"].items())
    lines.append(f"{'PASS' if result['passed'] else 'FAIL'}  {verdict}")
    return "\n".join(lines)


def main(
    argv: list[str] | None = None,
    collector: Collector = collect,
    out: Path = OUT,
    workers: int | None = None,
) -> int:
    argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    ).parse_args(argv)  # no options: seeds, thresholds and output are fixed
    # taken before the run, so that they describe the code that ran
    commit = _git("rev-parse", "HEAD")
    own_output = ":(exclude)evidence/harder_data"  # this command's earlier output is no change
    clean = not _git("status", "--porcelain", "--untracked-files=all", "--", ".", own_output)
    digest = code_hash()

    todo = jobs(SEEDS)
    workers = workers or min(len(todo), os.cpu_count() or 1)
    if workers == 1:
        done = [collector(*job) for job in todo]
    else:
        with ProcessPoolExecutor(workers) as ex:
            done = list(ex.map(collector, *zip(*todo, strict=True)))
    values = assemble(SEEDS, dict(zip(todo, done, strict=True)))
    checks = judge(values)
    result = {
        "passed": all(checks.values()),
        "checks": checks,
        "seeds": list(SEEDS),
        "thresholds": {
            "oracle_min": ORACLE_MIN,
            "column_limit": COLUMN_LIMIT,
            "null_range": list(NULL_RANGE),
            "habit_rules": {h: list(v) for h, v in HABIT_RULES.items()},
        },
        "values": values,
        "best_column": best_columns(values),
        "commit": commit,
        "tree_clean": clean,
        "code_hash": digest,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, sort_keys=True, indent=1) + "\n")
    print(_table(result))
    print(f"wrote {out}" + ("" if clean else " (the git tree was not clean)"))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
