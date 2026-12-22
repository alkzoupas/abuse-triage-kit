"""Dev seeds 101-103, s=0.5, n=5000. Uses the kit's splits, features, gb+sim settings, two_stage.
Fixed before looking: primary outlier score = ECOD-style tail score (no parameters), fit on the
unlabeled population. IsolationForest (200 trees, otherwise defaults, seed 0) is a secondary check. No tuning.
"""
import json
import sys
from collections import defaultdict

import numpy as np
from sklearn.ensemble import IsolationForest

from triage_kit.detectors.feature_model import FeatureModel
from triage_kit.detectors.features import FEATURE_NAMES, HOUR, feature_table
from triage_kit.detectors.rules import RulesDetector
from triage_kit.eval.metrics import average_precision
from triage_kit.eval.second_stage import heldout_split_of, two_stage
from triage_kit.eval.splits import cell_ids, make_splits
from triage_kit.generator import FAMILIES, GeneratorConfig, generate
from triage_kit.schema import group_events

COL = FEATURE_NAMES.index("new_device_then_account_change")
B = len(FEATURE_NAMES)


def fixed_takeover(ae):
    """Same feature, but a failed login does not make a device 'known'."""
    seen, ev = set(), ae.events
    for i, e in enumerate(ev):
        if e.type == "login" and seen and e.device_id not in seen:
            for x in ev[i + 1 : i + 12]:
                if x.type in ("profile_update", "payout_change") and x.ts - e.ts <= HOUR:
                    return 1.0
        if e.type != "login_fail":
            seen.add(e.device_id)
    return 0.0


def tail_score(X):
    """ECOD (Li et al. 2022): sum over features of -log empirical tail probability, max of
    left / right / skew-chosen tail. Unlabeled, parameter-free."""
    n = len(X)
    L = np.empty_like(X)
    R = np.empty_like(X)
    for j in range(X.shape[1]):
        s = np.sort(X[:, j])
        L[:, j] = -np.log(np.searchsorted(s, X[:, j], side="right") / n)
        R[:, j] = -np.log((n - np.searchsorted(s, X[:, j], side="left")) / n)
    c = X - X.mean(0)
    skew = (c**3).mean(0) / np.maximum(X.std(0), 1e-12) ** 3
    A = np.where(skew < 0, L, R)
    return np.maximum.reduce([L.sum(1), R.sum(1), A.sum(1)])


def rank01(s):
    u, inv = np.unique(s, return_inverse=True)
    return inv / max(1, len(u) - 1)


def main(n, k):
    ap = defaultdict(list)
    st = defaultdict(list)
    for seed in (101, 102, 103):
        g = generate(GeneratorConfig(seed=seed, s=0.5, n_accounts=n))
        data = group_events(g.accounts, g.events)
        labels = {r["account_id"]: r for r in g.labels}
        pos = {a.account_id: i for i, a in enumerate(data)}
        _, X, names = feature_table(data, reference=data)
        Xf = X.copy()
        Xf[:, COL] = [fixed_takeover(a) for a in data]
        fam_arr = np.array([labels[a.account_id]["family"] for a in data])
        if n == 5000:
            print(f"seed {seed}: fixed takeover feature fires on ato {Xf[fam_arr=='ato', COL].mean():.3f}, benign {Xf[fam_arr=='benign', COL].mean():.4f} (before: {X[fam_arr=='ato', COL].mean():.3f}, {X[fam_arr=='benign', COL].mean():.4f})", flush=True)
        splits = {sp.name: sp for sp in make_splits([a.account for a in data], labels)}
        rules = RulesDetector(seen_families=FAMILIES)
        full = {
            "rules:all": rules.score_many(data, X[:, :B]),
            "rules:all fixed": rules.score_many(data, Xf[:, :B]),
            "tail": tail_score(X[:, :B]),
            "tail fixed": tail_score(Xf[:, :B]),
            "iforest": -IsolationForest(random_state=0, n_estimators=200).fit(X[:, :B]).score_samples(X[:, :B]),
        }
        gb = {}
        for name, sp in splits.items():
            tr = np.array([pos[a] for a in sorted(sp.train_ids)])
            y = np.array([int(labels[a]["is_abuse"]) for a in sorted(sp.train_ids)])
            gb[name] = FeatureModel("gb+sim").fit_table(X[tr], y, names).predict_table(X)
            gb[name + " fixed"] = FeatureModel("gb+sim").fit_table(Xf[tr], y, names).predict_table(Xf)
        for cond in ("in_family", "heldout"):
            for f in FAMILIES:
                sp = splits["in_family" if cond == "in_family" else heldout_split_of()[f]]
                ids = np.array([pos[a] for a in cell_ids(sp, f, labels)])
                y = (fam_arr[ids] == f).astype(int)
                s1 = gb[sp.name][ids]
                ones = np.ones(len(ids))
                ap[cond, f, "gb+sim"].append(average_precision(y, s1))
                ap[cond, f, "gb+sim fixed"].append(average_precision(y, gb[sp.name + " fixed"][ids]))
                for d, s in full.items():
                    ap[cond, f, d].append(average_precision(y, s[ids]))
                ap[cond, f, "gb+tail rank mean"].append(average_precision(y, rank01(s1) + rank01(full["tail"][ids])))
                r0 = two_stage(y, s1, np.zeros(len(ids)), ones, k)
                st[cond, f, "stage1"].append(r0["stage1_recall"])
                st[cond, f, "random"].append(r0["added_recall"])
                st[cond, f, "more gb"].append(two_stage(y, s1, s1, ones, k)["added_recall"])
                for d, s in full.items():
                    st[cond, f, d].append(two_stage(y, s1, s[ids], ones, k)["added_recall"])
    for title, tab, cols in (
        ("PR-AUC, mean of 3 dev seeds", ap, ["gb+sim", "gb+sim fixed", "rules:all", "rules:all fixed", "tail", "tail fixed", "iforest", "gb+tail rank mean"]),
        (f"Two-stage at k={k}: stage-1 recall, then added recall", st, ["stage1", "random", "more gb", "rules:all", "rules:all fixed", "tail", "tail fixed", "iforest"]),
    ):
        for cond in ("heldout", "in_family"):
            print(f"\n{title} [{cond}] n={n}")
            print(f"{'family':19s}" + "".join(f"{c[:16]:>18s}" for c in cols))
            for f in FAMILIES:
                print(f"{f:19s}" + "".join(f"{np.mean(tab[cond, f, c]):18.3f}" for c in cols))
    print("\nper-seed held-out added recall:")
    for f in ("ato", "card_testing"):
        for c in ("stage1", "rules:all", "rules:all fixed", "tail", "tail fixed", "iforest"):
            print(f"  {f:14s}{c:18s}", [round(v, 3) for v in st["heldout", f, c]])


main(int(sys.argv[1]), int(sys.argv[2]))
