"""Coordinator's separate version of the harder-data calculation, written from the amendment before the
builder's code was seen. It shares the generator, the features and the model class with the kit, and
nothing else: split, folds, flags, outlier scores, ROC-AUC, intervals and verdicts are written again here.

usage: reference41.py OUT.json   (dev seeds 101 to 103)
"""
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.ensemble import IsolationForest

TYPES = ["ato", "review_ring", "promo_abuse", "scraping", "card_testing", "template_operator"]
TRAINS_ON = {  # section C read as "drop T and its relatives"
    "ato": {"review_ring", "promo_abuse", "scraping", "card_testing"},
    "review_ring": {"ato", "promo_abuse", "scraping", "card_testing"},
    "promo_abuse": {"ato", "review_ring", "scraping"},
    "scraping": {"ato", "review_ring", "promo_abuse", "card_testing", "template_operator"},
    "card_testing": {"ato", "review_ring", "scraping", "template_operator"},
    "template_operator": {"scraping", "card_testing"},
}
SECOND = ["rules", "iforest", "sqz", "more", "random"]


def flags(score, avail, k):
    """share of each account flagged when k units of flag go to the highest scores; ties share"""
    out = np.zeros(len(score))
    left = float(k)
    for v in np.unique(score[avail > 0])[::-1]:
        tie = (score == v) & (avail > 0)
        size = avail[tie].sum()
        out[tie] = avail[tie] * min(1.0, left / size)
        left -= min(left, size)
        if left <= 0:
            break
    return out


def auc(pos, neg):
    neg = np.sort(neg)
    return float(np.mean(np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")) / 2 / len(neg))


def dataset(job):
    from triage_kit.detectors.feature_model import FeatureModel
    from triage_kit.detectors.features import FEATURE_NAMES, feature_table
    from triage_kit.detectors.rules import RulesDetector
    from triage_kit.generator import FAMILIES, GeneratorConfig, generate
    from triage_kit.schema import group_events

    seed, s, scale = job
    assert seed in (101, 102, 103)
    g = generate(GeneratorConfig(seed=seed, s=s, benign_mode="messy", habit_scale=scale))
    data = group_events(g.accounts, g.events)
    lab = {r["account_id"]: r for r in g.labels}
    ids = np.array([a.account_id for a in data])
    fam = np.array([lab[i]["family"] for i in ids])
    born = np.array([a.account.created_at for a in data])
    # split: units in time order, 60% train; members on the other side of the cutoff are left out
    unit = np.array([lab[i]["group_id"] or i for i in ids])
    first = {}
    for i in np.argsort(ids):
        first.setdefault(unit[i], born[i])
    cut = np.quantile(np.array(sorted(first.values())), 0.6)
    side = np.array([first[u] <= cut for u in unit])
    own = born <= cut
    train, test = side & own, ~side & ~own
    F_all = feature_table(data, reference=data)
    X, names = F_all[1], F_all[2]
    F = X[:, : len(FEATURE_NAMES)]
    iso = np.mean([-IsolationForest(n_estimators=200, random_state=r).fit(F).score_samples(F) for r in range(5)], axis=0)
    live = F.max(0) > F.min(0)
    sqz = (((F[:, live] - F[:, live].mean(0)) / F[:, live].std(0)) ** 2).sum(1)
    rules = np.asarray(RulesDetector(seen_families=FAMILIES).score_many(data, F), float)

    order = np.argsort(ids)  # rows in account order, as the kit trains
    def model(allowed):
        rows = np.array([i for i in order if train[i] and (fam[i] == "benign" or fam[i] in allowed)])
        return FeatureModel("gb+sim").fit_table(X[rows], (fam[rows] != "benign").astype(int), names).predict_table(X)

    T = np.array([i for i in order if test[i]])
    free = {t: model(TRAINS_ON[t]) for t in TYPES}
    every = model(set(TYPES))
    if s == 0:
        ben = T[fam[T] == "benign"]
        return {t: {n: auc(v[T[fam[T] == t]], v[ben]) for n, v in
                    (("in_family", every), ("relative_free", free[t]), ("rules", rules), ("iforest", iso), ("sqz", sqz))} for t in TYPES}
    out = {"N": len(T), "n": {t: int((fam[T] == t).sum()) for t in TYPES}, "k": {}}

    def two(p, y, k):
        a = flags(p[T], np.ones(len(T)), k)
        r = {"stage1": float(a[y].sum() / y.sum())}
        rest = 1.0 - a
        for n, v in (("rules", rules), ("iforest", iso), ("sqz", sqz), ("more", p), ("random", np.zeros(len(p)))):
            r[n] = float(flags(v[T], rest, k)[y].sum() / y.sum())
        return r

    for k in (100, 200, 400):
        o = {}
        for t in TYPES:
            y = fam[T] == t
            o[t] = two(free[t], y, k)
            few = T[(fam[T] == "benign") | (fam[T] == t)]
            o[t]["only_ordinary"] = float(flags(free[t][few], np.ones(len(few)), k)[fam[few] == t].sum() / y.sum())
        o["all"] = two(every, fam[T] != "benign", k)
        out["k"][k] = o
    return out


def interval(v, level=0.95):
    from scipy.special import stdtrit
    v = np.asarray(v, float); n = len(v)
    m = math.fsum(v) / n
    h = stdtrit(n - 1, 1 - (1 - level) / 2) * math.sqrt(math.fsum((x - m) ** 2 for x in v) / (n - 1) / n)
    return round(m, 6), round(m - h, 6), round(m + h, 6)


def answers(half, zero, k=200):
    """half: list of dataset() results at s = 0.5; zero: list at s = 0"""
    val = {m: np.array([np.mean([d["k"][k][t][m] for t in TYPES]) for d in half]) for m in SECOND}
    real = SECOND[:-1]
    lead = max(real, key=lambda m: (val[m].mean(), -real.index(m)))
    bar = [m for m in real if m == lead or not interval(val[lead] - val[m])[1] > 0]
    beats = [m for m in real if interval(val[m] - val["random"])[1] > 0]
    q2 = {t: (interval([d["k"][k][t]["stage1"] for d in half]), interval([d["k"][k][t]["stage1"] - k / d["N"] for d in half])) for t in TYPES}
    cells = {(t, c): interval([z[t][c] - 0.5 for z in zero], 1 - 0.05 / 30) for t in TYPES for c in zero[0][t]}
    miss = [c for c, (_, lo, hi) in cells.items() if lo > 0 or hi < 0]
    return {"value": {m: interval(v) for m, v in val.items()}, "leader": lead, "bar": bar if beats else ["random"], "beats_random": beats,
            "better": [t for t in TYPES if q2[t][1][1] > 0], "q2": q2, "null_misses": [list(c) for c in miss], "valid": len(miss) < 2, "cells": len(cells)}


if __name__ == "__main__":
    jobs = [(sd, s, sc) for sd in (101, 102, 103) for s, sc in ((0.5, 1.0), (0.5, 0.5), (0.5, 2.0), (0.0, 1.0))]
    with ProcessPoolExecutor(6) as ex:
        R = dict(zip(jobs, ex.map(dataset, jobs)))
    json.dump({f"{a}|{b}|{c}": v for (a, b, c), v in R.items()}, open(sys.argv[1], "w"))
    print(f"wrote {len(R)} data sets")
