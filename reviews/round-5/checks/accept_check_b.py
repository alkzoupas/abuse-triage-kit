"""Coordinator check of check B's arithmetic on STANDARD data: my own PR-AUC, ROC-AUC and columns."""
import sys

import numpy as np

from triage_kit.detectors.features import FEATURE_NAMES, feature_table
from triage_kit.eval.check_b import collect
from triage_kit.eval.oracle import oracle_scores
from triage_kit.generator import FAMILIES, GeneratorConfig, generate
from triage_kit.schema import group_events


def ap(y, s):
    o = np.argsort(-s, kind="stable"); y, s = y[o], s[o]
    last = np.r_[s[1:] != s[:-1], True]
    tp, n = np.cumsum(y)[last], np.arange(1, len(y) + 1)[last]
    return float((np.diff(np.r_[0, tp]) * tp / n).sum() / y.sum())


def roc(y, s):
    p, n = s[y == 1], np.sort(s[y == 0])
    return float((np.searchsorted(n, p, "left") + np.searchsorted(n, p, "right")).mean() / 2 / len(n))


worst, k = 0.0, 0
for s in (1.0, 0.5, 0.0):
    got = collect(101, s, "standard")
    g = generate(GeneratorConfig(seed=101, s=s)); data = group_events(g.accounts, g.events)
    fam = {r["account_id"]: r["family"] for r in g.labels}; fam = np.array([fam[a.account_id] for a in data])
    _, X, names = feature_table(data, reference=data)
    assert names[:35] == [*FEATURE_NAMES, "template_sim"]  # later similarity versions are not in the amendment
    for f in FAMILIES:
        m = (fam == "benign") | (fam == f); y = (fam[m] == f).astype(float)
        if s == 1.0:
            pairs = [(got["oracle"][f], ap(y, oracle_scores(f, data, g.meta)[m]))]
        else:
            c = list(got["columns"][f].values()); assert len(c) == 35
            pairs = [(c[j], max(ap(y, X[m, j]), ap(y, -X[m, j])) if s == 0.5 else roc(y, X[m, j])) for j in range(35)]
        for a, b in pairs: worst = max(worst, abs(a - b)); k += 1
print(f"{k} values, largest difference {worst:.2e}"); sys.exit(worst > 1e-9)
