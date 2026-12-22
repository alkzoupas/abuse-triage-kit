"""One dev seed per process; writes out3_<seed>.json. Choices fixed before looking:
A overlap: hide review_ring AND template_operator together, compare with the kit's folds.
B link: one extra feature, shared rare review targets (df 2..10), added to gb+sim.
C budget split: stage 1 spends 25 flags on gb+sim and 25 on IsolationForest (next best if both agree).
D mixed queue: every test account in one queue instead of one family at a time, k=50 and k=200.
"""
import json
import sys
from collections import Counter, defaultdict

import numpy as np
from sklearn.ensemble import IsolationForest

from triage_kit.detectors.feature_model import FeatureModel
from triage_kit.detectors.features import FEATURE_NAMES, feature_table
from triage_kit.detectors.rules import RulesDetector
from triage_kit.eval.metrics import average_precision
from triage_kit.eval.second_stage import heldout_split_of, take_top_k, two_stage
from triage_kit.eval.splits import cell_ids, make_splits
from triage_kit.generator import FAMILIES, GeneratorConfig, generate
from triage_kit.schema import group_events

seed = int(sys.argv[1])
B = len(FEATURE_NAMES)
g = generate(GeneratorConfig(seed=seed, s=0.5))
data = group_events(g.accounts, g.events)
labels = {r["account_id"]: r for r in g.labels}
pos = {a.account_id: i for i, a in enumerate(data)}
fam = np.array([labels[a.account_id]["family"] for a in data])
_, X, names = feature_table(data, reference=data)
splits = {sp.name: sp for sp in make_splits([a.account for a in data], labels)}
held = heldout_split_of()
iso = -IsolationForest(random_state=0, n_estimators=200).fit(X[:, :B]).score_samples(X[:, :B])
rules = RulesDetector(seen_families=FAMILIES).score_many(data, X[:, :B])
out = {}


def fit(train_ids, M, nm, drop=()):
    ids = [a for a in sorted(train_ids) if labels[a]["family"] not in drop]
    tr = np.array([pos[a] for a in ids])
    y = np.array([int(labels[a]["is_abuse"]) for a in ids])
    return FeatureModel("gb+sim").fit_table(M[tr], y, nm).predict_table(M)


def cell(sp, f):
    ids = np.array([pos[a] for a in cell_ids(sp, f, labels)])
    return ids, (fam[ids] == f).astype(int)


gb = {n: fit(sp.train_ids, X, names) for n, sp in splits.items()}

# A. do the held-out folds really hide the mechanism?
both = fit(splits["in_family"].train_ids, X, names, drop=("review_ring", "template_operator"))
for f in ("review_ring", "template_operator"):
    ids, y = cell(splits[held[f]], f)
    out[f"A {f}"] = {"kit fold": average_precision(y, gb[held[f]][ids]), "both hidden": average_precision(y, both[ids])}

# B. shared rare review targets
toks = [{e.target_id for e in a.events if e.type == "review" and e.target_id} for a in data]
df = Counter(t for ts in toks for t in ts)
by = defaultdict(list)
for i, ts in enumerate(toks):
    for t in ts:
        if 2 <= df[t] <= 10:
            by[t].append(i)
link = np.zeros(len(data))
for i, ts in enumerate(toks):
    c = Counter(j for t in ts for j in by.get(t, ()) if j != i)
    link[i] = max(c.values(), default=0)
XL = np.column_stack([X, link])
nl = [*names, "shared_review_targets"]
gl = {n: fit(sp.train_ids, XL, nl) for n, sp in splits.items()}
for f in FAMILIES:
    for cond, sp in (("in", splits["in_family"]), ("held", splits[held[f]])):
        ids, y = cell(sp, f)
        out[f"B {cond} {f}"] = {"gb+sim": average_precision(y, gb[sp.name][ids]), "+link": average_precision(y, gl[sp.name][ids])}

# C. split stage-1 budget
def split_flags(a, b, k):
    oa, ob, got = np.argsort(-a, kind="stable"), np.argsort(-b, kind="stable"), []
    seen, ia, ib = set(), iter(oa), iter(ob)
    while len(got) < k:
        for it in (ia, ib):
            i = next(x for x in it if x not in seen)
            seen.add(i)
            got.append(i)
    return np.array(got[:k])


for f in FAMILIES:
    for cond, sp in (("in", splits["in_family"]), ("held", splits[held[f]])):
        ids, y = cell(sp, f)
        s = gb[sp.name][ids]
        out[f"C {cond} {f}"] = {
            "gb+sim top 50": two_stage(y, s, s, np.ones(len(y)), 50)["stage1_recall"],
            "25 gb + 25 iforest": y[split_flags(s, iso[ids], 50)].sum() / y.sum(),
        }

# D. mixed queue
te = np.array([pos[a] for a in sorted(splits["in_family"].test_ids)])
out["D abuse share of test"] = {"share": float((fam[te] != "benign").mean()), "n_abuse": int((fam[te] != "benign").sum())}
for k in (50, 200):
    for f in FAMILIES:
        sp = splits[held[f]]
        ids, y = cell(sp, f)
        one = np.ones(len(y))
        per = two_stage(y, gb[sp.name][ids], rules[ids], one, k)
        ym = (fam[te] == f).astype(int)
        mix = two_stage(ym, gb[sp.name][te], rules[te], np.ones(len(te)), k)
        mi = two_stage(ym, gb[sp.name][te], iso[te], np.ones(len(te)), k)
        out[f"D k={k} {f}"] = {
            "per-family s1": per["stage1_recall"], "per-family +rules": per["added_recall"],
            "mixed s1": mix["stage1_recall"], "mixed +rules": mix["added_recall"], "mixed +iforest": mi["added_recall"],
        }
json.dump(out, open(f"out3_{seed}.json", "w"), default=float)
