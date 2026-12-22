"""Robustness of the IsolationForest second stage: 5 random states, two fit populations, and the
review ring with both review-without-purchase families hidden. One dev seed per process."""
import json, sys
import numpy as np
from sklearn.ensemble import IsolationForest
from triage_kit.detectors.feature_model import FeatureModel
from triage_kit.detectors.features import FEATURE_NAMES, feature_table
from triage_kit.detectors.rules import RulesDetector
from triage_kit.eval.second_stage import heldout_split_of, two_stage
from triage_kit.eval.splits import cell_ids, make_splits
from triage_kit.generator import FAMILIES, GeneratorConfig, generate
from triage_kit.schema import group_events

seed = int(sys.argv[1]); B = len(FEATURE_NAMES)
g = generate(GeneratorConfig(seed=seed, s=0.5)); data = group_events(g.accounts, g.events)
L = {r["account_id"]: r for r in g.labels}; pos = {a.account_id: i for i, a in enumerate(data)}
fam = np.array([L[a.account_id]["family"] for a in data])
_, X, names = feature_table(data, reference=data)
sp = {s.name: s for s in make_splits([a.account for a in data], L)}; held = heldout_split_of()
def fit(ids):
    ids = sorted(ids); t = np.array([pos[a] for a in ids]); y = np.array([int(L[a]["is_abuse"]) for a in ids])
    return FeatureModel("gb+sim").fit_table(X[t], y, names).predict_table(X)
def iso(rows, rs): return -IsolationForest(n_estimators=200, random_state=rs).fit(X[rows, :B]).score_samples(X[:, :B])
allrows = np.arange(len(X)); out = {}
full = [iso(allrows, r) for r in range(5)]
for f in ("ato", "card_testing", "scraping"):
    s = sp[held[f]]; ids = np.array([pos[a] for a in cell_ids(s, f, L)]); y = (fam[ids] == f).astype(int); one = np.ones(len(y))
    s1 = fit(s.train_ids)[ids]; tr = np.array([pos[a] for a in sorted(s.train_ids)])
    out[f] = {"unlabeled population": [two_stage(y, s1, z[ids], one, 50)["added_recall"] for z in full],
              "train accounts only": [two_stage(y, s1, iso(tr, r)[ids], one, 50)["added_recall"] for r in range(5)]}
s = sp["in_family"]; both = fit([a for a in s.train_ids if L[a]["family"] not in ("review_ring", "template_operator")])
rules = RulesDetector(seen_families=FAMILIES).score_many(data, X[:, :B])
for f in ("review_ring", "template_operator"):
    ids = np.array([pos[a] for a in cell_ids(s, f, L)]); y = (fam[ids] == f).astype(int); one = np.ones(len(y))
    out["both hidden " + f] = {"stage1": [two_stage(y, both[ids], both[ids], one, 50)["stage1_recall"]],
        "+rules": [two_stage(y, both[ids], rules[ids], one, 50)["added_recall"]],
        "+iforest": [two_stage(y, both[ids], z[ids], one, 50)["added_recall"] for z in full]}
json.dump(out, open(f"out6_{seed}.json", "w"), default=float)
