"""Coordinator check of design-review findings 1, 2 and 6. Dev seeds only, fixed feature."""
import json
import sys

import numpy as np
from sklearn.ensemble import IsolationForest

from triage_kit.detectors.feature_model import FeatureModel
from triage_kit.detectors.features import FEATURE_NAMES, feature_table
from triage_kit.detectors.rules import RulesDetector
from triage_kit.eval.second_stage import heldout_split_of, two_stage
from triage_kit.eval.splits import cell_ids, make_splits
from triage_kit.generator import FAMILIES, GeneratorConfig, generate
from triage_kit.schema import group_events

seed = int(sys.argv[1])
g = generate(GeneratorConfig(seed=seed, s=0.5))
data = group_events(g.accounts, g.events)
L = {r["account_id"]: r for r in g.labels}
pos = {a.account_id: i for i, a in enumerate(data)}
fam = np.array([L[a.account_id]["family"] for a in data])
_, X, names = feature_table(data, reference=data)
B = X[:, : len(FEATURE_NAMES)]
sd = B.std(0)
z = (B - B.mean(0)) / np.where(sd > 0, sd, 1.0)
second = {
    "forest mean of 5": np.mean([-IsolationForest(n_estimators=200, random_state=r).fit(B).score_samples(B) for r in range(5)], axis=0),
    "sum of squared z": (z**2).sum(1),
    "rules:all": RulesDetector(seen_families=FAMILIES).score_many(data, B),
}
sp = {s.name: s for s in make_splits([a.account for a in data], L)}
out = {}
for f in FAMILIES:
    s = sp[heldout_split_of()[f]]
    tr = sorted(s.train_ids)
    m = FeatureModel("gb+sim").fit_table(X[[pos[a] for a in tr]], [int(L[a]["is_abuse"]) for a in tr], names)
    ids = [pos[a] for a in cell_ids(s, f, L)]
    y = (fam[ids] == f).astype(int)
    s1 = m.predict_table(X[ids])
    one = np.ones(len(y))
    out[f] = {"stage1": two_stage(y, s1, s1, one, 50)["stage1_recall"], **{k: two_stage(y, s1, v[ids], one, 50)["added_recall"] for k, v in second.items()}}
json.dump(out, open(sys.argv[2], "w"), default=float)
