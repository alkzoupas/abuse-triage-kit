"""Coordinator check of the round 5 design review. Standard data on dev seeds only, plus single
habit quantities drawn from the draft's text. No messy dataset is built, no detector scores one.

usage: verify_design39.py SEED OUT.json
"""
import json
import sys
import time

import numpy as np
from sklearn.ensemble import IsolationForest

from triage_kit.detectors.feature_model import FeatureModel
from triage_kit.detectors.features import FEATURE_NAMES, feature_table
from triage_kit.detectors.rules import RulesDetector
from triage_kit.eval.metrics import average_precision
from triage_kit.eval.oracle import oracle_scores
from triage_kit.eval.second_stage import two_stage
from triage_kit.eval.splits import make_splits
from triage_kit.generator import FAMILIES, GeneratorConfig, generate
from triage_kit.schema import group_events

RELATIVES = {
    "ato": ("template_operator",),
    "review_ring": ("template_operator",),
    "promo_abuse": ("template_operator", "card_testing"),
    "scraping": (),
    "card_testing": ("promo_abuse",),
    "template_operator": ("ato", "review_ring", "promo_abuse"),
}
seed = int(sys.argv[1])
assert seed in (101, 102, 103)
rng = np.random.default_rng(seed)
out, clock = {}, {}


def load(s):
    g = generate(GeneratorConfig(seed=seed, s=s))
    data = group_events(g.accounts, g.events)
    lab = {r["account_id"]: r for r in g.labels}
    return g, data, lab, np.array([lab[a.account_id]["family"] for a in data])


def win(ts, width=600):
    ts = np.sort(ts)
    return int((np.searchsorted(ts, ts + width) - np.arange(len(ts))).max())


# --- A. the generator check at s = 1 -------------------------------------------------
g, data, lab, fam = load(1.0)
ben = np.flatnonzero(fam == "benign")
raw = {f: oracle_scores(f, data, g.meta) for f in FAMILIES}
ap = lambda f, sc: float(average_precision((fam[(fam == "benign") | (fam == f)] == f).astype(int),
                                           sc[(fam == "benign") | (fam == f)]))
out["oracle standard s=1"] = {f: round(ap(f, raw[f]), 3) for f in FAMILIES}

catalog = sorted({e.target_id for a in data for e in a.events if e.type == "view"})
pop = 1.0 / (rng.permutation(len(catalog)) + 1.0) ** 0.8
pop /= pop.sum()


def browser():
    """views of one power browser: list of (times, listings) per session"""
    ses = []
    for _ in range(rng.integers(1, 4)):
        n = int(rng.integers(50, 251))
        gaps = np.maximum(1, rng.lognormal(np.log(2), 0.9, n).astype(int))
        ses.append((np.cumsum(gaps), rng.choice(len(catalog), n, p=pop)))
    return ses


def longest_run(ids):
    best = cur = 1 if len(ids) else 0
    for a, b in zip(ids, ids[1:]):
        cur = cur + 1 if (b - a) % 2000 == 1 else 1
        best = max(best, cur)
    return best


num = lambda t: int(t[1:])
runs = np.array([longest_run([num(e.target_id) for e in a.events if e.type == "view"]) for a in data], float)
wants = [
    {(st["type"], st["target"]) for st in t["steps"] if "target" in st}
    for t in g.meta["families"]["template_operator"]["templates"].values()
]
wants = [w for w in wants if w]
holders = rng.choice(ben, round(0.02 * len(ben)), replace=False)
sc, rn, tp = raw["scraping"].copy(), runs.copy(), raw["template_operator"].copy()
for i in holders:
    b = browser()
    sc[i] = max(sc[i], *(win(t) for t, _ in b))
    rn[i] = max(rn[i], *(longest_run([num(catalog[j]) for j in ids]) for _, ids in b))
    toks = {("view", catalog[j]) for _, ids in b for j in ids}
    tp[i] = max(tp[i], max(len(toks & w) / len(w) for w in wants))
out["scraping oracle"] = {"today, 2% browsers": round(ap("scraping", sc), 3),
                          "id runs, standard": round(ap("scraping", runs), 3),
                          "id runs, 2% browsers": round(ap("scraping", rn), 3)}
out["template oracle"] = {"2% browsers": round(ap("template_operator", tp), 3),
                          "browser scores": [round(float(np.quantile(tp[holders], q)), 2) for q in (0.1, 0.5, 0.9)],
                          "smallest script target sets": sorted(len(w) for w in wants)[:5]}

# --- B. shared queue, relative-free folds, standard data at s = 0.5 -------------------
t0 = time.time()
g, data, lab, fam = load(0.5)
clock["generate"] = time.time() - t0
t0 = time.time()
_, X, names = feature_table(data, reference=data)
clock["features"] = time.time() - t0
pos = {a.account_id: i for i, a in enumerate(data)}
inf = next(s for s in make_splits([a.account for a in data], lab) if s.name == "in_family")
tr = np.array([pos[a] for a in sorted(inf.train_ids)])
te = np.array([pos[a] for a in sorted(inf.test_ids)])
F = X[:, : len(FEATURE_NAMES)]
iso = np.mean([-IsolationForest(random_state=r, n_estimators=200).fit(F).score_samples(F) for r in range(3)], axis=0)
sd = F.std(0)
sq = ((np.divide(F - F.mean(0), sd, out=np.zeros_like(F), where=sd > 0)) ** 2).sum(1)
rules = RulesDetector(seen_families=FAMILIES).score_many(data, F)
out["share of ordinary accounts with a rule firing"] = float((rules[fam == "benign"] > 0).mean())


def model(rows):
    return FeatureModel("gb+sim").fit_table(X[rows], (fam[rows] != "benign").astype(int), names).predict_table(X)


t0 = time.time()
one = np.ones(len(te))
for f in FAMILIES:
    rows = tr[~np.isin(fam[tr], (f, *RELATIVES[f]))]
    p = model(rows)[te]
    y = (fam[te] == f).astype(int)
    r = {"n": int(y.sum())}
    for nm, s2 in (("rules", rules), ("iforest", iso), ("sq_z", sq), ("more", None)):
        t = two_stage(y, p, p if s2 is None else s2[te], one, 200)
        r["stage1"], r["+" + nm] = round(float(t["stage1_recall"]), 3), round(float(t["added_recall"]), 3)
    only = np.isin(fam[te], ("benign", f))
    r["stage1, benign only"] = round(float(two_stage(y[only], p[only], p[only], one[only], 200)["stage1_recall"]), 3)
    out[f"queue {f}"] = r
clock["six models and queues"] = time.time() - t0

# retraining on resampled training accounts: does the answer move with the same test accounts?
f = "review_ring"
rows = tr[~np.isin(fam[tr], (f, *RELATIVES[f]))]
y = (fam[te] == f).astype(int)
out["ring stage1, 6 refits"] = [
    round(float(two_stage(y, q, q, one, 200)["stage1_recall"]), 2)
    for q in (model(np.sort(rng.choice(rows, len(rows))))[te] for _ in range(6))
]
out["seconds"] = {k: round(v, 1) for k, v in clock.items()}
json.dump(out, open(sys.argv[2], "w"), indent=1)
