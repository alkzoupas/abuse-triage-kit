"""Acceptance check for story 36, written by the coordinator before seeing the code.

A separate version of the whole calculation (scores, two-stage flags with ties, paired bootstrap,
widening, overlap, verdict) on a DEV seed with made-up LLM scores, compared with compute().

    accept36.py <seed> <n_boot> [--self]     --self checks this reference against second_stage.py only
"""
import sys

import numpy as np
from sklearn.ensemble import IsolationForest

from triage_kit.detectors.feature_model import FeatureModel
from triage_kit.detectors.features import FEATURE_NAMES, feature_table
from triage_kit.detectors.rules import RulesDetector
from triage_kit.eval.metrics import expansion_factor
from triage_kit.eval.second_stage import cell_second_stage, heldout_split_of
from triage_kit.eval.splits import cell_ids, make_splits, unit_of
from triage_kit.generator import FAMILIES, GeneratorConfig, generate
from triage_kit.schema import group_events

seed, n_boot, self_only = int(sys.argv[1]), int(sys.argv[2]), "--self" in sys.argv
assert not 9000 <= seed <= 9999
g = generate(GeneratorConfig(seed=seed, s=0.5))
data = group_events(g.accounts, g.events)
L = {r["account_id"]: r for r in g.labels}
pos = {a.account_id: i for i, a in enumerate(data)}
_, X, names = feature_table(data, reference=data)
B = X[:, :34]
assert len(FEATURE_NAMES) == 34

score = {}
for r in range(5):
    score[f"iforest:{r}"] = -IsolationForest(n_estimators=200, random_state=r).fit(B).score_samples(B)
score["iforest_mean"] = sum(score[f"iforest:{r}"] for r in range(5)) / 5
sq = np.zeros(len(B))
for j in range(34):
    c = B[:, j]
    v = ((c - c.mean()) ** 2).mean()
    if v > 0:
        sq += (c - c.mean()) ** 2 / v
score["squared_z"] = sq
score["rules:all"] = np.array(RulesDetector(seen_families=FAMILIES).score_many(data, B), dtype=float)
score["random"] = np.zeros(len(B))

splits = {s.name: s for s in make_splits([a.account for a in data], L)}
test_ids = sorted(splits["in_family"].test_ids)
rng = np.random.default_rng(5)
v2 = {a: round(float(np.clip(0.45 * L[a]["is_abuse"] + 0.7 * rng.random(), 0, 1)), 2) for a in test_ids}
v1 = {a: round(float(np.clip(0.25 * L[a]["is_abuse"] + 0.7 * rng.random(), 0, 1)), 1) for a in test_ids}
gone = test_ids[7]
del v1[gone]
score["llm:v2"] = np.array([v2.get(a.account_id, np.nan) for a in data])
score["llm:v1"] = np.array([v1.get(a.account_id, 0.5) for a in data])


def flag(s, avail, k):
    """Flags by going down the score one tied block at a time."""
    out, left = np.zeros(len(s)), float(k)
    order = np.argsort(-s, kind="stable")
    i = 0
    while i < len(order) and left > 1e-12:
        j = i
        while j < len(order) and s[order[j]] == s[order[i]]:
            j += 1
        block = order[i:j]
        size = avail[block].sum()
        if size > 0:
            f = min(1.0, left / size)
            out[block] = avail[block] * f
            left -= f * size
        i = j
    return out


def interval(est, samples, n_units):
    lo, hi = np.quantile(samples, [0.025, 0.975])
    f = expansion_factor(n_units, 0.05)
    return [lo, hi], [min(lo, est - f * max(est - lo, 0)), max(hi, est + f * max(hi - est, 0))]


PAIRS = [("llm:v2", "iforest_mean"), ("llm:v2", "squared_z"), ("iforest_mean", "rules:all"), ("squared_z", "rules:all")]
stage1 = {}
for nme, sp in splits.items():
    tr = sorted(sp.train_ids)
    m = FeatureModel("gb+sim").fit_table(X[[pos[a] for a in tr]], [int(L[a]["is_abuse"]) for a in tr], names)
    stage1[nme] = dict(zip(test_ids, m.predict_table(X[[pos[a] for a in test_ids]])))


def reference(cond, fi, fam):
    sp = splits["in_family" if cond == "in_family" else heldout_split_of()[fam]]
    ids = cell_ids(sp, fam, L)
    ix = [pos[a] for a in ids]
    y = np.array([L[a]["family"] == fam for a in ids], dtype=float)
    s1 = np.array([stage1[sp.name][a] for a in ids])
    sec = {k: v[ix] for k, v in score.items()} | {"more-stage-1": s1}
    units = np.array([unit_of(L[a]) for a in ids]).astype(str)
    bseed = seed * 100_000 + 70_000 + (0 if cond == "heldout" else 100) + fi
    uniq = np.unique(units)
    row = {u: np.nonzero(units == u)[0] for u in uniq}
    isp = np.array([y[row[u]].max() == 1 for u in uniq])
    pu, nu = np.nonzero(isp)[0], np.nonzero(~isp)[0]
    r = np.random.default_rng(bseed)
    W = []
    for _ in range(n_boot):
        w = np.zeros(len(ids))
        for pool in (pu, nu):
            for u, c in zip(*np.unique(r.choice(pool, size=len(pool)), return_counts=True)):
                w[row[uniq[u]]] += c
        W.append(w)
    nun = min(len(pu), len(nu))
    out = {"n": len(ids), "n_pos": int(y.sum()), "budgets": {}}
    for k2 in (50, 100):
        def added(w):
            f1 = flag(s1, w, 50)
            return f1, {k: flag(s, w - f1, k2) for k, s in sec.items()}
        one = np.ones(len(ids))
        f1, f2 = added(one)
        est = {k: (v * y).sum() / y.sum() for k, v in f2.items()}
        boot = {k: np.empty(n_boot) for k in sec}
        for b, w in enumerate(W):
            _, fb = added(w)
            for k in sec:
                boot[k][b] = (fb[k] * y).sum() / (w * y).sum()
        st = {k: (est[k], *interval(est[k], boot[k], nun)) for k in sec}
        pr = {}
        for a, c in PAIRS:
            d = est[a] - est[c]
            o = None
            if a.startswith("llm"):
                o = dict.fromkeys(("stage1", "both", "first_only", "second_only", "neither"), 0.0)
                for i in np.nonzero(y)[0]:
                    o["stage1"] += f1[i]
                    rest = 1 - f1[i]
                    if rest > 1e-12:
                        p, q = f2[a][i] / rest, f2[c][i] / rest
                        o["both"] += rest * p * q
                        o["first_only"] += rest * p * (1 - q)
                        o["second_only"] += rest * (1 - p) * q
                        o["neither"] += rest * (1 - p) * (1 - q)
            pr[f"{a} - {c}"] = (d, *interval(d, boot[a] - boot[c], nun), o)
        out["budgets"][k2] = (st, pr)
        out["stage1_recall"] = (f1 * y).sum() / y.sum()
    if self_only:
        c = cell_second_stage(y.astype(int), s1, {k: v for k, v in sec.items() if k != "random"}, units, 50, n_boot, bseed)
        for k in sec:
            e, pl, wi = out["budgets"][50][0][k]
            got = c["stage2"][k]
            assert np.allclose([e, *pl, *wi], [got["added_recall"], *got["added_recall_ci95_plain"], *got["added_recall_ci95"]], atol=2e-6), (fam, cond, k)
    return out


bad = 0


def cmp(where, mine, theirs, tol=2e-6):
    global bad
    if not np.allclose(np.asarray(mine, float), np.asarray(theirs, float), atol=tol):
        bad += 1
        print("MISMATCH", where, mine, theirs)


ref = {(f, c): reference(c, i, f) for c in ("heldout", "in_family") for i, f in enumerate(FAMILIES)}
if self_only:
    print(f"seed {seed}: reference equals second_stage.py in {len(ref)} cells")
    sys.exit(0)

from triage_kit.eval.outlier_second_stage import compute  # noqa: E402

res = compute(seed, n_boot=n_boot, llm={"llm:v2": v2, "llm:v1": v1})
assert res["llm_v1_filled"] == 1, res["llm_v1_filled"]
n_cmp = 0
assert len(res["cells"]) == 12
for c in res["cells"]:
    m = ref[c["family"], c["condition"]]
    w = f"{c['family']}/{c['condition']}"
    cmp(w, [m["n"], m["n_pos"], m["stage1_recall"]], [c["n"], c["n_pos"], c["stage1_recall"]])
    for k2, (st, pr) in m["budgets"].items():
        b = c["budgets"][str(k2)]
        assert set(b["stage2"]) == set(st), set(b["stage2"]) ^ set(st)
        assert set(b["pairs"]) == set(pr), set(b["pairs"]) ^ set(pr)
        for k, (e, pl, wi) in st.items():
            t = b["stage2"][k]
            cmp(f"{w}/{k2}/{k}", [e, *pl, *wi], [t["added_recall"], *t["added_recall_ci95_plain"], *t["added_recall_ci95"]])
            n_cmp += 5
        for k, (d, pl, wi, o) in pr.items():
            t = b["pairs"][k]
            cmp(f"{w}/{k2}/{k}", [d, *pl, *wi], [t["diff"], *t["ci95_plain"], *t["ci95"]])
            n_cmp += 5
            if o:
                cmp(f"{w}/{k2}/{k}/overlap", list(o.values()), [t["overlap"][x] for x in o], 1e-4)
                n_cmp += 5
want = {}
for f in ("ato", "card_testing"):
    pr = ref[f, "heldout"]["budgets"][50][1]
    a, z = (np.round(pr[f"llm:v2 - {s}"][2], 6) for s in ("iforest_mean", "squared_z"))
    want[f] = "outlier_ahead" if a[1] < 0 or z[1] < 0 else "llm_ahead" if a[0] > 0 and z[0] > 0 else "not_shown"
    if res["primary"][f]["result"] != want[f]:
        bad += 1
        print("MISMATCH verdict", f, want[f], res["primary"][f]["result"])
try:
    compute(seed, n_boot=2, llm={"llm:v2": {a: v for a, v in v2.items() if a != gone}, "llm:v1": v1})
    bad += 1
    print("MISMATCH: a missing llm:v2 score did not stop the run")
except Exception as e:  # noqa: BLE001
    print("missing llm:v2 score stops the run:", type(e).__name__)
print(f"seed {seed}: {n_cmp} values compared, verdicts {want}, {'FAIL' if bad else 'PASS'}")
sys.exit(bool(bad))
