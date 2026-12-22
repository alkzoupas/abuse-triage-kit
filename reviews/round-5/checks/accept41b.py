"""After the review fixes: every field of the earlier dev run is unchanged, and the new flag records match
a separate calculation. usage: accept41b.py OLD.json NEW.json"""
import json
import sys

import numpy as np

sys.path.insert(0, "reviews/round-5/checks")
import reference41 as R

old, new = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
lost, count = [], 0


def inside(a, b, where=""):
    """everything in a is in b with the same value; b may hold more"""
    global count
    if isinstance(a, dict):
        for k in a:
            if k not in b: lost.append(f"{where}/{k} missing")
            else: inside(a[k], b[k], f"{where}/{k}")
    elif isinstance(a, list):
        if len(a) != len(b): lost.append(f"{where} length")
        for i, (x, y) in enumerate(zip(a, b)): inside(x, y, f"{where}/{i}")
    else:
        count += 1
        if a != b: lost.append(f"{where}: {a} -> {b}")


for k in ("data_sets", "answers", "settings", "check_b_code_hash"): inside(old[k], new[k], k)
print(f"{count} old values, {len(lost)} changed", lost[:5])

bad = checked = 0
NAME = {"rules:all": "rules", "iforest_mean": "iforest", "squared_z": "sqz", "more-stage-1": "more", "random": "random"}
for d in new["data_sets"]:
    c = d["test_counts"]; N = sum(c.values())
    if d["s"] == 0: continue
    assert N == d["n_test"]
    for t in R.TYPES:
        for m, n in d["train_counts"][f"relative_free_{t}"].items():
            checked += 1; bad += (n > 0) != (m == "ordinary" or m in R.TRAINS_ON[t])
        for k, x in d["types"][t]["K"].items():
            f = x["flags"]; assert set(f) == {"stage1", *NAME}
            for stage, w in f.items():
                rec = x["stage1_recall"] if stage == "stage1" else x["added"][stage]
                checked += 3
                bad += abs(sum(w.values()) - int(k)) > 1e-6
                bad += abs(w[t] / c[t] - rec) > 1e-9
                bad += any(v < -1e-12 or v > c[g] + 1e-9 for g, v in w.items())
            # what stage 1 left over, shared evenly, is what random takes from every group
            for g in c:
                checked += 1
                bad += abs(f["random"][g] - int(k) * (c[g] - f["stage1"][g]) / (N - int(k))) > 1e-6
print(f"flag records: {checked} checks, {bad} bad")

# who holds a habit, counted again from the events of one data set: messy minus standard for ordinary accounts
from triage_kit.generator import GeneratorConfig, generate
def per(mode):
    g = generate(GeneratorConfig(seed=102, s=0.5, benign_mode=mode)); n = {}
    for e in g.events: n[e.account_id] = n.get(e.account_id, 0) + 1
    return g, n
(gs, a), (gm, b) = per("standard"), per("messy")
from triage_kit.eval.splits import make_splits
test = make_splits(gm.accounts, {r["account_id"]: r for r in gm.labels})[0].test_ids
holders = sum(b[r["account_id"]] != a[r["account_id"]] for r in gm.labels if r["family"] == "benign" and r["account_id"] in test)
got = next(d for d in new["data_sets"] if (d["seed"], d["s"], d["habit_scale"]) == (102, 0.5, 1.0))["test_counts"]["ordinary_habit"]
print("ordinary test accounts with a habit, from events:", holders, "saved:", got)
sys.exit(bool(lost or bad or holders != got))
