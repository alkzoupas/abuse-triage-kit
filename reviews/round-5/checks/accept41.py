"""Compare the kit's harder-data evaluation with reference41.py.
usage: accept41.py KIT_DEV.json REFERENCE.json"""
import json
import sys

import numpy as np

sys.path.insert(0, "reviews/round-5/checks")
import reference41 as R
from triage_kit.eval import harder_data as H

NAME = {"rules": "rules:all", "iforest": "iforest_mean", "sqz": "squared_z", "more": "more-stage-1", "random": "random"}
CELL = {"in_family": "gb+sim in-family", "relative_free": "gb+sim relative-free", **{k: NAME[k] for k in ("rules", "iforest", "sqz")}}
kit, ref = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
n, worst, bad = 0, 0.0, []


def same(a, b, where):
    global n, worst
    n += 1
    worst = max(worst, abs(a - b))
    if abs(a - b) > 1e-9: bad.append((where, a, b))


assert len(kit["data_sets"]) == len(ref) == 12
for d in kit["data_sets"]:
    r = ref[f"{d['seed']}|{d['s']}|{d['habit_scale']}"]
    w = (d["seed"], d["s"], d["habit_scale"])
    if d["s"] == 0:
        for t in R.TYPES:
            for c, k in CELL.items(): same(d["auc"][t][k], r[t][c], (*w, t, c))
        continue
    same(d["n_test"], r["N"], w)
    for k in ("100", "200", "400"):
        q = r["k"][k]
        same(d["all_abuse"][k]["stage1_recall"], q["all"]["stage1"], (*w, k, "all"))
        for a, b in NAME.items(): same(d["all_abuse"][k]["added"][b], q["all"][a], (*w, k, "all", a))
        for t in R.TYPES:
            x = d["types"][t]["K"][k]
            same(d["types"][t]["count"], r["n"][t], (*w, t))
            same(x["stage1_recall"], q[t]["stage1"], (*w, k, t, "stage1")); same(x["solo_stage1_recall"], q[t]["only_ordinary"], (*w, k, t, "solo"))
            same(x["k_share"], int(k) / r["N"], (*w, k))
            for a, b in NAME.items(): same(x["added"][b], q[t][a], (*w, k, t, a))
print(f"data sets: {n} values, largest difference {worst:.1e}, {len(bad)} differ"); [print("  ", b) for b in bad[:8]]

# verdicts on made-up results: 400 worlds of 40 data sets, around every boundary
rng = np.random.default_rng(1)
check = json.load(open("evidence/harder_data/check_b.json"))
seen, wrong = {}, 0
FLAGS = {s: dict.fromkeys(H.GROUPS, 1.0) for s in H.STAGES}  # reported only, plays no part in a verdict


def agree(sets, null):
    kitsets = []
    for i, (d, z) in enumerate(zip(sets, null)):
        types = {t: {"count": 30, "K": {k: {"stage1_recall": d["k"][200][t]["stage1"], "k_share": 200 / d["N"], "solo_stage1_recall": 0.5, "flags": FLAGS, "added": {b: d["k"][200][t][a] for a, b in NAME.items()}} for k in ("100", "200", "400")}} for t in R.TYPES}
        every = {k: {"stage1_recall": 0.5, "flags": FLAGS, "added": {b: 0.1 for b in NAME.values()}} for k in ("100", "200", "400")}
        for h in (1.0, 0.5, 2.0): kitsets.append({"seed": i, "s": 0.5, "habit_scale": h, "n_test": d["N"], "types": types, "all_abuse": every})
        kitsets.append({"seed": i, "s": 0.0, "habit_scale": 1.0, "auc": {t: {CELL[c]: v for c, v in z[t].items()} for t in R.TYPES}})
    a, b = H.answers(kitsets, check), R.answers(sets, null)
    q = a["question1"]
    ok = (sorted(q["bar"]) == sorted(NAME[m] for m in b["bar"]) and q["leader"] == NAME[b["leader"]]
          and [t for t in R.TYPES if a["question2"][t]["better"]] == b["better"] and a["valid"] == b["valid"] and a["null_control"]["n_misses"] == len(b["null_misses"])
          and all(abs(q["methods"][NAME[m]][e] - v[j]) < 2e-6 for m, v in b["value"].items() for j, e in enumerate(("mean", "lo", "hi"))))
    key = (len(b["bar"]) if b["bar"] != ["random"] else "none", b["valid"], bool(b["better"]), len(b["better"]) == 6)
    seen[key] = seen.get(key, 0) + 1
    text = H.readme_text(a)
    if not b["valid"]: ok = ok and "gave no valid result" in text and "strongest" not in text and "Averaged" not in text
    return ok, a, b


for w in range(400):
    base = rng.choice([0.0, 0.3]) ; gap = rng.choice([0, 0.004, 0.01, 0.05], 5); lift = rng.choice([-0.05, 0.0, 0.01, 0.1], 6); bias = rng.choice([0.0, 0.0, 0.02]) 
    sets, null = [], []
    for _ in range(40):
        N = int(rng.integers(1880, 1960)); d = {"N": N, "k": {200: {}}}
        for j, t in enumerate(R.TYPES):
            d["k"][200][t] = {"stage1": 200 / N + lift[j] + rng.normal(0, .03), **{m: 0.1 + (base + gap[i] if m != "random" else 0) + rng.normal(0, .02) for i, m in enumerate(R.SECOND)}}
        sets.append(d)
        null.append({t: {c: 0.5 + (bias if (ti, ci) in ((0, 0), (1, 1)) else 0) + rng.normal(0, .03) for ci, c in enumerate(CELL)} for ti, t in enumerate(R.TYPES)})
    ok, a, b = agree(sets, null)
    if not ok:
        wrong += 1
        if wrong < 4: print("   differs:", a["question1"]["bar"], b["bar"], a["valid"], b["valid"])
print(f"verdicts: 400 made-up worlds, {wrong} disagree; (bar size, valid, any better, all better) seen: {dict(sorted(seen.items(), key=str))}")

# the answers on the dev data sets themselves, compared without printing them
R3 = lambda s, sc: [{**ref[f"{x}|{s}|{sc}"], "k": {int(k): v for k, v in ref[f"{x}|{s}|{sc}"]["k"].items()}} if s else ref[f"{x}|{s}|{sc}"] for x in (101, 102, 103)]
b, a = R.answers(R3(0.5, 1.0), R3(0.0, 1.0)), kit["answers"]
dev = sorted(a["question1"]["bar"]) == sorted(NAME[m] for m in b["bar"]) and [t for t in R.TYPES if a["question2"][t]["better"]] == b["better"] and a["null_control"]["n_misses"] == len(b["null_misses"])
print("dev answers agree:", dev)
sys.exit(bool(bad or wrong or not dev))
