"""Recompute the published harder-data answers from the saved per-data-set numbers with reference41."""
import json
import sys

sys.path.insert(0, "reviews/round-5/checks")
import reference41 as R

D = json.load(open("evidence/harder_data/results.json"))
NAME = {"rules": "rules:all", "iforest": "iforest_mean", "sqz": "squared_z", "more": "more-stage-1", "random": "random"}
CELL = {"in_family": "gb+sim in-family", "relative_free": "gb+sim relative-free", **{k: NAME[k] for k in ("rules", "iforest", "sqz")}}
sets = [d for d in D["data_sets"] if (d["s"], d["habit_scale"]) == (0.5, 1.0)]; zero = [d for d in D["data_sets"] if d["s"] == 0]
assert [d["seed"] for d in sets] == [d["seed"] for d in zero] == list(range(9101, 9141)) and len(D["data_sets"]) == 160
half = [{"N": d["n_test"], "k": {200: {t: {"stage1": d["types"][t]["K"]["200"]["stage1_recall"], **{a: d["types"][t]["K"]["200"]["added"][b] for a, b in NAME.items()}} for t in R.TYPES}}} for d in sets]
b = R.answers(half, [{t: {c: d["auc"][t][k] for c, k in CELL.items()} for t in R.TYPES} for d in zero]); a = D["answers"]
q = a["question1"]
ok = [sorted(q["bar"]) == sorted(NAME[m] for m in b["bar"]), q["leader"] == NAME[b["leader"]], a["valid"] == b["valid"], a["null_control"]["n_misses"] == len(b["null_misses"]),
      [t for t in R.TYPES if a["question2"][t]["better"]] == b["better"],
      all(abs(q["methods"][NAME[m]][e] - v[j]) < 2e-6 for m, v in b["value"].items() for j, e in enumerate(("mean", "lo", "hi"))),
      all(abs(a["table"][t]["stage1_recall"][e] - b["q2"][t][0][j]) < 2e-6 for t in R.TYPES for j, e in enumerate(("mean", "lo", "hi")))]
print("agrees with the reference:", ok); sys.exit(not all(ok))
