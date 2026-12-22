"""Recompute the numbers added to docs/FINDINGS.md after the closing check, from results.json."""
import json
import sys

sys.path.insert(0, "reviews/round-5/checks")
from reference41 import interval

D = [d for d in json.load(open("evidence/harder_data/results.json"))["data_sets"] if (d["s"], d["habit_scale"]) == (0.5, 1.0)]
A = json.load(open("evidence/harder_data/results.json"))["answers"]
assert len(D) == 40
add = lambda t, m: [d["types"][t]["K"]["200"]["added"][m] for d in D]
dif = lambda t, a, b: interval([x - y for x, y in zip(add(t, a), add(t, b))])
f = lambda v: "%.3f (%.3f to %.3f)" % v
print("all types known, more flags minus rules:", f(interval([d["all_abuse"]["200"]["added"]["more-stage-1"] - d["all_abuse"]["200"]["added"]["rules:all"] for d in D])))
r = A["reported"]
for n, x in {"100": r["budgets"]["100"], "200": r, "400": r["budgets"]["400"], "half": r["half_habits"], "double": r["double_habits"]}.items():
    v = {m: c["mean"] for m, c in x["all_abuse"]["added"].items()}; print("   highest at", n, max(v, key=v.get))
for t, a, b in (("template_operator", "squared_z", "rules:all"), ("template_operator", "iforest_mean", "rules:all"), ("promo_abuse", "rules:all", "squared_z"), ("review_ring", "rules:all", "more-stage-1"),
                ("ato", "rules:all", "squared_z"), ("scraping", "rules:all", "squared_z"), ("card_testing", "rules:all", "squared_z"), ("card_testing", "rules:all", "iforest_mean")):
    print(f"{t}: {a} minus {b}:", f(dif(t, a, b)))
for t in ("review_ring", "scraping", "ato"):
    print(t, "ordinary competitors only, minus random:", f(interval([d["types"][t]["K"]["200"]["solo_stage1_recall"] - 200 / (d["test_counts"]["ordinary_habit"] + d["test_counts"]["ordinary_no_habit"] + d["test_counts"][t]) for d in D])))
h = {t: sum(d["types"][t]["K"]["200"]["flags"]["rules:all"]["ordinary_habit"] for d in D) / 40 for t in A["table"]}
print("rules' flags on ordinary accounts with a habit:", {k: round(v, 1) for k, v in h.items()})
