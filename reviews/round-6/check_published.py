"""Rebuild every harder-data table row in docs/FINDINGS.md, and the README section, from the saved files."""
import json
import sys
from pathlib import Path

D = json.load(open("evidence/harder_data/results.json")); B = json.load(open("evidence/harder_data/check_b.json"))
A, F, RM = D["answers"], Path("docs/FINDINGS.md").read_text().split("\n## Harder data\n")[1], Path("README.md").read_text()
T = {"ato": "account takeover", "review_ring": "review ring", "promo_abuse": "promo abuse", "scraping": "scraping", "card_testing": "card testing", "template_operator": "template operator"}
M = {"rules:all": "rules", "iforest_mean": "IsolationForest", "squared_z": "squared z-scores", "more-stage-1": "more model flags"}
c = lambda v: f"{v['mean']:.3f} ({v['lo']:.3f} to {v['hi']:.3f})"
row = lambda *x: "| " + " | ".join(x) + " |"
want = []
q1, q2, r = A["question1"], A["question2"], A["reported"]
for m, n in M.items():
    want.append(row(n, c(q1["methods"][m]), "leader" if m == q1["leader"] else c(q1["leader_minus"][m]), c(q1["vs_random"][m])))
want.append("| random picks | " + c(q1["methods"]["random"]) + " |  |  |")
def types(tab):
    for t, n in T.items():
        x = tab[t]; want.append(row(n, c(x["stage1_recall"]), c(x["solo_stage1_recall"]), *(c(x["added"][m]) for m in M)))
types(A["table"]); types(r["half_habits"]["types"]); types(r["double_habits"]["types"]); types(r["budgets"]["100"]["types"]); types(r["budgets"]["400"]["types"])
for t, n in T.items():
    want.append(row(n, c(A["table"][t]["stage1_recall"]), f"{q2[t]['random']:.3f}", c(q2[t]["diff"]), "better than random" if q2[t]["better"] else "not shown to be better", c(A["table"][t]["solo_stage1_recall"])))
for m, n in {**M, "random": "random picks"}.items():
    want.append(row(n, c(r["half_habits"]["methods"][m]), c(q1["methods"][m]), c(r["double_habits"]["methods"][m])))
    want.append(row(n, c(r["budgets"]["100"]["methods"][m]), c(q1["methods"][m]), c(r["budgets"]["400"]["methods"][m])))
fl = r["flags"]["200"]
for t, n in T.items():
    s = fl["types"][t]["stage1"]; want.append(row(n, *(f"{v:.1f}" for v in (s[t], sum(s[u] for u in T if u != t), s["ordinary_habit"], s["ordinary_no_habit"]))))
s = fl["all_abuse"]["stage1"]; want.append(row("all six (model trained on every type)", f"{sum(s[u] for u in T):.1f}", "none", f"{s['ordinary_habit']:.1f}", f"{s['ordinary_no_habit']:.1f}"))
for n, x in (("100 flags", r["budgets"]["100"]["all_abuse"]), ("200 flags (main run)", r["all_abuse"]), ("400 flags", r["budgets"]["400"]["all_abuse"]), ("200 flags, half the odd accounts", r["half_habits"]["all_abuse"]), ("200 flags, twice the odd accounts", r["double_habits"]["all_abuse"])):
    want.append(row(n, c(x["stage1_recall"]), *(c(x["added"][m]) for m in (*M, "random"))))
for t, n in T.items():
    out = [n]
    for mode in ("standard", "messy"):
        v = [B["best_column"][mode][s][t] for s in ("101", "102", "103")]; p = [x["pr_auc"] for x in v]
        out += [", ".join(f"`{k}`" for k in dict.fromkeys(x["column"] for x in v)), f"{sum(p)/3:.3f} ({min(p):.3f} to {max(p):.3f})"]
    want.append(tuple(out))
for t, n in T.items():
    want.append(row(n, *(c(A["null_control"]["cells"][t][k]) for k in ("gb+sim in-family", "gb+sim relative-free", "rules:all", "iforest_mean", "squared_z"))))
lines = F.splitlines(); missing = []
for w in want:
    if isinstance(w, tuple):  # the named columns may stand in either order
        ok = any(l.startswith(f"| {w[0]} |") and all(x in l for x in w[1].split(", ") + w[3].split(", ")) and w[2] in l and w[4] in l for l in lines)
    else:
        ok = w in lines
    if not ok: missing.append(w)
cells = [l for l in lines if l.startswith("| ") and any(ch.isdigit() for ch in l) and "(" in l]
extra = [l for l in cells if l not in want and "PR-AUC" not in l and not l.startswith("| method |") and not any(isinstance(w, tuple) and l.startswith(f"| {w[0]} |") and w[2] in l for w in want)]
readme = D["readme"].strip() in RM
print(f"{len(want)} rows rebuilt, {len(missing)} missing, {len(extra)} rows not from the files; README text exact: {readme}")
for w in missing + extra: print("  ", w)
# random picks when only one type and ordinary accounts are ranked
for t, n in T.items():
    v = [200 / (x["test_counts"]["ordinary_habit"] + x["test_counts"]["ordinary_no_habit"] + x["test_counts"][t]) for x in D["data_sets"] if (x["s"], x["habit_scale"]) == (0.5, 1.0)]
    print(f"   {n}: random among ordinary competitors {sum(v)/40:.3f}, model {c(A['table'][t]['solo_stage1_recall'])}")
sys.exit(bool(missing or extra or not readme))
