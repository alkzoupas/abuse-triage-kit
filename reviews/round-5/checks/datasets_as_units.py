"""If each dataset gives one number and the interval is a t-interval over datasets, how wide is it,
and does it cover? Uses the standard dev values printed by verify_design39.py; no eval seed."""
import json
import sys

import numpy as np
from scipy.stats import t as tdist

d = [json.load(open(f"{sys.argv[1]}/v39_{s}.json")) for s in (101, 102, 103)]
F = [k[6:] for k in d[0] if k.startswith("queue")]
half = lambda sd, S: tdist.ppf(0.975, S - 1) * sd / np.sqrt(S)
print("stage-1 recall, half width of a 95% interval")
for f in F:
    v = np.array([x["queue " + f]["stage1"] for x in d])
    print(f"  {f:18s} mean {v.mean():.3f} sd {v.std(ddof=1):.3f}", {S: round(half(v.std(ddof=1), S), 3) for S in (3, 10, 20, 40)})
M = {m: np.array([np.mean([x["queue " + f]["+" + m] for f in F]) for x in d]) for m in ("rules", "iforest", "sq_z", "more")}
print("mean added recall over six types", {m: [round(a, 3) for a in v] for m, v in M.items()})
for a, b in (("rules", "sq_z"), ("rules", "iforest"), ("sq_z", "iforest")):
    v = M[a] - M[b]
    print(f"  {a} - {b}: {np.round(v,3)} sd {v.std(ddof=1):.3f}", {S: round(half(v.std(ddof=1), S), 3) for S in (3, 10, 20, 40)})
rng = np.random.default_rng(0)
print("coverage of a nominal 95% t-interval, 20,000 repeats")
for name, draw in {
    "lumpy like ring (75% near 0.02, 25% near 0.6)": lambda n: np.where(rng.random(n) < 0.25, rng.beta(6, 4, n), rng.beta(1, 49, n)),
    "very lumpy (90% / 10%)": lambda n: np.where(rng.random(n) < 0.10, rng.beta(6, 4, n), rng.beta(1, 49, n)),
    "smooth (binomial 30 at 0.10)": lambda n: rng.binomial(30, 0.10, n) / 30,
}.items():
    mu = draw(2_000_000).mean()
    r = {}
    for S in (3, 10, 20, 40):
        x = draw((20000, S))
        h = tdist.ppf(0.975, S - 1) * x.std(1, ddof=1) / np.sqrt(S)
        r[S] = round(float((abs(x.mean(1) - mu) <= h).mean()), 3)
    print(f"  {name}: {r}")
