"""Dev-seed probe (101-103, s=0.5). Read-only on the repo.
1. Does each rule fire on the family it targets?  2. Single-feature separability and ceilings.
3. How often does the reviewer prompt truncate the timeline?"""
import sys

import numpy as np

from triage_kit.detectors.features import FEATURE_NAMES, feature_matrix
from triage_kit.detectors.llm.render import MAX_LINES
from triage_kit.detectors.rules import load_rules
from triage_kit.eval.metrics import average_precision
from triage_kit.generator import FAMILIES, GeneratorConfig, generate
from triage_kit.schema import group_events

rules = load_rules()
fams = ["benign", *FAMILIES]
for seed in (101, 102, 103):
    g = generate(GeneratorConfig(seed=seed, s=0.5))
    data = group_events(g.accounts, g.events)
    fam = np.array([r["family"] for r in g.labels])
    assert [r["account_id"] for r in g.labels] == [a.account_id for a in data]
    X = feature_matrix(data)
    print(f"\n== seed {seed}: share of each family on which each rule fires")
    print(f"{'rule':34s}{'targets':18s}" + "".join(f"{f[:9]:>10s}" for f in fams))
    for r in rules:
        fire = np.array([r.fires(dict(zip(FEATURE_NAMES, row))) for row in X])
        print(f"{r.id:34s}{r.family:18s}" + "".join(f"{fire[fam == f].mean():10.3f}" for f in fams))
    print("best single feature per family vs benign (AP)")
    for f in FAMILIES:
        m = (fam == f) | (fam == "benign")
        y = (fam[m] == f).astype(int)
        best = max(
            ((average_precision(y, sg * X[m, j]), n, sg) for j, n in enumerate(FEATURE_NAMES) for sg in (1, -1)),
        )
        print(f"  {f:18s} {best[1]:28s} AP {best[0]:.3f}")
    n_ev = X[:, FEATURE_NAMES.index("n_events")]
    print("share with more events than the prompt shows:", {f: round(float((n_ev[fam == f] > MAX_LINES).mean()), 3) for f in fams})
    for n in ("max_login_fail_1h", "max_failed_payments_1h", "max_views_10min"):
        print("benign max", n, X[fam == "benign", FEATURE_NAMES.index(n)].max())
