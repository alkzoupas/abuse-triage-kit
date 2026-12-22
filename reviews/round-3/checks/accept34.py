"""Coordinator acceptance check for story 34, written before seeing the worker's code.
Usage: accept34.py <candidate_src> <base_src> <seed>
1. Differential: on a dev seed, base and candidate features differ only in the takeover column,
   and that column matches an independent reference written here.
2. Fuzz: 4,000 random short timelines, candidate feature and oracle bonus against the reference.
"""
import importlib
import random
import sys

import numpy as np

cand, base, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])


def load(src):
    for m in [m for m in sys.modules if m.startswith("triage_kit")]:
        del sys.modules[m]
    sys.path.insert(0, src)
    f = importlib.import_module("triage_kit.detectors.features")
    o = importlib.import_module("triage_kit.eval.oracle")
    g = importlib.import_module("triage_kit.generator")
    s = importlib.import_module("triage_kit.schema")
    sys.path.remove(src)
    assert f.__file__.startswith(src), f.__file__
    return f, o, g, s


def reference(events, strict):
    """A login is suspicious when some device is already known, this one is not, and an account
    change is among the next 11 events and within an hour. Known = used in any earlier event that
    is not a failed login. strict: oracle uses < 1 h, the feature <= 1 h."""
    for i, e in enumerate(events):
        known = {p.device_id for p in events[:i] if p.type != "login_fail"}
        if e.type != "login" or not known or e.device_id in known:
            continue
        for x in events[i + 1 : i + 12]:
            d = x.ts - e.ts
            if x.type in ("profile_update", "payout_change") and (d < 3600 if strict else d <= 3600):
                return 1
    return 0


out = {}
for tag, src in (("base", base), ("cand", cand)):
    f, o, g, s = load(src)
    G = g.generate(g.GeneratorConfig(seed=seed, s=0.5))
    data = s.group_events(G.accounts, G.events)
    out[tag] = f.feature_matrix(data)
    fam = np.array([r["family"] for r in G.labels])
    names = f.FEATURE_NAMES
    if tag == "cand":
        ref = np.array([reference(a.events, False) for a in data], dtype=float)
        orc = o.oracle_scores("ato", data, G.meta)
        fails = out[tag][:, names.index("max_login_fail_1h")]
        orc_ref = fails + 10 * np.array([reference(a.events, True) for a in data])
        rng = random.Random(seed)
        bad = fired = 0
        types = ["login", "login", "login_fail", "login_fail", "view", "profile_update", "payout_change"]
        for _ in range(4000):
            t, ev = 1000, []
            for _ in range(rng.randint(0, 16)):
                t += rng.choice([0, 5, 60, 600, 1800, 3599, 3600, 3601])
                ev.append(s.Event("a", t, rng.choice(types), "10.0.0.1", rng.choice("ABC")))
            ae = s.AccountEvents(s.Account("a", 500, "DE", "mail.example"), tuple(ev))
            got = f.account_features(ae)["new_device_then_account_change"]
            want = reference(ev, False)
            n = o._max_in_window([e.ts for e in ev if e.type == "login_fail"], 3600)
            bad += got != want or o._ato(ae, {}) != n + 10 * reference(ev, True)
            fired += want
        print(f"seed {seed} fuzz: {bad} mismatches in 4000 timelines ({fired} fire)")
col = names.index("new_device_then_account_change")
diff = [names[j] for j in range(len(names)) if not np.array_equal(out["base"][:, j], out["cand"][:, j])]
b, c = out["base"][:, col], out["cand"][:, col]
print(f"seed {seed} columns changed: {diff}")
print(f"seed {seed} takeover fires: ato {b[fam=='ato'].mean():.3f} -> {c[fam=='ato'].mean():.3f}, benign {b[fam=='benign'].mean():.4f} -> {c[fam=='benign'].mean():.4f}")
ok = bad == 0 and diff == [names[col]] and np.array_equal(c, ref) and np.array_equal(orc, orc_ref)
print(f"seed {seed} feature==reference {np.array_equal(c, ref)}, oracle==reference {np.array_equal(orc, orc_ref)}, {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
