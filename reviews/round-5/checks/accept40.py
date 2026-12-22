"""Coordinator acceptance check for the messy mode, written from the amendment before the code was seen.

For ordinary accounts, messy minus standard must be exactly the habit events, so habits are read off the
data and compared with the amendment's text. No detector, column or rule is evaluated.
usage: accept40.py   (dev seeds 101 to 103, in parallel; exit 1 on any failure)
"""
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import binomtest, kstest, norm

from triage_kit.generator import GeneratorConfig, generate
from triage_kit.generator.benign import PUBLIC_PROMO_CODES
from triage_kit.generator.text import REVIEW_CLAUSES

CLAUSES = {c.lower() for c in REVIEW_CLAUSES}  # written with a capital and a full stop, like ordinary reviews
SHARE = {"password": 0.05, "card": 0.03, "browser": 0.02, "reviews": 0.03, "coupon": 0.05, "seller": 0.02}
key = lambda e: (e.ts, e.type, e.ip, e.device_id, e.target_id, e.amount, e.success, e.rating, e.text)


def by_account(g):
    d = defaultdict(list)
    for e in g.events:
        d[e.account_id].append(e)
    return d


def habits_of(ev):
    c = Counter(e.type for e in ev)
    h = set()
    if c["login_fail"]: h.add("password")
    if c["promo_redeem"]: h.add("coupon")
    if c["review"]: h.add("reviews")
    if c["listing_create"]: h.add("seller")
    if any(e.type == "payment_attempt" and e.success is False for e in ev): h.add("card")
    if c["view"] - c["review"] >= 40: h.add("browser")
    return h


def one(seed):
    bad, q = [], defaultdict(list)
    say = lambda ok, msg: None if ok else bad.append(f"seed {seed}: {msg}")
    std, mes = (generate(GeneratorConfig(seed=seed, s=0.5, benign_mode=m)) for m in ("standard", "messy"))
    end = mes.meta["world"]["end_ts"]
    created = {a.account_id: a.created_at for a in mes.accounts}
    ben = [r["account_id"] for r in mes.labels if r["family"] == "benign"]
    say(ben == [r["account_id"] for r in std.labels if r["family"] == "benign"], "ordinary account ids differ")
    say({r["account_id"]: set(r) for r in mes.labels} == {r["account_id"]: set(r) for r in std.labels}, "label fields differ")
    A, B = by_account(std), by_account(mes)
    counts = Counter()
    for a in ben:
        x, y = Counter(map(key, A[a])), Counter(map(key, B[a]))
        say(not (x - y), f"{a}: ordinary events were lost or changed")
        extra = y - x
        ev = [e for e in B[a] if extra.get(key(e), 0) > 0]
        ev.sort(key=lambda e: e.ts)
        if not ev:
            continue
        h = habits_of(ev)
        counts.update(h or {"unknown"})
        say(all(created[a] <= e.ts < end for e in ev), f"{a}: habit event outside the account's life")
        if len(h) != 1:
            continue
        h, c0 = next(iter(h)), created[a]
        logins = [e for e in ev if e.type == "login"]
        say(all(e.success for e in logins) and logins, f"{a} {h}: no successful login")
        late = end - ev[-1].ts < 7200
        if h == "password":
            f = [e for e in ev if e.type == "login_fail"]
            q["pw_n"].append(len(f)); q["pw_gap"] += list(np.diff([e.ts for e in f]))
            say(3 <= len(f) <= 12 and len({e.ip for e in ev}) == 1 and len({e.device_id for e in ev}) == 1, f"{a} password shape")
            say(ev[len(f)].type == "login" and len(ev) <= len(f) + 2, f"{a} password order {[e.type for e in ev]}")
            new = ev[0].device_id not in {e.device_id for e in A[a]}
            upd = any(e.type == "profile_update" for e in ev)
            q["pw_upd"].append(upd); q["pw_new_seen"].append(new)
            say(not upd or new, f"{a} profile update without a new phone")
            if upd: q["pw_upd_gap"].append(ev[-1].ts - ev[-2].ts)
        if h == "card":
            p = [e for e in ev if e.type == "payment_attempt"]; d = [e for e in p if not e.success]
            q["card_n"].append(len(d)); q["card_gap"] += list(np.diff([e.ts for e in d])); q["card_buy"].append(any(e.type == "purchase" for e in ev))
            q["card_amt"].append(p[0].amount)
            say(2 <= len(d) <= 8 and len({e.amount for e in p}) == 1 and len(p) - len(d) <= 1, f"{a} card shape")
            say([e.type for e in ev[:2]] == ["login", "view"], f"{a} card order")
            say(any(e.success for e in p) == any(e.type == "purchase" for e in ev), f"{a} card: success and purchase disagree")
        if h == "browser":
            n = len(logins); q["br_ses"].append(n); q["br_buy"].append((sum(e.type == "purchase" for e in ev), n))
            starts = [e.ts for e in logins]
            for i, t in enumerate(starts):
                nxt = starts[i + 1] if i + 1 < n else end
                v = [e.ts for e in ev if e.type == "view" and t <= e.ts < nxt]
                if n == 1 and not late: q["br_views"].append(len(v)); q["br_gap"] += list(np.diff(v))
        if h == "reviews":
            r = [e for e in ev if e.type == "review"]; q["rv_n"].append(len(r))
            say(2 <= len(r) <= 4 and all(e.rating == 5 and e.text.rstrip(".").lower() in CLAUSES for e in r), f"{a} review shape {[(e.rating, e.text) for e in r]}")
            say({e.target_id for e in r} == {e.target_id for e in ev if e.type == "view"} and len(logins) == len(r), f"{a} review targets")
            say(not any(e.type == "purchase" for e in ev), f"{a} review with a purchase")
        if h == "coupon":
            p = [e for e in ev if e.type == "promo_redeem"]; q["cp_n"].append(len(p)); q["cp_first"].append(p[0].ts - c0)
            q["cp_gap"] += list(np.diff([e.ts for e in p])); q["cp_ok"] += [bool(e.success) for e in p]
            q["cp_ref"] += [e.target_id not in PUBLIC_PROMO_CODES for e in p]
            say(len({e.target_id for e in p}) == len(p) and 2 <= len(p) <= 4, f"{a} coupon codes not distinct")
            say(p[0].ts - logins[0].ts == 10, f"{a} coupon login {p[0].ts - logins[0].ts} s before the first code")
        if h == "seller":
            n = len(logins); q["sl_ses"].append(n); L = [e for e in ev if e.type == "listing_create"]
            q["sl_price"] += [e.amount for e in L]
            own = [e.target_id for e in B[a] if e.type == "listing_create"]
            say(len(set(own)) == len(own), f"{a} listing id used twice")
            if n and all(b.ts - x.ts > 4800 for x, b in zip(logins, logins[1:])) and not late:
                for i, x in enumerate(logins):
                    ts = [e.ts for e in L if x.ts <= e.ts < (logins[i + 1].ts if i + 1 < n else end)]
                    q["sl_per"].append(len(ts)); q["sl_gap"] += list(np.diff(ts))
    # at s = 0 abusive and ordinary accounts hold habits equally often (simple signatures, both groups)
    g0 = generate(GeneratorConfig(seed=seed, s=0.0, benign_mode="messy")); E = by_account(g0)
    sig = {"coupon": lambda ev: sum(e.type == "promo_redeem" for e in ev) >= 2,
           "seller": lambda ev: sum(e.type == "listing_create" for e in ev) >= 60,
           "password": lambda ev: sum(e.type == "login_fail" for e in ev) >= 5,
           "browser": lambda ev: sum(e.type == "view" for e in ev) >= 200}
    null = {k: [[sum(f(E[r["account_id"]]) for r in g0.labels if r["is_abuse"] == z), sum(r["is_abuse"] == z for r in g0.labels)] for z in (True, False)] for k, f in sig.items()}
    return bad, {k: [list(map(float, v)) if isinstance(v, tuple) else float(v) for v in x] for k, x in q.items()}, dict(counts), len(ben), null


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        R = list(ex.map(one, (101, 102, 103)))
    bad = [m for r in R for m in r[0]]
    Q = defaultdict(list)
    for r in R:
        for k, v in r[1].items(): Q[k] += v
    N = sum(r[3] for r in R)
    rng = np.random.default_rng(0)
    P = {}
    for h, p in SHARE.items():
        k = sum(r[2].get(h, 0) for r in R); P[f"share {h} {k/N:.4f} (want {p})"] = binomtest(k, N, p).pvalue
    if sum(r[2].get("unknown", 0) for r in R): bad.append("habit events that match no habit")
    def uni(name, lo, hi):
        v = np.array(Q[name]); 
        if not len(v) or v.min() < lo or v.max() > hi: bad.append(f"{name} outside [{lo},{hi}]: {v.min() if len(v) else 'none'} {v.max() if len(v) else ''}"); return
        c = np.bincount((v - lo).astype(int), minlength=hi - lo + 1)
        from scipy.stats import chisquare
        g = max(1, (hi - lo + 1) // 10); m = (hi - lo + 1) // g * g
        P[f"{name} uniform on {lo}..{hi}, n={len(v)}"] = chisquare(c[:m].reshape(-1, g).sum(1)).pvalue
    for a in (("pw_n", 3, 12), ("pw_gap", 10, 60), ("card_n", 2, 8), ("card_gap", 20, 120), ("br_ses", 1, 3), ("rv_n", 2, 4), ("cp_n", 2, 4),
              ("cp_first", 30, 600), ("cp_gap", 30, 180), ("sl_ses", 3, 6), ("sl_per", 30, 60), ("sl_gap", 45, 75), ("pw_upd_gap", 20, 300), ("br_views", 50, 250)): uni(*a)
    for n, p in (("card_buy", .7), ("cp_ok", .8), ("cp_ref", .2), ("pw_upd", .15)):
        P[f"{n} rate {np.mean(Q[n]):.3f} (want {p})"] = binomtest(int(sum(Q[n])), len(Q[n]), p).pvalue
    b = np.array(Q["br_buy"]); P[f"browser purchases per session {b[:,0].sum()/b[:,1].sum():.3f} (want 0.3)"] = binomtest(int(b[:, 0].sum()), int(b[:, 1].sum()), .3).pvalue
    P["card amount LogNormal(log 30, 0.8)"] = kstest(np.log(Q["card_amt"]), norm(np.log(30), .8).cdf).pvalue
    P["listing price LogNormal(log 40, 0.9)"] = kstest(np.log(rng.choice(Q["sl_price"], 2000, replace=False)), norm(np.log(40), .9).cdf).pvalue
    ref = np.maximum(1, rng.lognormal(np.log(2), .9, 200000)); got = np.array(Q["br_gap"])
    print(f"browser gaps: median {np.median(got):.2f} (reference {np.median(ref):.2f}, whole seconds may differ), mean {got.mean():.2f} ({ref.mean():.2f})")
    for k in R[0][4]:
        (a, m), (c, n) = (np.sum([r[4][k][i] for r in R], axis=0) for i in (0, 1))
        P[f"s=0 {k}: abusive {a/m:.4f}, ordinary {c/n:.4f}"] = binomtest(int(a), int(m), max(c / n, 1e-9)).pvalue
    lim = 0.01 / len(P)
    for k, v in P.items(): print(("ok  " if v > lim else "BAD ") + f"p={v:.4f}  {k}")
    bad += [k for k, v in P.items() if v <= lim]
    print(f"{len(bad)} problems"); [print("  ", m) for m in bad[:25]]
    sys.exit(bool(bad))
