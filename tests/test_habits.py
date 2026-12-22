"""Messy benign mode (PREREGISTRATION.md, "harder data", section A).

Nothing here runs a detector or a single column on messy data.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from triage_kit.generator import GeneratorConfig, benign, families, generate, write_generated
from triage_kit.generator.benign import DAY, PUBLIC_PROMO_CODES
from triage_kit.generator.text import REVIEW_CLAUSES
from triage_kit.schema import Event

ROOT = Path(__file__).resolve().parents[1]
SHARES = {
    "forgotten_password": 0.05,
    "expired_card": 0.03,
    "power_browser": 0.02,
    "bought_elsewhere": 0.03,
    "coupon_hunter": 0.05,
    "bulk_seller": 0.02,
}
HABIT_SEED = 7
N = 1200


def _habits() -> Any:
    from triage_kit.generator import habits

    return habits


# ------------------------------------------------------------------ standard data unchanged


def test_standard_dataset_matches_digest_taken_before_the_change(tmp_path: Path) -> None:
    want = json.loads((ROOT / "reviews/round-5/checks/standard_digests.json").read_text())
    write_generated(generate(GeneratorConfig(seed=101, s=0.5)), tmp_path)
    h = hashlib.sha256()
    for f in sorted(p for p in tmp_path.rglob("*") if p.is_file()):
        h.update(str(f.relative_to(tmp_path)).encode() + b"\0" + f.read_bytes())
    assert h.hexdigest() == want["101_s0.5_standard"]


# ------------------------------------------------------------------ config


def test_unknown_mode_is_refused() -> None:
    with pytest.raises(ValueError, match="benign_mode"):
        generate(GeneratorConfig(seed=101, n_accounts=N, benign_mode="mesy"))


@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_habit_scale_is_refused_in_standard_mode(scale: float) -> None:
    with pytest.raises(ValueError, match="habit_scale"):
        generate(GeneratorConfig(seed=101, n_accounts=N, habit_scale=scale))


@pytest.mark.parametrize("scale", [-0.5, math.nan, math.inf])
def test_senseless_habit_scale_is_refused(scale: float) -> None:
    with pytest.raises(ValueError, match="habit_scale"):
        generate(GeneratorConfig(seed=101, n_accounts=N, benign_mode="messy", habit_scale=scale))


def test_saved_config_names_the_mode_only_when_messy() -> None:
    assert not {"benign_mode", "habit_scale"} & set(_data("standard").meta["config"])
    cfg = _data("messy").meta["config"]
    assert (cfg["benign_mode"], cfg["habit_scale"]) == ("messy", 1.0)


# ------------------------------------------------------------------ membership


def _ids(n: int) -> list[str]:
    return [f"{i * 2654435761 % 2**48:012x}" for i in range(1, n + 1)]


def test_each_habit_is_held_at_about_its_share_and_independently() -> None:
    held = [set(_habits().held_habits(HABIT_SEED, a, 1.0)) for a in _ids(20_000)]
    for name, share in SHARES.items():
        got = sum(name in h for h in held) / len(held)
        assert abs(got - share) < 4 * math.sqrt(share * (1 - share) / len(held)), name
    both = sum({"forgotten_password", "coupon_hunter"} <= h for h in held) / len(held)
    assert 0.001 < both < 0.005  # independent: 0.0025


def test_halved_population_is_a_subset_of_the_full_one() -> None:
    n_half = n_full = 0
    for a in _ids(20_000):
        half, full, double = (set(_habits().held_habits(HABIT_SEED, a, x)) for x in (0.5, 1.0, 2.0))
        assert half <= full <= double
        n_half, n_full = n_half + len(half), n_full + len(full)
    assert 0.4 < n_half / n_full < 0.6


def test_membership_depends_on_the_data_set_seed() -> None:
    a = [_habits().held_habits(1, i, 1.0) for i in _ids(2000)]
    assert a != [_habits().held_habits(2, i, 1.0) for i in _ids(2000)]


# ------------------------------------------------------------------ quantities


def _world(end_days: int = 60) -> benign.World:
    w = benign.make_world(np.random.default_rng(0), 1_767_225_600, end_days, 2000)
    return replace(w, habit_seed=HABIT_SEED)


def _persona(account_id: str, created_at: int) -> benign.Persona:
    return benign.Persona(account_id, created_at, ["dev-first", "dev-second"], "10.1.1.1", False)


@cache
def _holders(name: str, n: int = 300) -> list[tuple[benign.Persona, list[list[Event]]]]:
    w = _world()
    rng = np.random.default_rng(3)
    out = []
    i = 0
    while len(out) < n:
        i += 1
        aid = f"{i * 2654435761 % 2**48:012x}"
        if name in _habits().held_habits(HABIT_SEED, aid, 1.0):
            p = _persona(aid, int(rng.integers(w.start_ts, w.signup_end_ts)))
            out.append((p, _habits().habit_sessions(w, p, 0)[name]))
    return out


def _gaps(events: list[Event]) -> list[int]:
    return [b.ts - a.ts for a, b in zip(events, events[1:], strict=False)]


def _at_home(p: benign.Persona, sess: list[Event]) -> None:
    assert {(e.ip, e.device_id) for e in sess} == {(p.home_ip, p.devices[0])}
    assert {e.account_id for e in sess} == {p.account_id}


def _opens_with_login(sess: list[Event]) -> None:
    assert sess[0].type == "login" and sess[0].success is True
    assert sum(e.type == "login" for e in sess) == 1


def _starts_in_range(p: benign.Persona, sess: list[Event]) -> None:
    assert p.created_at <= sess[0].ts < _world().end_ts - DAY


def test_forgotten_password() -> None:
    n_new = n_profile = 0
    n_fails: set[int] = set()
    for p, sessions in _holders("forgotten_password", 600):
        (sess,) = sessions
        _starts_in_range(p, sess)
        fails = [e for e in sess if e.type == "login_fail"]
        assert 3 <= len(fails) <= 12 and all(e.success is False for e in fails)
        n_fails.add(len(fails))
        assert sess[: len(fails)] == fails
        assert all(10 <= g <= 60 for g in _gaps(fails))
        rest = sess[len(fails) :]
        assert rest[0].type == "login" and rest[0].success is True
        assert rest[0].ts > fails[-1].ts
        assert {e.ip for e in sess} == {p.home_ip}
        (dev,) = {e.device_id for e in sess}
        new = dev not in p.devices
        n_new += new
        assert new or dev == p.devices[0]
        if len(rest) > 1:
            assert new and [e.type for e in rest[1:]] == ["profile_update"]
            assert 20 <= rest[1].ts - rest[0].ts <= 300
            n_profile += 1
    assert n_fails == set(range(3, 13))
    assert 0.23 < n_new / 600 < 0.37
    assert 0.38 < n_profile / n_new < 0.62


def test_expired_card() -> None:
    n_bought = 0
    n_declines: set[int] = set()
    for p, sessions in _holders("expired_card"):
        (sess,) = sessions
        _starts_in_range(p, sess)
        _at_home(p, sess)
        _opens_with_login(sess)
        assert sess[1].type == "view"
        pays = [e for e in sess if e.type == "payment_attempt"]
        declines = [e for e in pays if e.success is False]
        assert 2 <= len(declines) <= 8 and pays[: len(declines)] == declines
        n_declines.add(len(declines))
        assert all(20 <= g <= 120 for g in _gaps(declines))
        assert len({e.amount for e in pays}) == 1 and pays[0].amount == round(pays[0].amount, 2)
        rest = sess[2 + len(declines) :]
        if rest:
            assert [e.type for e in rest] == ["payment_attempt", "purchase"]
            assert rest[0].success is True
            assert rest[1].target_id == sess[1].target_id and rest[1].amount == pays[0].amount
            n_bought += 1
    assert n_declines == set(range(2, 9))
    assert 0.6 < n_bought / 300 < 0.8


def test_power_browser() -> None:
    n_sessions: set[int] = set()
    n_views: list[int] = []
    gaps: list[int] = []
    n_bought = 0
    for p, sessions in _holders("power_browser"):
        n_sessions.add(len(sessions))
        for sess in sessions:
            _starts_in_range(p, sess)
            _at_home(p, sess)
            _opens_with_login(sess)
            views = [e for e in sess if e.type == "view"]
            assert 50 <= len(views) <= 250 and sess[1 : 1 + len(views)] == views
            n_views.append(len(views))
            gaps += _gaps(views)
            rest = sess[1 + len(views) :]
            if rest:
                assert [e.type for e in rest] == ["payment_attempt", "purchase"]
                assert rest[0].success is True and rest[0].amount == rest[1].amount
                assert rest[1].target_id == views[-1].target_id
                n_bought += 1
    assert n_sessions == {1, 2, 3}
    assert min(n_views) < 60 and max(n_views) > 240
    assert min(gaps) >= 1 and 1 <= np.median(gaps) <= 2 and max(gaps) > 8  # uneven
    assert 0.23 < n_bought / len(n_views) < 0.37


def test_bought_elsewhere() -> None:
    clauses = {c[0].upper() + c[1:] + "." for c in REVIEW_CLAUSES}  # ordinary review form
    n_sessions: set[int] = set()
    for p, sessions in _holders("bought_elsewhere"):
        n_sessions.add(len(sessions))
        for sess in sessions:
            _starts_in_range(p, sess)
            _at_home(p, sess)
            _opens_with_login(sess)
            assert [e.type for e in sess] == ["login", "view", "review"]
            assert sess[2].target_id == sess[1].target_id and sess[2].rating == 5
            assert sess[2].text in clauses
    assert n_sessions == {2, 3, 4}


def test_coupon_hunter() -> None:
    n_codes: set[int] = set()
    codes: list[Event] = []
    for p, sessions in _holders("coupon_hunter"):
        (sess,) = sessions
        _at_home(p, sess)
        _opens_with_login(sess)
        red = sess[1:]
        assert {e.type for e in red} == {"promo_redeem"}
        assert 2 <= len(red) <= 4 and len({e.target_id for e in red}) == len(red)
        n_codes.add(len(red))
        assert 30 <= red[0].ts - p.created_at <= 600
        assert red[0].ts - sess[0].ts == 10
        assert all(30 <= g <= 180 for g in _gaps(red))
        assert red[-1].ts - p.created_at <= 3600
        codes += red
    assert n_codes == {2, 3, 4}
    referral = [e for e in codes if e.target_id not in PUBLIC_PROMO_CODES]
    assert all(re.fullmatch(r"REF-[0-9A-F]{6}", e.target_id or "") for e in referral)
    assert 0.15 < len(referral) / len(codes) < 0.25
    assert 0.75 < sum(e.success is True for e in codes) / len(codes) < 0.85


def test_bulk_seller() -> None:
    n_sessions: set[int] = set()
    for p, sessions in _holders("bulk_seller"):
        n_sessions.add(len(sessions))
        ids: list[str] = []
        for sess in sessions:
            _starts_in_range(p, sess)
            _at_home(p, sess)
            _opens_with_login(sess)
            listed = sess[1:]
            assert {e.type for e in listed} == {"listing_create"}
            assert 30 <= len(listed) <= 60
            assert all(45 <= g <= 75 for g in _gaps(listed))
            assert all(e.text and e.amount and e.amount > 0 for e in listed)
            ids += [e.target_id or "" for e in listed]
        assert ids == [f"N{p.account_id[:6]}{k:02d}" for k in range(1, len(ids) + 1)]
        assert [s[0].ts for s in sessions] == sorted(s[0].ts for s in sessions)
    assert n_sessions == {3, 4, 5, 6}


def test_bulk_listing_numbers_continue_the_ordinary_ones() -> None:
    p, _ = _holders("bulk_seller")[0]
    sessions = _habits().habit_sessions(_world(), p, 7)["bulk_seller"]
    assert sessions[0][1].target_id == f"N{p.account_id[:6]}08"


def test_events_at_or_after_the_end_are_dropped() -> None:
    w = _world()
    n_cut = 0
    for p, _ in _holders("coupon_hunter")[:40]:
        late = replace(p, created_at=w.end_ts - 100)
        sessions = _habits().habit_sessions(w, late, 0)
        events = [e for ss in sessions.values() for s in ss for e in s]
        assert all(e.ts < w.end_ts for e in events)
        assert all(s for ss in sessions.values() for s in ss)
        n_cut += sum(e.type == "promo_redeem" for e in events) < 4
    assert n_cut == 40


def test_habit_events_do_not_depend_on_the_callers_rng() -> None:
    w = _world()
    p = _holders("expired_card")[0][0]
    assert _habits().habit_sessions(w, p, 0) == _habits().habit_sessions(w, p, 0)
    a = benign.benign_sessions(np.random.default_rng(1), w, p)
    b = benign.benign_sessions(np.random.default_rng(2), w, p)
    tail = [s for ss in _habits().habit_sessions(w, p, 0).values() for s in ss]
    assert a[-len(tail) :][0][0] == b[-len(tail) :][0][0] == tail[0][0]


# ------------------------------------------------------------------ whole data sets


@cache
def _data(mode: str, scale: float = 1.0, s: float = 0.5) -> Any:
    return generate(
        GeneratorConfig(seed=101, s=s, n_accounts=N, benign_mode=mode, habit_scale=scale)
    )


def _key(e: Event) -> str:
    return json.dumps(e.to_dict(), sort_keys=True)


def _by_account(g: Any, only: set[str]) -> dict[str, Counter[str]]:
    out: dict[str, Counter[str]] = {a: Counter() for a in only}
    for e in g.events:
        if e.account_id in only:
            out[e.account_id][_key(e)] += 1
    return out


def test_benign_messy_minus_standard_is_exactly_the_habit_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    habits = _habits()
    real = habits.habit_sessions
    made: dict[str, Counter[str]] = {}

    def record(world: benign.World, p: benign.Persona, n_listed: int) -> Any:
        out = real(world, p, n_listed)
        made[p.account_id] = Counter(_key(e) for ss in out.values() for s in ss for e in s)
        return out

    monkeypatch.setattr(habits, "habit_sessions", record)
    messy = generate(GeneratorConfig(seed=101, s=0.5, n_accounts=N, benign_mode="messy"))
    std = _data("standard")
    ids = {r["account_id"] for r in std.labels if not r["is_abuse"]}
    # Abuse accounts may differ: family builders draw once per session they thin, habit
    # sessions included, so their later draws shift.
    assert ids == {r["account_id"] for r in messy.labels if not r["is_abuse"]}
    assert [x for x in messy.accounts if x.account_id in ids] == [
        x for x in std.accounts if x.account_id in ids
    ]
    a, b = _by_account(std, ids), _by_account(messy, ids)
    for i in ids:
        assert not a[i] - b[i], i  # nothing ordinary is lost
        assert b[i] - a[i] == made[i], i
        assert bool(made[i]) <= bool(habits.held_habits(101, i, 1.0))
    holders = [i for i in ids if habits.held_habits(101, i, 1.0)]
    assert len(holders) > 100 and sum(bool(made[i]) for i in holders) > 0.99 * len(holders)


def test_generate_and_base_give_the_same_habits_for_the_same_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    habits = _habits()
    real = habits.habit_sessions
    seen: dict[str, tuple[str, ...]] = {}

    def record(world: benign.World, p: benign.Persona, n_listed: int) -> Any:
        out = real(world, p, n_listed)
        seen[p.account_id] = tuple(out)
        return out

    monkeypatch.setattr(habits, "habit_sessions", record)
    g = generate(GeneratorConfig(seed=101, s=0.0, n_accounts=N, benign_mode="messy"))
    assert set(seen) == {a.account_id for a in g.accounts}  # abuse accounts draw habits too
    from_generate = dict(seen)
    seen.clear()
    w = replace(_world(), habit_seed=101)
    abuse = [r["account_id"] for r in g.labels if r["is_abuse"]]
    for aid in abuse:
        families._base(np.random.default_rng(5), w, aid)
    assert seen == {a: from_generate[a] for a in abuse}
    assert any(seen.values())
    for aid, kinds in from_generate.items():
        assert set(kinds) <= set(habits.held_habits(101, aid, 1.0))


def test_signup_session_stays_first_and_standard_sessions_are_a_prefix() -> None:
    w = _world()
    std_world = replace(w, habit_seed=None)
    n = 0
    for name in SHARES:
        for p, _ in _holders(name)[:20]:
            std = benign.benign_sessions(np.random.default_rng(9), std_world, p)
            messy = benign.benign_sessions(np.random.default_rng(9), w, p)
            assert messy[: len(std)] == std
            assert len(messy) > len(std)
            n += 1
    assert n == 120


def test_habits_are_off_unless_the_world_says_so() -> None:
    assert benign.make_world(np.random.default_rng(0), 0, 60, 10).habit_seed is None


def test_halved_data_is_a_subset_of_the_full_one() -> None:
    ids = {r["account_id"] for r in _data("standard").labels if not r["is_abuse"]}
    std, half, full = (
        _by_account(g, ids) for g in (_data("standard"), _data("messy", 0.5), _data("messy"))
    )
    assert all(not std[i] - half[i] and not half[i] - full[i] for i in ids)
    total = [sum(sum(c.values()) for c in d.values()) for d in (std, half, full)]
    assert total[0] < total[1] < total[2]
