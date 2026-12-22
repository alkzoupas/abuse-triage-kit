"""Odd habits of ordinary accounts, for `benign_mode="messy"`.

PREREGISTRATION.md, "harder data", section A. All shares and quantities are invented.

Each account draws each habit independently from its own random stream, seeded by data set
seed, account id and habit index, so the caller's rng is never touched: ordinary events are
the same as in standard mode. The first draw of a stream decides membership
(u < share * scale), so a population at a smaller scale is a subset of one at a larger
scale, with the same habit sessions. Nothing written to an event says it came from a habit.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any

import numpy as np

from triage_kit.generator import benign, text
from triage_kit.generator.benign import DAY, PUBLIC_PROMO_CODES, Persona, World
from triage_kit.schema import Event

_STREAM = 0x4AB175  # keeps these streams apart from every other use of the data set seed


def _u(rng: np.random.Generator, lo: int, hi: int) -> int:
    """Uniform whole number from lo to hi, both included."""
    return int(rng.integers(lo, hi + 1))


class _Sess:
    """One habit session. `add` puts an event `gap` seconds after the previous one, or after
    a benign think time when the entry states no gap."""

    def __init__(self, rng: np.random.Generator, p: Persona, t: int, dev: str) -> None:
        self.rng, self.p, self.t, self.dev = rng, p, t, dev
        self.events: list[Event] = []

    def add(self, type_: str, gap: int | None = None, **kw: Any) -> None:
        if self.events:
            self.t += benign._gap(self.rng) if gap is None else gap
        self.events.append(
            Event(
                account_id=self.p.account_id,
                ts=self.t,
                type=type_,
                ip=self.p.home_ip,
                device_id=self.dev,
                **kw,
            )
        )


def _start(rng: np.random.Generator, world: World, p: Persona) -> int:
    """A uniform time from signup to one day before the end."""
    return int(rng.integers(p.created_at, max(p.created_at + 1, world.end_ts - DAY)))


def _login(rng: np.random.Generator, p: Persona, t: int) -> _Sess:
    """A session on the first device, opened by a successful login."""
    s = _Sess(rng, p, t, p.devices[0])
    s.add("login", success=True)
    return s


def _amount(rng: np.random.Generator, median: float, sigma: float) -> float:
    return round(float(rng.lognormal(np.log(median), sigma)), 2)


def _forgotten_password(
    rng: np.random.Generator, world: World, p: Persona, n_listed: int
) -> list[list[Event]]:
    t = _start(rng, world, p)
    n_fail = _u(rng, 3, 12)
    new_phone = bool(rng.random() < 0.3)
    s = _Sess(rng, p, t, benign.random_device(rng) if new_phone else p.devices[0])
    for _ in range(n_fail):
        s.add("login_fail", gap=_u(rng, 10, 60), success=False)
    s.add("login", success=True)
    if new_phone and rng.random() < 0.5:
        s.add("profile_update", gap=_u(rng, 20, 300))
    return [s.events]


def _expired_card(
    rng: np.random.Generator, world: World, p: Persona, n_listed: int
) -> list[list[Event]]:
    s = _login(rng, p, _start(rng, world, p))
    listing = world.draw_listing(rng)
    s.add("view", target_id=listing)
    amount = _amount(rng, 30, 0.8)
    for i in range(_u(rng, 2, 8)):
        gap = None if i == 0 else _u(rng, 20, 120)
        s.add("payment_attempt", gap=gap, amount=amount, success=False)
    if rng.random() < 0.7:
        s.add("payment_attempt", amount=amount, success=True)
        s.add("purchase", target_id=listing, amount=amount)
    return [s.events]


def _power_browser(
    rng: np.random.Generator, world: World, p: Persona, n_listed: int
) -> list[list[Event]]:
    out = []
    for _ in range(_u(rng, 1, 3)):
        s = _login(rng, p, _start(rng, world, p))
        listing = ""
        for i in range(_u(rng, 50, 250)):
            gap = None if i == 0 else max(1, int(rng.lognormal(np.log(2), 0.9)))
            listing = world.draw_listing(rng)
            s.add("view", gap=gap, target_id=listing)
        if rng.random() < 0.3:
            amount = _amount(rng, 30, 0.8)
            s.add("payment_attempt", amount=amount, success=True)
            s.add("purchase", target_id=listing, amount=amount)
        out.append(s.events)
    return out


def _bought_elsewhere(
    rng: np.random.Generator, world: World, p: Persona, n_listed: int
) -> list[list[Event]]:
    out = []
    for _ in range(_u(rng, 2, 4)):
        s = _login(rng, p, _start(rng, world, p))
        listing = world.draw_listing(rng)
        s.add("view", target_id=listing)
        clause = text.pick(rng, text.REVIEW_CLAUSES)
        body = clause[0].upper() + clause[1:] + "."  # written like any ordinary review
        s.add("review", target_id=listing, rating=5, text=body)
        out.append(s.events)
    return out


def _coupon_hunter(
    rng: np.random.Generator, world: World, p: Persona, n_listed: int
) -> list[list[Event]]:
    first = p.created_at + _u(rng, 30, 600)
    s = _login(rng, p, first - 10)
    public = [str(c) for c in rng.permutation(PUBLIC_PROMO_CODES)]
    used: set[str] = set()
    for i in range(_u(rng, 2, 4)):
        if rng.random() < 0.2:
            code = "REF-" + "".join(f"{int(x):02X}" for x in rng.integers(0, 256, size=3))
            while code in used:
                code = "REF-" + "".join(f"{int(x):02X}" for x in rng.integers(0, 256, size=3))
        else:
            code = public.pop()
        used.add(code)
        gap = 10 if i == 0 else _u(rng, 30, 180)
        s.add("promo_redeem", gap=gap, target_id=code, success=bool(rng.random() < 0.8))
    return [s.events]


def _bulk_seller(
    rng: np.random.Generator, world: World, p: Persona, n_listed: int
) -> list[list[Event]]:
    out = []
    n = n_listed  # listing numbers continue from the account's ordinary ones
    starts = sorted(_start(rng, world, p) for _ in range(_u(rng, 3, 6)))
    for start in starts:
        s = _login(rng, p, start)
        for i in range(_u(rng, 30, 60)):
            n += 1
            s.add(
                "listing_create",
                gap=None if i == 0 else _u(rng, 45, 75),
                target_id=f"N{p.account_id[:6]}{n:02d}",
                text=text.benign_listing(rng),
                amount=_amount(rng, 40, 0.9),
            )
        out.append(s.events)
    return out


Build = Callable[[np.random.Generator, World, Persona, int], list[list[Event]]]

# (name, share of accounts, builder). A habit's index here seeds its stream: append only.
HABITS: tuple[tuple[str, float, Build], ...] = (
    ("forgotten_password", 0.05, _forgotten_password),
    ("expired_card", 0.03, _expired_card),
    ("power_browser", 0.02, _power_browser),
    ("bought_elsewhere", 0.03, _bought_elsewhere),
    ("coupon_hunter", 0.05, _coupon_hunter),
    ("bulk_seller", 0.02, _bulk_seller),
)


def _draw(seed: int, account_id: str, index: int) -> tuple[float, np.random.Generator]:
    """The habit's stream for this account, after its membership draw."""
    key = int.from_bytes(hashlib.sha256(account_id.encode()).digest()[:8], "big")
    rng = np.random.default_rng(np.random.SeedSequence([_STREAM, seed, key, index]))
    return float(rng.random()), rng


def held_habits(seed: int, account_id: str, scale: float = 1.0) -> tuple[str, ...]:
    """The habits this account holds, from the data set seed, id and scale alone."""
    return tuple(
        name
        for i, (name, share, _) in enumerate(HABITS)
        if _draw(seed, account_id, i)[0] < share * scale
    )


def habit_sessions(world: World, p: Persona, n_listed: int) -> dict[str, list[list[Event]]]:
    """Sessions of each habit the account holds, without events at or after the world's end.
    `n_listed` is the number of listings the account's ordinary timeline has numbered."""
    assert world.habit_seed is not None
    out = {}
    for i, (name, share, build) in enumerate(HABITS):
        u, rng = _draw(world.habit_seed, p.account_id, i)
        if u < share * world.habit_scale:
            sessions = build(rng, world, p, n_listed)
            kept = [[e for e in sess if e.ts < world.end_ts] for sess in sessions]
            out[name] = [sess for sess in kept if sess]
    return out
