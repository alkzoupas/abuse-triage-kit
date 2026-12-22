"""Messy scraping oracle (PREREGISTRATION.md, "harder data", section B), on hand-made runs."""

from __future__ import annotations

from typing import Any

import pytest

from triage_kit.eval.oracle import oracle_scores
from triage_kit.schema import Account, AccountEvents, Event

MESSY: dict[str, Any] = {"config": {"benign_mode": "messy"}, "world": {"n_listings": 10}}


def _account(views: list[int | str], step: int = 1) -> AccountEvents:
    events = []
    for i, v in enumerate(views):
        if v == "search":
            events.append(Event("a", i * step, "search", "10.0.0.1", "d", text="x"))
        else:
            events.append(Event("a", i * step, "view", "10.0.0.1", "d", target_id=f"L{v:05d}"))
    return AccountEvents(Account("a", 0, "DE", "mail.example"), events)


@pytest.mark.parametrize(
    "views,run",
    [
        ([], 0),
        (["search"], 0),
        ([4], 1),
        ([1, 2, 3], 3),
        ([1, "search", 2, "search", 3], 3),
        ([1, 2, 5, 6, 7, 2], 3),
        ([3, 2, 1], 1),
        ([3, 3, 3], 1),
        ([1, 3, 5], 1),
        ([8, 9, 0, 1], 4),  # wraps from the last listing to the first
        ([9, 0], 2),
    ],
)
def test_longest_run_of_consecutive_listing_ids(views: list[int | str], run: int) -> None:
    assert oracle_scores("scraping", [_account(views)], MESSY).tolist() == [run]


def test_the_run_ignores_how_far_apart_the_views_are() -> None:
    assert oracle_scores("scraping", [_account([1, 2, 3], step=5000)], MESSY).tolist() == [3]


def test_standard_mode_still_counts_views_in_ten_minutes() -> None:
    meta: dict[str, Any] = {"config": {}, "world": {"n_listings": 10}}
    got = oracle_scores("scraping", [_account([5] * 8, step=100), _account([1, 2], step=700)], meta)
    assert got.tolist() == [6, 1]  # 0 to 500 s are inside one 600 s window
