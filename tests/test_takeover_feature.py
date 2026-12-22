"""Story 34: a failed login must not make a device "known" to the takeover logic."""

from __future__ import annotations

import numpy as np

from triage_kit.detectors.features import account_features
from triage_kit.detectors.rules import RulesDetector
from triage_kit.eval.oracle import oracle_scores
from triage_kit.schema import Account, AccountEvents, Event

from .conftest import DEV_SEED, make_dataset

FEATURE = "new_device_then_account_change"
T0 = 1_700_000_000
OWN, NEW = "dev-own", "dev-new"


def _account(*steps: tuple[int, str, str]) -> AccountEvents:
    """Build an account from (seconds after T0, event type, device) steps."""
    acct = Account("acct-1", T0 - 86400, "US", "example.com")
    events = [
        Event("acct-1", T0 + dt, kind, "10.0.0.1", dev, success=kind != "login_fail")
        for dt, kind, dev in steps
    ]
    return AccountEvents(acct, events)


def _fails(start: int, device: str, n: int = 10) -> list[tuple[int, str, str]]:
    return [(start + 10 * i, "login_fail", device) for i in range(n)]


def _takeover(change_after: int = 600, change: str = "payout_change") -> AccountEvents:
    return _account(
        (0, "login", OWN),
        *_fails(10_000, NEW),
        (10_200, "login", NEW),
        (10_200 + change_after, change, NEW),
    )


def test_login_after_failures_from_new_device_counts() -> None:
    ae = _takeover()
    assert account_features(ae)[FEATURE] == 1.0
    _, rationale = RulesDetector(["ato"]).score(ae)
    assert FEATURE in rationale


def test_failures_only_then_change_from_known_device() -> None:
    ae = _account((0, "login", OWN), *_fails(10_000, NEW), (10_200, "profile_update", OWN))
    assert account_features(ae)[FEATURE] == 0.0


def test_device_used_successfully_before_is_not_new() -> None:
    ae = _account(
        (0, "login", OWN),
        (5_000, "login", NEW),
        *_fails(10_000, NEW),
        (10_200, "login", NEW),
        (10_800, "payout_change", NEW),
    )
    # The first use of NEW is over an hour before the change, so only its later login could count.
    assert account_features(ae)[FEATURE] == 0.0


def test_change_more_than_an_hour_after_login() -> None:
    assert account_features(_takeover(change_after=3601))[FEATURE] == 0.0


def test_first_ever_login_is_not_a_new_device() -> None:
    ae = _account((0, "login", NEW), (600, "payout_change", NEW))
    assert account_features(ae)[FEATURE] == 0.0


def test_first_login_after_failures_from_another_device() -> None:
    ae = _account(*_fails(0, OWN), (200, "login", NEW), (800, "payout_change", NEW))
    assert account_features(ae)[FEATURE] == 0.0


def test_first_login_after_failures_from_same_device() -> None:
    ae = _account(*_fails(0, OWN), (200, "login", OWN), (800, "payout_change", OWN))
    assert account_features(ae)[FEATURE] == 0.0


def test_oracle_gives_takeover_bonus() -> None:
    # 10 failed logins within the hour, plus the takeover bonus of 10.
    assert oracle_scores("ato", [_takeover()], {})[0] == 20.0


def test_feature_separates_takeover_from_benign_on_generated_data() -> None:
    ds = make_dataset(DEV_SEED, 0.5)
    col = np.array([account_features(ae)[FEATURE] for ae in ds.data])
    family = np.array([lab["family"] for lab in ds.labels])
    assert col[family == "ato"].mean() > 0.25
    assert col[family == "benign"].mean() < 0.02


def _viewed_then_login() -> AccountEvents:
    """NEW is used only for a view before it first logs in."""
    return _account(
        (0, "login", OWN),
        (5_000, "view", NEW),
        (10_200, "login", NEW),
        (10_800, "payout_change", NEW),
    )


def test_device_used_for_ordinary_activity_is_not_new() -> None:
    assert account_features(_viewed_then_login())[FEATURE] == 0.0


def test_oracle_no_bonus_for_device_used_for_ordinary_activity() -> None:
    assert oracle_scores("ato", [_viewed_then_login()], {})[0] == 0.0


def test_profile_update_counts_as_account_change() -> None:
    assert account_features(_takeover(change="profile_update"))[FEATURE] == 1.0


def test_oracle_gives_takeover_bonus_for_profile_update() -> None:
    assert oracle_scores("ato", [_takeover(change="profile_update")], {})[0] == 20.0


def test_change_exactly_an_hour_after_login_counts() -> None:
    assert account_features(_takeover(change_after=3600))[FEATURE] == 1.0


def test_change_after_several_ordinary_events_counts() -> None:
    ae = _account(
        (0, "login", OWN),
        (10_200, "login", NEW),
        *[(10_300 + i, "view", NEW) for i in range(5)],
        (10_800, "payout_change", NEW),
    )
    assert account_features(ae)[FEATURE] == 1.0


def test_oracle_no_bonus_for_first_ever_login() -> None:
    ae = _account((0, "login", NEW), (600, "payout_change", NEW))
    assert oracle_scores("ato", [ae], {})[0] == 0.0


def test_oracle_no_bonus_for_change_more_than_an_hour_after_login() -> None:
    # Only the 10 failed logins score.
    assert oracle_scores("ato", [_takeover(change_after=3601)], {})[0] == 10.0
