from dataclasses import replace

import pytest

from tests.conftest import Dataset
from triage_kit.eval.splits import (
    HELDOUT_FOLDS,
    RELATIVES,
    LeakageError,
    assert_relative_free,
    assert_split_ok,
    make_relative_free_splits,
    make_splits,
    unit_of,
    unit_times,
)
from triage_kit.eval.truth import COORDINATED
from triage_kit.generator import FAMILIES


def _splits(d: Dataset):  # type: ignore[no-untyped-def]
    return make_splits([ae.account for ae in d.data], {r["account_id"]: r for r in d.labels})


def test_one_in_family_split_and_three_rotated_heldout_folds(dev_s1: Dataset) -> None:
    sp = _splits(dev_s1)
    assert [s.name for s in sp] == ["in_family", "heldout_1", "heldout_2", "heldout_3"]
    held = [f for fold in HELDOUT_FOLDS for f in fold]
    assert sorted(held) == sorted(FAMILIES)  # each family held out exactly once
    for s in sp[1:]:
        assert len(s.train_families) == 4 and len(s.test_families) == 2


def test_no_account_or_group_in_both_train_and_test(dev_s1: Dataset) -> None:
    labels = {r["account_id"]: r for r in dev_s1.labels}
    for s in _splits(dev_s1):
        assert not (s.train_ids & s.test_ids)
        tr = {labels[a]["group_id"] for a in s.train_ids} - {None}
        te = {labels[a]["group_id"] for a in s.test_ids} - {None}
        assert not (tr & te)
        assert_split_ok(s, labels)


def test_heldout_never_trains_on_a_heldout_family(dev_s1: Dataset) -> None:
    labels = {r["account_id"]: r for r in dev_s1.labels}
    for s in _splits(dev_s1)[1:]:
        fams = {labels[a]["family"] for a in s.train_ids}
        assert not (fams & set(s.test_families))


def test_assertion_fires_on_a_leaky_split(dev_s1: Dataset) -> None:
    labels = {r["account_id"]: r for r in dev_s1.labels}
    s = _splits(dev_s1)[1]
    victim = next(a for a in s.test_ids if labels[a]["family"] in s.test_families)
    bad = s.__class__(
        s.name, s.train_ids | {victim}, s.test_ids - {victim}, s.train_families, s.test_families
    )
    with pytest.raises(LeakageError):
        assert_split_ok(bad, labels)
    group_member = next(a for a in s.test_ids if labels[a]["group_id"])
    bad2 = s.__class__(
        s.name, s.train_ids | {group_member}, s.test_ids, s.train_families, s.test_families
    )
    with pytest.raises(LeakageError):
        assert_split_ok(bad2, labels)


def test_split_is_by_time(dev_s1: Dataset) -> None:
    accts = {ae.account_id: ae.account for ae in dev_s1.data}
    labels = {r["account_id"]: r for r in dev_s1.labels}
    s = _splits(dev_s1)[0]
    unit_time = unit_times(list(accts.values()), labels)
    tr = max(unit_time[unit_of(labels[a])] for a in s.train_ids)
    te = min(unit_time[unit_of(labels[a])] for a in s.test_ids)
    assert tr < te
    assert max(accts[a].created_at for a in s.train_ids) < min(
        accts[a].created_at for a in s.test_ids
    )


def test_every_family_and_coordinated_group_count_reaches_test(dev_s1: Dataset) -> None:
    labels = {r["account_id"]: r for r in dev_s1.labels}
    s = _splits(dev_s1)[0]
    for fam in FAMILIES:
        assert any(labels[a]["family"] == fam for a in s.test_ids), fam
    for fam in COORDINATED:
        groups = {labels[a]["group_id"] for a in s.test_ids if labels[a]["family"] == fam}
        assert len(groups) >= 3, fam


def test_coordinated_groups_reach_test_even_at_null(dev_s0: Dataset) -> None:
    labels = {r["account_id"]: r for r in dev_s0.labels}
    s = _splits(dev_s0)[0]
    for fam in COORDINATED:
        groups = {labels[a]["group_id"] for a in s.test_ids if labels[a]["family"] == fam}
        assert len(groups) >= 3, fam


def test_strict_time_split_at_account_level_and_age_parity_at_null(dev_s0: Dataset) -> None:
    """Every train account is created before every test account. Without this, at s = 0
    whole groups of independently-aged accounts land in test and are older than the
    benign test accounts, which leaks group membership through account age."""
    import numpy as np

    accts = {ae.account_id: ae.account for ae in dev_s0.data}
    labels = {r["account_id"]: r for r in dev_s0.labels}
    s = _splits(dev_s0)[0]
    assert max(accts[a].created_at for a in s.train_ids) < min(
        accts[a].created_at for a in s.test_ids
    )
    ben = np.mean([accts[a].created_at for a in s.test_ids if labels[a]["family"] == "benign"])
    for fam in COORDINATED:
        grp = np.mean([accts[a].created_at for a in s.test_ids if labels[a]["family"] == fam])
        assert abs(grp - ben) < 4 * 86400, fam  # within 4 days on average
    assert s.excluded_ids and not (s.excluded_ids & (s.train_ids | s.test_ids))
    assert all(labels[a]["group_id"] for a in s.excluded_ids)


# Relative-free folds (PREREGISTRATION.md, "harder data", section C). A literal copy of the
# entry's table, so that a change to RELATIVES has to change it here too.
ENTRY_RELATIVES = {
    "ato": {"template_operator"},
    "review_ring": {"template_operator"},
    "promo_abuse": {"template_operator", "card_testing"},
    "scraping": set(),
    "card_testing": {"promo_abuse"},
    "template_operator": {"ato", "review_ring", "promo_abuse"},
}


def _folds(d: Dataset):  # type: ignore[no-untyped-def]
    labels = {r["account_id"]: r for r in d.labels}
    return make_relative_free_splits([ae.account for ae in d.data], labels), labels


def test_relatives_match_the_entry_table() -> None:
    assert {f: set(r) for f, r in RELATIVES.items()} == ENTRY_RELATIVES


@pytest.mark.parametrize("family", sorted(ENTRY_RELATIVES))
def test_relative_free_fold_drops_the_type_and_its_relatives(dev_s1: Dataset, family: str) -> None:
    folds, labels = _folds(dev_s1)
    base = _splits(dev_s1)[0]
    sp = folds[family]
    hidden = ENTRY_RELATIVES[family] | {family}
    assert sp.train_ids == {a for a in base.train_ids if labels[a]["family"] not in hidden}
    assert sp.test_ids == base.test_ids
    assert {labels[a]["family"] for a in sp.train_ids} == {"benign", *FAMILIES} - hidden
    assert_relative_free(sp, family, labels)


def _plant(sp, account: str):  # type: ignore[no-untyped-def]
    return replace(sp, train_ids=sp.train_ids | {account}, test_ids=sp.test_ids - {account})


@pytest.mark.parametrize(
    "family,hidden",
    [(f, h) for f, rel in sorted(ENTRY_RELATIVES.items()) for h in sorted(rel | {f})],
)
def test_a_planted_relative_or_the_type_itself_is_caught(
    dev_s1: Dataset, family: str, hidden: str
) -> None:
    folds, labels = _folds(dev_s1)
    sp = folds[family]
    victim = min(a for a in sp.test_ids if labels[a]["family"] == hidden)
    with pytest.raises(LeakageError, match=hidden):
        assert_relative_free(_plant(sp, victim), family, labels)


@pytest.mark.parametrize("family", sorted(ENTRY_RELATIVES))
def test_an_account_on_both_sides_is_caught(dev_s1: Dataset, family: str) -> None:
    folds, labels = _folds(dev_s1)
    sp = folds[family]
    victim = min(a for a in sp.test_ids if labels[a]["family"] == "benign")
    bad = replace(sp, train_ids=sp.train_ids | {victim})
    with pytest.raises(LeakageError, match="both train and test"):
        assert_relative_free(bad, family, labels)


@pytest.mark.parametrize("family", sorted(ENTRY_RELATIVES))
def test_a_group_on_both_sides_is_caught(dev_s1: Dataset, family: str) -> None:
    folds, labels = _folds(dev_s1)
    sp = folds[family]
    # two benign test accounts, given one made-up group, one of them moved to train
    a, b = sorted(x for x in sp.test_ids if labels[x]["family"] == "benign")[:2]
    grouped = {**labels, **{x: {**labels[x], "group_id": "planted"} for x in (a, b)}}
    with pytest.raises(LeakageError, match="groups straddle"):
        assert_relative_free(_plant(sp, a), family, grouped)
