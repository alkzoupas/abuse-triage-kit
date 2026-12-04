from pathlib import Path

import pytest

from triage_kit.detectors.rules import RuleError, RulesDetector, load_rules


def test_empty_all_is_rejected_with_rule_id_and_missing_condition(tmp_path: Path) -> None:
    path = tmp_path / "rules.yaml"
    path.write_text(
        "rules:\n"
        "  - id: accidental_empty\n"
        "    family: scraping\n"
        "    says: An accidentally empty conjunction\n"
        "    if: {all: []}\n"
        "    weight: 0.4\n"
    )

    with pytest.raises(RuleError, match="rule accidental_empty:.*at least one condition"):
        load_rules(path)


@pytest.mark.parametrize(
    ("views", "purchases", "expected"),
    [(200, 0, True), (199, 0, False), (200, 1, False), (199, 1, False)],
)
def test_two_condition_rule_requires_both_conditions(
    tmp_path: Path, views: int, purchases: int, expected: bool
) -> None:
    path = tmp_path / "rules.yaml"
    path.write_text(
        "rules:\n"
        "  - id: both_required\n"
        "    family: scraping\n"
        "    says: Many views and no purchase\n"
        "    if:\n"
        "      all:\n"
        "        - {feature: n_view, at_least: 200}\n"
        "        - {feature: n_purchase, at_most: 0}\n"
        "    weight: 0.4\n"
    )

    rule = load_rules(path)[0]
    features = {"n_view": float(views), "n_purchase": float(purchases)}
    assert rule.fires(features) is expected
    score, fired = RulesDetector(("scraping",), path)._combine(features)
    assert score == pytest.approx(0.4 if expected else 0.0)
    assert [r.id for r in fired] == (["both_required"] if expected else [])


@pytest.mark.parametrize(("views", "expected"), [(200, True), (199, False)])
def test_single_condition_rule_keeps_its_score(tmp_path: Path, views: int, expected: bool) -> None:
    path = tmp_path / "rules.yaml"
    path.write_text(
        "rules:\n"
        "  - id: single_condition\n"
        "    family: scraping\n"
        "    says: Many views\n"
        "    if: {feature: n_view, at_least: 200}\n"
        "    weight: 0.7\n"
    )

    score, fired = RulesDetector(("scraping",), path)._combine({"n_view": float(views)})
    assert score == pytest.approx(0.7 if expected else 0.0)
    assert [r.id for r in fired] == (["single_condition"] if expected else [])
