"""Regression checks for required preregistration history anchors."""

import re
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests import test_prereg_order as prereg_order


def _prepare_checkout(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    missing_path: str | None = None,
    missing_history: str | None = None,
) -> None:
    """Use temporary paths and fake history without touching the real checkout."""
    history = {"PREREGISTRATION.md": "prereg-commit"}
    for index, anchor in enumerate(prereg_order.ANCHORS):
        if anchor != missing_path:
            path = root / anchor
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix:
                path.touch()
            else:
                path.mkdir()
        history[anchor] = "" if anchor == missing_history else f"anchor-commit-{index}"
    monkeypatch.setattr(prereg_order, "ROOT", root)
    monkeypatch.setattr(prereg_order, "_first_commit_adding", history.__getitem__)
    monkeypatch.setattr(prereg_order.subprocess, "run", Mock(return_value=Mock(returncode=0)))


@pytest.mark.parametrize("anchor", prereg_order.ANCHORS)
def test_missing_anchor_path_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, anchor: str
) -> None:
    _prepare_checkout(tmp_path, monkeypatch, missing_path=anchor)

    with pytest.raises(AssertionError, match=re.escape(anchor)):
        prereg_order.test_preregistration_precedes_detectors_and_eval_entry_point()


@pytest.mark.parametrize("anchor", prereg_order.ANCHORS)
def test_empty_anchor_history_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, anchor: str
) -> None:
    _prepare_checkout(tmp_path, monkeypatch, missing_history=anchor)

    with pytest.raises(AssertionError, match=re.escape(anchor)):
        prereg_order.test_preregistration_precedes_detectors_and_eval_entry_point()
