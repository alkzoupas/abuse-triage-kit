"""Seeds 9101 to 9140 are the sealed eval seeds of "harder data": no path may generate them
before the approved run. `make_world` is stubbed, so nothing here can generate anything."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from triage_kit import byo, demo
from triage_kit.eval import outlier_second_stage, second_stage
from triage_kit.eval.run_eval import RunConfig, run_eval
from triage_kit.generator import GeneratorConfig, benign, generate


class Generating(Exception):
    """Raised in place of the first step of generation."""


@pytest.fixture(autouse=True)
def _no_generation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def stop(*a: Any, **k: Any) -> Any:
        raise Generating

    monkeypatch.setattr(benign, "make_world", stop)
    monkeypatch.chdir(tmp_path)  # so no existing data/ folder can be read


def _demo(seed: int, tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = demo.load_prereg
    monkeypatch.setattr(demo, "load_prereg", lambda p: {**real(p), "primary_seed": seed})
    demo.main(out_dir=tmp)


PATHS: dict[str, Callable[[int, Path, pytest.MonkeyPatch], object]] = {
    "generate": lambda seed, tmp, mp: generate(GeneratorConfig(seed=seed)),
    "generate messy": lambda seed, tmp, mp: generate(
        GeneratorConfig(seed=seed, benign_mode="messy")
    ),
    "run_eval": lambda seed, tmp, mp: run_eval(
        RunConfig(seed=seed, s=0.5, data_root=tmp / "data", results_root=tmp / "results")
    ),
    "second_stage": lambda seed, tmp, mp: second_stage.run(seed, 0.5, 5000, "none"),
    "outlier_second_stage": lambda seed, tmp, mp: outlier_second_stage.compute(seed),
    "demo": _demo,
    "byo": lambda seed, tmp, mp: byo.train_synthetic_model(seed=seed),
}


@pytest.mark.parametrize("path", sorted(PATHS))
@pytest.mark.parametrize("seed", [9101, 9120, 9140])
def test_sealed_seed_is_refused(
    path: str, seed: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from triage_kit.generator import SealedSeedError

    with pytest.raises(SealedSeedError, match=str(seed)):
        PATHS[path](seed, tmp_path, monkeypatch)
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


@pytest.mark.parametrize("seed", [101, 9100, 9141])
def test_neighbouring_seeds_are_not_refused(seed: int) -> None:
    with pytest.raises(Generating):
        generate(GeneratorConfig(seed=seed))


def test_the_context_manager_opens_the_seeds_and_closes_them_again() -> None:
    from triage_kit.generator import SealedSeedError, sealed_seeds_allowed

    with pytest.raises(Generating), sealed_seeds_allowed():
        generate(GeneratorConfig(seed=9101))
    with pytest.raises(SealedSeedError):
        generate(GeneratorConfig(seed=9101))


def test_only_the_approved_run_opens_the_seeds() -> None:
    src = Path(__file__).resolve().parents[1] / "src" / "triage_kit"
    users = [p for p in src.rglob("*.py") if "sealed_seeds_allowed(" in p.read_text()]
    # the definition, and the one module that holds the approved run
    assert sorted(p.relative_to(src).as_posix() for p in users) == [
        "eval/harder_data.py",
        "generator/__init__.py",
    ]
