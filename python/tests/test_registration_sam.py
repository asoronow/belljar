"""Loading of the segmentation model, with the model library replaced by a stand-in."""

from __future__ import annotations

import logging
import pickle
import subprocess
import sys
import types
from typing import TYPE_CHECKING

import pytest

from belljar.registration.sam import load_sam_predictor

if TYPE_CHECKING:
    from pathlib import Path


class StandInModel:
    """Records the devices it is moved to and refuses the ones it is told to."""

    def __init__(self, checkpoint: str, refuses: tuple[str, ...]) -> None:
        self.checkpoint = checkpoint
        self.refuses = refuses
        self.moves: list[str] = []

    def to(self, device: str) -> StandInModel:
        self.moves.append(str(device))
        if str(device) in self.refuses:
            raise TypeError(f"cannot run on {device}")
        return self


class StandInPredictor:
    def __init__(self, model: StandInModel) -> None:
        self.model = model


@pytest.fixture
def weights(tmp_path: Path) -> Path:
    path = tmp_path / "sam_vit_b.pth"
    path.write_bytes(b"")
    return path


def _install_stand_in(
    monkeypatch: pytest.MonkeyPatch,
    *,
    mps: bool,
    cuda: bool,
    refuses: tuple[str, ...] = (),
) -> None:
    import torch

    library = types.ModuleType("segment_anything")
    vars(library).update(
        SamPredictor=StandInPredictor,
        sam_model_registry={"vit_b": lambda checkpoint: StandInModel(checkpoint, refuses)},
    )
    monkeypatch.setitem(sys.modules, "segment_anything", library)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)


def _model(predictor: object) -> StandInModel:
    assert isinstance(predictor, StandInPredictor)
    return predictor.model


def test_missing_weights_raise_before_the_model_library_is_needed(tmp_path: Path) -> None:
    missing = tmp_path / "sam_vit_b.pth"

    with pytest.raises(FileNotFoundError, match=str(missing)):
        load_sam_predictor(missing)


def test_importing_the_loader_does_not_import_the_model_library() -> None:
    check = (
        "import sys, belljar.registration.sam; "
        "assert 'segment_anything' not in sys.modules; "
        "assert 'torch' not in sys.modules"
    )

    subprocess.run([sys.executable, "-c", check], check=True)


def test_checkpoint_is_read_from_the_given_path(
    monkeypatch: pytest.MonkeyPatch, weights: Path
) -> None:
    _install_stand_in(monkeypatch, mps=False, cuda=False)

    assert _model(load_sam_predictor(str(weights))).checkpoint == str(weights)


@pytest.mark.parametrize(
    ("mps", "cuda", "expected"),
    [(True, True, "mps"), (False, True, "cuda"), (False, False, "cpu")],
)
def test_apple_gpu_is_preferred_then_cuda_then_cpu(
    monkeypatch: pytest.MonkeyPatch, weights: Path, mps: bool, cuda: bool, expected: str
) -> None:
    _install_stand_in(monkeypatch, mps=mps, cuda=cuda)

    assert _model(load_sam_predictor(weights)).moves == [expected]


def test_model_the_accelerator_refuses_runs_on_the_cpu_with_a_warning(
    monkeypatch: pytest.MonkeyPatch, weights: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _install_stand_in(monkeypatch, mps=True, cuda=False, refuses=("mps",))

    with caplog.at_level(logging.WARNING, logger="belljar.registration.sam"):
        predictor = load_sam_predictor(weights)

    assert _model(predictor).moves == ["mps", "cpu"]
    assert [record.levelname for record in caplog.records] == ["WARNING"]
    assert caplog.records[0].getMessage() == (
        "Segment Anything could not be moved to mps (TypeError: cannot run on mps); "
        "running it on the CPU"
    )


def test_accepted_accelerator_logs_nothing(
    monkeypatch: pytest.MonkeyPatch, weights: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _install_stand_in(monkeypatch, mps=True, cuda=False)

    with caplog.at_level(logging.WARNING, logger="belljar.registration.sam"):
        load_sam_predictor(weights)

    assert not caplog.records


def test_weights_the_stand_in_cannot_unpickle_name_the_file(
    monkeypatch: pytest.MonkeyPatch, weights: Path
) -> None:
    _install_stand_in(monkeypatch, mps=False, cuda=False)

    def unreadable(checkpoint: str) -> StandInModel:
        raise pickle.UnpicklingError("invalid load key, 'x'")

    monkeypatch.setitem(sys.modules["segment_anything"].sam_model_registry, "vit_b", unreadable)

    with pytest.raises(RuntimeError, match=f"could not be loaded from {weights}") as raised:
        load_sam_predictor(weights)
    assert "UnpicklingError: invalid load key" in str(raised.value)
    assert isinstance(raised.value.__cause__, pickle.UnpicklingError)


def test_file_that_is_not_a_checkpoint_names_the_file(tmp_path: Path) -> None:
    pytest.importorskip("torch", exc_type=ImportError)
    pytest.importorskip("segment_anything", exc_type=ImportError)
    not_weights = tmp_path / "sam_vit_b.pth"
    not_weights.write_bytes(b"these are not model weights\n" * 50)

    with pytest.raises(RuntimeError, match=f"could not be loaded from {not_weights}"):
        load_sam_predictor(not_weights, device="cpu")


def test_explicit_device_is_used_without_a_fallback(
    monkeypatch: pytest.MonkeyPatch, weights: Path
) -> None:
    _install_stand_in(monkeypatch, mps=True, cuda=True, refuses=("cuda",))

    assert _model(load_sam_predictor(weights, device="cpu")).moves == ["cpu"]
    with pytest.raises(TypeError, match="cannot run on cuda"):
        load_sam_predictor(weights, device="cuda")
