"""Loading of the segmentation model, with the model library replaced by a stand-in."""

from __future__ import annotations

import logging
import os
import pickle
import subprocess
import sys
import types
from typing import TYPE_CHECKING, Any

import pytest
import torch

from belljar.registration.sam import load_sam_predictor

if TYPE_CHECKING:
    from pathlib import Path


STATE = {"weight": torch.arange(6.0).reshape(2, 3), "bias": torch.tensor([1.0, -1.0])}


class StandInModel:
    """Records how it is built, filled and moved, and refuses the devices it is told to."""

    def __init__(self, checkpoint: str | None, refuses: tuple[str, ...]) -> None:
        self.checkpoint = checkpoint
        self.refuses = refuses
        self.moves: list[str] = []
        self.loads: list[tuple[dict[str, torch.Tensor], bool]] = []

    def load_state_dict(self, state: dict[str, torch.Tensor], strict: bool) -> None:
        self.loads.append((state, strict))
        if state.keys() != STATE.keys():
            raise RuntimeError(f"Unexpected key(s) in state_dict: {sorted(state)}")

    def to(self, device: str) -> StandInModel:
        self.moves.append(str(device))
        if str(device) in self.refuses:
            raise TypeError(f"cannot run on {device}")
        return self


class StandInPredictor:
    def __init__(self, model: StandInModel) -> None:
        self.model = model


class RunsCodeWhenUnpickled:
    """Unpickling an instance makes the directory it names."""

    def __init__(self, flag: Path) -> None:
        self.flag = flag

    def __reduce__(self) -> tuple[Any, tuple[str]]:
        return os.mkdir, (str(self.flag),)


@pytest.fixture
def weights(tmp_path: Path) -> Path:
    path = tmp_path / "sam_vit_b.pth"
    torch.save(STATE, path)
    return path


def _install_stand_in(
    monkeypatch: pytest.MonkeyPatch,
    *,
    mps: bool,
    cuda: bool,
    refuses: tuple[str, ...] = (),
) -> None:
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


def test_model_is_built_empty_and_filled_strictly_from_the_given_path(
    monkeypatch: pytest.MonkeyPatch, weights: Path
) -> None:
    _install_stand_in(monkeypatch, mps=False, cuda=False)

    model = _model(load_sam_predictor(str(weights)))

    assert model.checkpoint is None
    ((state, strict),) = model.loads
    assert strict is True
    assert state.keys() == STATE.keys()
    assert all(torch.equal(state[name], STATE[name]) for name in STATE)


@pytest.mark.parametrize("written_by", ["torch", "pickle"])
def test_checkpoint_that_would_run_code_is_refused_without_running_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, written_by: str
) -> None:
    _install_stand_in(monkeypatch, mps=False, cuda=False)
    flag = tmp_path / "code_ran"
    checkpoint = tmp_path / "sam_vit_b.pth"
    payload = {**STATE, "extra": RunsCodeWhenUnpickled(flag)}
    if written_by == "torch":
        torch.save(payload, checkpoint)
        torch.load(checkpoint, weights_only=False)
    else:
        checkpoint.write_bytes(pickle.dumps(payload, protocol=2))
        pickle.loads(checkpoint.read_bytes())
    assert flag.is_dir()
    flag.rmdir()

    with pytest.raises(RuntimeError, match=f"could not be loaded from {checkpoint}") as raised:
        load_sam_predictor(checkpoint)

    assert not flag.exists()
    assert isinstance(raised.value.__cause__, pickle.UnpicklingError)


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


def test_state_the_model_does_not_take_names_the_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_stand_in(monkeypatch, mps=False, cuda=False)
    other = tmp_path / "sam_vit_b.pth"
    torch.save({"another": torch.zeros(2)}, other)

    with pytest.raises(RuntimeError, match=f"could not be loaded from {other}") as raised:
        load_sam_predictor(other)
    assert "RuntimeError: Unexpected key(s) in state_dict: ['another']" in str(raised.value)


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
