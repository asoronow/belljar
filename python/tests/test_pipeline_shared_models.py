"""The holder of the models: one load for each key, and what the steps and the server ask of it."""

from __future__ import annotations

import gc
import json
import os
import threading
import weakref
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pytest
import torch

from belljar.atlas import factory
from belljar.config import BelljarConfig, DenseRegistrationConfig
from belljar.estimation import predictor
from belljar.pipeline import align as align_module
from belljar.pipeline import detect as detect_module
from belljar.pipeline import estimate as estimate_module
from belljar.pipeline.align import AlignStep
from belljar.pipeline.detect import DetectStep
from belljar.pipeline.estimate import EstimateStep
from belljar.pipeline.params import DetectParams, EstimateParams
from belljar.pipeline.progress import NoProgress, StepCancelled
from belljar.pipeline.shared_models import HeldModel, SharedModels, weights_identity
from belljar.server import BelljarServer
from belljar.types import DetectionResult
from tests import alignment_synthetic as world
from tests import registration_synthetic as synthetic
from tests.progress_recording import RecordingProgress
from tests.server_client import Client

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray


class Model:
    """Stands in for a model; ``device`` is where it says it is.

    It holds itself, as a module of torch does through its parameters and
    hooks, so it is gone only once it was collected.
    """

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.itself = self


@dataclass
class Counted:
    """Loads stand-in models and keeps count of them.

    Attributes:
        loads: How many were loaded.
        made: A weak reference to each, in order.
    """

    device: str = "cpu"
    loads: int = 0
    made: list[weakref.ref[Any]] = field(default_factory=list)

    def load(self) -> Model:
        return self.keep(Model(self.device))

    def keep(self, model: Any) -> Any:
        self.loads += 1
        self.made.append(weakref.ref(model))
        return model

    @property
    def alive_now(self) -> int:
        """How many are there at this moment, with nothing collected for the count."""
        return sum(made() is not None for made in self.made)

    @property
    def alive(self) -> int:
        gc.collect()
        return self.alive_now


class TestHolder:
    def test_model_is_loaded_once_for_a_key(self) -> None:
        held: HeldModel[Model] = HeldModel()
        counted = Counted()

        first = held.model(("weights", "cpu"), counted.load)
        second = held.model(("weights", "cpu"), counted.load)

        assert first is second
        assert counted.loads == 1
        assert held.held

    def test_another_key_loads_anew(self) -> None:
        held: HeldModel[Model] = HeldModel()
        counted = Counted()
        first = held.model(("weights", "cpu"), counted.load)

        second = held.model(("weights", "mps"), counted.load)

        assert first is not second
        assert held.model(("weights", "mps"), counted.load) is second
        assert counted.loads == 2

    @pytest.mark.parametrize("device", ["cuda", "cuda:1", "mps"])
    def test_model_on_an_accelerator_is_gone_before_the_next_is_loaded(
        self, monkeypatch: pytest.MonkeyPatch, device: str
    ) -> None:
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
        monkeypatch.setattr(torch.mps, "empty_cache", lambda: None)
        held: HeldModel[Model] = HeldModel()
        counted = Counted(device)
        held.model("old", counted.load)
        alive_at_the_load: list[int] = []

        def load() -> Model:
            alive_at_the_load.append(counted.alive_now)
            return counted.load()

        held.model("new", load)

        assert alive_at_the_load == [0]
        assert (counted.loads, counted.alive_now) == (2, 1)

    @pytest.mark.parametrize(
        ("device", "emptied"),
        [
            ("cuda", ["cuda"]),
            ("cuda:0", ["cuda"]),
            ("mps", ["mps"]),
            ("mps:0", ["mps"]),
            ("cpu", []),
            (None, []),
        ],
    )
    def test_memory_of_the_accelerator_a_model_was_on_is_given_back(
        self, monkeypatch: pytest.MonkeyPatch, device: str | None, emptied: list[str]
    ) -> None:
        calls: list[str] = []
        collections: list[None] = []
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("cuda"))
        monkeypatch.setattr(torch.mps, "empty_cache", lambda: calls.append("mps"))
        held: HeldModel[object] = HeldModel()
        held.model("old", lambda: Model(device) if device else object())
        monkeypatch.setattr(gc, "collect", lambda: collections.append(None))

        held.model("new", lambda: Model("cpu"))

        assert calls == emptied
        assert len(collections) == len(emptied)

    def test_torch_without_the_function_for_an_accelerator_is_passed_over(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delattr(torch.mps, "empty_cache")
        held: HeldModel[Model] = HeldModel()
        held.model("key", lambda: Model("mps"))

        held.release()

        assert not held.held

    def test_device_of_a_module_is_that_of_its_parameters(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[None] = []
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(None))
        module: HeldModel[torch.nn.Module] = HeldModel()
        without_parameters: HeldModel[torch.nn.Module] = HeldModel()
        module.model("key", lambda: torch.nn.Linear(2, 2))
        without_parameters.model("key", torch.nn.Identity)

        module.release()
        without_parameters.release()

        assert calls == []

    def test_load_that_fails_is_not_held_and_the_next_one_loads(self) -> None:
        held: HeldModel[Model] = HeldModel()
        counted = Counted()
        held.model("old", counted.load)

        def broken() -> Model:
            raise RuntimeError("not a checkpoint")

        with pytest.raises(RuntimeError, match="not a checkpoint"):
            held.model("new", broken)

        assert not held.held
        assert counted.alive == 0
        assert held.model("new", counted.load) is held.model("new", counted.load)
        assert counted.loads == 2

    @pytest.mark.parametrize("stopped", [KeyboardInterrupt, StepCancelled])
    def test_load_that_is_stopped_leaves_the_holder_usable(
        self, stopped: type[BaseException]
    ) -> None:
        held: HeldModel[Model] = HeldModel()
        counted = Counted()

        def stop() -> Model:
            raise stopped

        with pytest.raises(stopped):
            held.model("key", stop)

        assert not held.held
        assert held.model("key", counted.load) is not None
        assert counted.loads == 1

    def test_memory_does_not_grow_over_ten_runs_that_each_change_the_key(self) -> None:
        held: HeldModel[Model] = HeldModel()
        counted = Counted()

        for run in range(10):
            held.model(("weights", run // 2), counted.load)
            assert counted.alive == 1

        assert counted.loads == 5

    def test_release_lets_go_of_the_model_and_of_nothing_when_none_is_held(self) -> None:
        held: HeldModel[Model] = HeldModel()
        counted = Counted()
        held.model("key", counted.load)

        held.release()
        held.release()

        assert (held.held, counted.alive) == (False, 0)

    def test_models_of_the_steps_are_held_side_by_side_and_let_go_together(self) -> None:
        models, counted = SharedModels(), Counted()
        models.segmentation.model("key", lambda: counted.keep(Predictor([])))
        models.features.model("key", lambda: counted.keep(Extractor()))
        models.estimator.model("key", lambda: counted.keep(torch.nn.Identity()))
        assert counted.alive == 3

        models.release()

        assert counted.alive == 0

    def test_two_threads_that_ask_at_once_load_once(self) -> None:
        held: HeldModel[Model] = HeldModel()
        counted = Counted()
        loading, go_on = threading.Event(), threading.Event()
        got: list[Model] = []

        def slow() -> Model:
            loading.set()
            assert go_on.wait(10)
            return counted.load()

        def ask() -> None:
            got.append(held.model("key", slow))

        threads = [threading.Thread(target=ask) for _ in range(2)]
        threads[0].start()
        assert loading.wait(10)
        threads[1].start()
        threads[1].join(0.1)
        assert threads[1].is_alive()
        go_on.set()
        for thread in threads:
            thread.join(10)

        assert counted.loads == 1
        assert got[0] is got[1]


class TestWeightsIdentity:
    def test_file_as_it_is_has_one_identity_however_it_is_named(self, tmp_path: Path) -> None:
        file = tmp_path / "weights.pth"
        file.write_bytes(b"weights")
        (tmp_path / "link.pth").symlink_to(file)

        assert weights_identity(file) == weights_identity(str(tmp_path / "." / "weights.pth"))
        assert weights_identity(tmp_path / "link.pth") == weights_identity(file)

    def test_identity_changes_with_the_size_the_time_and_the_path(self, tmp_path: Path) -> None:
        file = tmp_path / "weights.pth"
        file.write_bytes(b"weights")
        before = weights_identity(file)

        os.utime(file, ns=(before.modified_ns + 10**9, before.modified_ns + 10**9))
        later = weights_identity(file)
        file.write_bytes(b"other weights")
        os.utime(file, ns=(later.modified_ns, later.modified_ns))
        longer = weights_identity(file)
        copy = tmp_path / "copy.pth"
        copy.write_bytes(b"other weights")
        os.utime(copy, ns=(later.modified_ns, later.modified_ns))

        assert len({before, later, longer, weights_identity(copy)}) == 4

    def test_file_put_in_the_place_of_another_of_its_size_and_time_is_another(
        self, tmp_path: Path
    ) -> None:
        file = tmp_path / "weights.pth"
        file.write_bytes(b"weights")
        before = weights_identity(file)

        _replace_keeping_size_and_time(file, b"WEIGHTS")
        after = weights_identity(file)

        assert (after.path, after.size, after.modified_ns) == (
            before.path,
            before.size,
            before.modified_ns,
        )
        assert after.inode != before.inode
        assert after != before

    def test_file_written_in_place_with_its_size_and_time_kept_is_another(
        self, tmp_path: Path
    ) -> None:
        file = tmp_path / "weights.pth"
        file.write_bytes(b"weights")
        os.utime(file, ns=(10**18, 10**18))
        before = weights_identity(file)

        with open(file, "r+b") as held:
            held.write(b"WEIGHTS")
        os.utime(file, ns=(10**18, 10**18))
        after = weights_identity(file)

        assert (after.size, after.modified_ns, after.inode) == (
            before.size,
            before.modified_ns,
            before.inode,
        )
        assert after.changed_ns > before.changed_ns

    def test_file_that_is_not_there_has_an_identity_of_its_own(self, tmp_path: Path) -> None:
        missing = weights_identity(tmp_path / "missing.pth")

        assert (missing.size, missing.modified_ns) == (-1, -1)
        assert missing != weights_identity(tmp_path / "other.pth")


class Predictor(synthetic.ScriptedPredictor):
    """The stand-in segmentation model, which answers only for an image it was given.

    As the real predictor, it keeps the image of ``set_image`` and answers
    every click on it. Each answer names the image it was for, and an answer
    asked for before any image was given is refused.

    Attributes:
        images: How many images it was given.
        answered_for: For each answer, which image it was for, counted from one.
    """

    def __init__(self, masks: list[Any]) -> None:
        if masks:
            super().__init__(masks)
        self.images = 0
        self.answered_for: list[int] = []

    def set_image(self, image: NDArray[np.uint8]) -> None:
        super().set_image(image)
        self.images += 1

    def predict(self, **prompt: Any) -> Any:
        if not self.images:
            raise RuntimeError("predict was called before any image was set")
        self.answered_for.append(self.images)
        return super().predict(**prompt)


class Extractor:
    """The stand-in feature model, one object for each load."""

    def __call__(self, image: NDArray[np.uint8], *, long_side: int | None = None) -> torch.Tensor:
        return synthetic.derivative_features(image, long_side=long_side)


@dataclass
class Loaders:
    """The loaders of the align step, counting the stand-in models they make."""

    sam: Counted = field(default_factory=Counted)
    dinov2: Counted = field(default_factory=Counted)
    predictors: list[weakref.ref[Predictor]] = field(default_factory=list)

    def made_predictor(self, made: Predictor) -> Predictor:
        self.predictors.append(weakref.ref(made))
        return self.sam.keep(made)

    @property
    def loads(self) -> tuple[int, int]:
        return self.sam.loads, self.dinov2.loads

    @property
    def alive(self) -> tuple[int, int]:
        return self.sam.alive, self.dinov2.alive


@pytest.fixture
def loaders(monkeypatch: pytest.MonkeyPatch) -> Loaders:
    counted = Loaders()
    section = synthetic.synthetic_slide(torn=False).section
    world.register_stand_in_weights(monkeypatch)
    monkeypatch.setattr(
        align_module,
        "load_sam_predictor",
        lambda weights_path: counted.made_predictor(Predictor([section])),
    )
    monkeypatch.setattr(
        align_module,
        "load_feature_extractor",
        lambda weights_path, settings: counted.dinov2.keep(Extractor()),
    )
    return counted


@pytest.fixture
def home(tmp_path: Path) -> Path:
    world.place_weights(tmp_path / "home")
    world.write_slides(tmp_path / "sections", ["intact", "torn", "blank"])
    return tmp_path / "home"


def _align(
    models: SharedModels | None,
    home: Path,
    names: list[str],
    progress: Any = None,
    config: BelljarConfig | None = None,
) -> Any:
    """Run a step made anew, as the server makes one when its settings changed."""
    root = home.parent
    step = AlignStep(config or world.config(home), atlas_provider=world.atlas(), models=models)
    return step.run(
        progress or NoProgress(), world.params(root / "sections", root / "aligned", names)
    )


def _rewrite(file: Path) -> None:
    """Write a file again with what it holds, as a later moment would."""
    found = file.stat()
    file.write_bytes(file.read_bytes())
    os.utime(file, ns=(found.st_atime_ns, found.st_mtime_ns + 10**9))


def _replace_keeping_size_and_time(file: Path, content: bytes) -> None:
    """Put a file of the same size in the place of another, with the time of the other."""
    found = file.stat()
    assert len(content) == found.st_size
    new = file.with_name(file.name + ".new")
    new.write_bytes(content)
    os.utime(new, ns=(found.st_atime_ns, found.st_mtime_ns))
    os.replace(new, file)


class TestAlignStep:
    def test_two_runs_with_one_holder_load_each_model_once(
        self, loaders: Loaders, home: Path
    ) -> None:
        models = SharedModels()

        first = _align(models, home, ["intact"])
        second = _align(models, home, ["intact"])

        assert first.success and second.success
        assert loaders.loads == (1, 1)
        assert _sections(first.metrics) == _sections(second.metrics)

    def test_run_with_the_models_of_another_gives_what_a_run_of_its_own_gives(
        self, loaders: Loaders, home: Path
    ) -> None:
        models = SharedModels()
        _align(models, home, ["torn"])
        root = home.parent

        reused = _align(models, home, ["intact"])
        labels = (root / "aligned" / "Annotation_intact.tif").read_bytes()
        alone = _align(None, home, ["intact"])

        assert loaders.loads == (2, 2)
        assert _sections(reused.metrics) == _sections(alone.metrics)
        assert (root / "aligned" / "Annotation_intact.tif").read_bytes() == labels

    def test_every_section_of_a_later_run_is_answered_for_its_own_image(
        self, loaders: Loaders, home: Path
    ) -> None:
        models = SharedModels()
        _align(models, home, ["torn", "intact"])
        shared = loaders.predictors[0]()
        assert shared is not None
        answers_of_the_first_run = len(shared.answered_for)

        _align(models, home, ["intact"])

        assert len(loaders.predictors) == 1
        assert shared.images == 3
        later = shared.answered_for[answers_of_the_first_run:]
        assert later
        assert set(later) == {3}

    def test_stand_in_predictor_refuses_to_answer_before_it_was_given_an_image(self) -> None:
        with pytest.raises(RuntimeError, match="before any image was set"):
            Predictor([]).predict()

    def test_step_without_a_holder_loads_for_itself(self, loaders: Loaders, home: Path) -> None:
        _align(None, home, ["intact"])
        _align(None, home, ["intact"])

        assert loaders.loads == (2, 2)
        assert loaders.alive == (0, 0)

    @pytest.mark.parametrize(
        ("file", "loads"), [(world.SAM_FILE, (2, 1)), (world.DINOV2_FILE, (1, 2))]
    )
    def test_weight_file_written_again_is_loaded_anew_and_the_old_model_let_go(
        self, loaders: Loaders, home: Path, file: str, loads: tuple[int, int]
    ) -> None:
        models = SharedModels()
        _align(models, home, ["intact"])

        _rewrite(home / "models" / file)
        result = _align(models, home, ["intact"])

        assert result.success
        assert loaders.loads == loads
        assert loaders.alive == (1, 1)

    def test_weight_file_replaced_by_one_of_its_size_and_time_is_loaded_anew(
        self, loaders: Loaders, home: Path
    ) -> None:
        models = SharedModels()
        _align(models, home, ["intact"])
        file = home / "models" / world.SAM_FILE

        _replace_keeping_size_and_time(file, file.read_bytes())
        result = _align(models, home, ["intact"])

        assert result.success
        assert loaders.loads == (2, 1)
        assert loaders.alive == (1, 1)

    def test_models_directory_that_moved_is_loaded_from_anew(
        self, loaders: Loaders, home: Path, tmp_path: Path
    ) -> None:
        models = SharedModels()
        _align(models, home, ["intact"])
        world.place_weights(tmp_path / "other")
        elsewhere = world.config(tmp_path / "other")

        _align(models, home, ["intact"], config=elsewhere)

        assert loaders.loads == (2, 2)
        assert loaders.alive == (1, 1)

    def test_setting_that_defines_a_model_loads_that_model_anew_and_no_other(
        self, loaders: Loaders, home: Path
    ) -> None:
        models = SharedModels()
        _align(models, home, ["intact"])
        settings = world.config(home).dense_registration

        unrelated = world.config(
            home, dense_registration=settings.model_copy(update={"bending_weight": 0.3})
        )
        _align(models, home, ["intact"], config=unrelated)
        assert loaders.loads == (1, 1)

        finer = world.config(
            home,
            dense_registration=settings.model_copy(
                update={"feature_long_side": DenseRegistrationConfig().feature_long_side + 14}
            ),
        )
        _align(models, home, ["intact"], config=finer)
        assert loaders.loads == (1, 2)
        assert loaders.alive == (1, 1)

    def test_memory_does_not_grow_over_ten_runs(self, loaders: Loaders, home: Path) -> None:
        models = SharedModels()

        for run in range(10):
            if run == 5:
                _rewrite(home / "models" / world.SAM_FILE)
            assert _align(models, home, ["intact"]).success
            assert loaders.alive == (1, 1)

        assert loaders.loads == (2, 1)
        del models
        assert loaders.alive == (0, 0)

    def test_load_that_fails_is_tried_again_by_the_next_run(
        self, loaders: Loaders, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        models = SharedModels()

        def broken(weights_path: Path, settings: object) -> Extractor:
            raise RuntimeError("not the weights of this model")

        with monkeypatch.context() as patched:
            patched.setattr(align_module, "load_feature_extractor", broken)
            failed = _align(models, home, ["intact"])

        assert failed.success is False
        assert "feature model of the dense registration could not be loaded" in failed.errors[0]
        assert (models.segmentation.held, models.features.held) == (False, False)
        assert loaders.alive == (0, 0)

        assert _align(models, home, ["intact"]).success
        assert loaders.loads == (2, 1)

    def test_run_that_aligns_no_section_lets_its_models_go(
        self, loaders: Loaders, home: Path
    ) -> None:
        models = SharedModels()
        assert _align(models, home, ["intact"]).success

        failed = _align(models, home, ["blank"])

        assert failed.success is False
        assert (models.segmentation.held, models.features.held) == (False, False)
        assert _align(models, home, ["intact"]).success
        assert loaders.loads == (2, 2)

    def test_run_in_which_one_section_fails_and_another_is_aligned_keeps_its_models(
        self, loaders: Loaders, home: Path
    ) -> None:
        models = SharedModels()

        result = _align(models, home, ["blank", "intact"])

        assert result.success
        assert result.metrics["sections_processed"] == 1
        assert (models.segmentation.held, models.features.held) == (True, True)

    def test_run_that_ends_in_an_error_lets_its_models_go(
        self, loaders: Loaders, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        models = SharedModels()
        assert _align(models, home, ["intact"]).success

        class Fault(RuntimeError):
            pass

        def faulty(self: object, *args: object, **kwargs: object) -> None:
            raise Fault("the backend gave up")

        with monkeypatch.context() as patched:
            patched.setattr(RecordingProgress, "report", faulty)
            with pytest.raises(Fault):
                _align(models, home, ["intact"], RecordingProgress())

        assert (models.segmentation.held, models.features.held) == (False, False)
        assert loaders.alive == (0, 0)
        assert _align(models, home, ["intact"]).success
        assert loaders.loads == (2, 2)

    def test_run_that_fails_before_it_takes_its_models_leaves_those_held(
        self, loaders: Loaders, home: Path, tmp_path: Path
    ) -> None:
        models = SharedModels()
        assert _align(models, home, ["intact"]).success
        (tmp_path / "empty").mkdir()
        step = AlignStep(world.config(home), atlas_provider=world.atlas(), models=models)

        failed = step.run(
            NoProgress(), world.params(tmp_path / "empty", tmp_path / "aligned", ["intact"])
        )

        assert failed.errors == ["No image files found in input directory"]
        assert (models.segmentation.held, models.features.held) == (True, True)
        assert loaders.loads == (1, 1)

    def test_cancelled_run_leaves_its_models_to_the_next(
        self, loaders: Loaders, home: Path
    ) -> None:
        models = SharedModels()

        with pytest.raises(StepCancelled):
            _align(models, home, ["intact", "torn"], RecordingProgress(cancel_at="intact"))
        result = _align(models, home, ["intact", "torn"])

        assert result.metrics["sections_processed"] == 2
        assert loaders.loads == (1, 1)
        assert loaders.alive == (1, 1)


class Estimator(torch.nn.Module):
    """A small stand-in for the estimator, with a dropout layer as the real one has.

    Attributes:
        fail_at: The forward pass, counted from one, that raises; None for none.
        passes: How many forward passes were asked for.
    """

    def __init__(self) -> None:
        super().__init__()
        self.pool = torch.nn.AdaptiveAvgPool2d(4)
        self.dropout = torch.nn.Dropout(0.2)
        self.head = torch.nn.Linear(16, 9)
        self.fail_at: int | None = None
        self.passes = 0

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        self.passes += 1
        if self.passes == self.fail_at:
            raise RuntimeError("the backend gave up")
        return self.head(self.dropout(self.pool(image).flatten(1)))


class TestEstimateStep:
    @pytest.fixture
    def checkpoint(self, tmp_path: Path) -> Path:
        path = tmp_path / "estimator.pt"
        path.write_bytes(b"stand-in for a checkpoint")
        return path

    @pytest.fixture
    def counted(self, monkeypatch: pytest.MonkeyPatch) -> Counted:
        counted = Counted()

        def load_model(model_path: Path, config: object) -> torch.nn.Module:
            torch.manual_seed(0)
            return counted.keep(Estimator().eval())

        monkeypatch.setattr(estimate_module, "load_model", load_model)
        monkeypatch.setattr(predictor, "_get_device", lambda: torch.device("cpu"))
        return counted

    @staticmethod
    def _estimate(
        models: SharedModels,
        images: Path,
        checkpoint: Path,
        out: Path,
        progress: Any = None,
        **settings: Any,
    ) -> Any:
        config = BelljarConfig()
        config = config.model_copy(
            update={"estimation": config.estimation.model_copy(update=settings)}
        )
        return EstimateStep(config, models=models).run(
            progress or NoProgress(),
            EstimateParams(input_dir=images, output_dir=out, model_path=checkpoint),
        )

    @pytest.fixture
    def images(self, tmp_path: Path) -> Path:
        folder = tmp_path / "images"
        folder.mkdir()
        rng = np.random.default_rng(0)
        for index in range(3):
            image = rng.integers(0, 255, (64, 64), dtype=np.uint8)
            assert cv2.imwrite(str(folder / f"section_{index}.png"), image)
        return folder

    def test_two_runs_with_one_holder_load_the_estimator_once_and_estimate_the_same(
        self, counted: Counted, images: Path, checkpoint: Path, tmp_path: Path
    ) -> None:
        models = SharedModels()

        first = self._estimate(models, images, checkpoint, tmp_path / "first")
        second = self._estimate(models, images, checkpoint, tmp_path / "second")

        assert first.success and second.success
        assert counted.loads == 1
        assert models.estimator.held
        assert _alignments(tmp_path / "first") == _alignments(tmp_path / "second")

    def test_checkpoint_written_again_or_another_build_of_the_model_is_loaded_anew(
        self, counted: Counted, images: Path, checkpoint: Path, tmp_path: Path
    ) -> None:
        models = SharedModels()
        self._estimate(models, images, checkpoint, tmp_path / "out")

        self._estimate(models, images, checkpoint, tmp_path / "out", mc_dropout_samples=3)
        assert counted.loads == 1

        _rewrite(checkpoint)
        self._estimate(models, images, checkpoint, tmp_path / "out")
        assert (counted.loads, counted.alive) == (2, 1)

        self._estimate(models, images, checkpoint, tmp_path / "out", orthogonalize_directions=False)
        assert (counted.loads, counted.alive) == (3, 1)

    def test_estimator_is_usable_after_a_cancel_between_two_sections(
        self, counted: Counted, images: Path, checkpoint: Path, tmp_path: Path
    ) -> None:
        models = SharedModels()

        with pytest.raises(StepCancelled):
            self._estimate(
                models,
                images,
                checkpoint,
                tmp_path / "cancelled",
                RecordingProgress(cancel_at="section_0"),
            )
        after = self._estimate(models, images, checkpoint, tmp_path / "after")
        alone = self._estimate(SharedModels(), images, checkpoint, tmp_path / "alone")

        assert after.success and alone.success
        assert counted.loads == 2
        assert after.metrics["sections_estimated"] == 3
        assert _alignments(tmp_path / "after") == _alignments(tmp_path / "alone")

    def test_dropout_is_off_again_after_an_error_inside_the_uncertainty_passes(self) -> None:
        model = Estimator().eval()
        model.fail_at = 2
        config = BelljarConfig().estimation.model_copy(update={"mc_dropout_samples": 4})
        image = np.random.default_rng(0).integers(0, 255, (64, 64), dtype=np.uint8)
        cpu = torch.device("cpu")

        with pytest.raises(RuntimeError, match="the backend gave up"):
            predictor.predict_with_uncertainty(image, model, config, cpu)

        assert model.passes == 2
        assert not model.dropout.training
        assert not model.training
        model.fail_at = None
        first = predictor.predict_slice_position(image, model, config, cpu)
        again = predictor.predict_slice_position(image, model, config, cpu)
        assert first["z_position"] == again["z_position"]

    def test_run_that_estimates_no_section_lets_the_estimator_go(
        self,
        counted: Counted,
        images: Path,
        checkpoint: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        models = SharedModels()
        assert self._estimate(models, images, checkpoint, tmp_path / "out").success

        def faulty(*args: object, **kwargs: object) -> None:
            raise RuntimeError("the backend gave up")

        with monkeypatch.context() as patched:
            patched.setattr(estimate_module, "predict_slice_position", faulty)
            failed = self._estimate(models, images, checkpoint, tmp_path / "out")

        assert failed.errors == ["All estimations failed"]
        assert not models.estimator.held
        assert self._estimate(models, images, checkpoint, tmp_path / "out").success
        assert counted.loads == 2

    def test_run_that_ends_in_an_error_lets_the_estimator_go(
        self,
        counted: Counted,
        images: Path,
        checkpoint: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        models = SharedModels()
        assert self._estimate(models, images, checkpoint, tmp_path / "out").success

        def faulty(*args: object, **kwargs: object) -> None:
            raise OSError("the disk is gone")

        with monkeypatch.context() as patched:
            patched.setattr(estimate_module, "integrate_angles", faulty)
            with pytest.raises(OSError, match="the disk is gone"):
                self._estimate(models, images, checkpoint, tmp_path / "out")

        assert not models.estimator.held
        assert counted.alive == 0


class TestDetectStep:
    @pytest.fixture
    def weights(self, tmp_path: Path) -> Path:
        path = tmp_path / "cells.pt"
        path.write_bytes(b"stand-in for weights")
        return path

    @pytest.fixture
    def images(self, tmp_path: Path) -> Path:
        folder = tmp_path / "images"
        folder.mkdir()
        for index in range(3):
            image = np.full((32, 32), 40 * index, dtype=np.uint8)
            assert cv2.imwrite(str(folder / f"section_{index}.png"), image)
        return folder

    @pytest.fixture
    def counted(self, monkeypatch: pytest.MonkeyPatch) -> Counted:
        counted = Counted()

        def detect(image: Any, model: Model, config: Any, channel_index: int = 0) -> Any:
            assert isinstance(model, Model)
            height, width = image.shape[:2]
            return DetectionResult([[1.0, 2.0, 5.0, 6.0]], [0.9], width, height, channel_index)

        monkeypatch.setattr(
            detect_module, "create_detection_model", lambda path, config: counted.load()
        )
        monkeypatch.setattr(detect_module, "detect_neurons", detect)
        return counted

    @staticmethod
    def _detect(
        models: SharedModels,
        images: Path,
        weights: Path,
        out: Path,
        progress: Any = None,
        **settings: Any,
    ) -> Any:
        config = BelljarConfig()
        config = config.model_copy(
            update={"detection": config.detection.model_copy(update=settings)}
        )
        return DetectStep(config, models=models).run(
            progress or NoProgress(),
            DetectParams(input_dir=images, output_dir=out, model_path=weights),
        )

    def test_two_runs_with_one_holder_load_the_model_once_and_write_the_same(
        self, counted: Counted, images: Path, weights: Path, tmp_path: Path
    ) -> None:
        models = SharedModels()

        first = self._detect(models, images, weights, tmp_path / "first")
        second = self._detect(models, images, weights, tmp_path / "second")

        assert first.success and second.success
        assert counted.loads == 1 and models.detector.held
        assert first.metrics == second.metrics
        for name in ("section_0.json", "section_2.json"):
            written = (tmp_path / "first" / name).read_bytes()
            assert written == (tmp_path / "second" / name).read_bytes()

    def test_weights_written_again_or_another_threshold_is_loaded_anew(
        self, counted: Counted, images: Path, weights: Path, tmp_path: Path
    ) -> None:
        models = SharedModels()
        self._detect(models, images, weights, tmp_path / "out")

        self._detect(models, images, weights, tmp_path / "out", tile_size=256)
        assert counted.loads == 1

        _rewrite(weights)
        self._detect(models, images, weights, tmp_path / "out")
        assert (counted.loads, counted.alive) == (2, 1)

        self._detect(models, images, weights, tmp_path / "out", confidence_threshold=0.9)
        assert (counted.loads, counted.alive) == (3, 1)

    def test_model_is_kept_after_a_cancel_between_two_images(
        self, counted: Counted, images: Path, weights: Path, tmp_path: Path
    ) -> None:
        models = SharedModels()

        with pytest.raises(StepCancelled):
            self._detect(
                models, images, weights, tmp_path / "out", RecordingProgress(cancel_at="section_1")
            )
        after = self._detect(models, images, weights, tmp_path / "out")

        assert after.success and counted.loads == 1

    def test_run_that_detects_in_no_image_lets_the_model_go(
        self,
        counted: Counted,
        images: Path,
        weights: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        models = SharedModels()
        assert self._detect(models, images, weights, tmp_path / "out").success

        def faulty(*args: object, **kwargs: object) -> None:
            raise RuntimeError("the backend gave up")

        with monkeypatch.context() as patched:
            patched.setattr(detect_module, "detect_neurons", faulty)
            failed = self._detect(models, images, weights, tmp_path / "out")

        assert not failed.success and not models.detector.held
        assert self._detect(models, images, weights, tmp_path / "out").success
        assert counted.loads == 2

    def test_run_that_ends_in_an_error_lets_the_model_go(
        self,
        counted: Counted,
        images: Path,
        weights: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        models = SharedModels()
        assert self._detect(models, images, weights, tmp_path / "out").success

        def faulty(folder: Path) -> None:
            raise OSError("the disk is gone")

        monkeypatch.setattr(detect_module, "list_images", faulty)
        with pytest.raises(OSError, match="the disk is gone"):
            self._detect(models, images, weights, tmp_path / "out")

        assert not models.detector.held and counted.alive == 0

    def test_letting_go_of_every_model_lets_go_of_the_detector(
        self, counted: Counted, images: Path, weights: Path, tmp_path: Path
    ) -> None:
        models = SharedModels()
        self._detect(models, images, weights, tmp_path / "out")

        models.release()

        assert not models.detector.held and counted.alive == 0


def _sections(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    """What a run says of its sections, without how long each took."""
    return [
        {key: value for key, value in section.items() if key != "seconds"}
        for section in metrics["per_section"]
    ]


def _alignments(folder: Path) -> Any:
    return json.loads((folder / "estimates.json").read_text())["alignments"]


class TestServer:
    @pytest.fixture
    def client(self, loaders: Loaders, home: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
        monkeypatch.setattr(factory, "create_atlas_provider", lambda config: world.atlas())
        with Client(BelljarServer(world.config(home))) as client:
            yield client

    @staticmethod
    def _run(client: Client, home: Path) -> dict[str, Any]:
        root = home.parent
        answer = client.call(
            "pipeline.align",
            {
                "input_dir": str(root / "sections"),
                "output_dir": str(root / "aligned"),
                "alignments": world.rows(["intact"]),
                "positions_atlas": world.POSITIONS_ATLAS,
            },
        )
        return answer["result"]

    def test_runs_of_one_server_load_each_model_once(
        self, client: Client, loaders: Loaders, home: Path
    ) -> None:
        first = self._run(client, home)
        second = self._run(client, home)

        assert first["success"] and second["success"]
        assert _sections(first["metrics"]) == _sections(second["metrics"])
        assert loaders.loads == (1, 1)

    def test_settings_that_define_no_model_keep_the_models_and_others_let_them_go(
        self, client: Client, loaders: Loaders, home: Path
    ) -> None:
        self._run(client, home)

        client.call("config.set", {"align": {"torch_threads": 2}})
        assert self._run(client, home)["success"]
        assert loaders.loads == (1, 1)

        client.call("config.set", {"dense_registration": {"feature_long_side": 462}})
        assert self._run(client, home)["success"]
        assert loaders.loads == (1, 2)
        assert loaders.alive == (1, 1)
