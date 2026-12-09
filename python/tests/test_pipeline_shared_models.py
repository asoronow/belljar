"""The holder of the models: one load for each key, and what the steps and the server ask of it."""

from __future__ import annotations

import gc
import os
import threading
import weakref
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import torch

from belljar.atlas import factory
from belljar.config import BelljarConfig, DenseRegistrationConfig
from belljar.estimation import predictor
from belljar.pipeline import align as align_module
from belljar.pipeline import estimate as estimate_module
from belljar.pipeline.align import FEATURE_MODEL, SEGMENTATION_MODEL, AlignStep
from belljar.pipeline.estimate import ESTIMATOR_MODEL, EstimateStep
from belljar.pipeline.params import EstimateParams
from belljar.pipeline.progress import NoProgress, StepCancelled
from belljar.pipeline.shared_models import SharedModels, weights_identity
from belljar.server import BelljarServer
from tests import alignment_synthetic as world
from tests import registration_synthetic as synthetic
from tests.progress_recording import RecordingProgress
from tests.server_client import Client

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray


class Model:
    """Stands in for a model; ``device`` is where it says it is."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device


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
    def alive(self) -> int:
        gc.collect()
        return sum(made() is not None for made in self.made)


class TestHolder:
    def test_model_is_loaded_once_for_a_key(self) -> None:
        models, counted = SharedModels(), Counted()

        first = models.model("m", ("weights", "cpu"), counted.load)
        second = models.model("m", ("weights", "cpu"), counted.load)

        assert first is second
        assert counted.loads == 1
        assert models.holds("m")

    def test_another_key_loads_anew_and_lets_the_model_before_go(self) -> None:
        models, counted = SharedModels(), Counted()
        models.model("m", ("weights", "cpu"), counted.load)
        alive_at_the_load: list[int] = []

        def load() -> Model:
            alive_at_the_load.append(counted.alive)
            return counted.load()

        models.model("m", ("weights", "mps"), load)

        assert alive_at_the_load == [0]
        assert (counted.loads, counted.alive) == (2, 1)

    def test_models_of_different_names_are_held_side_by_side(self) -> None:
        models, counted = SharedModels(), Counted()

        one = models.model("one", "key", counted.load)
        other = models.model("other", "key", counted.load)

        assert one is not other
        assert models.model("one", "key", counted.load) is one
        assert (counted.loads, counted.alive) == (2, 2)

    def test_load_that_fails_is_not_held_and_the_next_one_loads(self) -> None:
        models, counted = SharedModels(), Counted()
        models.model("m", "old", counted.load)

        def broken() -> Model:
            raise RuntimeError("not a checkpoint")

        with pytest.raises(RuntimeError, match="not a checkpoint"):
            models.model("m", "new", broken)

        assert not models.holds("m")
        assert counted.alive == 0
        assert models.model("m", "new", counted.load) is models.model("m", "new", counted.load)
        assert counted.loads == 2

    @pytest.mark.parametrize("stopped", [KeyboardInterrupt, StepCancelled])
    def test_load_that_is_stopped_leaves_the_holder_usable(
        self, stopped: type[BaseException]
    ) -> None:
        models, counted = SharedModels(), Counted()

        def stop() -> Model:
            raise stopped

        with pytest.raises(stopped):
            models.model("m", "key", stop)

        assert not models.holds("m")
        assert models.model("m", "key", counted.load) is not None
        assert counted.loads == 1

    def test_memory_does_not_grow_over_ten_runs_that_each_change_the_key(self) -> None:
        models, counted = SharedModels(), Counted()

        for run in range(10):
            models.model("m", ("weights", run // 2), counted.load)
            assert counted.alive == 1

        assert counted.loads == 5

    def test_release_lets_go_of_one_model_or_of_all(self) -> None:
        models, counted = SharedModels(), Counted()
        models.model("one", "key", counted.load)
        models.model("other", "key", counted.load)

        models.release("one")
        assert (models.holds("one"), models.holds("other"), counted.alive) == (False, True, 1)

        models.release()
        models.release("never held")
        assert counted.alive == 0

    @pytest.mark.parametrize(
        ("device", "emptied"), [("cuda", 1), ("cuda:0", 1), ("cpu", 0), ("mps", 0), (None, 0)]
    )
    def test_cuda_memory_is_given_back_only_for_a_model_that_was_on_cuda(
        self, monkeypatch: pytest.MonkeyPatch, device: str | None, emptied: int
    ) -> None:
        calls: list[None] = []
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(None))
        models = SharedModels()
        models.model("m", "old", lambda: Model(device) if device else object())

        models.model("m", "new", lambda: Model("cpu"))

        assert len(calls) == emptied

    def test_device_of_a_module_is_that_of_its_parameters(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[None] = []
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(None))
        models = SharedModels()
        models.model("m", "key", lambda: torch.nn.Linear(2, 2))
        models.model("empty", "key", torch.nn.Identity)

        models.release()

        assert calls == []

    def test_two_threads_that_ask_at_once_load_once(self) -> None:
        models, counted = SharedModels(), Counted()
        loading, go_on = threading.Event(), threading.Event()
        got: list[Model] = []

        def slow() -> Model:
            loading.set()
            assert go_on.wait(10)
            return counted.load()

        def ask() -> None:
            got.append(models.model("m", "key", slow))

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

    def test_file_that_is_not_there_has_an_identity_of_its_own(self, tmp_path: Path) -> None:
        missing = weights_identity(tmp_path / "missing.pth")

        assert (missing.size, missing.modified_ns) == (-1, -1)


class Predictor(synthetic.ScriptedPredictor):
    """The stand-in segmentation model, one object for each load."""


class Extractor:
    """The stand-in feature model, one object for each load."""

    def __call__(self, image: NDArray[np.uint8], *, long_side: int | None = None) -> torch.Tensor:
        return synthetic.derivative_features(image, long_side=long_side)


@dataclass
class Loaders:
    """The loaders of the align step, counting the stand-in models they make."""

    sam: Counted = field(default_factory=Counted)
    dinov2: Counted = field(default_factory=Counted)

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
        lambda weights_path: counted.sam.keep(Predictor([section])),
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
    world.write_slides(tmp_path / "sections", ["intact", "torn"])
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
        labels = (root / "aligned" / "Annotation_intact.npy").read_bytes()
        alone = _align(None, home, ["intact"])

        assert loaders.loads == (2, 2)
        assert _sections(reused.metrics) == _sections(alone.metrics)
        assert (root / "aligned" / "Annotation_intact.npy").read_bytes() == labels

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
            assert _align(models, home, []).success is False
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
        assert (models.holds(SEGMENTATION_MODEL), models.holds(FEATURE_MODEL)) == (True, False)

        assert _align(models, home, ["intact"]).success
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
            model = torch.nn.Sequential(
                torch.nn.AdaptiveAvgPool2d(4),
                torch.nn.Flatten(),
                torch.nn.Dropout(0.2),
                torch.nn.Linear(16, 9),
            )
            return counted.keep(model.eval())

        monkeypatch.setattr(estimate_module, "load_model", load_model)
        monkeypatch.setattr(predictor, "_get_device", lambda: torch.device("cpu"))
        return counted

    @staticmethod
    def _estimate(
        models: SharedModels, images: Path, checkpoint: Path, out: Path, **settings: Any
    ) -> Any:
        config = BelljarConfig()
        config = config.model_copy(
            update={"estimation": config.estimation.model_copy(update=settings)}
        )
        return EstimateStep(config, models=models).run(
            NoProgress(),
            EstimateParams(input_dir=images, output_dir=out, model_path=checkpoint),
        )

    @pytest.fixture
    def images(self, tmp_path: Path) -> Path:
        import cv2

        folder = tmp_path / "images"
        folder.mkdir()
        rng = np.random.default_rng(0)
        for index in range(2):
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
        assert models.holds(ESTIMATOR_MODEL)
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


def _sections(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    """What a run says of its sections, without how long each took."""
    return [
        {key: value for key, value in section.items() if key != "seconds"}
        for section in metrics["per_section"]
    ]


def _alignments(folder: Path) -> Any:
    import json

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
