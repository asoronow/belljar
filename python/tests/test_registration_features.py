"""Feature reduction, and feature extraction with the model library replaced by a stand-in."""

from __future__ import annotations

import logging
import subprocess
import sys
import types
from typing import Any

import numpy as np
import pytest
import torch

from belljar.registration.features import (
    DINOV2_MODEL,
    PATCH_SIZE,
    load_dinov2_extractor,
    reduce_pair,
)

PREFIX_TOKENS = 3
STAND_IN_CHANNELS = 5


class StandInModel:
    """Records how it is used; its tokens are the mean of each patch, once per channel."""

    num_prefix_tokens = PREFIX_TOKENS

    def __init__(self, refuses: tuple[str, ...]) -> None:
        self.refuses = refuses
        self.moves: list[str] = []
        self.in_eval_mode = False
        self.inputs: list[torch.Tensor] = []

    def eval(self) -> StandInModel:
        self.in_eval_mode = True
        return self

    def to(self, device: str) -> StandInModel:
        self.moves.append(str(device))
        if str(device) in self.refuses:
            raise TypeError(f"cannot run on {device}")
        return self

    def forward_features(self, batch: torch.Tensor) -> torch.Tensor:
        assert not torch.is_grad_enabled()
        self.inputs.append(batch)
        patches = torch.nn.functional.avg_pool2d(batch[:, :1], PATCH_SIZE)
        tokens = patches.flatten(2).transpose(1, 2).repeat(1, 1, STAND_IN_CHANNELS)
        prefix = torch.full((1, PREFIX_TOKENS, STAND_IN_CHANNELS), 1e6)
        return torch.cat([prefix, tokens], dim=1)


class StandInLibrary:
    """Stands in for the model library; records the models it creates and their arguments."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.refuses: tuple[str, ...] = ()

    def create_model(self, name: str, **arguments: Any) -> StandInModel:
        model = StandInModel(self.refuses)
        self.calls.append({"name": name, "model": model, **arguments})
        return model

    @property
    def model(self) -> StandInModel:
        assert len(self.calls) == 1
        return self.calls[0]["model"]


@pytest.fixture
def library(monkeypatch: pytest.MonkeyPatch) -> StandInLibrary:
    stand_in = StandInLibrary()
    module = types.ModuleType("timm")
    vars(module).update(create_model=stand_in.create_model)
    monkeypatch.setitem(sys.modules, "timm", module)
    return stand_in


def _accelerators(monkeypatch: pytest.MonkeyPatch, *, mps: bool, cuda: bool) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)


def _random_pair(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    mixing = torch.randn(40, 40, generator=generator)
    first = torch.einsum("dc,nchw->ndhw", mixing, torch.randn(1, 40, 9, 7, generator=generator))
    second = torch.einsum("dc,nchw->ndhw", mixing, torch.randn(1, 40, 6, 8, generator=generator))
    return first, second


def _line_of_tokens(axis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Two feature maps whose tokens lie along one axis, at known positions on it."""
    along_first = torch.tensor([-3.0, -1.0, 2.0, 4.0])
    along_second = torch.tensor([-2.0, 1.0, 3.0, -4.0])
    first = (along_first[None, :] * axis[:, None]).reshape(1, 3, 2, 2)
    second = (along_second[None, :] * axis[:, None]).reshape(1, 3, 2, 2)
    return first, second


def test_importing_the_module_does_not_import_torch_or_the_model_library() -> None:
    check = (
        "import sys, belljar.registration.features; "
        "assert 'timm' not in sys.modules; "
        "assert 'torch' not in sys.modules"
    )

    subprocess.run([sys.executable, "-c", check], check=True)


def test_model_is_created_pretrained_for_images_of_any_size(
    monkeypatch: pytest.MonkeyPatch, library: StandInLibrary
) -> None:
    _accelerators(monkeypatch, mps=False, cuda=False)

    load_dinov2_extractor()

    assert len(library.calls) == 1
    call = library.calls[0]
    assert call["name"] == DINOV2_MODEL == "vit_small_patch14_dinov2.lvd142m"
    assert call["pretrained"] is True
    assert call["dynamic_img_size"] is True
    assert call["num_classes"] == 0
    assert call["model"].in_eval_mode


@pytest.mark.parametrize(
    ("mps", "cuda", "expected"),
    [(True, True, "mps"), (False, True, "cuda"), (False, False, "cpu")],
)
def test_apple_gpu_is_preferred_then_cuda_then_cpu(
    monkeypatch: pytest.MonkeyPatch,
    library: StandInLibrary,
    mps: bool,
    cuda: bool,
    expected: str,
) -> None:
    _accelerators(monkeypatch, mps=mps, cuda=cuda)

    load_dinov2_extractor()

    assert library.model.moves == [expected]


def test_model_the_accelerator_refuses_runs_on_the_cpu_with_a_warning(
    monkeypatch: pytest.MonkeyPatch,
    library: StandInLibrary,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _accelerators(monkeypatch, mps=True, cuda=False)
    library.refuses = ("mps",)

    with caplog.at_level(logging.WARNING, logger="belljar.registration.features"):
        extractor = load_dinov2_extractor(long_side=28)

    assert library.model.moves == ["mps", "cpu"]
    assert [record.levelname for record in caplog.records] == ["WARNING"]
    assert caplog.records[0].getMessage() == (
        "DINOv2 could not be moved to mps (TypeError: cannot run on mps); running it on the CPU"
    )
    assert extractor(np.zeros((28, 28), np.uint8)).device.type == "cpu"


def test_accepted_accelerator_logs_nothing(
    monkeypatch: pytest.MonkeyPatch,
    library: StandInLibrary,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _accelerators(monkeypatch, mps=False, cuda=False)

    with caplog.at_level(logging.WARNING, logger="belljar.registration.features"):
        load_dinov2_extractor()

    assert not caplog.records


def test_explicit_device_is_used_without_a_fallback(
    monkeypatch: pytest.MonkeyPatch, library: StandInLibrary
) -> None:
    _accelerators(monkeypatch, mps=True, cuda=True)
    library.refuses = ("cuda",)

    load_dinov2_extractor(device="cpu")
    assert library.model.moves == ["cpu"]
    with pytest.raises(TypeError, match="cannot run on cuda"):
        load_dinov2_extractor(device="cuda")


def test_image_is_scaled_to_whole_patches_with_the_long_side_as_asked(
    library: StandInLibrary,
) -> None:
    extractor = load_dinov2_extractor(device="cpu", long_side=140)

    features = extractor(np.zeros((300, 200), np.uint8))

    batch = library.model.inputs[0]
    # 200 * 140 / 300 = 93.3, which is 6.67 patches and rounds to 7.
    assert batch.shape == (1, 3, 140, 7 * PATCH_SIZE)
    assert features.shape == (1, STAND_IN_CHANNELS, 10, 7)
    assert features.dtype == torch.float32


def test_long_side_asked_for_in_a_call_holds_for_that_call_alone(
    library: StandInLibrary,
) -> None:
    extractor = load_dinov2_extractor(device="cpu", long_side=140)
    image = np.zeros((300, 200), np.uint8)

    magnified = extractor(image, long_side=280)
    as_loaded = extractor(image)

    # 200 * 280 / 300 = 186.7, which is 13.33 patches and rounds to 13.
    assert library.model.inputs[0].shape == (1, 3, 280, 13 * PATCH_SIZE)
    assert magnified.shape == (1, STAND_IN_CHANNELS, 20, 13)
    assert library.model.inputs[1].shape == (1, 3, 140, 7 * PATCH_SIZE)
    assert as_loaded.shape == (1, STAND_IN_CHANNELS, 10, 7)


def test_grey_image_is_repeated_over_three_channels_and_normalised_as_imagenet(
    library: StandInLibrary,
) -> None:
    extractor = load_dinov2_extractor(device="cpu", long_side=2 * PATCH_SIZE)
    image = np.full((2 * PATCH_SIZE, 2 * PATCH_SIZE), 255, np.uint8)
    image[:, :PATCH_SIZE] = 0

    extractor(image)

    batch = library.model.inputs[0]
    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])
    torch.testing.assert_close(batch[0, :, 0, 0], (0 - mean) / std)
    torch.testing.assert_close(batch[0, :, 0, -1], (1 - mean) / std)


def test_tokens_come_back_as_a_map_without_the_prefix_tokens(
    library: StandInLibrary,
) -> None:
    extractor = load_dinov2_extractor(device="cpu", long_side=3 * PATCH_SIZE)
    image = np.zeros((2 * PATCH_SIZE, 3 * PATCH_SIZE), np.uint8)
    image[PATCH_SIZE:, 2 * PATCH_SIZE :] = 255

    features = extractor(image)

    assert features.shape == (1, STAND_IN_CHANNELS, 2, 3)
    assert features.max() < 1e5
    brightest = features[0, 0].flatten().argmax().item()
    assert divmod(brightest, 3) == (1, 2)


@pytest.mark.parametrize(
    "image",
    [np.zeros((20, 20, 3), np.uint8), np.zeros((20, 20), np.float32)],
    ids=["colour", "float"],
)
def test_extractor_takes_only_8_bit_grey_images(library: StandInLibrary, image: np.ndarray) -> None:
    extractor = load_dinov2_extractor(device="cpu")

    with pytest.raises(ValueError, match="8-bit grayscale"):
        extractor(image)


@pytest.mark.parametrize("shape", [(0, 20), (20, 0)], ids=["no rows", "no columns"])
def test_image_without_pixels_is_refused(library: StandInLibrary, shape: tuple[int, int]) -> None:
    extractor = load_dinov2_extractor(device="cpu")

    with pytest.raises(ValueError, match="image without pixels"):
        extractor(np.zeros(shape, np.uint8))
    assert not library.model.inputs


def test_reduced_features_are_unit_vectors_with_the_asked_number_of_components() -> None:
    first, second = _random_pair()

    reduced_first, reduced_second = reduce_pair(first, second, components=24)

    assert reduced_first.shape == (1, 24, 9, 7)
    assert reduced_second.shape == (1, 24, 6, 8)
    assert reduced_first.dtype == torch.float32
    torch.testing.assert_close(reduced_first.norm(dim=1), torch.ones(1, 9, 7))
    torch.testing.assert_close(reduced_second.norm(dim=1), torch.ones(1, 6, 8))


def test_reduction_is_bit_identical_between_calls() -> None:
    first, second = _random_pair()

    one = reduce_pair(first, second)
    two = reduce_pair(first.clone(), second.clone())

    assert torch.equal(one[0], two[0])
    assert torch.equal(one[1], two[1])


def test_reduction_keeps_the_directions_that_vary_most() -> None:
    generator = torch.Generator().manual_seed(1)
    strong = torch.randn(1, 2, 8, 8, generator=generator) * 10
    weak = torch.randn(1, 3, 8, 8, generator=generator) * 0.01
    first = torch.cat([weak[:, :1], strong[:, :1], weak[:, 1:2], strong[:, 1:], weak[:, 2:]], 1)

    reduced, _ = reduce_pair(first, first.flip(2), components=2)

    centred = strong - strong.mean(dim=(2, 3), keepdim=True)
    direction = torch.nn.functional.normalize(centred, dim=1)
    agreement = torch.linalg.lstsq(reduced[0].flatten(1).T, direction[0].flatten(1).T).solution
    torch.testing.assert_close(agreement @ agreement.T, torch.eye(2), atol=1e-3, rtol=0)


@pytest.mark.parametrize(
    "axis",
    [(0.9, 0.3, 0.1), (-0.9, 0.3, 0.1), (0.3, 0.9, 0.1), (0.3, -0.9, 0.1), (-0.1, -0.3, 0.9)],
)
def test_component_points_the_way_of_its_largest_loading(axis: tuple[float, ...]) -> None:
    first, second = _line_of_tokens(torch.tensor(axis))

    reduced_first, reduced_second = reduce_pair(first, second, components=1)

    # A token whose value in the channel with the largest loading lies above the mean of all
    # tokens is on the positive side of the component, whichever way the decomposition
    # happened to return it.
    heaviest = int(torch.tensor(axis).abs().argmax())
    channel = torch.cat([first[0, heaviest].flatten(), second[0, heaviest].flatten()])
    above_mean = torch.where(channel > channel.mean(), 1.0, -1.0)
    reduced = torch.cat([reduced_first.flatten(), reduced_second.flatten()])
    torch.testing.assert_close(reduced, above_mean)


def test_more_components_than_channels_are_refused() -> None:
    first, second = _random_pair()

    with pytest.raises(ValueError, match="41 components .* 40 channels"):
        reduce_pair(first, second, components=41)


def test_feature_maps_with_different_channel_counts_are_refused() -> None:
    first, second = _random_pair()

    with pytest.raises(ValueError, match="same number of channels"):
        reduce_pair(first, second[:, :30])
