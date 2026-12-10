"""Synthetic structure map and cortex image shared by the evaluation tests."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from belljar.io.label_files import LabelDescription, encode_label_file

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

ROOT = 997
ISOCORTEX = 315
SOMATOSENSORY = 322
VISUAL = 385
MOTOR = 500

SS_L1, SS_L23, SS_L4, SS_L5, SS_L6A, SS_L6B = 793, 346, 865, 921, 686, 719
VIS_L1, VIS_L2, VIS_L3, VIS_L4, VIS_L5, VIS_L6 = 593, 821, 822, 721, 778, 33
MOTOR_L1, MOTOR_L23, MOTOR_L5, MOTOR_L6A = 320, 943, 648, 844

HIPPOCAMPAL_FORMATION = 1089
DENTATE_GYRUS = 726
DENTATE_GRANULE = 632
DENTATE_MOLECULAR = 10703
AMMONS_HORN = 375
CA1 = 382
ENTORHINAL_L1, ENTORHINAL_L2 = 1121, 20

THALAMUS, HYPOTHALAMUS, MIDBRAIN, STRIATUM, CAUDOPUTAMEN = 549, 1097, 313, 477, 672
FIBER_TRACTS, CORPUS_CALLOSUM = 1009, 776
VENTRICLES, LATERAL_VENTRICLE = 73, 81

_GREY = f"{ROOT}/8"
_CORTEX = f"{_GREY}/567/688/695/{ISOCORTEX}"
_HPF = f"{_GREY}/567/688/695/{HIPPOCAMPAL_FORMATION}"


def synthetic_structure_map() -> dict[int, dict[str, Any]]:
    """A cut-down mouse ontology with every kind of structure the groups look for."""
    entries: list[tuple[int, str, str]] = [
        (ROOT, "root", str(ROOT)),
        (8, "Basic cell groups and regions", _GREY),
        (ISOCORTEX, "Isocortex", _CORTEX),
        (SOMATOSENSORY, "Primary somatosensory area", f"{_CORTEX}/453/{SOMATOSENSORY}"),
        (VISUAL, "Primary visual area", f"{_CORTEX}/669/{VISUAL}"),
        (MOTOR, "Somatomotor areas", f"{_CORTEX}/{MOTOR}"),
        (HIPPOCAMPAL_FORMATION, "Hippocampal formation", _HPF),
        (DENTATE_GYRUS, "Dentate gyrus", f"{_HPF}/1080/{DENTATE_GYRUS}"),
        (AMMONS_HORN, "Ammon's horn", f"{_HPF}/1080/{AMMONS_HORN}"),
        (CA1, "Field CA1", f"{_HPF}/1080/{AMMONS_HORN}/{CA1}"),
        (THALAMUS, "Thalamus", f"{_GREY}/343/1129/{THALAMUS}"),
        (HYPOTHALAMUS, "Hypothalamus", f"{_GREY}/343/1129/{HYPOTHALAMUS}"),
        (MIDBRAIN, "Midbrain", f"{_GREY}/343/{MIDBRAIN}"),
        (STRIATUM, "Striatum", f"{_GREY}/567/623/{STRIATUM}"),
        (CAUDOPUTAMEN, "Caudoputamen", f"{_GREY}/567/623/{STRIATUM}/485/{CAUDOPUTAMEN}"),
        (FIBER_TRACTS, "fiber tracts", f"{ROOT}/{FIBER_TRACTS}"),
        (CORPUS_CALLOSUM, "corpus callosum", f"{ROOT}/{FIBER_TRACTS}/983/{CORPUS_CALLOSUM}"),
        (VENTRICLES, "ventricular systems", f"{ROOT}/{VENTRICLES}"),
        (LATERAL_VENTRICLE, "lateral ventricle", f"{ROOT}/{VENTRICLES}/{LATERAL_VENTRICLE}"),
    ]
    layered = [
        (
            SOMATOSENSORY,
            "Primary somatosensory area",
            f"{_CORTEX}/453/{SOMATOSENSORY}",
            [
                (SS_L1, "layer 1"),
                (SS_L23, "layer 2/3"),
                (SS_L4, "layer 4"),
                (SS_L5, "layer 5"),
                (SS_L6A, "layer 6a"),
                (SS_L6B, "layer 6b"),
            ],
        ),
        (
            VISUAL,
            "Primary visual area",
            f"{_CORTEX}/669/{VISUAL}",
            [
                (VIS_L1, "layer 1"),
                (VIS_L2, "layer 2"),
                (VIS_L3, "layer 3"),
                (VIS_L4, "layer 4"),
                (VIS_L5, "layer 5"),
                (VIS_L6, "layer 6"),
            ],
        ),
        (
            MOTOR,
            "Somatomotor areas",
            f"{_CORTEX}/{MOTOR}",
            [
                (MOTOR_L1, "Layer 1"),
                (MOTOR_L23, "Layer 2/3"),
                (MOTOR_L5, "Layer 5"),
                (MOTOR_L6A, "Layer 6a"),
            ],
        ),
        (
            DENTATE_GYRUS,
            "Dentate gyrus",
            f"{_HPF}/1080/{DENTATE_GYRUS}",
            [
                (DENTATE_GRANULE, "granule cell layer"),
                (DENTATE_MOLECULAR, "molecular layer"),
            ],
        ),
        (
            HIPPOCAMPAL_FORMATION,
            "Entorhinal area, lateral part",
            f"{_HPF}/822/918",
            [
                (ENTORHINAL_L1, "layer 1"),
                (ENTORHINAL_L2, "layer 2"),
            ],
        ),
    ]
    for _parent, parent_name, parent_path, children in layered:
        for child_id, suffix in children:
            entries.append((child_id, f"{parent_name}, {suffix}", f"{parent_path}/{child_id}"))
    structure_map: dict[int, dict[str, Any]] = {
        structure_id: {"name": name, "acronym": name[:3], "id_path": id_path}
        for structure_id, name, id_path in entries
    }
    structure_map[0] = {"name": "Lost in Warp", "acronym": "LIW", "id_path": "0"}
    return structure_map


@dataclass(frozen=True)
class Band:
    """One horizontal band of the synthetic cortex: rows ``top`` to ``bottom`` exclusive."""

    label: int
    top: int
    bottom: int
    brightness: int


WIDTH = 240
HEIGHT = 300
PIA_ROW = 20
WHITE_MATTER_ROW = 180
CORTEX_THICKNESS = WHITE_MATTER_ROW - PIA_ROW

# Bright means more cell bodies: layer 1 is sparse, layer 4 is the dense band.
BANDS: tuple[Band, ...] = (
    Band(SS_L1, 20, 40, 60),
    Band(SS_L23, 40, 80, 150),
    Band(SS_L4, 80, 100, 220),
    Band(SS_L5, 100, 140, 120),
    Band(SS_L6A, 140, 180, 130),
    Band(CORPUS_CALLOSUM, 180, 200, 40),
    Band(CAUDOPUTAMEN, 200, 300, 100),
)
BACKGROUND_BRIGHTNESS = 5
GRANULE_BRIGHTNESS = 250
GRANULE_BOX = (slice(230, 270), slice(60, 180))


def cortex_tissue() -> np.ndarray:
    """An 8-bit image of horizontal cortical bands above a bright granule-layer patch."""
    tissue = np.full((HEIGHT, WIDTH), BACKGROUND_BRIGHTNESS, dtype=np.uint8)
    for band in BANDS:
        tissue[band.top : band.bottom] = band.brightness
    tissue[GRANULE_BOX] = GRANULE_BRIGHTNESS
    return tissue


def cortex_labels(shift: int = 0) -> np.ndarray:
    """Labels for :func:`cortex_tissue`, moved ``shift`` rows deeper (negative: shallower).

    The whole label image moves, so the labelled pia and white matter move with the layers.
    """
    labels = np.zeros((HEIGHT, WIDTH), dtype=np.uint32)
    for band in BANDS:
        labels[band.top : band.bottom] = band.label
    labels[GRANULE_BOX] = DENTATE_GRANULE
    if shift == 0:
        return labels
    shifted = np.zeros_like(labels)
    if shift > 0:
        shifted[shift:] = labels[:-shift]
    else:
        shifted[:shift] = labels[-shift:]
        shifted[shift:] = CAUDOPUTAMEN
    return shifted


def cortex_tissue_mask() -> np.ndarray:
    """The tissue of :func:`cortex_tissue`: everything from the pia down."""
    mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
    mask[PIA_ROW:] = True
    return mask


def write_labels(folder: Path, shifts: Mapping[str, int], *, pickled: bool = False) -> Path:
    """Write an align run without reports: per section, the cortex labels moved by its shift.

    Args:
        folder: Directory to write into; made when it is not there.
        shifts: Section name -> rows its labels lie too deep.
        pickled: Write ``Annotation_<section>.pkl`` as the desktop app does,
            in place of the ``.tif`` of the align step.

    Returns:
        The folder.
    """
    folder.mkdir(parents=True, exist_ok=True)
    for name, shift in shifts.items():
        if pickled:
            with open(folder / f"Annotation_{name}.pkl", "wb") as file:
                pickle.dump(cortex_labels(shift), file)
        else:
            write_label_file(folder / f"Annotation_{name}.tif", cortex_labels(shift))
    return folder


def write_label_file(path: Path, labels: np.ndarray) -> None:
    """Write labels as the align step does."""
    height, width = labels.shape
    described = LabelDescription("synthetic_atlas", None, width, height, "W")
    path.write_bytes(encode_label_file(labels, described))


def write_images(folder: Path, names: Iterable[str]) -> Path:
    """Write :func:`cortex_tissue` as ``<name>.png`` for every name; return the folder."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        assert cv2.imwrite(str(folder / f"{name}.png"), cortex_tissue())
    return folder


def write_hand_labels(folder: Path, names: Iterable[str]) -> Path:
    """Write the unmoved cortex labels as ``<name>.npy`` for every name; return the folder."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        np.save(folder / f"{name}.npy", cortex_labels())
    return folder


# Ids the structure groups look structures up by. A real atlas keeps these small while
# giving many leaf structures ids in the hundreds of millions.
GROUP_ROOT_IDS = frozenset(
    {
        0,
        ISOCORTEX,
        SOMATOSENSORY,
        VISUAL,
        HIPPOCAMPAL_FORMATION,
        DENTATE_GYRUS,
        AMMONS_HORN,
        THALAMUS,
        HYPOTHALAMUS,
        MIDBRAIN,
        STRIATUM,
        FIBER_TRACTS,
        VENTRICLES,
    }
)
LARGE_ID_OFFSET = 600_000_000


def _large(structure_id: int) -> int:
    return structure_id if structure_id in GROUP_ROOT_IDS else structure_id + LARGE_ID_OFFSET


def large_id_structure_map() -> dict[int, dict[str, Any]]:
    """The synthetic ontology with every id but the group roots moved above 2**24."""
    return {
        _large(structure_id): {
            **entry,
            "id_path": "/".join(str(_large(int(part))) for part in entry["id_path"].split("/")),
        }
        for structure_id, entry in synthetic_structure_map().items()
    }


def large_id_labels(labels: np.ndarray) -> np.ndarray:
    """A label image re-keyed to match :func:`large_id_structure_map`."""
    moved = labels.astype(np.uint32)
    moved[(labels > 0) & ~np.isin(labels, list(GROUP_ROOT_IDS))] += LARGE_ID_OFFSET
    return moved
