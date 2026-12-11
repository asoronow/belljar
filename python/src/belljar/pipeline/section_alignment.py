"""One section through the align step: prepared, registered, measured and written out.

    tissue    The image is read as it is stored, its polarity is decided, and
              it is reduced to 8-bit grayscale with bright tissue.
    slice     The atlas is cut along the plane the alignment states.
    register  By the registrar of the run: the dense registration, or the
              classical one when the weights of the dense one could not be
              had.
    measure   The label-free measures of the labels on the prepared tissue,
              and from them whether the section wants looking at. They are
              taken inside a tissue mask thresholded from the image, which
              keeps every piece of tissue, and never inside a mask the
              registration made: where the registration missed a piece, its
              own mask misses it too, and the two would agree that nothing
              is wrong.
    write     The files below, each named by its section.

The files of a section are all there and all of one run, or none is there.
Whatever an earlier run left of a section is removed before the section is
aligned. Each file is then written under its name followed by ``.part`` and
moved into place once all are written, the labels last, so that labels in
the output directory mean the rest of the section is beside them. A section
that fails at any point leaves no file behind.

Files
-----
``Annotation_<section>.tif``
    The labels: one atlas structure id per pixel of the image, uint32, as a
    tiled and compressed TIFF that names its atlas, the size of the image,
    the hemisphere and, when it was given, the size of a pixel. A second
    image in it holds the side of the atlas each pixel maps to.
    :mod:`belljar.io.label_files` describes it. A version of this package
    that wrote ``Annotation_<section>.npy`` in its place left a bare array
    of the same ids; such a file is removed once the files of its section
    are written whole again, and not before.
``Atlas_<section>.png``
    The atlas reference slice laid on the image as the labels were: for the
    dense registration through its final map, so that the two match pixel
    for pixel.
``Label_<section>.png``
    The labels in the colours of the atlas.
``Composite_<section>.png``
    The image as it is stored, in grey, with the coloured labels laid over
    it: a brightfield section keeps its dark tissue on a bright slide.
``Masks_<section>.npz``
    Boolean images on the grid of the image: ``outline``, the section as it
    was found on the slide; ``tissue``, its solid tissue; ``gaps``, its tears
    and holes. With ``cut``, on the grid of the atlas slice, when the atlas
    was cut. Written for the dense registration only.
``Report_<section>.json``
    What was done to the section and how it came out, as strict JSON.

Report
------
A report is one JSON object. A value that could not be computed is null, and
no number is NaN or infinite. Keys may be added; ``schema`` is raised when
one changes its meaning or goes away.

``schema``
    Version of this layout, ``REPORT_SCHEMA``: 2. A report of version 1 has
    no ``measures_mask``, and the ``measures`` and ``check_position`` of a
    section the dense registration aligned were taken inside the tissue the
    registration itself found.
``section``
    Name of the section.
``belljar_version``
    Version of the package that wrote the report.
``seconds``
    Time the section took, from reading its image until its files were ready
    to be written, to the millisecond.
``method``
    ``name`` is ``"dense"`` or ``"classical"``. ``fallback_reason`` says why
    the classical registration ran in place of the dense one, and is null
    when the dense one ran.
``slice``
    The alignment the atlas slice was cut by: ``ap_position``, ``x_angle``,
    ``y_angle``, ``z_angle``, ``tilt_model``, ``hemisphere`` and ``region``.
    ``positions_atlas`` is the atlas of the run as the position counts it:
    its ``name``, the number of its ``planes``, and the ``first_plane`` and
    the ``last_plane`` of its brain.
    ``converted_from`` is null when the position was stated in planes of the
    atlas the section was aligned to, or of one whose brain lies between the
    same planes. Otherwise it holds the ``atlas`` the position was stated in,
    the number of its ``planes``, the ``first_plane`` and the ``last_plane``
    of its brain and the ``ap_position`` stated, and the ``ap_position`` of
    the slice is that position at the same share of the way through the brain
    of the atlas of the run, as
    :meth:`belljar.types.PositionAtlas.plane_in` gives it.
``polarity``
    The polarity the image was read in and what decided it, as
    :meth:`belljar.imaging.polarity.PolarityDecision.to_dict` gives it.
``alignment``
    What the dense registration measured and decided, as
    :meth:`belljar.registration.section.AlignmentReport.to_dict` gives it;
    null for the classical registration. Its ``polished_before_choice`` says
    when the registrations of a cut section were compared. True: they were
    compared after their polish, and ``fit_first``, ``fit_cut``,
    ``fit_cut_refit``, ``explained_cut`` and ``explained_cut_refit`` are of
    polished registrations. False: they were compared before their polish,
    or the polish is off, and those five measures are of registrations
    without a polish. Null: the atlas was not cut.
``classical``
    ``mutual_information`` and ``normalized_cross_correlation`` of the
    classical registration; null for the dense one.
``measures``
    The label-free measures of the final labels, as
    :meth:`belljar.evaluation.measures.SectionMeasures.to_dict` gives them.
    They are taken on the prepared tissue inside the mask ``measures_mask``
    names, for either registration. ``coverage`` is therefore the share of
    all the tissue on the image that carries a label, where
    ``tissue_coverage`` under ``alignment`` is the share of the tissue the
    registration found: a section of which a piece was missed has a high
    ``tissue_coverage`` and a low ``coverage``.
``measures_mask``
    Name of the tissue mask the measures were taken inside:
    ``"tissue_reference_mask"``, the mask
    :func:`belljar.evaluation.measures.tissue_reference_mask` thresholds
    from the prepared tissue.
``check_folding``
    Whether the registration, or the map the labels came through, folds on
    more of the section than passes unremarked. Null for the classical
    registration, whose folding is not measured.
``check_position``
    Whether the labels may sit in the wrong place: the layer 4 label lies at
    either end of the depth range its offset is searched over, the labelled
    area and the tissue overlap with a Dice under ``MIN_OUTLINE_DICE``, or
    the position was converted from another atlas, which no measure of the
    section confirms.
``atlas``
    ``name`` and ``reference`` of the atlas, its ``version`` as its
    distributor states it (null for an atlas that states none), the
    ``age_range`` of the settings that selected it (``"adult"`` when the
    atlas was named), its ``files`` (``name``,
    ``file_name`` and ``sha256`` of each, none for an atlas that is not kept
    as registered files), and ``missing_structure_groups``, the structure
    groups the atlas has no structure for: the measures that read one of
    them are null.
``weights``
    ``name``, ``file_name`` and ``sha256`` of each weight file the
    registration ran on; none for the classical registration.
``torch_threads``
    Number of threads torch computed on while the section was aligned. The
    last bits of every fit depend on it, so two runs agree to the pixel only
    on the same number.
"""

from __future__ import annotations

import io
import json
import os
import time
from dataclasses import asdict, dataclass, replace
from enum import Enum
from pathlib import PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Any, Protocol

import cv2
import numpy as np
import torch

import belljar
from belljar.atlas.section_slice import slice_for_alignment
from belljar.atlas.structures import colorize_annotation
from belljar.evaluation.measures import (
    LAYER4_SHIFTS_PERCENT,
    section_measures,
    tissue_reference_mask,
)
from belljar.imaging.polarity import decide, load_image, to_bright_tissue, to_grey_uint8
from belljar.io.atomic import part_path
from belljar.io.label_files import LABEL_FILE_EXTENSION, LabelDescription, encode_label_file
from belljar.io.strict_json import strict
from belljar.registration.classical import register_to_atlas
from belljar.registration.labels import sample_labels
from belljar.registration.refine import label_refiner, sample_image
from belljar.registration.section import align_section

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from numpy.typing import NDArray

    from belljar.atlas.section_slice import AtlasSlice
    from belljar.atlas.source import AtlasSource
    from belljar.config import BelljarConfig, RegistrationConfig
    from belljar.evaluation.measures import SectionMeasures
    from belljar.evaluation.structures import StructureGroups
    from belljar.imaging.polarity import Polarity, PolarityDecision
    from belljar.io.verified_files import RegisteredFile
    from belljar.registration.features import FeatureExtractor
    from belljar.registration.section import SectionAlignment
    from belljar.registration.section_mask import PointPromptPredictor
    from belljar.types import PositionAtlas, RegistrationMetrics, SliceAlignment

    BoolImage = NDArray[np.bool_]
    GreyImage = NDArray[np.uint8]

__all__ = [
    "MEASURES_MASK",
    "MIN_OUTLINE_DICE",
    "REPORT_SCHEMA",
    "AlignedSection",
    "ClassicalRegistrar",
    "ConvertedPosition",
    "DenseRegistrar",
    "Method",
    "PreparedTissue",
    "Registered",
    "Registrar",
    "SectionAligner",
    "SectionFiles",
    "check_warning",
    "checked_section_name",
    "position_wants_checking",
    "prepare_tissue",
    "section_summary",
]

REPORT_SCHEMA = 2
MIN_OUTLINE_DICE = 0.9
MEASURES_MASK = "tissue_reference_mask"

_TISSUE_WEIGHT = 0.8
_LABEL_WEIGHT = 0.2

_LABELS = "Annotation"
# Kind and extension of every file of a section, in the order they are moved into place.
_FILE_KINDS = {
    "Atlas": "png",
    "Label": "png",
    "Composite": "png",
    "Masks": "npz",
    "Report": "json",
    _LABELS: LABEL_FILE_EXTENSION,
}
# The extension the labels of a section had before they were a TIFF.
_EARLIER_LABELS = "npy"


class Method(str, Enum):
    """The registration a section's labels came from."""

    DENSE = "dense"
    CLASSICAL = "classical"


@dataclass(frozen=True, eq=False)
class PreparedTissue:
    """A section image as the registration takes it.

    Attributes:
        image: 8-bit grayscale, bright where there is tissue.
        as_stored: The image in 8-bit grayscale as its file shows it: dark
            tissue on a bright slide for a brightfield image. The same as
            ``image`` for a fluorescence image.
        polarity: The polarity the image was read in, with what decided it.
    """

    image: GreyImage
    as_stored: GreyImage
    polarity: PolarityDecision


@dataclass(frozen=True, eq=False)
class Registered:
    """A section registered to its atlas slice, by either method.

    Attributes:
        labels: Atlas labels on the grid of the section image.
        atlas_on_section: The atlas reference slice on the same grid.
        sides: The side of the atlas each pixel of the section maps to, as
            :mod:`belljar.io.label_files` names the sides.
        dense: The outcome of the dense registration; None for the classical
            one.
        classical: The quality measures of the classical registration; None
            for the dense one.
    """

    labels: NDArray[np.uint32]
    atlas_on_section: GreyImage
    sides: NDArray[np.uint8]
    dense: SectionAlignment | None = None
    classical: RegistrationMetrics | None = None


class Registrar(Protocol):
    """Registers the sections of one run to their atlas slices."""

    @property
    def method(self) -> Method:
        """The registration it runs."""
        ...

    @property
    def fallback_reason(self) -> str | None:
        """Why it runs in place of the dense registration; None for the dense one itself."""
        ...

    @property
    def weights(self) -> Sequence[RegisteredFile]:
        """The weight files it runs on."""
        ...

    def register(self, tissue: GreyImage, atlas_slice: AtlasSlice) -> Registered:
        """Carry the labels of an atlas slice onto a section image.

        Args:
            tissue: 8-bit grayscale section image, bright where there is
                tissue.
            atlas_slice: The atlas along the plane of the section.
        """
        ...


class DenseRegistrar:
    """The dense registration, with its models and its refinement set up once."""

    method = Method.DENSE
    fallback_reason = None

    def __init__(
        self,
        predictor: PointPromptPredictor,
        extractor: FeatureExtractor,
        groups: StructureGroups,
        config: BelljarConfig,
        weights: Sequence[RegisteredFile] = (),
    ) -> None:
        """Set the registration up.

        Args:
            predictor: Segmentation model that finds the section on its slide.
            extractor: Feature extractor of the registration and of its
                refinement.
            groups: Structure id groups of the atlas the sections are
                registered to.
            config: Application settings; ``dense_registration``,
                ``atlas_cut`` and ``refinement`` are read here.
            weights: The weight files the two models were loaded from.
        """
        self.weights = tuple(weights)
        self._predictor = predictor
        self._extractor = extractor
        self._ventricle_ids = groups.ventricles
        self._settings = config.dense_registration
        self._cut_settings = config.atlas_cut
        self._refine = label_refiner(extractor, groups, config.refinement)

    def register(self, tissue: GreyImage, atlas_slice: AtlasSlice) -> Registered:
        """Align the section and lay the atlas slice on it through the final map.

        Raises:
            SectionNotFoundError: If no section is found on the image.
            ValueError: If the alignment refuses its inputs.
        """
        alignment = align_section(
            tissue,
            atlas_slice.reference,
            atlas_slice.labels,
            atlas_pixel_um=atlas_slice.pixel_um,
            predictor=self._predictor,
            extractor=self._extractor,
            ventricle_ids=self._ventricle_ids,
            settings=self._settings,
            cut_settings=self._cut_settings,
            refine=self._refine,
        )
        if alignment.registration.atlas.shape != atlas_slice.sides.shape:
            raise ValueError(
                f"the registration maps into an atlas slice of shape "
                f"{alignment.registration.atlas.shape}, and the slice it was given has shape "
                f"{atlas_slice.sides.shape}"
            )
        return Registered(
            labels=alignment.labels,
            # The map points into the atlas slice of the chosen registration, the cut one when
            # the atlas was cut, which is the slice the labels were looked up in.
            atlas_on_section=sample_image(alignment.registration.atlas, alignment.positions),
            # A cut erases a part of the slice and leaves the rest where it was, so the
            # sides of the slice are those of the slice the map points into.
            sides=sample_labels(atlas_slice.sides, alignment.positions),
            dense=alignment,
        )


class ClassicalRegistrar:
    """The classical registration, which runs when the dense one cannot."""

    method = Method.CLASSICAL
    weights = ()

    def __init__(
        self,
        structure_map: dict[int, dict[str, Any]],
        settings: RegistrationConfig,
        fallback_reason: str,
    ) -> None:
        """Set the registration up.

        Args:
            structure_map: Structure id -> entry of the atlas.
            settings: Settings of the classical registration.
            fallback_reason: Why the dense registration does not run.
        """
        self.fallback_reason = fallback_reason
        self._structure_map = structure_map
        self._settings = settings

    def register(self, tissue: GreyImage, atlas_slice: AtlasSlice) -> Registered:
        """Register the whole image to the atlas slice by its grey values."""
        labels, atlas_on_section, _, metrics, sides = register_to_atlas(
            tissue,
            atlas_slice.reference,
            atlas_slice.labels,
            self._structure_map,
            self._settings,
            atlas_slice.sides,
        )
        return Registered(
            labels=np.asarray(labels, dtype=np.uint32),
            atlas_on_section=np.asarray(atlas_on_section, dtype=np.uint8),
            sides=np.asarray(sides, dtype=np.uint8),
            classical=metrics,
        )


@dataclass(frozen=True)
class ConvertedPosition:
    """Where a position was stated before it was converted to the atlas of a run.

    Attributes:
        atlas: Name of the atlas whose planes the position counted.
        planes: Number of coronal planes of that atlas.
        first_plane: The first of them that holds a label.
        last_plane: The last of them that holds a label.
        ap_position: The position as stated, in those planes.
    """

    atlas: str
    planes: int
    first_plane: int
    last_plane: int
    ap_position: float


@dataclass(frozen=True, eq=False)
class AlignedSection:
    """One section with everything the align step makes of it.

    Attributes:
        alignment: The alignment the atlas slice was cut by.
        converted_from: Where the position of ``alignment`` was stated, when
            that was in another atlas; None when it was stated in the atlas
            of the run.
        tissue: The prepared section image.
        registered: The labels and what came with them.
        measures: The label-free measures of the labels, inside the tissue
            :func:`belljar.evaluation.measures.tissue_reference_mask` finds
            on the prepared image.
        check_folding: Whether the registration folds on more of the section
            than passes unremarked; None when its folding is not measured.
        check_position: Whether the labels may sit in the wrong place.
    """

    alignment: SliceAlignment
    converted_from: ConvertedPosition | None
    tissue: PreparedTissue
    registered: Registered
    measures: SectionMeasures
    check_folding: bool | None
    check_position: bool


def prepare_tissue(path: Path, polarity: Polarity | str | None = None) -> PreparedTissue:
    """Read a section image as the registration takes it.

    Args:
        path: Image file.
        polarity: Polarity set by the user; decided from the file's metadata
            and its pixels when omitted.

    Returns:
        The image as 8-bit grayscale, with bright tissue and as it is stored,
        and the polarity it was read in.

    Raises:
        FileNotFoundError: If there is no file at ``path``.
        ImageDecodeError: If the file cannot be decoded.
        ValueError: If the image is not a grayscale or colour image with its
            channels last, or ``polarity`` is not a known polarity.
    """
    stored = load_image(path)
    decision = decide(path, stored, user=polarity)
    grey = to_grey_uint8(stored)
    return PreparedTissue(
        image=to_bright_tissue(grey, decision.polarity), as_stored=grey, polarity=decision
    )


def checked_section_name(name: str) -> str:
    """Return a section name that can stand in the names of its files, or refuse it.

    The files of a section are named after it, so a name that holds a path
    would put them, and the removal of what an earlier run left of them,
    outside the output directory.

    Args:
        name: Name of a section, as its alignment states it.

    Returns:
        The name.

    Raises:
        ValueError: If the name is empty or blank, is ``.`` or ``..``, or
            holds a path separator, a drive or a NUL character.
    """
    plain = (
        name.strip() != ""
        and name not in (".", "..")
        and "\0" not in name
        and PurePosixPath(name).name == name
        and PureWindowsPath(name).name == name
    )
    if not plain:
        raise ValueError(
            f"the section name {name!r} cannot name the files of a section: it has to be a "
            "plain file name, not empty and without a folder in it"
        )
    return name


def position_wants_checking(measures: SectionMeasures) -> bool:
    """Tell whether the measures of a section say its labels may sit in the wrong place.

    They do when the depth shift that would put the layer 4 label on its
    bright band is at either end of the range it is searched over, so that
    the band may lie further off still, or when the labelled area and the
    tissue overlap with a Dice under ``MIN_OUTLINE_DICE``.
    """
    offset_limits = (min(LAYER4_SHIFTS_PERCENT), max(LAYER4_SHIFTS_PERCENT))
    return measures.l4_offset in offset_limits or measures.outline < MIN_OUTLINE_DICE


class SectionFiles:
    """The files of one section in an output directory, written all or none.

    Attributes:
        paths: Where each file of the section goes, by its kind: the word
            its name starts with.
    """

    def __init__(self, output_dir: Path, section_name: str) -> None:
        """Name the files.

        Args:
            output_dir: Directory the files are in.
            section_name: Name of the section.

        Raises:
            ValueError: If the name cannot name files, as
                :func:`checked_section_name` tells.
        """
        name = checked_section_name(section_name)
        self.paths = {
            kind: output_dir / f"{kind}_{name}.{extension}"
            for kind, extension in _FILE_KINDS.items()
        }
        self._earlier_labels = output_dir / f"{_LABELS}_{name}.{_EARLIER_LABELS}"

    def remove(self) -> None:
        """Remove every file of the section, whichever run wrote it, and every part file.

        Labels an earlier version left of the section as an array file stay:
        they are the labels of the section until others are written whole.

        Raises:
            OSError: If a file is there and cannot be removed.
        """
        for path in self.paths.values():
            path.unlink(missing_ok=True)
            part_path(path).unlink(missing_ok=True)

    def write(self, contents: dict[str, bytes]) -> None:
        """Put the files of the section in place, or none of them.

        Every file is written beside its place first. The files are then
        moved into place, the labels last, and labels an earlier version
        left of the section as an array file are removed. If anything fails
        on the way, every file of the section is removed again.

        Args:
            contents: What each file holds, by its kind. The kinds a section
                has no file of are left out, the labels never.

        Raises:
            ValueError: If ``contents`` names a kind a section has no file
                of, or holds no labels.
            OSError: If a file cannot be written or moved.
        """
        unknown = sorted(set(contents) - set(self.paths))
        if unknown or _LABELS not in contents:
            raise ValueError(
                f"the files of a section are {', '.join(self.paths)}, the labels among them; "
                f"got {', '.join(contents)}"
            )
        kinds = [kind for kind in self.paths if kind in contents]
        complete = False
        try:
            for kind in kinds:
                part_path(self.paths[kind]).write_bytes(contents[kind])
            for kind in kinds:
                os.replace(part_path(self.paths[kind]), self.paths[kind])
            self._earlier_labels.unlink(missing_ok=True)
            complete = True
        finally:
            if not complete:
                self.remove()


class SectionAligner:
    """Takes the sections of one run through the align step, one at a time."""

    def __init__(
        self,
        atlas: AtlasSource,
        groups: StructureGroups,
        registrar: Registrar,
        config: BelljarConfig,
        positions_atlas: PositionAtlas | None = None,
    ) -> None:
        """Set the run up.

        Args:
            atlas: The atlas the sections are aligned to.
            groups: Structure id groups of ``atlas``.
            registrar: The registration of the run.
            config: Application settings; ``atlas.cerebrum_parent_ids`` and
                ``atlas.age_range`` are read here.
            positions_atlas: The atlas whose planes the positions of the
                alignments count; ``atlas`` when omitted. Positions of an
                atlas whose brain lies between other planes are converted to
                ``atlas``, and their sections marked for a check of their
                position.

        Raises:
            ValueError: If fewer than two planes of ``atlas`` hold a label,
                or ``positions_atlas`` has the name of ``atlas`` and other
                planes.
        """
        self._positions = atlas.positions
        self._stated_in = (
            None
            if positions_atlas is None or positions_atlas.lies_as(self._positions)
            else positions_atlas
        )
        self._atlas = atlas
        self._groups = groups
        self._registrar = registrar
        self._cerebrum_parent_ids = config.atlas.cerebrum_parent_ids
        self._age_range = config.atlas.age_range

    def align(self, tissue: PreparedTissue, alignment: SliceAlignment) -> AlignedSection:
        """Cut the atlas slice of a section, register the section to it and measure the labels.

        The labels are measured inside the tissue thresholded from the image,
        whichever registration made them, so that tissue the registration
        did not find counts against it.

        Args:
            tissue: The prepared section image.
            alignment: Where the section lies, in planes of the atlas the
                positions of the run are stated in.

        Raises:
            SectionNotFoundError: If the dense registration finds no section
                on the image.
            ValueError: If the alignment states a slice that cannot be cut,
                or the registration refuses its inputs.
        """
        converted_from = None
        stated_in = self._stated_in
        if stated_in is not None:
            converted_from = ConvertedPosition(
                stated_in.name,
                stated_in.planes,
                stated_in.first_plane,
                stated_in.last_plane,
                alignment.ap_position,
            )
            alignment = replace(
                alignment,
                ap_position=stated_in.plane_in(self._positions, alignment.ap_position),
            )
        atlas_slice = slice_for_alignment(self._atlas, alignment, self._cerebrum_parent_ids)
        registered = self._registrar.register(tissue.image, atlas_slice)
        measures = section_measures(
            tissue.image, registered.labels, tissue_reference_mask(tissue.image), self._groups
        )
        dense = registered.dense
        return AlignedSection(
            alignment=alignment,
            converted_from=converted_from,
            tissue=tissue,
            registered=registered,
            measures=measures,
            check_folding=None if dense is None else dense.report.check_folding,
            check_position=converted_from is not None or position_wants_checking(measures),
        )

    def report(self, aligned: AlignedSection, seconds: float) -> dict[str, Any]:
        """Describe an aligned section as its report file holds it.

        Args:
            aligned: The section.
            seconds: Time the section took.

        Returns:
            The report, laid out as the module describes, of values strict
            JSON can hold.
        """
        alignment, registered = aligned.alignment, aligned.registered
        dense, classical = registered.dense, registered.classical
        return strict(
            {
                "schema": REPORT_SCHEMA,
                "section": alignment.section_name,
                "belljar_version": belljar.__version__,
                "seconds": round(seconds, 3),
                "method": {
                    "name": self._registrar.method.value,
                    "fallback_reason": self._registrar.fallback_reason,
                },
                "slice": {
                    "ap_position": alignment.ap_position,
                    "x_angle": alignment.x_angle,
                    "y_angle": alignment.y_angle,
                    "z_angle": alignment.z_angle,
                    "tilt_model": alignment.tilt_model,
                    "hemisphere": alignment.hemisphere,
                    "region": alignment.region,
                    "positions_atlas": asdict(self._positions),
                    "converted_from": (
                        None if aligned.converted_from is None else asdict(aligned.converted_from)
                    ),
                },
                "polarity": aligned.tissue.polarity.to_dict(),
                "alignment": None if dense is None else dense.report.to_dict(),
                "classical": None if classical is None else asdict(classical),
                "measures": aligned.measures.to_dict(),
                "measures_mask": MEASURES_MASK,
                "check_folding": aligned.check_folding,
                "check_position": aligned.check_position,
                "atlas": {
                    "name": self._atlas.atlas_name,
                    "version": self._atlas.version,
                    "reference": self._atlas.reference_name,
                    "age_range": self._age_range,
                    "files": [_file_identity(file) for file in self._atlas.files],
                    "missing_structure_groups": self._groups.missing(),
                },
                "weights": [_file_identity(file) for file in self._registrar.weights],
                "torch_threads": torch.get_num_threads(),
            }
        )

    def contents(
        self, aligned: AlignedSection, seconds: float, pixel_size_um: float | None = None
    ) -> dict[str, bytes]:
        """Encode every file of an aligned section, its report among them.

        Args:
            aligned: The section.
            seconds: Time the section took before this call; the time the
                images take to encode is added in the report.
            pixel_size_um: Size of a pixel of the section image in
                micrometres, which the label file then states.

        Returns:
            What each file holds, by its kind, for :meth:`SectionFiles.write`.
            There are masks for the dense registration only.
        """
        started = time.perf_counter()
        registered = aligned.registered
        # The colours of the structure map are red first, and an image is encoded blue first.
        colours = cv2.cvtColor(
            colorize_annotation(registered.labels, self._atlas.structure_map), cv2.COLOR_RGB2BGR
        )
        composite = cv2.addWeighted(
            cv2.cvtColor(aligned.tissue.as_stored, cv2.COLOR_GRAY2BGR),
            _TISSUE_WEIGHT,
            colours,
            _LABEL_WEIGHT,
            0,
        )
        height, width = aligned.tissue.as_stored.shape[:2]
        described = LabelDescription(
            atlas_name=self._atlas.atlas_name,
            atlas_version=self._atlas.version,
            source_width=width,
            source_height=height,
            hemisphere=aligned.alignment.hemisphere,
            pixel_size_um=pixel_size_um,
        )
        contents = {
            _LABELS: encode_label_file(registered.labels, described, registered.sides),
            "Atlas": _png(registered.atlas_on_section),
            "Label": _png(colours),
            "Composite": _png(composite),
        }
        dense = registered.dense
        if dense is not None:
            masks: dict[str, BoolImage] = {
                "outline": dense.masks.outline,
                "tissue": dense.masks.tissue,
                "gaps": dense.masks.gaps,
            }
            if dense.cut is not None:
                masks["cut"] = dense.cut
            packed = io.BytesIO()
            np.savez_compressed(packed, **masks)
            contents["Masks"] = packed.getvalue()
        report = self.report(aligned, seconds + time.perf_counter() - started)
        contents["Report"] = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
        return contents

    def align_file(
        self,
        image_path: Path,
        alignment: SliceAlignment,
        output_dir: Path,
        polarity: Polarity | str | None = None,
        pixel_size_um: float | None = None,
    ) -> dict[str, Any]:
        """Take one section from its image file to its files in the output directory.

        The files an earlier run left of the section are removed once the
        section is aligned, or could not be, and the section's own are
        written all or none, as :meth:`SectionFiles.write` does it: when
        this raises, the output directory holds no file of the section. A
        run that is cancelled on the way leaves the files as they were.

        Args:
            image_path: The section image.
            alignment: Where the section lies, as :meth:`align` takes it; its
                ``section_name`` names the files written.
            output_dir: Directory the files are written into; it exists.
            polarity: Polarity set by the user; decided from the image when
                omitted.
            pixel_size_um: Size of a pixel of the image in micrometres,
                when it is known; the label file states it.

        Returns:
            The report of the section, as written.

        Raises:
            FileNotFoundError: If there is no file at ``image_path``.
            ImageDecodeError: If the image cannot be decoded.
            SectionNotFoundError: If the dense registration finds no section
                on the image.
            ValueError: If the image, the polarity or the alignment cannot be
                used, or the name of the section cannot name its files.
            OSError: If a file cannot be removed or written.
        """
        files = SectionFiles(output_dir, alignment.section_name)
        started = time.perf_counter()
        try:
            aligned = self.align(prepare_tissue(image_path, polarity), alignment)
            contents = self.contents(aligned, time.perf_counter() - started, pixel_size_um)
        except Exception:
            files.remove()
            raise
        files.remove()
        files.write(contents)
        return json.loads(contents["Report"])


def section_summary(report: dict[str, Any]) -> dict[str, Any]:
    """Pick from a report what a table of the sections of a run shows.

    Returns:
        ``section``, ``method``, ``candidate`` (the registration the labels
        were taken from; None for the classical registration),
        ``check_folding``, ``check_position``, ``outline_dice`` and
        ``seconds``.
    """
    dense = report["alignment"]
    return {
        "section": report["section"],
        "method": report["method"]["name"],
        "candidate": None if dense is None else dense["candidate"],
        "check_folding": report["check_folding"],
        "check_position": report["check_position"],
        "outline_dice": report["measures"]["outline"],
        "seconds": report["seconds"],
    }


def check_warning(report: dict[str, Any]) -> str | None:
    """Say why a section wants looking at, from its report; None when nothing asks for it."""
    reasons: list[str] = []
    dense, measures = report["alignment"], report["measures"]
    if report["check_folding"] and dense is not None:
        if dense["used_affine_fallback"]:
            reasons.append(
                f"its registration folded on {dense['folding']:.1%} of the section and the "
                "labels came through the affine alone"
            )
        else:
            folding = max(dense["folding"], dense["final_folding"])
            reasons.append(f"its registration folds on {folding:.1%} of the section")
    converted_from = report["slice"].get("converted_from")
    if converted_from is not None:
        reasons.append(
            f"its position, plane {report['slice']['ap_position']:.0f}, was converted from "
            f"plane {converted_from['ap_position']:.0f} of the {converted_from['planes']} of "
            f"{converted_from['atlas']}"
        )
    if report["check_position"]:
        offset, outline = measures["l4_offset"], measures["outline"]
        if offset in (min(LAYER4_SHIFTS_PERCENT), max(LAYER4_SHIFTS_PERCENT)):
            reasons.append(
                f"its layer 4 label lies {abs(offset):.0f}% of the cortical thickness or more "
                "off the bright band, the end of the range searched"
            )
        if outline < MIN_OUTLINE_DICE:
            reasons.append(
                f"its labels and its tissue overlap with a Dice of {outline:.2f}, under "
                f"{MIN_OUTLINE_DICE}"
            )
    if not reasons:
        return None
    return f"Check {report['section']}: " + "; ".join(reasons)


def _file_identity(file: RegisteredFile) -> dict[str, str]:
    return {"name": file.name, "file_name": file.file_name, "sha256": file.sha256}


def _png(image: NDArray) -> bytes:
    encoded, data = cv2.imencode(".png", image)
    if not encoded:
        raise ValueError(f"an image of {image.dtype} with shape {image.shape} has no PNG form")
    return data.tobytes()
