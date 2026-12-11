"""One section through the align step: prepared, registered, measured and written out.

- **tissue**: The image is read as it is stored, its polarity is decided,
  and it is reduced to 8-bit grayscale with bright tissue.
- **slice**: The atlas is cut along the plane the alignment states.
- **register**: By the dense registration of the run.
- **measure**: The label-free measures of the labels on the prepared tissue,
  and from them whether the section wants looking at. They are taken inside
  a tissue mask thresholded from the image, which keeps every piece of
  tissue, and never inside a mask the registration made: where the
  registration missed a piece, its own mask misses it too, and the two
  would agree that nothing is wrong.
- **write**: The files of the section, each named by its section.

`SectionFiles` describes the files of a section, and
`SectionAligner.report` the report among them.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Any

import torch

import belljar
from belljar.atlas.section_slice import slice_for_alignment
from belljar.imaging.polarity import decide, load_image, to_bright_tissue, to_grey_uint8
from belljar.io.atomic import part_path, write_whole
from belljar.io.label_files import LABEL_FILE_EXTENSION, LabelDescription, encode_label_file
from belljar.io.painted_masks import painted_pixels
from belljar.io.strict_json import strict
from belljar.pipeline.alignment_pictures import (
    PICTURE_KINDS,
    atlas_picture,
    label_pictures,
    picture_path,
)
from belljar.registration.labels import sample_labels
from belljar.registration.measures import (
    LAYER4_SHIFTS_PERCENT,
    section_measures,
    tissue_reference_mask,
)
from belljar.registration.refine import label_refiner, sample_image
from belljar.registration.section import align_section

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import numpy as np
    from numpy.typing import NDArray

    from belljar.atlas.section_slice import AtlasSlice
    from belljar.atlas.source import AtlasSource
    from belljar.atlas.structure_groups import StructureGroups
    from belljar.config import BelljarConfig
    from belljar.imaging.polarity import Polarity, PolarityDecision
    from belljar.io.painted_masks import Stroke
    from belljar.io.verified_files import RegisteredFile
    from belljar.registration.features import FeatureExtractor
    from belljar.registration.measures import SectionMeasures
    from belljar.registration.section import SectionAlignment
    from belljar.registration.section_mask import PointPromptPredictor
    from belljar.types import PositionAtlas, SliceAlignment

    BoolImage = NDArray[np.bool_]
    GreyImage = NDArray[np.uint8]

__all__ = [
    "MEASURES_MASK",
    "MIN_OUTLINE_DICE",
    "REPORT_SCHEMA",
    "AlignedSection",
    "ConvertedPosition",
    "DenseRegistrar",
    "PreparedTissue",
    "Registered",
    "SectionAligner",
    "SectionFiles",
    "check_warning",
    "checked_section_name",
    "position_wants_checking",
    "prepare_tissue",
    "section_summary",
]

REPORT_SCHEMA = 2
"""The version of the layout of a report, which `SectionAligner.report` describes."""

MIN_OUTLINE_DICE = 0.9
"""The Dice of the labelled area and the tissue under which a position wants checking."""

MEASURES_MASK = "tissue_reference_mask"
"""The name a report gives the tissue mask its measures are taken inside."""

# Files beside the labels that only earlier versions wrote; a section aligned again loses them.
_EARLIER_KINDS = (("Masks", "npz"),)


@dataclass(frozen=True, eq=False)
class PreparedTissue:
    """A section image as the registration takes it.

    Attributes:
        image: 8-bit grayscale, bright where there is tissue.
        polarity: The polarity the image was read in, with what decided it.
        grey: 8-bit grayscale as the image shows its tissue, dark or bright.
    """

    image: GreyImage
    polarity: PolarityDecision
    grey: GreyImage


@dataclass(frozen=True, eq=False)
class Registered:
    """A section registered to its atlas slice.

    Attributes:
        labels: Atlas labels on the grid of the section image.
        sides: The side of the atlas each pixel of the section maps to, as
            `belljar.io.label_files` names the sides.
        dense: The outcome of the registration.
    """

    labels: NDArray[np.uint32]
    sides: NDArray[np.uint8]
    dense: SectionAlignment


class DenseRegistrar:
    """The dense registration, with its models and its refinement set up once."""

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

    def register(
        self, tissue: GreyImage, atlas_slice: AtlasSlice, cut: BoolImage | None = None
    ) -> Registered:
        """Align the section and lay the atlas slice on it through the final map.

        Args:
            tissue: The prepared section image.
            atlas_slice: The atlas slice of the section.
            cut: Pixels of the slice to erase before the section is
                registered to it, as `belljar.registration.section.align_section`
                takes them; the cut is searched for when omitted.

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
            cut=cut,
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
            # A cut erases a part of the slice and leaves the rest where it was, so the
            # sides of the slice are those of the slice the map points into.
            sides=sample_labels(atlas_slice.sides, alignment.positions),
            dense=alignment,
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
            `belljar.registration.measures.tissue_reference_mask` finds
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
        The image as 8-bit grayscale with bright tissue, and the polarity it
        was read in.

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
        image=to_bright_tissue(grey, decision.polarity), polarity=decision, grey=grey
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
    """The label file, the report and the pictures of one section in an output directory.

    The files of a section are all there and of one run, or none is there.
    Each is written under its name followed by ``.part`` and moved into
    place, the labels last, so that labels in the output directory mean the
    report and the pictures are beside them. A section that fails leaves no
    file behind, and what an earlier version left of it under other names is
    removed with them.

    - ``Annotation_<section>.tif``: The labels: one atlas structure id per
      pixel of the image, uint32, as a tiled and compressed TIFF that names
      its atlas, the size of the image, the hemisphere and, when it is
      given, the size of a pixel. A second image in it holds the side of the
      atlas each pixel maps to. `belljar.io.label_files` describes it.
    - ``Report_<section>.json``: What was done to the section and how it
      came out, as strict JSON, laid out as `SectionAligner.report`
      describes.
    - ``Atlas_<section>.png``, ``Label_<section>.png``,
      ``Composite_<section>.png``: The pictures of the alignment, which
      `belljar.pipeline.alignment_pictures` describes.

    Attributes:
        labels: Where the labels go. Their presence marks the section aligned.
        report: Where the report goes.
        pictures: Where each picture goes, by its kind.
    """

    def __init__(self, output_dir: Path, section_name: str) -> None:
        """Name the files.

        Raises:
            ValueError: If the name cannot name files, as
                `checked_section_name` tells.
        """
        name = checked_section_name(section_name)
        self.labels = output_dir / f"Annotation_{name}.{LABEL_FILE_EXTENSION}"
        self.report = output_dir / f"Report_{name}.json"
        self.pictures = {kind: picture_path(output_dir, kind, name) for kind in PICTURE_KINDS}
        self._earlier = [
            output_dir / f"{kind}_{name}.{extension}" for kind, extension in _EARLIER_KINDS
        ]

    def remove(self) -> None:
        """Remove every file of the section, also those only earlier versions wrote.

        Raises:
            OSError: If a file is there and cannot be removed.
        """
        for path in (self.labels, self.report, *self.pictures.values(), *self._earlier):
            path.unlink(missing_ok=True)
            part_path(path).unlink(missing_ok=True)

    def write(self, labels: bytes, report: bytes, pictures: dict[str, bytes]) -> None:
        """Put the files in place, the labels last, or none of them.

        Args:
            labels: The label file.
            report: The report.
            pictures: The PNG of each picture, by its kind.

        Raises:
            OSError: If a file cannot be written or moved.
        """
        try:
            write_whole(self.report, report)
            for kind, picture in pictures.items():
                write_whole(self.pictures[kind], picture)
            write_whole(self.labels, labels)
        except BaseException:
            self.remove()
            raise


class SectionAligner:
    """Takes the sections of one run through the align step, one at a time."""

    def __init__(
        self,
        atlas: AtlasSource,
        groups: StructureGroups,
        registrar: DenseRegistrar,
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

    def align(
        self,
        tissue: PreparedTissue,
        alignment: SliceAlignment,
        mask: Sequence[Stroke] = (),
    ) -> AlignedSection:
        """Cut the atlas slice of a section, register the section to it and measure the labels.

        The labels are measured inside the tissue thresholded from the image,
        whichever registration made them, so that tissue the registration
        did not find counts against it.

        Args:
            tissue: The prepared section image.
            alignment: Where the section lies, in planes of the atlas the
                positions of the run are stated in.
            mask: The painted mask of the section. What it paints out is
                erased from the slice and its labels in place of the cut the
                registration would search for; without strokes the cut is
                searched for.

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
        cut = None
        if mask:
            height, width = atlas_slice.labels.shape
            cut = painted_pixels(mask, (height, width), atlas_slice.pixel_um)
        registered = self._registrar.register(tissue.image, atlas_slice, cut)
        measures = section_measures(
            tissue.image, registered.labels, tissue_reference_mask(tissue.image), self._groups
        )
        return AlignedSection(
            alignment=alignment,
            converted_from=converted_from,
            tissue=tissue,
            registered=registered,
            measures=measures,
            check_folding=registered.dense.report.check_folding,
            check_position=converted_from is not None or position_wants_checking(measures),
        )

    def report(self, aligned: AlignedSection, seconds: float) -> dict[str, Any]:
        """Describe an aligned section as its report file holds it.

        A report is one JSON object. A value that could not be computed is
        null, and no number is NaN or infinite. Keys may be added;
        ``schema`` is raised when one changes its meaning or goes away.

        - ``schema``: Version of this layout, ``REPORT_SCHEMA``.
        - ``section``, ``belljar_version``: Name of the section, and the
          version of the package that wrote the report.
        - ``seconds``: Time the section took, from reading its image until
          its files were ready to be written, to the millisecond.
        - ``method``: ``name`` is ``"dense"`` and ``fallback_reason`` null,
          in every report.
        - ``slice``: The alignment the atlas slice was cut by:
          ``ap_position``, ``x_angle``, ``y_angle``, ``z_angle``,
          ``tilt_model``, ``hemisphere`` and ``region``. ``positions_atlas``
          is the atlas of the run as the position counts it: its ``name``,
          the number of its ``planes``, and the ``first_plane`` and the
          ``last_plane`` of its brain. ``converted_from`` is null when the
          position was stated in planes of the atlas the section was aligned
          to, or of one whose brain lies between the same planes. Otherwise
          it holds the ``atlas`` the position was stated in, its ``planes``,
          ``first_plane`` and ``last_plane`` and the ``ap_position`` stated,
          and the ``ap_position`` of the slice is that position at the same
          share of the way through the brain of the atlas of the run, as
          `belljar.types.PositionAtlas.plane_in` gives it.
        - ``polarity``: The polarity the image was read in and what decided
          it, as `belljar.imaging.polarity.PolarityDecision.to_dict` gives
          it.
        - ``alignment``: What the registration measured and decided, as
          `belljar.registration.section.AlignmentReport.to_dict` gives it.
          Its ``polished_before_choice`` says when the registrations of a
          cut section were compared. True: after their polish, and
          ``fit_first``, ``fit_cut``, ``fit_cut_refit``, ``explained_cut``
          and ``explained_cut_refit`` are of polished registrations. False:
          before their polish, or the polish is off. Null: the atlas was not
          cut.
        - ``classical``: Null, in every report.
        - ``measures``: The label-free measures of the final labels, as
          `belljar.registration.measures.SectionMeasures.to_dict` gives
          them, taken on the prepared tissue inside the mask
          ``measures_mask`` names. ``coverage`` is therefore the share of
          all the tissue on the image that carries a label, where
          ``tissue_coverage`` under ``alignment`` is the share of the tissue
          the registration found: a section of which a piece was missed has
          a high ``tissue_coverage`` and a low ``coverage``.
        - ``measures_mask``: Name of the tissue mask the measures were taken
          inside: ``"tissue_reference_mask"``, the mask
          `belljar.registration.measures.tissue_reference_mask` thresholds
          from the prepared tissue.
        - ``check_folding``: Whether the registration, or the map the labels
          came through, folds on more of the section than passes unremarked.
        - ``check_position``: Whether the labels may sit in the wrong place:
          the layer 4 label lies at either end of the depth range its offset
          is searched over, the labelled area and the tissue overlap with a
          Dice under ``MIN_OUTLINE_DICE``, or the position was converted
          from another atlas, which no measure of the section confirms.
        - ``atlas``: ``name`` and ``reference`` of the atlas, its
          ``version`` as its distributor states it (null for an atlas that
          states none), the ``age_range`` of the settings that selected it,
          its ``files`` (``name``, ``file_name`` and ``sha256`` of each,
          none for an atlas that is not kept as registered files), and
          ``missing_structure_groups``, the structure groups the atlas has
          no structure for: the measures that read one of them are null.
        - ``weights``: ``name``, ``file_name`` and ``sha256`` of each weight
          file the registration ran on.
        - ``torch_threads``: Number of threads torch computed on while the
          section was aligned. The last bits of every fit depend on it, so
          two runs agree to the pixel only on the same number.

        Args:
            aligned: The section.
            seconds: Time the section took.

        Returns:
            The report, of values strict JSON can hold.
        """
        alignment, registered = aligned.alignment, aligned.registered
        return strict(
            {
                "schema": REPORT_SCHEMA,
                "section": alignment.section_name,
                "belljar_version": belljar.__version__,
                "seconds": round(seconds, 3),
                "method": {"name": "dense", "fallback_reason": None},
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
                "alignment": registered.dense.report.to_dict(),
                "classical": None,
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

    def label_file(self, aligned: AlignedSection, pixel_size_um: float | None = None) -> bytes:
        """Encode the label file of an aligned section.

        Args:
            aligned: The section.
            pixel_size_um: Size of a pixel of the section image in
                micrometres, which the label file then states.
        """
        height, width = aligned.tissue.image.shape[:2]
        described = LabelDescription(
            atlas_name=self._atlas.atlas_name,
            atlas_version=self._atlas.version,
            source_width=width,
            source_height=height,
            hemisphere=aligned.alignment.hemisphere,
            pixel_size_um=pixel_size_um,
        )
        registered = aligned.registered
        return encode_label_file(registered.labels, described, registered.sides)

    def pictures(self, aligned: AlignedSection) -> dict[str, bytes]:
        """Encode the pictures of an aligned section, by the kind of each."""
        dense = aligned.registered.dense
        return {
            "Atlas": atlas_picture(sample_image(dense.registration.atlas, dense.positions)),
            **label_pictures(
                aligned.tissue.grey, aligned.registered.labels, self._atlas.structure_map
            ),
        }

    def align_file(
        self,
        image_path: Path,
        alignment: SliceAlignment,
        output_dir: Path,
        polarity: Polarity | str | None = None,
        pixel_size_um: float | None = None,
        mask: Sequence[Stroke] = (),
    ) -> dict[str, Any]:
        """Take one section from its image file to its files in the output directory.

        The files an earlier run left of the section are removed once the
        section is aligned, or could not be, and the section's own are
        written all or none, as `SectionFiles.write` does it: when
        this raises, the output directory holds no file of the section. A
        run that is cancelled on the way leaves the files as they were.

        Args:
            image_path: The section image.
            alignment: Where the section lies, as `align` takes it; its
                ``section_name`` names the files written.
            output_dir: Directory the files are written into; it exists.
            polarity: Polarity set by the user; decided from the image when
                omitted.
            pixel_size_um: Size of a pixel of the image in micrometres,
                when it is known; the label file states it.
            mask: The painted mask of the section, as `align` takes it.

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
            aligned = self.align(prepare_tissue(image_path, polarity), alignment, mask)
            labels = self.label_file(aligned, pixel_size_um)
            pictures = self.pictures(aligned)
            report = self.report(aligned, time.perf_counter() - started)
            text = json.dumps(report, indent=2, allow_nan=False) + "\n"
        except Exception:
            files.remove()
            raise
        files.remove()
        files.write(labels, text.encode("utf-8"), pictures)
        return json.loads(text)


def section_summary(report: dict[str, Any]) -> dict[str, Any]:
    """Pick from a report what a table of the sections of a run shows.

    Returns:
        ``section``, ``method``, ``candidate`` (the registration the labels
        were taken from), ``check_folding``, ``check_position``,
        ``outline_dice`` and ``seconds``.
    """
    dense = report["alignment"]
    return {
        "section": report["section"],
        "method": report["method"]["name"],
        "candidate": dense["candidate"],
        "check_folding": report["check_folding"],
        "check_position": report["check_position"],
        "outline_dice": report["measures"]["outline"],
        "seconds": report["seconds"],
    }


def check_warning(report: dict[str, Any]) -> str | None:
    """Say why a section wants looking at, from its report; None when nothing asks for it."""
    reasons: list[str] = []
    dense, measures = report["alignment"], report["measures"]
    if report["check_folding"]:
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
