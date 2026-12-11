import { isRecord } from "../api.mjs";
import type { Mark } from "./setup-model.mjs";

/** What of its atlas slice a section shows: all of it, the cerebrum alone, or all but the cerebrum. */
export type Region = "A" | "C" | "NC";

/** The choices of what a section shows of its slice, as the screen names them. */
export const REGION_CHOICES: readonly { readonly value: Region; readonly label: string }[] = [
  { value: "A", label: "Whole section" },
  { value: "C", label: "Cortex only" },
  { value: "NC", label: "No cortex" },
];

/** Whether a value names what a section shows of its slice. */
export function isRegion(value: unknown): value is Region {
  return value === "A" || value === "C" || value === "NC";
}

/** The fixed tag of a section that shows less than its whole slice; null for one that shows all of it. */
export function regionTag(region: unknown): string | null {
  return region === "C" ? "CORTEX" : region === "NC" ? "NO CORTEX" : null;
}

/** Where one section is thought to be cut, and how that came about. */
export interface Position {
  readonly section: string;
  /** The coronal plane of the atlas the section lies at, front to back. */
  readonly ap: number;
  /** The tilt about the left-to-right axis, in degrees: the cut leans top to bottom. */
  readonly angleX: number;
  /** The tilt about the top-to-bottom axis, in degrees: the cut leans left to right. */
  readonly angleY: number;
  /** Whether the angles of the section are those of every section that shares them. */
  readonly linked: boolean;
  readonly region: Region;
  readonly hemisphere: string;
  readonly tiltModel: string;
  readonly edited: boolean;
  /** Whether a review accepted the position, as estimated or as corrected. */
  readonly accepted: boolean;
  /** Whether a painted mask was saved for the section when the positions were read. */
  readonly masked: boolean;
}

/** The least and the most a value can be. */
export type Range = readonly [least: number, most: number];

/** The positions of the sections of a project, in order, with the ranges their values lie in. */
export interface Positions {
  readonly sections: readonly Position[];
  readonly apRange: Range;
  readonly angleRange: Range;
}

/** One of the two angles of a cut. */
export type Axis = "angleX" | "angleY";

const POSITIONS_HASH = "#positions/";

/** The folder of the project whose positions a hash names, or null when it names none. */
export function positionsFolderOfHash(hash: string): string | null {
  if (!hash.startsWith(POSITIONS_HASH) || hash.length === POSITIONS_HASH.length) {
    return null;
  }
  try {
    return decodeURIComponent(hash.slice(POSITIONS_HASH.length));
  } catch {
    return null;
  }
}

function finite(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function rangeOf(value: unknown): Range | null {
  if (!Array.isArray(value) || value.length !== 2) {
    return null;
  }
  const [least, most]: unknown[] = value;
  return finite(least) && finite(most) && least < most ? [least, most] : null;
}

/** What `review.positions.get` or `review.positions.set` answered; null when it is not such an answer. */
export function parsePositions(result: unknown): Positions | null {
  if (!isRecord(result) || !Array.isArray(result["sections"])) {
    return null;
  }
  const apRange = rangeOf(result["ap_range"]);
  const angleRange = rangeOf(result["angle_range"]);
  if (apRange === null || angleRange === null) {
    return null;
  }
  const sections: Position[] = [];
  for (const row of result["sections"]) {
    if (!isRecord(row)) {
      return null;
    }
    const { section, ap, angle_x: angleX, angle_y: angleY, angles_linked: linked, region, hemisphere, tilt_model: tiltModel } = row;
    if (
      typeof section !== "string" ||
      section === "" ||
      !finite(ap) ||
      !finite(angleX) ||
      !finite(angleY) ||
      typeof linked !== "boolean" ||
      !isRegion(region) ||
      typeof hemisphere !== "string" ||
      typeof tiltModel !== "string"
    ) {
      return null;
    }
    sections.push({ section, ap, angleX, angleY, linked, region, hemisphere, tiltModel, edited: row["source"] === "edited", accepted: row["accepted"] === true, masked: row["masked"] === true });
  }
  return { sections, apRange, angleRange };
}

/** The value, or the end of the range it lies beyond. */
export function clamp(value: number, [least, most]: Range): number {
  return Math.min(Math.max(value, least), most);
}

function replaced(positions: Positions, change: (position: Position, index: number) => Position): Positions {
  return { ...positions, sections: positions.sections.map(change) };
}

/** Move one section along the front-to-back axis, within the brain. */
export function withAp(positions: Positions, index: number, ap: number): Positions {
  const moved = clamp(ap, positions.apRange);
  return replaced(positions, (position, at) => (at === index ? { ...position, ap: moved } : position));
}

/**
 * Tilt the cut of a section. A section that shares its angles tilts every
 * section that shares them; one that has its own tilts alone.
 */
export function withAngle(positions: Positions, index: number, axis: Axis, degrees: number): Positions {
  const tilted = clamp(degrees, positions.angleRange);
  const shared = positions.sections[index]?.linked === true;
  return replaced(positions, (position, at) => (at === index || (shared && position.linked) ? { ...position, [axis]: tilted } : position));
}

/**
 * Have a section share its angles or keep its own. One that starts to share
 * takes the angles of those that already do.
 */
export function withLinked(positions: Positions, index: number, linked: boolean): Positions {
  const sharing = positions.sections.find((position, at) => at !== index && position.linked);
  return replaced(positions, (position, at) => {
    if (at !== index) {
      return position;
    }
    return linked && sharing !== undefined
      ? { ...position, linked, angleX: sharing.angleX, angleY: sharing.angleY }
      : { ...position, linked };
  });
}

/** State what of its atlas slice one section shows. */
export function withRegion(positions: Positions, index: number, region: Region): Positions {
  return replaced(positions, (position, at) => (at === index ? { ...position, region } : position));
}

function same(one: Position, other: Position): boolean {
  return (
    one.ap === other.ap &&
    one.angleX === other.angleX &&
    one.angleY === other.angleY &&
    one.linked === other.linked &&
    one.region === other.region
  );
}

/** Whether a section stands otherwise than it was last saved. */
export function isChanged(saved: Positions, now: Positions, index: number): boolean {
  const before = saved.sections[index];
  const after = now.sections[index];
  return before !== undefined && after !== undefined && !same(before, after);
}

/** Whether any section stands otherwise than it was last saved. */
export function isDirty(saved: Positions, now: Positions): boolean {
  return now.sections.some((_position, index) => isChanged(saved, now, index));
}

const ESTIMATED: Mark = { tone: "plain", icon: "ring", word: "ESTIMATED" };
const ACCEPTED: Mark = { tone: "good", icon: "check", word: "ACCEPTED" };
const EDITED: Mark = { tone: "good", icon: "check", word: "EDITED" };
/** The mark of what was changed on screen and waits to be saved. */
export const UNSAVED: Mark = { tone: "warn", icon: "half", word: "UNSAVED" };

/** The mark of a section in the list: how its position came about, or that it waits to be saved. */
export function positionMark(saved: Positions, now: Positions, index: number): Mark {
  if (isChanged(saved, now, index)) {
    return UNSAVED;
  }
  const position = now.sections[index];
  if (position?.edited === true) {
    return EDITED;
  }
  return position?.accepted === true ? ACCEPTED : ESTIMATED;
}

/** Whether a section has yet to be accepted as it stands: it never was, or it was changed since. */
export function isUnaccepted(saved: Positions, now: Positions, index: number): boolean {
  return now.sections[index]?.accepted === false || isChanged(saved, now, index);
}

/**
 * The params of `review.positions.set` that accept one section as it stands,
 * or every section when none is named. The server marks every section it is
 * sent as accepted, so beside those only the sections that were changed are
 * sent, which saves them.
 */
export function acceptParams(folder: string, saved: Positions, now: Positions, index: number | null): Record<string, unknown> {
  return {
    folder,
    sections: now.sections
      .filter((_position, at) => (index === null ? isUnaccepted(saved, now, at) : at === index || isChanged(saved, now, at)))
      .map((position) => ({
        section: position.section,
        ap: position.ap,
        angle_x: position.angleX,
        angle_y: position.angleY,
        angles_linked: position.linked,
        region: position.region,
      })),
  };
}

/** The section to show after one was accepted: the next that is not, going round, or the same when all are. */
export function nextUnaccepted(positions: Positions, from: number): number {
  const count = positions.sections.length;
  for (let step = 1; step < count; step++) {
    const at = (from + step) % count;
    if (positions.sections[at]?.accepted === false) {
      return at;
    }
  }
  return from;
}

/** How many of the sections are accepted, as the screen tells it. */
export function acceptedText(positions: Positions): string {
  const accepted = positions.sections.filter((position) => position.accepted).length;
  return `${String(accepted)} / ${String(positions.sections.length)} accepted`;
}

/** Whether every section is accepted. */
export function allAccepted(positions: Positions): boolean {
  return positions.sections.every((position) => position.accepted);
}

/** The least and the most the distance between sections can be, in micrometres. */
export const SPACING: Range = [10, 200];

/** The distance between sections a project states in what `project.open` answered; null when it states none. */
export function parseSpacing(result: unknown): number | null {
  const settings = isRecord(result) ? result["settings"] : null;
  const spacing = isRecord(settings) ? settings["section_spacing_um"] : null;
  return finite(spacing) ? spacing : null;
}

/** A spacing as it stands in its field: empty for none. */
export function spacingText(spacing: number | null): string {
  return spacing === null ? "" : String(spacing);
}

/**
 * The spacing a field states: null for an empty field, which states none,
 * and undefined for what is not a whole number of micrometres in the range.
 */
export function spacingOf(text: string): number | null | undefined {
  const typed = text.trim();
  if (typed === "") {
    return null;
  }
  const spacing = Number(typed);
  return Number.isInteger(spacing) && spacing >= SPACING[0] && spacing <= SPACING[1] ? spacing : undefined;
}

/** Why the sections that are not accepted cannot be predicted from the accepted ones; null when they can. */
export function predictRefusal(saved: Positions, now: Positions): string | null {
  if (isDirty(saved, now)) {
    return "Accept the changed sections first";
  }
  return saved.sections.filter((position) => position.accepted).length < 2 ? "Accept two sections first" : null;
}

/** How many sections `review.positions.repredict` answered that it moved; null when it did not tell. */
export function parseRepredicted(result: unknown): number | null {
  const moved = isRecord(result) ? result["repredicted"] : null;
  return Array.isArray(moved) ? moved.length : null;
}

/** What a prediction did, as the banner tells it. */
export function movedText(moved: number): string {
  return moved === 0 ? "No section moved" : moved === 1 ? "1 section moved" : `${String(moved)} sections moved`;
}

/** The longer side a plane of the atlas is asked for at, in pixels. */
export const SLICE_SIZE = 512;

/** The params of `view.atlas_slice` for the plane a section is cut at. */
export function sliceParams(position: Position): Record<string, unknown> {
  return {
    ap: position.ap,
    angle_x: position.angleX,
    angle_y: position.angleY,
    max_size: SLICE_SIZE,
    region: position.region,
    ...(position.hemisphere === "W" || position.hemisphere === "L" || position.hemisphere === "R" ? { hemisphere: position.hemisphere } : {}),
    ...(position.tiltModel === "rotation" || position.tiltModel === "linear" ? { tilt_model: position.tiltModel } : {}),
  };
}

/** What a key does on the screen: accept this section, show another, or move this one a plane on. */
export type KeyMove = { readonly accept: true } | { readonly section: number } | { readonly ap: number };

/** What a key asks for; null for a key the screen does not answer to. */
export function keyMove(key: string): KeyMove | null {
  switch (key) {
    case " ":
      return { accept: true };
    case "ArrowLeft":
      return { section: -1 };
    case "ArrowRight":
      return { section: 1 };
    case "ArrowUp":
      return { ap: 1 };
    case "ArrowDown":
      return { ap: -1 };
    default:
      return null;
  }
}

/** An angle as the screen reads it: degrees to one decimal. */
export function angleText(degrees: number): string {
  return `${degrees.toFixed(1)}°`;
}
