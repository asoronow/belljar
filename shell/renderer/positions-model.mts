import { isRecord } from "./json.mjs";
import type { ProjectStatus } from "./projects-model.mjs";
import type { Mark } from "./setup-model.mjs";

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
  readonly hemisphere: string;
  readonly tiltModel: string;
  readonly edited: boolean;
}

export type Range = readonly [least: number, most: number];

export interface Positions {
  readonly sections: readonly Position[];
  readonly apRange: Range;
  readonly angleRange: Range;
}

export type Axis = "angleX" | "angleY";

const POSITIONS_HASH = "#positions/";

export function positionsHash(folder: string): string {
  return `${POSITIONS_HASH}${encodeURIComponent(folder)}`;
}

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
    const { section, ap, angle_x: angleX, angle_y: angleY, angles_linked: linked, hemisphere, tilt_model: tiltModel } = row;
    if (
      typeof section !== "string" ||
      section === "" ||
      !finite(ap) ||
      !finite(angleX) ||
      !finite(angleY) ||
      typeof linked !== "boolean" ||
      typeof hemisphere !== "string" ||
      typeof tiltModel !== "string"
    ) {
      return null;
    }
    sections.push({ section, ap, angleX, angleY, linked, hemisphere, tiltModel, edited: row["source"] === "edited" });
  }
  return { sections, apRange, angleRange };
}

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

function same(one: Position, other: Position): boolean {
  return one.ap === other.ap && one.angleX === other.angleX && one.angleY === other.angleY && one.linked === other.linked;
}

/** Whether a section stands otherwise than it was last saved. */
export function isChanged(saved: Positions, now: Positions, index: number): boolean {
  const before = saved.sections[index];
  const after = now.sections[index];
  return before !== undefined && after !== undefined && !same(before, after);
}

export function isDirty(saved: Positions, now: Positions): boolean {
  return now.sections.some((_position, index) => isChanged(saved, now, index));
}

const ESTIMATED: Mark = { tone: "plain", icon: "ring", word: "ESTIMATED" };
const EDITED: Mark = { tone: "good", icon: "check", word: "EDITED" };
const UNSAVED: Mark = { tone: "warn", icon: "half", word: "UNSAVED" };

/** The mark of a section in the list: how its position came about, or that it waits to be saved. */
export function positionMark(saved: Positions, now: Positions, index: number): Mark {
  if (isChanged(saved, now, index)) {
    return UNSAVED;
  }
  return now.sections[index]?.edited === true ? EDITED : ESTIMATED;
}

/** The params of `review.positions.set` for every section. */
export function saveParams(folder: string, positions: Positions): Record<string, unknown> {
  return {
    folder,
    sections: positions.sections.map((position) => ({
      section: position.section,
      ap: position.ap,
      angle_x: position.angleX,
      angle_y: position.angleY,
      angles_linked: position.linked,
    })),
  };
}

export const SLICE_SIZE = 512;

/** The params of `view.atlas_slice` for the plane a section is cut at. */
export function sliceParams(position: Position): Record<string, unknown> {
  return {
    ap: position.ap,
    angle_x: position.angleX,
    angle_y: position.angleY,
    max_size: SLICE_SIZE,
    ...(position.hemisphere === "W" || position.hemisphere === "L" || position.hemisphere === "R" ? { hemisphere: position.hemisphere } : {}),
    ...(position.tiltModel === "rotation" || position.tiltModel === "linear" ? { tilt_model: position.tiltModel } : {}),
  };
}

/** What a key does on the screen: another section, or the position of this one a plane on. */
export function keyMove(key: string): { readonly section: number } | { readonly ap: number } | null {
  switch (key) {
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

export function angleText(degrees: number): string {
  return `${degrees.toFixed(1)}°`;
}

/** Whether a project has positions to review: its estimate step is done for a section. */
export function hasEstimates(status: ProjectStatus): boolean {
  return status.steps.some((count) => count.step === "estimate" && count.done > 0);
}
