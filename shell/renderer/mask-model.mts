import { isRecord } from "../api.mjs";

/** A place on the atlas slice of a section, in micrometres from its top left corner. */
export type MaskPoint = readonly [x: number, y: number];

/** One path of the round brush over the atlas slice of a section. */
export interface Stroke {
  /** The radius of the brush, in micrometres. */
  readonly radiusUm: number;
  /** Where the centre of the brush went; it covers the straight line from each point to the next. */
  readonly points: readonly MaskPoint[];
}

/** The most strokes a mask may have, and the most points a stroke. */
export interface MaskLimits {
  readonly strokes: number;
  readonly points: number;
}

/** The mask of one section as the server keeps it. */
export interface PaintedMask {
  readonly strokes: readonly Stroke[];
  readonly limits: MaskLimits;
}

/** The radii the brush is offered in, in micrometres, and the one it starts with. */
export const BRUSH = { least: 20, most: 200, step: 10, start: 60 } as const;

/** The mask of a section that has none. */
export const NO_STROKES: readonly Stroke[] = [];

function finite(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function pointOf(value: unknown): MaskPoint | null {
  if (!Array.isArray(value) || value.length !== 2) {
    return null;
  }
  const [x, y]: unknown[] = value;
  return finite(x) && finite(y) ? [x, y] : null;
}

function strokeOf(value: unknown): Stroke | null {
  if (!isRecord(value) || !finite(value["radius_um"]) || !Array.isArray(value["points"])) {
    return null;
  }
  const points = value["points"].map(pointOf);
  return points.every((point) => point !== null) ? { radiusUm: value["radius_um"], points } : null;
}

/** What `review.mask.get` or `review.mask.set` answered; null when it is not such an answer. */
export function parseMask(result: unknown): PaintedMask | null {
  if (!isRecord(result) || !Array.isArray(result["strokes"])) {
    return null;
  }
  const { strokes_limit: most, points_limit: mostPoints } = result;
  const strokes = result["strokes"].map(strokeOf);
  if (!finite(most) || !finite(mostPoints) || !strokes.every((stroke) => stroke !== null)) {
    return null;
  }
  return { strokes: strokes.length === 0 ? NO_STROKES : strokes, limits: { strokes: most, points: mostPoints } };
}

/** Strokes as the server takes them, in `review.mask.set` and as the `mask` of `view.atlas_slice`. */
export function strokesParam(strokes: readonly Stroke[]): readonly Record<string, unknown>[] {
  return strokes.map((stroke) => ({ radius_um: stroke.radiusUm, points: stroke.points }));
}

/** A width and a height, of an element in CSS pixels or of an image in its own. */
export interface Size {
  readonly width: number;
  readonly height: number;
}

/**
 * The place on the slice under the pointer, in micrometres.
 *
 * @param pointer - The pointer, counted from the top left corner of the element that shows the image.
 * @param box - The size of that element, which shows the whole image as large as fits, centred.
 * @param image - The size of the image of the slice, in its own pixels.
 * @param pixelUm - The size of one pixel of the image, in micrometres.
 * @returns The place, moved to the nearest edge of the slice when the pointer is outside it.
 */
export function pointerPoint(pointer: { readonly x: number; readonly y: number }, box: Size, image: Size, pixelUm: number): MaskPoint {
  const scale = Math.min(box.width / image.width, box.height / image.height);
  const along = (at: number, room: number, length: number): number => {
    const pixels = (at - (room - length * scale) / 2) / scale;
    return Math.min(Math.max(pixels, 0), length) * pixelUm;
  };
  return [along(pointer.x, box.width, image.width), along(pointer.y, box.height, image.height)];
}

/** Whether the mask takes no further stroke. */
export function isFull(strokes: readonly Stroke[], limits: MaskLimits): boolean {
  return strokes.length >= limits.strokes;
}

/** The mask with a stroke begun at a point; the same mask when it is full. */
export function begun(strokes: readonly Stroke[], limits: MaskLimits, radiusUm: number, point: MaskPoint): readonly Stroke[] {
  return isFull(strokes, limits) ? strokes : [...strokes, { radiusUm, points: [point] }];
}

/**
 * The mask with its last stroke drawn on to a point.
 *
 * A point nearer the one before it than a quarter of the brush adds nothing
 * and is left out. A stroke that has all the points it may have is carried on
 * by a new one from where it ends; when the mask is full by then, the mask is
 * given back as it is.
 */
export function extended(strokes: readonly Stroke[], limits: MaskLimits, point: MaskPoint): readonly Stroke[] {
  const last = strokes.at(-1);
  const from = last?.points.at(-1);
  if (last === undefined || from === undefined || Math.hypot(point[0] - from[0], point[1] - from[1]) < last.radiusUm / 4) {
    return strokes;
  }
  if (last.points.length < limits.points) {
    return [...strokes.slice(0, -1), { ...last, points: [...last.points, point] }];
  }
  return isFull(strokes, limits) ? strokes : [...strokes, { radiusUm: last.radiusUm, points: [from, point] }];
}

/** The mask without its last stroke. */
export function undone(strokes: readonly Stroke[]): readonly Stroke[] {
  return strokes.length <= 1 ? NO_STROKES : strokes.slice(0, -1);
}

/** The radius of the brush as the screen reads it. */
export function brushText(radiusUm: number): string {
  return `${String(radiusUm)} µm`;
}
