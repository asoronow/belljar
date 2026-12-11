import { isRecord } from "../api.mjs";

/**
 * The `meta.json` of the tiles of a section, read into what a viewer draws
 * from. The main process reads the file with this before it hands it to the
 * window, and the window reads what it is handed with it again, so both hold
 * a meta to the same bounds.
 */

/** A width and a height, in pixels. */
export interface Size {
  readonly width: number;
  readonly height: number;
}

/** The tiles of a section as a viewer draws from them: the size of the image and of each level. */
export interface Pyramid extends Size {
  readonly channels: number;
  readonly tileSize: number;
  /** Level 0 is the full size, each next one half the one before, and the last fits one tile. */
  readonly levels: readonly Size[];
  /** For each channel, the values of the source image its tiles run from black to white over. */
  readonly displayRange: readonly (readonly [number, number])[];
}

/** The longest side an image may have, in pixels. */
export const SIDE_LIMIT = 1_000_000;
/** The most channels an image may have. */
export const CHANNELS_LIMIT = 16;
/** The least and the greatest size a tile may have, in pixels. */
export const TILE_SIZES = [64, 4096] as const;

function whole(value: unknown, least: number, most: number): value is number {
  return typeof value === "number" && Number.isInteger(value) && value >= least && value <= most;
}

function sizeOf(value: unknown): Size | null {
  return isRecord(value) && whole(value["width"], 1, SIDE_LIMIT) && whole(value["height"], 1, SIDE_LIMIT)
    ? { width: value["width"], height: value["height"] }
    : null;
}

/** The levels of a section: its size, then halves rounded up, down to the first that fits one tile. */
export function levelsOf(size: Size, tileSize: number): Size[] {
  const levels = [size];
  for (let last = size; last.width > tileSize || last.height > tileSize; ) {
    last = { width: Math.max(1, Math.ceil(last.width / 2)), height: Math.max(1, Math.ceil(last.height / 2)) };
    levels.push(last);
  }
  return levels;
}

/**
 * Read a meta; null when it is not one a viewer draws: another version, a
 * size, a count of channels or a tile size out of bounds, levels that are
 * not the halves of the size down to the first that fits one tile, or a
 * display range that is not two numbers for each channel.
 */
export function parsePyramid(meta: unknown): Pyramid | null {
  if (!isRecord(meta) || meta["version"] !== 1) {
    return null;
  }
  const size = sizeOf(meta);
  const { channels, tile_size: tileSize, levels, display_range: ranges } = meta;
  const [least, most] = TILE_SIZES;
  if (size === null || !whole(channels, 1, CHANNELS_LIMIT) || !whole(tileSize, least, most) || !Array.isArray(levels)) {
    return null;
  }
  const expected = levelsOf(size, tileSize);
  if (levels.length !== expected.length) {
    return null;
  }
  for (const [index, wanted] of expected.entries()) {
    const level = sizeOf(levels[index]);
    if (level === null || level.width !== wanted.width || level.height !== wanted.height) {
      return null;
    }
  }
  if (!Array.isArray(ranges) || ranges.length !== channels) {
    return null;
  }
  const displayRange: [number, number][] = [];
  for (const range of ranges) {
    const [low, high, ...more]: unknown[] = Array.isArray(range) ? range : [];
    if (typeof low !== "number" || typeof high !== "number" || !Number.isFinite(low) || !Number.isFinite(high) || more.length > 0) {
      return null;
    }
    displayRange.push([low, high]);
  }
  return { ...size, channels, tileSize, levels: expected, displayRange };
}

/** A pyramid written as a meta again, holding nothing but what {@link parsePyramid} reads of one. */
export function metaOf(pyramid: Pyramid): Record<string, unknown> {
  return {
    version: 1,
    width: pyramid.width,
    height: pyramid.height,
    channels: pyramid.channels,
    tile_size: pyramid.tileSize,
    levels: pyramid.levels.map((level) => ({ width: level.width, height: level.height })),
    display_range: pyramid.displayRange.map(([low, high]) => [low, high]),
  };
}
