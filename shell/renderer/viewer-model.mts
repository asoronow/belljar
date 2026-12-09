import { isRecord } from "./json.mjs";

/**
 * The geometry of the image viewer: which level of a pyramid to draw at a
 * scale, which tiles of it are in view, and how a point of the screen and a
 * pixel of the section answer to each other. Nothing here touches the page.
 *
 * A section is kept as a pyramid of tiles. Level 0 is the full size and each
 * next level is half the one before, rounded up. Lengths named "section" are
 * in pixels of level 0; lengths named "screen" are in CSS pixels of the
 * viewer, from its top left corner.
 */

export interface Size {
  readonly width: number;
  readonly height: number;
}

export interface Point {
  readonly x: number;
  readonly y: number;
}

export interface Rect extends Point, Size {}

export interface Pyramid extends Size {
  readonly channels: number;
  readonly tileSize: number;
  readonly levels: readonly Size[];
  /** For each channel, the values of the source image its tiles run from black to white over. */
  readonly displayRange: readonly (readonly [number, number])[];
}

/** Where the viewer looks: the pixel of the section at its centre, and screen pixels per section pixel. */
export interface View {
  readonly centerX: number;
  readonly centerY: number;
  readonly scale: number;
}

export interface TileAddress {
  readonly level: number;
  readonly col: number;
  readonly row: number;
}

export const MAX_SCALE = 16;
/** The share of the viewer a fitted section leaves free around itself. */
const FIT_MARGIN = 0.04;
const LEVELS_LIMIT = 32;

function wholeAbove(value: unknown, least: number): value is number {
  return typeof value === "number" && Number.isInteger(value) && value >= least;
}

function sizeOf(value: unknown): Size | null {
  return isRecord(value) && wholeAbove(value["width"], 1) && wholeAbove(value["height"], 1)
    ? { width: value["width"], height: value["height"] }
    : null;
}

function halved(length: number): number {
  return Math.max(1, Math.ceil(length / 2));
}

/**
 * Read the `meta.json` of the tiles of a section; null when it is not one
 * this viewer can draw: another version, or levels that do not halve from the
 * full size down.
 */
export function parsePyramid(meta: unknown): Pyramid | null {
  if (!isRecord(meta) || meta["version"] !== 1) {
    return null;
  }
  const size = sizeOf(meta);
  const { channels, tile_size: tileSize, levels, display_range: ranges } = meta;
  if (size === null || !wholeAbove(channels, 1) || !wholeAbove(tileSize, 1) || !Array.isArray(levels)) {
    return null;
  }
  if (levels.length === 0 || levels.length > LEVELS_LIMIT) {
    return null;
  }
  const read: Size[] = [];
  let expected: Size = size;
  for (const entry of levels) {
    const level = sizeOf(entry);
    if (level === null || level.width !== expected.width || level.height !== expected.height) {
      return null;
    }
    read.push(level);
    expected = { width: halved(level.width), height: halved(level.height) };
  }
  const displayRange: [number, number][] = [];
  for (const range of Array.isArray(ranges) ? ranges : []) {
    const [low, high]: unknown[] = Array.isArray(range) ? range : [];
    if (typeof low === "number" && typeof high === "number") {
      displayRange.push([low, high]);
    }
  }
  return { ...size, channels, tileSize, levels: read, displayRange };
}

/** How many pixels of the section one pixel of a level covers along a side. */
export function levelFactor(level: number): number {
  return 2 ** level;
}

/**
 * The level to draw at a scale: the coarsest one that still has a pixel of
 * its own for every pixel of the device, so nothing is drawn blurred that the
 * pyramid holds sharper.
 */
export function levelFor(pyramid: Pyramid, scale: number, pixelRatio: number): number {
  const density = scale * pixelRatio;
  if (!(density > 0)) {
    return pyramid.levels.length - 1;
  }
  const level = Math.floor(Math.log2(1 / density) + 1e-9);
  return Math.min(pyramid.levels.length - 1, Math.max(0, level));
}

/** The smallest scale: the whole section takes a quarter of the fitted size. */
export function minScale(pyramid: Size, viewport: Size): number {
  return Math.min(fitView(pyramid, viewport).scale / 4, 1);
}

function clampScale(scale: number, pyramid: Size, viewport: Size): number {
  return Math.min(MAX_SCALE, Math.max(minScale(pyramid, viewport), scale));
}

/** The view that shows the whole section, centred. */
export function fitView(pyramid: Size, viewport: Size): View {
  const room = 1 - 2 * FIT_MARGIN;
  const scale = Math.min((viewport.width * room) / pyramid.width, (viewport.height * room) / pyramid.height);
  return { centerX: pyramid.width / 2, centerY: pyramid.height / 2, scale: scale > 0 ? Math.min(scale, MAX_SCALE) : 1 };
}

/** The view at one screen pixel per section pixel, about the centre of another. */
export function actualSizeView(view: View, pyramid: Size, viewport: Size): View {
  return clampView({ ...view, scale: 1 }, pyramid, viewport);
}

/** Keep the centre of a view on the section, so the section cannot be lost off the screen. */
export function clampView(view: View, pyramid: Size, viewport: Size): View {
  return {
    centerX: Math.min(pyramid.width, Math.max(0, view.centerX)),
    centerY: Math.min(pyramid.height, Math.max(0, view.centerY)),
    scale: clampScale(view.scale, pyramid, viewport),
  };
}

export function toSection(view: View, viewport: Size, screen: Point): Point {
  return {
    x: view.centerX + (screen.x - viewport.width / 2) / view.scale,
    y: view.centerY + (screen.y - viewport.height / 2) / view.scale,
  };
}

export function toScreen(view: View, viewport: Size, section: Point): Point {
  return {
    x: (section.x - view.centerX) * view.scale + viewport.width / 2,
    y: (section.y - view.centerY) * view.scale + viewport.height / 2,
  };
}

/** Move a view by a distance on the screen, as a drag of the section by that much. */
export function panned(view: View, pyramid: Size, viewport: Size, dx: number, dy: number): View {
  return clampView({ ...view, centerX: view.centerX - dx / view.scale, centerY: view.centerY - dy / view.scale }, pyramid, viewport);
}

/**
 * Zoom by a factor so that the pixel of the section under a point of the
 * screen stays under it. Where the scale is at its limit the view stays as
 * it is.
 */
export function zoomedAbout(view: View, pyramid: Size, viewport: Size, factor: number, anchor: Point): View {
  const scale = clampScale(view.scale * factor, pyramid, viewport);
  if (scale === view.scale) {
    return view;
  }
  const held = toSection(view, viewport, anchor);
  return clampView(
    {
      centerX: held.x - (anchor.x - viewport.width / 2) / scale,
      centerY: held.y - (anchor.y - viewport.height / 2) / scale,
      scale,
    },
    pyramid,
    viewport,
  );
}

/** The part of the section in view, cut to the section; null when none of it is. */
export function visibleRect(view: View, pyramid: Size, viewport: Size): Rect | null {
  const from = toSection(view, viewport, { x: 0, y: 0 });
  const to = toSection(view, viewport, { x: viewport.width, y: viewport.height });
  const x = Math.max(0, from.x);
  const y = Math.max(0, from.y);
  const right = Math.min(pyramid.width, to.x);
  const bottom = Math.min(pyramid.height, to.y);
  return right > x && bottom > y ? { x, y, width: right - x, height: bottom - y } : null;
}

/** The pixels of the section a tile covers. The tiles of the last column and row are cut short. */
export function tileRect(pyramid: Pyramid, tile: TileAddress): Rect {
  const factor = levelFactor(tile.level);
  const span = pyramid.tileSize * factor;
  const x = tile.col * span;
  const y = tile.row * span;
  return { x, y, width: Math.min(span, pyramid.width - x), height: Math.min(span, pyramid.height - y) };
}

/**
 * The tiles of a level that a view shows, nearest the centre of the view
 * first, so that what is looked at is loaded before what is at the edge.
 */
export function visibleTiles(pyramid: Pyramid, level: number, view: View, viewport: Size): TileAddress[] {
  const size = pyramid.levels[level];
  const seen = visibleRect(view, pyramid, viewport);
  if (size === undefined || seen === null) {
    return [];
  }
  const span = pyramid.tileSize * levelFactor(level);
  const lastCol = Math.ceil(size.width / pyramid.tileSize) - 1;
  const lastRow = Math.ceil(size.height / pyramid.tileSize) - 1;
  const fromCol = Math.min(lastCol, Math.floor(seen.x / span));
  const fromRow = Math.min(lastRow, Math.floor(seen.y / span));
  const toCol = Math.min(lastCol, Math.ceil((seen.x + seen.width) / span) - 1);
  const toRow = Math.min(lastRow, Math.ceil((seen.y + seen.height) / span) - 1);
  const tiles: TileAddress[] = [];
  for (let row = fromRow; row <= toRow; row++) {
    for (let col = fromCol; col <= toCol; col++) {
      tiles.push({ level, col, row });
    }
  }
  const distance = (tile: TileAddress): number =>
    Math.hypot((tile.col + 0.5) * span - view.centerX, (tile.row + 0.5) * span - view.centerY);
  return tiles.sort((a, b) => distance(a) - distance(b));
}

export function tileKey(channel: number, tile: TileAddress): string {
  return `${String(channel)}/${String(tile.level)}/${String(tile.col)}_${String(tile.row)}`;
}

/** The path the app serves the tiles of a section under, which `meta.json` and the tiles are named from. */
export function tilesBase(folder: string, stem: string): string {
  return `tiles/${encodeURIComponent(folder)}/${encodeURIComponent(stem)}`;
}

/**
 * The address of the tile of a key. The revision tells one building of the
 * tiles from the next, and the attempt one try at loading from the one before
 * it, so that no answer kept from an earlier one is shown.
 */
export function tileUrl(base: string, key: string, revision: number, attempt = 0): string {
  return `${base}/${key}.png?v=${String(revision)}${attempt > 0 ? `.${String(attempt)}` : ""}`;
}

/** A device rectangle with whole edges, so that neighbouring tiles meet without a seam. */
export function deviceRect(view: View, viewport: Size, pixelRatio: number, rect: Rect): Rect {
  const from = toScreen(view, viewport, rect);
  const to = toScreen(view, viewport, { x: rect.x + rect.width, y: rect.y + rect.height });
  const x = Math.round(from.x * pixelRatio);
  const y = Math.round(from.y * pixelRatio);
  return { x, y, width: Math.round(to.x * pixelRatio) - x, height: Math.round(to.y * pixelRatio) - y };
}

/** A colour as its share of red, green and blue, each from 0 to 1. */
export type Tint = readonly [red: number, green: number, blue: number];

export interface NamedTint {
  readonly name: string;
  readonly tint: Tint;
}

export const TINTS: readonly NamedTint[] = [
  { name: "Gray", tint: [1, 1, 1] },
  { name: "Blue", tint: [0.3, 0.55, 1] },
  { name: "Green", tint: [0.2, 1, 0.3] },
  { name: "Red", tint: [1, 0.25, 0.2] },
  { name: "Magenta", tint: [1, 0.25, 1] },
  { name: "Yellow", tint: [1, 0.9, 0.2] },
  { name: "Cyan", tint: [0.2, 0.95, 1] },
];

export interface ChannelSetting {
  readonly visible: boolean;
  readonly tint: Tint;
}

/**
 * What the channels of a section start as: one channel is gray, and several
 * take blue, green, red and on, the order fluorescence channels are most
 * often kept in.
 */
export function defaultChannels(count: number): ChannelSetting[] {
  const [gray, ...colours] = TINTS;
  return Array.from({ length: count }, (_channel, index) => ({
    visible: true,
    tint: (count === 1 ? gray : colours[index % colours.length])?.tint ?? [1, 1, 1],
  }));
}

export function tintCss(tint: Tint): string {
  const [red, green, blue] = tint.map((share) => String(Math.round(Math.min(1, Math.max(0, share)) * 255)));
  return `rgb(${red ?? "255"}, ${green ?? "255"}, ${blue ?? "255"})`;
}

export function tintName(tint: Tint): string {
  return TINTS.find((named) => named.tint.every((share, index) => share === tint[index]))?.name ?? "Custom";
}

/** A place of an overlay image in the section: `x' = a·x + c·y + e`, `y' = b·x + d·y + f`. */
export type Affine = readonly [a: number, b: number, c: number, d: number, e: number, f: number];

export const IDENTITY: Affine = [1, 0, 0, 1, 0, 0];

/** The transform that lays an image of one size over a rectangle of the section. */
export function affineOnto(image: Size, rect: Rect): Affine {
  return [rect.width / image.width, 0, 0, rect.height / image.height, rect.x, rect.y];
}

/** A transform of the section followed by the view: from pixels of an overlay image to device pixels. */
export function deviceAffine(view: View, viewport: Size, pixelRatio: number, affine: Affine): Affine {
  const [a, b, c, d, e, f] = affine;
  const scale = view.scale * pixelRatio;
  const origin = toScreen(view, viewport, { x: e, y: f });
  return [a * scale, b * scale, c * scale, d * scale, origin.x * pixelRatio, origin.y * pixelRatio];
}

export function zoomText(scale: number): string {
  const percent = scale * 100;
  return `${percent >= 10 ? String(Math.round(percent)) : percent.toFixed(1)}%`;
}

/** The pixel of the section under a point, or null when the point is off the section. */
export function pixelAt(pyramid: Size, section: Point): Point | null {
  const x = Math.floor(section.x);
  const y = Math.floor(section.y);
  return x >= 0 && y >= 0 && x < pyramid.width && y < pyramid.height ? { x, y } : null;
}
