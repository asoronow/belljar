/**
 * What the image viewer works out without the page.
 *
 * A section is kept as a pyramid of tiles. Level 0 is the full size and each
 * next level is half the one before, rounded up. Lengths named "section" are
 * in pixels of level 0; lengths named "screen" are in CSS pixels of the
 * viewer, from its top left corner.
 *
 * @module
 */

import type { Pyramid, Size } from "../shared/pyramid.mjs";

export { parsePyramid, type Pyramid, type Size } from "../shared/pyramid.mjs";

/** A place, in pixels of the section or of the screen. */
export interface Point {
  readonly x: number;
  readonly y: number;
}

/** A rectangle by its top left corner and its size. */
export interface Rect extends Point, Size {}

/** Where the viewer looks: the pixel of the section at its centre, and screen pixels per section pixel. */
export interface View {
  readonly centerX: number;
  readonly centerY: number;
  readonly scale: number;
}

/** A tile of a pyramid by its level, column and row. */
export interface TileAddress {
  readonly level: number;
  readonly col: number;
  readonly row: number;
}

/** The most screen pixels one pixel of the section is shown over. */
export const MAX_SCALE = 16;
/** The least share of the viewer a section is zoomed out to, along the side that fits it. */
export const MIN_SHARE = 0.23;

/** What the pictures of the tiles kept may take, each of four bytes for a pixel. */
export const KEPT_BYTES = 256 * 1024 * 1024;
/** The fewest and the most pictures of tiles kept, whatever their size. */
export const KEPT_TILES = [48, 1024] as const;

/** How many pictures of tiles of a size are kept: what the bytes allow, and never too few to fill a large window. */
export function keptTiles(tileSize: number, bytes: number = KEPT_BYTES): number {
  const [least, most] = KEPT_TILES;
  const fit = Math.floor(bytes / (tileSize * tileSize * 4));
  return Number.isFinite(fit) ? Math.min(most, Math.max(least, fit)) : least;
}
/** The share of the viewer a fitted section leaves free around itself. */
const FIT_MARGIN = 0.04;

/** The view that shows the whole section, centred. */
export function fitView(pyramid: Size, viewer: Size): View {
  const room = 1 - 2 * FIT_MARGIN;
  const scale = Math.min((viewer.width * room) / pyramid.width, (viewer.height * room) / pyramid.height);
  return { centerX: pyramid.width / 2, centerY: pyramid.height / 2, scale: scale > 0 ? Math.min(scale, MAX_SCALE) : 1 };
}

/** The place of the section under a place of the screen. */
export function toSection(view: View, viewer: Size, screen: Point): Point {
  return {
    x: view.centerX + (screen.x - viewer.width / 2) / view.scale,
    y: view.centerY + (screen.y - viewer.height / 2) / view.scale,
  };
}

/** The place of the screen a place of the section is shown at. */
export function toScreen(view: View, viewer: Size, section: Point): Point {
  return {
    x: (section.x - view.centerX) * view.scale + viewer.width / 2,
    y: (section.y - view.centerY) * view.scale + viewer.height / 2,
  };
}

/**
 * A view as the library holds one. It measures along the width of the
 * section: the section runs from 0 to 1 across, its height by the same unit,
 * and a zoom of 1 fits the width of the section to the width of the viewer.
 */
export interface LibraryView {
  readonly x: number;
  readonly y: number;
  readonly zoom: number;
}

/** A view as the library holds it. */
export function libraryView(view: View, pyramid: Size, viewer: Size): LibraryView {
  return { x: view.centerX / pyramid.width, y: view.centerY / pyramid.width, zoom: (view.scale * pyramid.width) / viewer.width };
}

/** The view that a view of the library stands for. */
export function viewOfLibrary(held: LibraryView, pyramid: Size, viewer: Size): View {
  return { centerX: held.x * pyramid.width, centerY: held.y * pyramid.width, scale: (held.zoom * viewer.width) / pyramid.width };
}

/**
 * What the library is told of a pyramid. It numbers the levels the other way
 * round: its highest level is the full size, and each one below is half the
 * one above.
 */
export interface SourceShape {
  readonly width: number;
  readonly height: number;
  readonly tileSize: number;
  readonly tileOverlap: 0;
  readonly minLevel: 0;
  readonly maxLevel: number;
}

/** The shape of a pyramid as the library is told it. */
export function sourceShape(pyramid: Pyramid): SourceShape {
  return {
    width: pyramid.width,
    height: pyramid.height,
    tileSize: pyramid.tileSize,
    tileOverlap: 0,
    minLevel: 0,
    maxLevel: pyramid.levels.length - 1,
  };
}

/**
 * The tile of the pyramid that the library asks for by its level, column and row,
 * or null when the pyramid has no such tile.
 */
export function tileOfLibrary(pyramid: Pyramid, libraryLevel: number, col: number, row: number): TileAddress | null {
  const level = pyramid.levels.length - 1 - libraryLevel;
  const size = pyramid.levels[level];
  if (size === undefined || !Number.isInteger(col) || !Number.isInteger(row) || col < 0 || row < 0) {
    return null;
  }
  const inLevel = col < Math.ceil(size.width / pyramid.tileSize) && row < Math.ceil(size.height / pyramid.tileSize);
  return inLevel ? { level, col, row } : null;
}

/** The size in pixels of the image of a tile; the tiles of the last column and row are cut short. */
export function tileSizeOf(pyramid: Pyramid, tile: TileAddress): Size {
  const size = pyramid.levels[tile.level] ?? { width: 0, height: 0 };
  return {
    width: Math.max(0, Math.min(pyramid.tileSize, size.width - tile.col * pyramid.tileSize)),
    height: Math.max(0, Math.min(pyramid.tileSize, size.height - tile.row * pyramid.tileSize)),
  };
}

/** The name of a tile of a channel under the tiles of its section: `<channel>/<level>/<col>_<row>`. */
export function tileKey(channel: number, tile: TileAddress): string {
  return `${String(channel)}/${String(tile.level)}/${String(tile.col)}_${String(tile.row)}`;
}

/** The path the app serves the tiles of a section under. */
export function tilesBase(folder: string, stem: string, detection = false): string {
  return `${detection ? "tiles_detection" : "tiles"}/${encodeURIComponent(folder)}/${encodeURIComponent(stem)}`;
}

/**
 * The address of the tile of a key. The revision tells one building of the
 * tiles from the next, and the attempt one try at loading from the one before
 * it, so that no answer kept from an earlier one is shown.
 */
export function tileUrl(base: string, key: string, revision: number, attempt = 0): string {
  return `${base}/${key}.png?v=${String(revision)}${attempt > 0 ? `.${String(attempt)}` : ""}`;
}

/** A colour as its share of red, green and blue, each from 0 to 1. */
export type Tint = readonly [red: number, green: number, blue: number];

/** A tint the viewer offers, by the name it is chosen by. */
export interface NamedTint {
  readonly name: string;
  readonly tint: Tint;
}

/** The tints a channel can be given, in the order they are offered. */
export const TINTS: readonly NamedTint[] = [
  { name: "Gray", tint: [1, 1, 1] },
  { name: "Blue", tint: [0.3, 0.55, 1] },
  { name: "Green", tint: [0.2, 1, 0.3] },
  { name: "Red", tint: [1, 0.25, 0.2] },
  { name: "Magenta", tint: [1, 0.25, 1] },
  { name: "Yellow", tint: [1, 0.9, 0.2] },
  { name: "Cyan", tint: [0.2, 0.95, 1] },
];

/** How one channel of a section is shown. */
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

/** A tint as a CSS colour. */
export function tintCss(tint: Tint): string {
  const [red, green, blue] = tint.map((share) => String(Math.round(Math.min(1, Math.max(0, share)) * 255)));
  return `rgb(${red ?? "255"}, ${green ?? "255"}, ${blue ?? "255"})`;
}

/** The name of a tint, or "Custom" for one that is not offered. */
export function tintName(tint: Tint): string {
  return TINTS.find((named) => named.tint.every((share, index) => share === tint[index]))?.name ?? "Custom";
}

/** One channel as it goes into the picture of a tile. */
export interface Layer {
  readonly channel: number;
  readonly tint: Tint;
}

/** The channels of a pyramid that are shown, in order, each with its tint. */
export function layersOf(settings: readonly ChannelSetting[], pyramid: Pyramid): Layer[] {
  return settings.flatMap((setting, channel) => (setting.visible && channel < pyramid.channels ? [{ channel, tint: setting.tint }] : []));
}

/** Whether a tint leaves a channel as it is, so that the image of its tile needs no colouring. */
export function isGray(tint: Tint): boolean {
  return tint.every((share) => share === 1);
}

/**
 * A name for the picture the layers make of a tile, by which the library
 * keeps it: the same layers of the same building of the tiles give the same
 * name, and any change of them another.
 */
export function pictureKey(base: string, revision: number, layers: readonly Layer[], tile: TileAddress): string {
  const look = layers.map((layer) => `${String(layer.channel)}:${tintCss(layer.tint)}`).join(";");
  return `${base}/${String(tile.level)}/${String(tile.col)}_${String(tile.row)}?v=${String(revision)}&look=${encodeURIComponent(look)}`;
}

/** A place of an overlay image in the section: `x' = a·x + c·y + e`, `y' = b·x + d·y + f`. */
export type Affine = readonly [a: number, b: number, c: number, d: number, e: number, f: number];

/** The transform that lays an image of one size over a rectangle of the section. */
export function affineOnto(image: Size, rect: Rect): Affine {
  return [rect.width / image.width, 0, 0, rect.height / image.height, rect.x, rect.y];
}

/** A transform of the section followed by the view: from pixels of an overlay image to pixels of the screen. */
export function screenAffine(view: View, viewer: Size, affine: Affine): Affine {
  const [a, b, c, d, e, f] = affine;
  const origin = toScreen(view, viewer, { x: e, y: f });
  return [a * view.scale, b * view.scale, c * view.scale, d * view.scale, origin.x, origin.y];
}

/** A transform as CSS takes one, for an element whose origin is its top left corner. */
export function cssMatrix(affine: Affine): string {
  return `matrix(${affine.map((value) => String(Number(value.toFixed(6)))).join(", ")})`;
}

/** A scale as the percentage the viewer reads. */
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
