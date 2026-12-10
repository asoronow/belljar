import { readFile, realpath, stat } from "node:fs/promises";
import { isAbsolute, join, sep } from "node:path";

import { metaOf, parsePyramid } from "../renderer/pyramid.mjs";
import { APP_HOST, APP_SCHEME } from "./assets.mjs";

/**
 * The image tiles of a section, as the window is given them.
 *
 * A project keeps the tiles of each section under `tiles/<stem>/`: a
 * `meta.json`, and the tiles of each channel and level as
 * `<channel>/<level>/<col>_<row>.png`. The window loads a tile as an image
 * from `belljar://app/tiles/<folder>/<stem>/<channel>/<level>/<col>_<row>.png`,
 * with the folder of the project and the stem each written as one encoded
 * segment, and asks for the meta through the bridge. A section that has a
 * second image, the one its cells are detected in, keeps the tiles of that
 * one the same way under `tiles_detection/<stem>/`, loaded from
 * `belljar://app/tiles_detection/...`. Nothing else under a project is given,
 * and nothing of a folder the window was not shown or did not choose.
 */

/** The folders of a project that hold tiles, by the image of a section they are of. */
export const TILE_FOLDERS = { alignment: "tiles", detection: "tiles_detection" } as const;
export type TileImage = keyof typeof TILE_FOLDERS;
export const TILES_PATH = "/tiles/";
export const DETECTION_TILES_PATH = "/tiles_detection/";
export const META_SIZE_LIMIT = 256 * 1024;
export const TILE_SIZE_LIMIT = 8 * 1024 * 1024;

export interface TileRequest {
  readonly folder: string;
  readonly stem: string;
  /** The image of the section the tile is of; the alignment image when left out. */
  readonly image?: TileImage;
  /** The place of the tile under the tiles of the section: channel, level, and its file. */
  readonly file: readonly [channel: string, level: string, tile: string];
}

// The server names every output of a section by its stem, which it keeps to these characters.
const STEM = /^[^./\\\0]+$/;
const INDEX = /^(?:0|[1-9]\d{0,5})$/;
const TILE = /^(?:0|[1-9]\d{0,5})_(?:0|[1-9]\d{0,5})\.png$/;

function decoded(segment: string): string | null {
  try {
    return decodeURIComponent(segment);
  } catch {
    return null;
  }
}

export function isStem(value: unknown): value is string {
  return typeof value === "string" && STEM.test(value);
}

/** Whether a URL is one of the tiles path, whatever it names there. */
export function isTileUrl(url: string): boolean {
  try {
    const parsed = new URL(url);
    const tiles = parsed.pathname.startsWith(TILES_PATH) || parsed.pathname.startsWith(DETECTION_TILES_PATH);
    return parsed.protocol === `${APP_SCHEME}:` && parsed.host === APP_HOST && tiles;
  } catch {
    return false;
  }
}

/**
 * The tile a URL of the tiles path names, or null when it is not written as
 * a tile of a section of an absolute folder.
 */
export function parseTileUrl(url: string): TileRequest | null {
  if (!isTileUrl(url)) {
    return null;
  }
  const { pathname } = new URL(url);
  const image: TileImage = pathname.startsWith(TILES_PATH) ? "alignment" : "detection";
  const [rawFolder, rawStem, ...file] = pathname.slice((image === "alignment" ? TILES_PATH : DETECTION_TILES_PATH).length).split("/");
  const folder = rawFolder === undefined ? null : decoded(rawFolder);
  const stem = rawStem === undefined ? null : decoded(rawStem);
  if (folder === null || stem === null || folder.includes("\0") || !isAbsolute(folder) || !isStem(stem)) {
    return null;
  }
  const [channel, level, tile] = file;
  if (file.length !== 3 || channel === undefined || level === undefined || tile === undefined) {
    return null;
  }
  return INDEX.test(channel) && INDEX.test(level) && TILE.test(tile) ? { folder, stem, ...(image === "detection" ? { image } : {}), file: [channel, level, tile] } : null;
}

export type TileMeta =
  | { readonly tiles: "none" }
  | { readonly tiles: "unreadable" }
  | { readonly tiles: "ready"; readonly meta: Record<string, unknown> };

interface Found {
  readonly path: string;
  readonly size: number;
}

/**
 * A file under the tiles of a section, or null when the folder is not known
 * to the window, the file is not there, or a link leads it out of the tiles
 * of the project.
 */
async function fileUnderTiles(
  folder: string,
  stem: string,
  image: TileImage,
  file: readonly string[],
  knows: (folder: string) => boolean,
): Promise<Found | null> {
  if (!knows(folder) || !isStem(stem)) {
    return null;
  }
  try {
    const tiles = join(await realpath(folder), TILE_FOLDERS[image]);
    const path = await realpath(join(folder, TILE_FOLDERS[image], stem, ...file));
    if (!path.startsWith(tiles + sep)) {
      return null;
    }
    const found = await stat(path);
    return found.isFile() ? { path, size: found.size } : null;
  } catch {
    return null;
  }
}

/** The file of a tile, or null when the window is not given it: one larger than a tile can be among them. */
export async function tileFile(request: TileRequest, knows: (folder: string) => boolean): Promise<string | null> {
  const [channel, level, tile] = request.file;
  if (!INDEX.test(channel) || !INDEX.test(level) || !TILE.test(tile)) {
    return null;
  }
  const found = await fileUnderTiles(request.folder, request.stem, request.image ?? "alignment", request.file, knows);
  return found !== null && found.size <= TILE_SIZE_LIMIT ? found.path : null;
}

/**
 * The meta of the tiles of a section, holding only what a viewer reads of
 * one. There is none before the tiles are built and for the moment in which
 * they are being replaced. One that is there and is larger than a meta can
 * be, or is not a meta within the bounds of a pyramid, is unreadable: the
 * tiles are to be built again. Whether the image they were made of has
 * changed since is the server's to tell.
 */
export async function readTileMeta(
  folder: string,
  stem: string,
  knows: (folder: string) => boolean,
  image: TileImage = "alignment",
): Promise<TileMeta> {
  const found = await fileUnderTiles(folder, stem, image, ["meta.json"], knows);
  if (found === null) {
    return { tiles: "none" };
  }
  if (found.size > META_SIZE_LIMIT) {
    return { tiles: "unreadable" };
  }
  let text: string;
  try {
    text = await readFile(found.path, "utf8");
  } catch {
    // Gone between the look and the read, as when the tiles are being replaced.
    return { tiles: "none" };
  }
  try {
    const pyramid = parsePyramid(JSON.parse(text));
    return pyramid === null ? { tiles: "unreadable" } : { tiles: "ready", meta: metaOf(pyramid) };
  } catch {
    return { tiles: "unreadable" };
  }
}
