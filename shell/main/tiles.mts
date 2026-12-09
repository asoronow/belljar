import { readFile, realpath } from "node:fs/promises";
import { isAbsolute, join, sep } from "node:path";

import { APP_HOST, APP_SCHEME } from "./assets.mjs";

/**
 * The image tiles of a section, as the window is served them.
 *
 * A project keeps the tiles of each section under `tiles/<stem>/`: a
 * `meta.json`, and the tiles of each channel and level as
 * `<channel>/<level>/<col>_<row>.png`. The window names a file by the folder
 * of the project and the stem, as
 * `belljar://app/tiles/<folder>/<stem>/meta.json` and
 * `belljar://app/tiles/<folder>/<stem>/<channel>/<level>/<col>_<row>.png`,
 * with the folder and the stem each written as one encoded segment. Nothing
 * else under a project is served, and nothing of a folder the window was not
 * shown or did not choose.
 */

export const TILES_PATH = "/tiles/";

export interface TileRequest {
  readonly folder: string;
  readonly stem: string;
  /** The path of the file under the tiles of the section, as its segments. */
  readonly file: readonly string[];
  readonly contentType: string;
}

export interface TileFile {
  readonly path: string;
  readonly contentType: string;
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

/** Whether a URL is one of the tiles path, whatever it names there. */
export function isTileUrl(url: string): boolean {
  try {
    const parsed = new URL(url);
    return parsed.protocol === `${APP_SCHEME}:` && parsed.host === APP_HOST && parsed.pathname.startsWith(TILES_PATH);
  } catch {
    return false;
  }
}

/**
 * What a URL of the tiles path names, or null when it is not written as the
 * meta or a tile of a section of an absolute folder.
 */
export function parseTileUrl(url: string): TileRequest | null {
  if (!isTileUrl(url)) {
    return null;
  }
  const [rawFolder, rawStem, ...file] = new URL(url).pathname.slice(TILES_PATH.length).split("/");
  const folder = rawFolder === undefined ? null : decoded(rawFolder);
  const stem = rawStem === undefined ? null : decoded(rawStem);
  if (folder === null || stem === null || folder.includes("\0") || !isAbsolute(folder) || !STEM.test(stem)) {
    return null;
  }
  if (file.length === 1 && file[0] === "meta.json") {
    return { folder, stem, file, contentType: "application/json; charset=utf-8" };
  }
  const [channel, level, tile] = file;
  if (file.length === 3 && channel !== undefined && level !== undefined && tile !== undefined) {
    if (INDEX.test(channel) && INDEX.test(level) && TILE.test(tile)) {
      return { folder, stem, file, contentType: "image/png" };
    }
  }
  return null;
}

/**
 * The file a request names, or null when the folder is not known to the
 * window, the file is not there, or a link leads it out of the tiles of the
 * project.
 */
export async function tileFile(request: TileRequest, knows: (folder: string) => boolean): Promise<TileFile | null> {
  if (!knows(request.folder) || !STEM.test(request.stem)) {
    return null;
  }
  try {
    const tiles = join(await realpath(request.folder), "tiles");
    const path = await realpath(join(request.folder, "tiles", request.stem, ...request.file));
    return path.startsWith(tiles + sep) ? { path, contentType: request.contentType } : null;
  } catch {
    return null;
  }
}

/**
 * The meta of the tiles of a section as it was written, or null while there
 * is none to read: before the tiles are built, and for the moment in which
 * they are being replaced.
 */
export async function readTileMeta(folder: string, stem: string, knows: (folder: string) => boolean): Promise<unknown> {
  if (!STEM.test(stem)) {
    return null;
  }
  const file = await tileFile({ folder, stem, file: ["meta.json"], contentType: "application/json" }, knows);
  if (file === null) {
    return null;
  }
  try {
    return JSON.parse(await readFile(file.path, "utf8"));
  } catch {
    return null;
  }
}

export function isStem(value: unknown): value is string {
  return typeof value === "string" && STEM.test(value);
}
