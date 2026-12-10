import type { BigIntStats } from "node:fs";
import { readFile, realpath, stat } from "node:fs/promises";
import { isAbsolute, join, sep } from "node:path";

import { isRecord } from "../api.mjs";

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
 * segment, and asks for the meta through the bridge. Nothing else under a
 * project is given, and nothing of a folder the window was not shown or did
 * not choose.
 */

export const TILES_PATH = "/tiles/";
export const META_SIZE_LIMIT = 256 * 1024;
export const TILE_SIZE_LIMIT = 8 * 1024 * 1024;

export interface TileRequest {
  readonly folder: string;
  readonly stem: string;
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
    return parsed.protocol === `${APP_SCHEME}:` && parsed.host === APP_HOST && parsed.pathname.startsWith(TILES_PATH);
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
  const [rawFolder, rawStem, ...file] = new URL(url).pathname.slice(TILES_PATH.length).split("/");
  const folder = rawFolder === undefined ? null : decoded(rawFolder);
  const stem = rawStem === undefined ? null : decoded(rawStem);
  if (folder === null || stem === null || folder.includes("\0") || !isAbsolute(folder) || !isStem(stem)) {
    return null;
  }
  const [channel, level, tile] = file;
  if (file.length !== 3 || channel === undefined || level === undefined || tile === undefined) {
    return null;
  }
  return INDEX.test(channel) && INDEX.test(level) && TILE.test(tile) ? { folder, stem, file: [channel, level, tile] } : null;
}

export type TileMeta =
  | { readonly tiles: "none" }
  | { readonly tiles: "unreadable" }
  | { readonly tiles: "ready"; readonly meta: Record<string, unknown> }
  | { readonly tiles: "stale"; readonly meta: Record<string, unknown> };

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
  file: readonly string[],
  knows: (folder: string) => boolean,
): Promise<Found | null> {
  if (!knows(folder) || !isStem(stem)) {
    return null;
  }
  try {
    const tiles = join(await realpath(folder), "tiles");
    const path = await realpath(join(folder, "tiles", stem, ...file));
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
  const found = await fileUnderTiles(request.folder, request.stem, request.file, knows);
  return found !== null && found.size <= TILE_SIZE_LIMIT ? found.path : null;
}

export const STAT_TIMEOUT_MS = 2_000;

/** A number of the meta as it is written there. */
class NumberText {
  constructor(readonly text: string) {}
}

// The images of a section in the order the server prefers them for its tiles. The first two
// are kept in the project, in the folder of their name, as `<stem>.tif`.
const SOURCE_KINDS = ["sharpened", "max", "source"] as const;
const WHOLE = /^(?:0|[1-9]\d*)$/;

/**
 * The parts of a path the meta records of an image kept inside the project:
 * a relative one, written with forward slashes, that names nothing above
 * where it starts. Any other is null, and is not looked at.
 */
export function partsInside(path: unknown): readonly string[] | null {
  if (typeof path !== "string" || path === "" || path.startsWith("/") || /[\\\0]/.test(path) || /^[A-Za-z]:/.test(path)) {
    return null;
  }
  const parts = path.split("/");
  return parts.every((part) => part !== "" && part !== "." && part !== "..") ? parts : null;
}

/** A file under a folder, by the parts of its path from there, or null when it is not there or a link leads it out. */
async function fileInside(root: string, parts: readonly string[]): Promise<BigIntStats | null> {
  const looked = (async (): Promise<BigIntStats | null> => {
    try {
      const path = await realpath(join(root, ...parts));
      if (!path.startsWith(root + sep)) {
        return null;
      }
      const found = await stat(path, { bigint: true });
      return found.isFile() ? found : null;
    } catch {
      return null;
    }
  })();
  // A folder on a drive that has gone away can keep a look waiting for as long as it likes.
  let timer: NodeJS.Timeout | undefined;
  const late = new Promise<null>((resolve) => {
    timer = setTimeout(resolve, STAT_TIMEOUT_MS, null);
  });
  try {
    return await Promise.race([looked, late]);
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Whether the server would build the tiles of a section anew, as far as the
 * project itself tells: an image it prefers to the one they were made of is
 * there now, or that image, kept inside the project, has another size or
 * time of change than the meta records. An image kept elsewhere is not
 * looked at; the server tells of it when it is asked to build.
 */
async function isStale(folder: string, stem: string, meta: unknown): Promise<boolean> {
  const source = isRecord(meta) ? meta["source"] : null;
  if (!isRecord(source)) {
    return false;
  }
  const rank = SOURCE_KINDS.findIndex((kind) => kind === source["kind"]);
  if (rank < 0) {
    return false;
  }
  let root: string;
  try {
    root = await realpath(folder);
  } catch {
    return false;
  }
  for (const preferred of SOURCE_KINDS.slice(0, rank)) {
    if ((await fileInside(root, [preferred, `${stem}.tif`])) !== null) {
      return true;
    }
  }
  const parts = partsInside(source["path"]);
  const { size_bytes: size, mtime_ns: changed } = source;
  if (parts === null || typeof size !== "number" || !Number.isSafeInteger(size) || size < 0 || !(changed instanceof NumberText) || !WHOLE.test(changed.text)) {
    return false;
  }
  const found = await fileInside(root, parts);
  return found !== null && (found.size !== BigInt(size) || found.mtimeNs !== BigInt(changed.text));
}

/**
 * A time in nanoseconds is larger than a number holds exactly, so every
 * `mtime_ns` that is a number is kept as the text the meta writes it in.
 */
function keepTimeText(key: string, value: unknown, context?: { readonly source?: unknown }): unknown {
  return key === "mtime_ns" && typeof value === "number" && typeof context?.source === "string" ? new NumberText(context.source) : value;
}

/**
 * The meta of the tiles of a section, holding only what a viewer reads of
 * one. There is none before the tiles are built and for the moment in which
 * they are being replaced. One that is there and is larger than a meta can
 * be, or is not a meta within the bounds of a pyramid, is unreadable: the
 * tiles are to be built again. So are those of an image that has changed
 * since, which are stale.
 */
export async function readTileMeta(folder: string, stem: string, knows: (folder: string) => boolean): Promise<TileMeta> {
  const found = await fileUnderTiles(folder, stem, ["meta.json"], knows);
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
    const meta: unknown = JSON.parse(text, keepTimeText);
    const pyramid = parsePyramid(meta);
    if (pyramid === null) {
      return { tiles: "unreadable" };
    }
    return { tiles: (await isStale(folder, stem, meta)) ? "stale" : "ready", meta: metaOf(pyramid) };
  } catch {
    return { tiles: "unreadable" };
  }
}
