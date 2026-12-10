import { constants, createReadStream } from "node:fs";
import { copyFile, lstat, mkdir, open, realpath, rm, symlink } from "node:fs/promises";
import { dirname, join, sep } from "node:path";
import { createGunzip } from "node:zlib";

import { BuildError } from "./download.mjs";

export interface UnpackLimits {
  /** The most the archive may hold once decompressed, headers included. */
  readonly maxBytes: number;
  readonly maxEntries: number;
  readonly maxFileBytes: number;
}

export const UNPACK_LIMITS: UnpackLimits = {
  maxBytes: 2 * 1024 * 1024 * 1024,
  maxEntries: 60_000,
  maxFileBytes: 512 * 1024 * 1024,
};

const BLOCK = 512;
const MAX_NAME_BYTES = 4096;

function refuse(why: string): never {
  throw new BuildError("archive", why);
}

/** The decompressed bytes of an archive, taken a counted number at a time. */
class Bytes {
  readonly #source: AsyncIterator<Buffer>;
  readonly #limit: number;
  #held: Buffer = Buffer.alloc(0);
  #seen = 0;

  constructor(source: AsyncIterable<Buffer>, limit: number) {
    this.#source = source[Symbol.asyncIterator]();
    this.#limit = limit;
  }

  async #more(): Promise<boolean> {
    const next = await this.#source.next();
    if (next.done === true) {
      return false;
    }
    this.#seen += next.value.length;
    if (this.#seen > this.#limit) {
      refuse("The archive holds more than an interpreter does");
    }
    this.#held = this.#held.length === 0 ? next.value : Buffer.concat([this.#held, next.value]);
    return true;
  }

  /** The next `count` bytes; null when the archive ends before the first of them. */
  async take(count: number): Promise<Buffer | null> {
    while (this.#held.length < count) {
      if (!(await this.#more())) {
        if (this.#held.length === 0) {
          return null;
        }
        refuse("The archive ends in the middle of an entry");
      }
    }
    const taken = this.#held.subarray(0, count);
    this.#held = this.#held.subarray(count);
    return taken;
  }

  /** The next `count` bytes in the pieces they arrive in. */
  async *pieces(count: number): AsyncGenerator<Buffer> {
    let left = count;
    while (left > 0) {
      if (this.#held.length === 0 && !(await this.#more())) {
        refuse("The archive ends in the middle of a file");
      }
      const piece = this.#held.subarray(0, left);
      this.#held = this.#held.subarray(piece.length);
      left -= piece.length;
      yield piece;
    }
  }

  async skip(count: number): Promise<void> {
    for await (const _piece of this.pieces(count)) {
      // Passed over.
    }
  }
}

function text(field: Buffer): string {
  const end = field.indexOf(0);
  return field.subarray(0, end === -1 ? field.length : end).toString("utf8");
}

function octal(field: Buffer): number {
  const written = text(field).trim();
  if (written === "") {
    return 0;
  }
  if (!/^[0-7]+$/.test(written)) {
    refuse("A number of the archive is not written as tar writes one");
  }
  const value = Number.parseInt(written, 8);
  return Number.isSafeInteger(value) ? value : refuse("A number of the archive is too large");
}

function checksumHolds(header: Buffer): boolean {
  let sum = 0;
  for (let at = 0; at < BLOCK; at++) {
    sum += at >= 148 && at < 156 ? 0x20 : (header[at] ?? 0);
  }
  return sum === octal(header.subarray(148, 156));
}

/**
 * The parts of a path of the archive under the folder it is unpacked in. A
 * path that is absolute, names a drive, or steps out of where it starts is
 * refused; the folder itself is an empty list.
 */
export function partsUnder(path: string): string[] {
  if (path.startsWith("/") || /[\\\0]/.test(path) || /^[A-Za-z]:/.test(path)) {
    refuse("A path of the archive is not one inside it");
  }
  const parts = path.split("/").filter((part) => part !== "" && part !== ".");
  if (parts.includes("..")) {
    refuse("A path of the archive leads out of it");
  }
  return parts;
}

/** Where a link in the archive leads, as parts from the top of the archive. */
function linkTarget(from: readonly string[], target: string): string[] {
  if (target === "" || target.startsWith("/") || /[\\\0]/.test(target) || /^[A-Za-z]:/.test(target)) {
    refuse("A link of the archive leads out of it");
  }
  const at = from.slice(0, -1);
  for (const part of target.split("/")) {
    if (part === "..") {
      if (at.pop() === undefined) {
        refuse("A link of the archive leads out of it");
      }
    } else if (part !== "" && part !== ".") {
      at.push(part);
    }
  }
  return at;
}

/** The records of an extended header: `<length> <key>=<value>\n`, the length that of the whole record. */
function paxRecords(data: Buffer): Map<string, string> {
  const records = new Map<string, string>();
  let at = 0;
  while (at < data.length) {
    const space = data.indexOf(0x20, at);
    const length = space === -1 ? Number.NaN : Number(data.subarray(at, space).toString("ascii"));
    if (!Number.isSafeInteger(length) || length <= space - at + 1 || at + length > data.length) {
      refuse("An extended header of the archive cannot be read");
    }
    const record = data.subarray(space + 1, at + length - 1).toString("utf8");
    const equals = record.indexOf("=");
    if (equals > 0) {
      records.set(record.slice(0, equals), record.slice(equals + 1));
    }
    at += length;
  }
  return records;
}

interface Later {
  readonly parts: readonly string[];
  readonly target: string;
}

async function isRealFolder(path: string): Promise<boolean> {
  try {
    return (await lstat(path)).isDirectory();
  } catch {
    return false;
  }
}

/** Make sure every folder above a path under `root` is a folder and no link. */
async function foldersAbove(root: string, parts: readonly string[]): Promise<void> {
  let at = root;
  for (const part of parts.slice(0, -1)) {
    at = join(at, part);
    if (!(await isRealFolder(at))) {
      refuse("A path of the archive passes through something that is no folder");
    }
  }
}

/**
 * Unpack a gzipped tar archive into a folder that is not there yet.
 *
 * Only files, folders and links are taken. Every path stays under the
 * folder; links are made last, after every file is written, and each is then
 * followed to see that it ends inside. The archive is to have been checked
 * against its hash before: this keeps a mistaken or damaged one from writing
 * elsewhere, and bounds what it can fill. A folder that could not be
 * unpacked whole is removed.
 */
export async function unpack(archive: string, folder: string, limits: UnpackLimits = UNPACK_LIMITS, signal?: AbortSignal): Promise<void> {
  await mkdir(dirname(folder), { recursive: true });
  // Fails when the folder is there: nothing is unpacked over what something else left.
  await mkdir(folder);
  const source = createReadStream(archive);
  const gunzip = createGunzip();
  source.on("error", (error) => gunzip.destroy(error));
  source.pipe(gunzip);
  try {
    await unpackInto(new Bytes(gunzip, limits.maxBytes), folder, limits, signal);
  } catch (error) {
    await rm(folder, { recursive: true, force: true });
    if (error instanceof BuildError || signal?.aborted === true) {
      throw error;
    }
    throw new BuildError("archive", error instanceof Error ? error.message : String(error));
  } finally {
    source.destroy();
    gunzip.destroy();
  }
}

async function unpackInto(bytes: Bytes, folder: string, limits: UnpackLimits, signal: AbortSignal | undefined): Promise<void> {
  const root = await realpath(folder);
  const links: Later[] = [];
  const copies: Later[] = [];
  let entries = 0;
  let longName: string | null = null;
  let longLink: string | null = null;
  let pax = new Map<string, string>();

  for (;;) {
    signal?.throwIfAborted();
    const header = await bytes.take(BLOCK);
    if (header === null || header.every((byte) => byte === 0)) {
      break;
    }
    if (!checksumHolds(header)) {
      refuse("The archive is damaged");
    }
    if (++entries > limits.maxEntries) {
      refuse("The archive holds more entries than an interpreter does");
    }
    const size = pax.has("size") ? Number(pax.get("size")) : octal(header.subarray(124, 136));
    if (!Number.isSafeInteger(size) || size < 0) {
      refuse("A size of the archive cannot be read");
    }
    const padded = Math.ceil(size / BLOCK) * BLOCK;
    const type = String.fromCharCode(header[156] ?? 0);

    if (type === "x" || type === "L" || type === "K") {
      if (size > MAX_NAME_BYTES * 4) {
        refuse("A name of the archive is too long");
      }
      const data = (await bytes.take(padded))?.subarray(0, size) ?? refuse("The archive ends in the middle of an entry");
      if (type === "x") {
        pax = paxRecords(data);
      } else if (type === "L") {
        longName = text(data);
      } else {
        longLink = text(data);
      }
      continue;
    }
    if (type === "g") {
      await bytes.skip(padded);
      continue;
    }

    const prefix = text(header.subarray(345, 500));
    const short = text(header.subarray(0, 100));
    const name = pax.get("path") ?? longName ?? (prefix === "" ? short : `${prefix}/${short}`);
    const linked = pax.get("linkpath") ?? longLink ?? text(header.subarray(157, 257));
    const mode = octal(header.subarray(100, 108));
    longName = null;
    longLink = null;
    pax = new Map();
    if (Buffer.byteLength(name) > MAX_NAME_BYTES) {
      refuse("A name of the archive is too long");
    }
    const parts = partsUnder(name);
    const path = join(root, ...parts);

    if (type === "5") {
      await bytes.skip(padded);
      await mkdir(path, { recursive: true });
    } else if (type === "0" || type === "\0") {
      if (parts.length === 0) {
        refuse("A file of the archive has no name");
      }
      if (size > limits.maxFileBytes) {
        refuse("A file of the archive is larger than any of an interpreter");
      }
      await mkdir(dirname(path), { recursive: true });
      // "wx": a second entry of the same name is refused, and nothing is written through what is there.
      const file = await open(path, "wx", (mode & 0o111) === 0 ? 0o644 : 0o755);
      try {
        for await (const piece of bytes.pieces(size)) {
          await file.write(piece);
        }
      } finally {
        await file.close();
      }
      await bytes.skip(padded - size);
    } else if (type === "2" || type === "1") {
      await bytes.skip(padded);
      if (parts.length === 0) {
        refuse("A link of the archive has no name");
      }
      if (type === "2") {
        linkTarget(parts, linked);
        links.push({ parts, target: linked });
      } else {
        copies.push({ parts, target: join(root, ...partsUnder(linked)) });
      }
    } else {
      refuse("The archive holds something that is neither a file, a folder nor a link");
    }
  }

  for (const copy of copies) {
    signal?.throwIfAborted();
    const from = await lstat(copy.target).catch(() => null);
    if (from === null || !from.isFile()) {
      refuse("A link of the archive names no file of it");
    }
    await mkdir(join(root, ...copy.parts.slice(0, -1)), { recursive: true });
    await copyFile(copy.target, join(root, ...copy.parts), constants.COPYFILE_EXCL);
  }
  for (const link of links) {
    signal?.throwIfAborted();
    await mkdir(join(root, ...link.parts.slice(0, -1)), { recursive: true });
    await foldersAbove(root, link.parts);
    await symlink(link.target, join(root, ...link.parts));
  }
  // A link can lead through another: where each ends is only known once all are made.
  for (const link of links) {
    const end = await realpath(join(root, ...link.parts)).catch(() => null);
    if (end !== null && end !== root && !end.startsWith(root + sep)) {
      refuse("A link of the archive leads out of it");
    }
  }
}
