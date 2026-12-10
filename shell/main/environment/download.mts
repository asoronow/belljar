import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { mkdir, open, rename, rm, stat } from "node:fs/promises";
import { request as httpRequest, type IncomingMessage } from "node:http";
import { request as httpsRequest } from "node:https";
import { dirname } from "node:path";
import { pipeline } from "node:stream/promises";

import type { FailureReason } from "./layout.mjs";

/** A step of a build that came to nothing, with what kind of failure it was. */
export class BuildError extends Error {
  readonly reason: FailureReason;

  constructor(reason: FailureReason, message: string) {
    super(message);
    this.name = "BuildError";
    this.reason = reason;
  }
}

export interface DownloadOptions {
  readonly url: string;
  /** Where the whole file ends up; what has arrived of it is kept beside it as `<dest>.part`. */
  readonly dest: string;
  readonly size: number;
  readonly sha256: string;
  readonly signal: AbortSignal;
  onProgress(received: number, total: number): void;
  /** How long the server may send nothing before the download is given up. */
  readonly idleTimeoutMs?: number;
}

const LOOPBACK = new Set(["127.0.0.1", "localhost", "[::1]"]);

export async function sha256Of(path: string, signal?: AbortSignal): Promise<string> {
  const hash = createHash("sha256");
  await pipeline(createReadStream(path), hash, signal === undefined ? {} : { signal });
  return hash.digest("hex");
}

async function sizeOf(path: string): Promise<number | null> {
  try {
    const found = await stat(path);
    return found.isFile() ? found.size : null;
  } catch {
    return null;
  }
}

function get(url: URL, from: number, options: DownloadOptions): Promise<IncomingMessage> {
  return new Promise((resolve, reject) => {
    const send = url.protocol === "https:" ? httpsRequest : httpRequest;
    const request = send(
      url,
      { method: "GET", headers: from > 0 ? { Range: `bytes=${String(from)}-` } : {}, signal: options.signal, timeout: options.idleTimeoutMs ?? 60_000 },
      resolve,
    );
    request.on("timeout", () => {
      request.destroy(new Error("The server sent nothing for too long"));
    });
    request.on("error", reject);
    request.end();
  });
}

/** Write what a response sends after the first `from` bytes of the part, and never more than the file is to hold. */
async function receive(response: IncomingMessage, part: string, from: number, options: DownloadOptions): Promise<void> {
  let received = from;
  // The listeners are set before anything is awaited: a connection that breaks while the
  // file is opened would otherwise go unnoticed. Each piece is written as it arrives, the
  // writes one after another, so that what came before a break is kept.
  const opened = open(part, from > 0 ? "a" : "w");
  let written: Promise<unknown> = opened;
  try {
    await new Promise<void>((resolve, reject) => {
      const stop = (): void => {
        response.destroy(new Error("Stopped"));
      };
      options.signal.addEventListener("abort", stop, { once: true });
      response.on("data", (chunk: Buffer) => {
        received += chunk.length;
        if (received > options.size) {
          response.destroy(new BuildError("mismatch", "More was sent than the file is to hold"));
          return;
        }
        const now = received;
        written = written.then(async () => {
          await (await opened).write(chunk);
          options.onProgress(now, options.size);
        });
        written.catch(() => {
          response.destroy();
        });
      });
      response.on("end", resolve);
      response.on("error", reject);
      response.on("close", () => {
        options.signal.removeEventListener("abort", stop);
        reject(new Error("The connection closed before the file ended"));
      });
    });
  } finally {
    response.destroy();
    try {
      await written;
    } finally {
      await (await opened).close();
    }
  }
}

/**
 * Download a file whose size and SHA-256 are known. What arrived of it
 * before is kept and the rest asked for. The file is put at its place only
 * when all of it hashes as expected; one that does not is removed, so that
 * the next attempt starts from nothing.
 */
export async function download(options: DownloadOptions): Promise<void> {
  const { dest, size, sha256, signal } = options;
  const url = new URL(options.url);
  if (url.protocol !== "https:" && !(url.protocol === "http:" && LOOPBACK.has(url.hostname))) {
    throw new BuildError("download", "Files are downloaded over https only");
  }
  if ((await sizeOf(dest)) === size && (await sha256Of(dest, signal)) === sha256) {
    options.onProgress(size, size);
    return;
  }
  const part = `${dest}.part`;
  await mkdir(dirname(dest), { recursive: true });
  let have = (await sizeOf(part)) ?? 0;
  if (have > size) {
    await rm(part, { force: true });
    have = 0;
  }
  for (let attempt = 0; have < size; attempt++) {
    let response: IncomingMessage;
    try {
      response = await get(url, have, options);
    } catch (error) {
      signal.throwIfAborted();
      throw new BuildError("download", error instanceof Error ? error.message : String(error));
    }
    const status = response.statusCode ?? 0;
    if (status === 416 && have > 0 && attempt === 0) {
      // The part is not a beginning of what the server has now.
      response.resume();
      await rm(part, { force: true });
      have = 0;
      continue;
    }
    if (status !== 200 && status !== 206) {
      response.resume();
      throw new BuildError("download", `The server answered ${String(status)}`);
    }
    try {
      await receive(response, part, status === 206 ? have : 0, options);
    } catch (error) {
      signal.throwIfAborted();
      if (error instanceof BuildError) {
        await rm(part, { force: true });
        throw error;
      }
      throw new BuildError("download", error instanceof Error ? error.message : String(error));
    }
    have = (await sizeOf(part)) ?? 0;
    if (have < size) {
      throw new BuildError("download", "The download ended early");
    }
  }
  if ((await sizeOf(part)) !== size || (await sha256Of(part, signal)) !== sha256) {
    await rm(part, { force: true });
    throw new BuildError("mismatch", "The file downloaded is not the one expected");
  }
  await rename(part, dest);
  options.onProgress(size, size);
}
