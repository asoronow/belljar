import { readFile } from "node:fs/promises";

import { CONTENT_SECURITY_POLICY, resolveAsset } from "./assets.mjs";
import { isTileUrl, parseTileUrl, tileFile } from "./tiles.mjs";

/**
 * What the window is answered with for a URL of its scheme: a file of the
 * window itself, or a tile of a project it knows. A URL of the tiles path is
 * answered from the tiles or not at all; it is never looked up among the
 * files of the window.
 */

export interface ServeOptions {
  /** The folder the files of the window are in. */
  readonly rendererRoot: string;
  /** Whether a folder is one whose tiles the window may have. */
  knowsFolder(folder: string): boolean;
}

const NOT_FOUND = 404;

function headers(contentType: string, more: Readonly<Record<string, string>> = {}): Record<string, string> {
  return {
    "content-type": contentType,
    "content-security-policy": CONTENT_SECURITY_POLICY,
    "x-content-type-options": "nosniff",
    ...more,
  };
}

async function fileResponse(path: string | null, fileHeaders: Record<string, string>): Promise<Response> {
  if (path === null) {
    return new Response(null, { status: NOT_FOUND });
  }
  let body: Uint8Array<ArrayBuffer>;
  try {
    body = new Uint8Array(await readFile(path));
  } catch {
    return new Response(null, { status: NOT_FOUND });
  }
  return new Response(body, { headers: fileHeaders });
}

/** A tile is written again when its section is built again, so the window keeps no copy of one. */
async function tileResponse(url: string, knows: (folder: string) => boolean): Promise<Response> {
  const named = parseTileUrl(url);
  return fileResponse(named === null ? null : await tileFile(named, knows), headers("image/png", { "cache-control": "no-store" }));
}

function assetResponse(root: string, url: string): Promise<Response> {
  const asset = resolveAsset(root, url);
  return fileResponse(asset?.path ?? null, headers(asset?.contentType ?? "application/octet-stream"));
}

/** Make the handler of the scheme of the window. */
export function createServe(options: ServeOptions): (request: Request) => Promise<Response> {
  return (request) =>
    isTileUrl(request.url)
      ? tileResponse(request.url, (folder) => options.knowsFolder(folder))
      : assetResponse(options.rendererRoot, request.url);
}
