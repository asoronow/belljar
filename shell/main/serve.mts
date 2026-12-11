import { randomBytes } from "node:crypto";
import { readFile } from "node:fs/promises";

import { CONTENT_SECURITY_POLICY, STYLE_NONCE_META, contentSecurityPolicy, resolveAsset } from "./assets.mjs";
import { isTileUrl, parseTileUrl, tileFile } from "./tiles.mjs";

/**
 * What the window is answered with for a URL of its scheme: a file of the
 * window itself, or a tile of a project it knows. A URL of the tiles path is
 * answered from the tiles or not at all; it is never looked up among the
 * files of the window.
 */

/** What the handler of the scheme serves from. */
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

/** A page is served with a nonce made for this one load, written into it and into its policy. */
async function pageResponse(path: string, contentType: string): Promise<Response> {
  let page: string;
  try {
    page = await readFile(path, "utf8");
  } catch {
    return new Response(null, { status: NOT_FOUND });
  }
  const nonce = randomBytes(16).toString("base64");
  return new Response(page.replace(STYLE_NONCE_META, STYLE_NONCE_META.replace('content=""', `content="${nonce}"`)), {
    headers: headers(contentType, { "content-security-policy": contentSecurityPolicy(nonce) }),
  });
}

function assetResponse(root: string, url: string): Promise<Response> {
  const asset = resolveAsset(root, url);
  if (asset?.contentType.startsWith("text/html") === true) {
    return pageResponse(asset.path, asset.contentType);
  }
  return fileResponse(asset?.path ?? null, headers(asset?.contentType ?? "application/octet-stream"));
}

/** Make the handler of the scheme of the window. */
export function createServe(options: ServeOptions): (request: Request) => Promise<Response> {
  return (request) =>
    isTileUrl(request.url)
      ? tileResponse(request.url, (folder) => options.knowsFolder(folder))
      : assetResponse(options.rendererRoot, request.url);
}
