import { extname, resolve, sep } from "node:path";

/** The scheme the files of the window are served under. */
export const APP_SCHEME = "belljar";
/** The one host of {@link APP_SCHEME}. */
export const APP_HOST = "app";
/** The origin of the window's own page. */
export const APP_ORIGIN = `${APP_SCHEME}://${APP_HOST}`;

/**
 * The policy a file of the window is served with. A page is served with a
 * nonce of its own, by which the style elements its libraries add are let
 * in; scripts come from the files of the window and nowhere else.
 */
export function contentSecurityPolicy(styleNonce?: string): string {
  return [
    "default-src 'none'",
    "script-src 'self'",
    styleNonce === undefined ? "style-src 'self'" : `style-src 'self' 'nonce-${styleNonce}'`,
    "font-src 'self'",
    "img-src 'self'",
    "base-uri 'none'",
    "form-action 'none'",
    "frame-ancestors 'none'",
  ].join("; ");
}

/** The policy of everything that is not a page. */
export const CONTENT_SECURITY_POLICY = contentSecurityPolicy();

/** Where a page keeps the nonce it is served with, for its script to read. */
export const STYLE_NONCE_META = '<meta name="style-nonce" content="" />';

const CONTENT_TYPES: Readonly<Record<string, string>> = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".woff2": "font/woff2",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
};

/** A file of the window and the content type it is served with. */
export interface Asset {
  readonly path: string;
  readonly contentType: string;
}

/**
 * The file a URL of the window names, or null when it names none the window
 * may have: another host, a path that leaves the root, or a kind of file that
 * is not served.
 */
export function resolveAsset(root: string, url: string): Asset | null {
  let parsed: URL;
  try {
    parsed = new URL(url);
  } catch {
    return null;
  }
  if (parsed.protocol !== `${APP_SCHEME}:` || parsed.host !== APP_HOST) {
    return null;
  }
  let pathname: string;
  try {
    pathname = decodeURIComponent(parsed.pathname);
  } catch {
    return null;
  }
  if (pathname.includes("\0") || pathname.includes("\\")) {
    return null;
  }
  const base = resolve(root);
  const path = resolve(base, `.${pathname === "/" ? "/index.html" : pathname}`);
  const contentType = CONTENT_TYPES[extname(path).toLowerCase()];
  if (!path.startsWith(base + sep) || contentType === undefined) {
    return null;
  }
  return { path, contentType };
}

/** Whether a frame at this URL is the window's own page, whose requests are carried out. */
export function isAppUrl(url: string | undefined): boolean {
  if (url === undefined) {
    return false;
  }
  try {
    const parsed = new URL(url);
    return parsed.protocol === `${APP_SCHEME}:` && parsed.host === APP_HOST;
  } catch {
    return false;
  }
}
