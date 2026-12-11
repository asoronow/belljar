import { isRecord } from "../api.mjs";

/** One page of the guide, as the contents list it. */
export interface GuidePage {
  readonly slug: string;
  readonly title: string;
}

/** Where a hash of the guide leads. */
export interface GuideTarget {
  readonly page: GuidePage;
  /** The heading of the page to go to, or null for its top. */
  readonly anchor: string | null;
}

/** The hash of the Guide view. */
export const GUIDE_HASH = "#guide";

/** The id a heading of a page carries in the window, for the anchor the guide names it by. */
export const ANCHOR_PREFIX = "guide-";

const NAME = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;

/** Whether a hash is one of the Guide view, whatever page it names. */
export function isGuideHash(hash: string): boolean {
  return hash === GUIDE_HASH || hash.startsWith(`${GUIDE_HASH}/`);
}

/** The hash of a page of the guide. */
export function guideHash(slug: string): string {
  return `${GUIDE_HASH}/${slug}`;
}

/** The pages of the contents, in order; null when the contents are not a list of pages. */
export function parsePages(value: unknown): readonly GuidePage[] | null {
  if (!Array.isArray(value)) {
    return null;
  }
  const pages: GuidePage[] = [];
  for (const entry of value) {
    if (!isRecord(entry) || typeof entry["slug"] !== "string" || typeof entry["title"] !== "string" || !NAME.test(entry["slug"])) {
      return null;
    }
    pages.push({ slug: entry["slug"], title: entry["title"] });
  }
  return pages;
}

/**
 * The page a hash names, and the heading within it. A hash that names no
 * page of the contents leads to the first page; null when there is no page.
 */
export function guideTarget(hash: string, pages: readonly GuidePage[]): GuideTarget | null {
  const [first] = pages;
  if (first === undefined) {
    return null;
  }
  const [, slug, anchor, ...more] = isGuideHash(hash) ? hash.slice(1).split("/") : [];
  const page = pages.find((candidate) => candidate.slug === slug);
  if (page === undefined) {
    return { page: first, anchor: null };
  }
  return { page, anchor: anchor !== undefined && more.length === 0 && NAME.test(anchor) ? anchor : null };
}

/**
 * The hash to put in place of one that names no page of the guide, or a
 * heading that cannot be one; null when the hash already names its target.
 */
export function settledHash(hash: string, target: GuideTarget): string | null {
  const settled = target.anchor === null ? guideHash(target.page.slug) : `${guideHash(target.page.slug)}/${target.anchor}`;
  return hash === settled ? null : settled;
}

/** Where the module of a page is, from the modules of the window. Only a page of the contents has one. */
export function pageModule(page: GuidePage): string {
  return `./generated/guide/${page.slug}.mjs`;
}

/** The HTML of a page from its module; null when the module holds none. */
export function htmlOf(module: unknown): string | null {
  const html = isRecord(module) ? module["html"] : null;
  return typeof html === "string" ? html : null;
}
