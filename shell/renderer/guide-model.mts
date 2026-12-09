import { isRecord } from "./json.mjs";

export interface GuidePage {
  readonly slug: string;
  readonly title: string;
}

export interface GuideTarget {
  readonly page: GuidePage;
  /** The heading of the page to go to, or null for its top. */
  readonly anchor: string | null;
}

export const GUIDE_HASH = "#guide";

/** The id a heading of a page carries in the window, for the anchor the guide names it by. */
export const ANCHOR_PREFIX = "guide-";

const NAME = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;

export function isGuideHash(hash: string): boolean {
  return hash === GUIDE_HASH || hash.startsWith(`${GUIDE_HASH}/`);
}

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

/** A piece of a page: text, or an element with its attributes and what it holds. */
export type GuideNode = string | readonly [tag: string, attributes: Readonly<Record<string, string>>, children: readonly GuideNode[]];

/** The elements a page is made of, each with the attributes it may carry. */
const ELEMENTS: Readonly<Record<string, readonly string[]>> = {
  a: ["href", "class", "aria-label"],
  blockquote: [],
  br: [],
  code: [],
  em: [],
  h2: ["id"],
  h3: ["id"],
  h4: ["id"],
  h5: ["id"],
  h6: ["id"],
  hr: [],
  img: ["src", "alt"],
  li: [],
  ol: ["start"],
  p: [],
  pre: [],
  s: [],
  span: ["class"],
  strong: [],
  table: [],
  tbody: [],
  td: [],
  th: [],
  thead: [],
  tr: [],
  ul: [],
};

const IMAGE_SOURCE = /^generated\/guide-images\/[A-Za-z0-9][A-Za-z0-9._-]*\.(?:png|jpe?g)$/;
const CLASS = /^guide-[a-z-]+$/;

export function isGuideElement(tag: string): boolean {
  return Object.hasOwn(ELEMENTS, tag);
}

/**
 * Whether an element of a page may carry an attribute with a value: a link
 * leads into the guide, an image comes from the images of the guide, an id
 * and a class are the guide's own.
 */
export function attributeAllowed(tag: string, name: string, value: string): boolean {
  if (!isGuideElement(tag) || !(ELEMENTS[tag] ?? []).includes(name)) {
    return false;
  }
  switch (name) {
    case "href":
      return value.startsWith(`${GUIDE_HASH}/`);
    case "src":
      return IMAGE_SOURCE.test(value);
    case "id":
      return value.startsWith(ANCHOR_PREFIX) && NAME.test(value.slice(ANCHOR_PREFIX.length));
    case "class":
      return CLASS.test(value);
    case "start":
      return /^\d+$/.test(value);
    default:
      return true;
  }
}

function isNode(value: unknown): value is GuideNode {
  if (typeof value === "string") {
    return true;
  }
  if (!Array.isArray(value) || value.length !== 3) {
    return false;
  }
  const [tag, attributes, children]: unknown[] = value;
  return (
    typeof tag === "string" &&
    isGuideElement(tag) &&
    isRecord(attributes) &&
    Object.entries(attributes).every(([name, held]) => typeof held === "string" && attributeAllowed(tag, name, held)) &&
    Array.isArray(children) &&
    children.every(isNode)
  );
}

/**
 * The tree of a page from its module; null when the module holds anything but
 * the elements and attributes of a page.
 */
export function nodesOf(module: unknown): readonly GuideNode[] | null {
  const nodes = isRecord(module) ? module["nodes"] : null;
  return Array.isArray(nodes) && nodes.every(isNode) ? nodes : null;
}
