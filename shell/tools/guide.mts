import MarkdownIt from "markdown-it";

import { attributeAllowed, isGuideElement, type GuideNode } from "../renderer/guide-model.mjs";

/**
 * The guide as the window shows it, made from the Markdown pages.
 *
 * A page becomes a fragment of HTML that holds nothing the window could be
 * led astray by: raw HTML in a page is shown as text, a link leads to another
 * page of the guide or is no link at all, and an image comes from the images
 * folder of the guide or is replaced by its description. `unsafeParts` states
 * the same rules over the finished fragment, so a page that slipped past the
 * renderer still does not pass. The fragment is then taken apart into a tree
 * of elements and text, and the tree is what the window is given.
 */

export interface PageSource {
  /** The name of the file, such as `align.md`. */
  readonly file: string;
  readonly markdown: string;
}

export interface Heading {
  readonly anchor: string;
  readonly text: string;
  readonly level: number;
}

export interface InternalLink {
  readonly slug: string;
  readonly anchor: string | null;
}

export interface RenderedPage {
  readonly slug: string;
  readonly title: string;
  readonly html: string;
  /** The same page as the tree the window builds it from. */
  readonly nodes: readonly GuideNode[];
  readonly headings: readonly Heading[];
  readonly links: readonly InternalLink[];
  /** The files of the images folder the page shows. */
  readonly images: readonly string[];
}

export interface GuideContext {
  /** The files of every page of the guide. */
  readonly files: readonly string[];
  /** The names of the files in the images folder of the guide. */
  readonly images: readonly string[];
}

export const GUIDE_ROUTE = "#guide";
export const IMAGES_URL = "generated/guide-images";
export const ANCHOR_PREFIX = "guide-";

const VOID_ELEMENTS = ["br", "hr", "img"];

const PAGE_FILE = /^[a-z0-9]+(?:-[a-z0-9]+)*\.md$/;
const PAGE_LINK = /^(?:\.\/)?([a-z0-9]+(?:-[a-z0-9]+)*\.md)?(?:#([a-z0-9]+(?:-[a-z0-9]+)*))?$/;
const IMAGE_SOURCE = /^(?:\.\/)?images\/([A-Za-z0-9][A-Za-z0-9._-]*\.(?:png|jpe?g))$/;

export function slugOf(file: string): string {
  if (!PAGE_FILE.test(file)) {
    throw new Error(`${file} is no name for a page: lower case letters, digits and hyphens, ending in .md`);
  }
  return file.slice(0, -".md".length);
}

export function pageHash(slug: string, anchor: string | null = null): string {
  return anchor === null ? `${GUIDE_ROUTE}/${slug}` : `${GUIDE_ROUTE}/${slug}/${anchor}`;
}

/** The anchor of a heading: its words in lower case, joined by hyphens. */
export function anchorOf(text: string): string {
  const anchor = text
    .toLowerCase()
    .normalize("NFKD")
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
  return anchor === "" ? "section" : anchor;
}

interface RenderState {
  readonly slug: string;
  readonly context: GuideContext;
  readonly headings: Heading[];
  readonly links: InternalLink[];
  readonly images: string[];
  /** For each link that is open, what closes it. */
  readonly closers: string[];
  heading: Heading | null;
}

// The renderer of markdown-it passes each rule the env object the page was parsed with.
const states = new WeakMap<object, RenderState>();

function stateOf(env: unknown): RenderState {
  const state = typeof env === "object" && env !== null ? states.get(env) : undefined;
  if (state === undefined) {
    throw new Error("the guide is rendered through renderPage");
  }
  return state;
}

function createRenderer(): MarkdownIt {
  const markdown = new MarkdownIt({ html: false, linkify: false, typographer: false });
  const escape = markdown.utils.escapeHtml;

  markdown.renderer.rules["link_open"] = (tokens, index, _options, env) => {
    const state = stateOf(env);
    const token = tokens[index];
    const href = token?.attrGet("href") ?? "";
    const internal = PAGE_LINK.exec(href);
    if (internal !== null && href !== "") {
      const [, file, anchor] = internal;
      if (file !== undefined && !state.context.files.includes(file)) {
        throw new Error(`${state.slug}.md links to ${file}, which is no page of the guide`);
      }
      const link = { slug: file === undefined ? state.slug : slugOf(file), anchor: anchor ?? null };
      state.links.push(link);
      state.closers.push("</a>");
      return `<a href="${escape(pageHash(link.slug, link.anchor))}">`;
    }
    if (href.endsWith(".md") || href.includes(".md#")) {
      throw new Error(`${state.slug}.md links to ${href}, which is not written as a page of the guide`);
    }
    // The window opens nothing outside the app, so an address is shown and is no link.
    const shown = token?.markup === "autolink" ? "" : ` (<span class="guide-address">${escape(href)}</span>)`;
    state.closers.push(`${shown}</span>`);
    return '<span class="guide-external">';
  };
  markdown.renderer.rules["link_close"] = (_tokens, _index, _options, env) => stateOf(env).closers.pop() ?? "";

  markdown.renderer.rules["image"] = (tokens, index, _options, env) => {
    const state = stateOf(env);
    const token = tokens[index];
    const description = escape(token?.content ?? "");
    const name = IMAGE_SOURCE.exec(token?.attrGet("src") ?? "")?.[1];
    if (name === undefined || !state.context.images.includes(name)) {
      return `<span class="guide-missing-image">${description}</span>`;
    }
    state.images.push(name);
    return `<img src="${IMAGES_URL}/${escape(name)}" alt="${description}">`;
  };

  markdown.renderer.rules["heading_open"] = (tokens, index, _options, env) => {
    const state = stateOf(env);
    const text = tokens[index + 1]?.children?.map((child) => (child.type === "text" || child.type === "code_inline" ? child.content : "")).join("") ?? "";
    const level = Number(tokens[index]?.tag.slice(1));
    const base = anchorOf(text);
    let anchor = base;
    for (let count = 2; state.headings.some((heading) => heading.anchor === anchor); count++) {
      anchor = `${base}-${String(count)}`;
    }
    state.heading = { anchor, text, level };
    state.headings.push(state.heading);
    return `<h${String(level)} id="${ANCHOR_PREFIX}${anchor}">`;
  };
  markdown.renderer.rules["heading_close"] = (tokens, index, _options, env) => {
    const state = stateOf(env);
    const heading = state.heading;
    state.heading = null;
    const link =
      heading === null
        ? ""
        : ` <a class="guide-anchor" href="${escape(pageHash(state.slug, heading.anchor))}" aria-label="${escape(`Link to ${heading.text}`)}">#</a>`;
    return `${link}</${tokens[index]?.tag ?? "h2"}>\n`;
  };

  // A table states the alignment of a column in a style attribute, which the window refuses.
  for (const cell of ["th_open", "td_open"]) {
    markdown.renderer.rules[cell] = (tokens, index) => `<${tokens[index]?.tag ?? "td"}>`;
  }
  markdown.renderer.rules["fence"] = (tokens, index) => `<pre><code>${escape(tokens[index]?.content ?? "")}</code></pre>\n`;
  markdown.renderer.rules["code_block"] = markdown.renderer.rules["fence"];
  return markdown;
}

const renderer = createRenderer();

/**
 * Render one page. The first thing in a page is its title, as a heading of
 * the first level; the title is taken out of the fragment, since the screen
 * shows it itself.
 *
 * @throws When the page has no title, has a second heading of the first
 *   level, or links to a page the guide does not have.
 */
export function renderPage(source: PageSource, context: GuideContext): RenderedPage {
  const slug = slugOf(source.file);
  const state: RenderState = { slug, context, headings: [], links: [], images: [], closers: [], heading: null };
  const env = {};
  states.set(env, state);
  const tokens = renderer.parse(source.markdown, env);
  const [open, inline, close] = tokens;
  if (open?.type !== "heading_open" || open.tag !== "h1" || inline === undefined || close === undefined) {
    throw new Error(`${source.file} does not begin with its title, as "# Title"`);
  }
  const body = tokens.slice(3);
  if (body.some((token) => token.type === "heading_open" && token.tag === "h1")) {
    throw new Error(`${source.file} has a second title; the sections of a page begin with "##"`);
  }
  const title = (inline.children ?? [])
    .map((child) => (child.type === "text" || child.type === "code_inline" ? child.content : ""))
    .join("")
    .trim();
  if (title === "") {
    throw new Error(`${source.file} has a title with no text`);
  }
  const html = renderer.renderer.render(body, renderer.options, env);
  const unsafe = unsafeParts(html);
  if (unsafe.length > 0) {
    throw new Error(`${source.file} renders to what the window is not given: ${unsafe.join(", ")}`);
  }
  return {
    slug,
    title,
    html,
    nodes: treeOf(html),
    headings: state.headings,
    links: state.links,
    images: [...new Set(state.images)],
  };
}

/** The links between the pages that lead nowhere, each as a sentence. */
export function brokenLinks(pages: readonly RenderedPage[]): string[] {
  const broken: string[] = [];
  for (const page of pages) {
    for (const link of page.links) {
      const target = pages.find((candidate) => candidate.slug === link.slug);
      if (target === undefined) {
        broken.push(`${page.slug} links to ${link.slug}, which is no page`);
      } else if (link.anchor !== null && !target.headings.some((heading) => heading.anchor === link.anchor)) {
        broken.push(`${page.slug} links to ${link.slug}#${link.anchor}, and ${link.slug} has no such heading`);
      }
    }
  }
  return broken;
}

const TAG = /<(\/?)([A-Za-z][A-Za-z0-9]*)((?:\s+[A-Za-z][A-Za-z0-9-]*="[^"<>]*")*)\s*\/?>/g;
const ATTRIBUTE = /([A-Za-z][A-Za-z0-9-]*)="([^"]*)"/g;

/**
 * What a fragment holds that the window is not given: an element or an
 * attribute outside the few the guide uses, a link that leaves the guide, an
 * image from outside its images folder, or a stray angle bracket. Empty for a
 * fragment that is safe to show.
 */
export function unsafeParts(html: string): string[] {
  const problems: string[] = [];
  const rest = html.replace(TAG, (_whole, _closing: string, name: string, attributes: string) => {
    const tag = name.toLowerCase();
    if (!isGuideElement(tag)) {
      problems.push(`<${tag}>`);
      return "";
    }
    for (const [, attribute, value] of attributes.matchAll(ATTRIBUTE)) {
      if (!attributeAllowed(tag, (attribute ?? "").toLowerCase(), decode(value ?? ""))) {
        problems.push(`${attribute ?? ""}="${value ?? ""}" on <${tag}>`);
      }
    }
    return "";
  });
  if (/[<>]/.test(rest)) {
    problems.push("an angle bracket outside an element");
  }
  return problems;
}

const ENTITIES: Readonly<Record<string, string>> = { "&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&#39;": "'" };

function decode(text: string): string {
  return text.replace(/&(?:amp|lt|gt|quot|#39);/g, (entity) => ENTITIES[entity] ?? entity);
}

/**
 * The fragment as a tree of elements and text, which is how the window is
 * given a page: it builds the elements itself and never reads HTML.
 *
 * @throws When the fragment is not safe to show, or its elements do not nest.
 */
export function treeOf(html: string): GuideNode[] {
  const unsafe = unsafeParts(html);
  if (unsafe.length > 0) {
    throw new Error(`the fragment holds what the window is not given: ${unsafe.join(", ")}`);
  }
  const top: GuideNode[] = [];
  const open: { readonly tag: string; readonly children: GuideNode[] }[] = [];
  const add = (node: GuideNode): void => {
    (open.at(-1)?.children ?? top).push(node);
  };
  let from = 0;
  for (const match of html.matchAll(TAG)) {
    const [whole, closing, name = "", attributes = ""] = match;
    if (match.index > from) {
      add(decode(html.slice(from, match.index)));
    }
    from = match.index + whole.length;
    const tag = name.toLowerCase();
    if (closing === "/") {
      if (open.pop()?.tag !== tag) {
        throw new Error(`</${tag}> closes an element that is not open`);
      }
      continue;
    }
    const named = Object.fromEntries(
      [...attributes.matchAll(ATTRIBUTE)].map(([, attribute = "", value = ""]) => [attribute.toLowerCase(), decode(value)]),
    );
    const children: GuideNode[] = [];
    add([tag, named, children]);
    if (!VOID_ELEMENTS.includes(tag)) {
      open.push({ tag, children });
    }
  }
  if (from < html.length) {
    add(decode(html.slice(from)));
  }
  const unclosed = open.at(-1);
  if (unclosed !== undefined) {
    throw new Error(`<${unclosed.tag}> is never closed`);
  }
  return top;
}

/** A module of the window that exports one value. */
export function moduleOf(name: string, value: unknown): string {
  // A line or paragraph separator is a line end in older script, and "</" could close a script element.
  const literal = JSON.stringify(value, null, 2)
    .replaceAll("\u2028", "\\u2028")
    .replaceAll("\u2029", "\\u2029")
    .replaceAll("</", "<\\/");
  return `export const ${name} = ${literal};\n`;
}
