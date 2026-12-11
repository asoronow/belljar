import { noteBanner } from "./components.mjs";
import { el } from "./dom.mjs";
import {
  ANCHOR_PREFIX,
  guideHash,
  guideTarget,
  settledHash,
  nodesOf,
  pageModule,
  parsePages,
  type GuideNode,
  type GuidePage,
  type GuideTarget,
} from "./guide-model.mjs";
import { isRecord } from "../api.mjs";
import type { Screen } from "./setup-screen.mjs";

const CONTENTS_MODULE = "./generated/guide-contents.mjs";
const HEADINGS = ["h2", "h3", "h4", "h5", "h6"];

function build(node: GuideNode): Node {
  if (typeof node === "string") {
    return document.createTextNode(node);
  }
  const [tag, attributes, children] = node;
  const element = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    element.setAttribute(name, value);
  }
  if (HEADINGS.includes(tag)) {
    // A heading is gone to by a link to it, and takes the focus then.
    element.setAttribute("tabindex", "-1");
  }
  element.append(...children.map(build));
  return element;
}

/**
 * The guide: its contents on one side and a page on the other. The page shown
 * is the one the address of the window names, so a link in a page, the
 * contents and the back of the window all lead through `shown`.
 */
export function createGuideScreen(): Screen {
  let pages: readonly GuidePage[] | null = null;
  let links = new Map<string, HTMLAnchorElement>();
  // A page asked for earlier can arrive after a newer one; only the newest is shown.
  let asked = 0;

  const heading = el("h1", { class: "screen__heading", tabindex: "-1" }, "Guide");
  const bannerSlot = el("div", { class: "banner-slot", role: "status", "aria-live": "polite" });
  const contents = el("ul", { class: "guide__list" });
  const article = el("article", { class: "guide__page" });
  const element = el(
    "div",
    { class: "screen guide" },
    el("nav", { class: "guide__contents", "aria-label": "Guide contents" }, contents),
    el("div", { class: "guide__main" }, heading, bannerSlot, article),
  );

  function fail(): void {
    article.replaceChildren();
    delete article.dataset["page"];
    heading.textContent = "Guide";
    document.title = "Guide · Belljar";
    bannerSlot.replaceChildren(noteBanner("fail", "The guide could not be loaded"));
  }

  async function loadContents(): Promise<readonly GuidePage[] | null> {
    if (pages === null) {
      try {
        const module: unknown = await import(CONTENTS_MODULE);
        pages = parsePages(isRecord(module) ? module["pages"] : null);
      } catch {
        pages = null;
      }
      if (pages !== null) {
        links = new Map(pages.map((page) => [page.slug, el("a", { class: "guide__link", href: guideHash(page.slug) }, page.title)]));
        contents.replaceChildren(...[...links.values()].map((link) => el("li", {}, link)));
      }
    }
    return pages;
  }

  function mark(current: GuidePage): void {
    for (const [slug, link] of links) {
      if (slug === current.slug) {
        link.setAttribute("aria-current", "page");
      } else {
        link.removeAttribute("aria-current");
      }
    }
  }

  function goTo(anchor: string | null): void {
    const target = anchor === null ? null : document.getElementById(`${ANCHOR_PREFIX}${anchor}`);
    if (target !== null && article.contains(target)) {
      target.scrollIntoView();
      target.focus();
    } else {
      window.scrollTo(0, 0);
    }
  }

  async function show(asking: number): Promise<void> {
    const listed = await loadContents();
    // The app focuses the heading as it shows a screen, before the page is built; the heading
    // is focused again once it says the title of that page.
    const focusHeading = document.activeElement === heading;
    const target: GuideTarget | null = listed === null ? null : guideTarget(window.location.hash, listed);
    if (asking !== asked) {
      return;
    }
    if (target === null) {
      fail();
      return;
    }
    const settled = settledHash(window.location.hash, target);
    if (settled !== null) {
      // The address is put right in place: going back does not return to one that names no page.
      window.history.replaceState(null, "", settled);
    }
    mark(target.page);
    if (article.dataset["page"] !== target.page.slug) {
      let nodes: readonly GuideNode[] | null;
      try {
        nodes = nodesOf(await import(pageModule(target.page)));
      } catch {
        nodes = null;
      }
      if (asking !== asked) {
        return;
      }
      if (nodes === null) {
        fail();
        return;
      }
      article.replaceChildren(...nodes.map(build));
      article.dataset["page"] = target.page.slug;
      heading.textContent = target.page.title;
      bannerSlot.replaceChildren();
    }
    document.title = `${target.page.title} · Guide · Belljar`;
    if (target.anchor === null && focusHeading) {
      heading.focus();
    }
    goTo(target.anchor);
  }

  return {
    element,
    heading,
    shown: () => {
      void show(++asked);
    },
    hidden: () => {
      asked += 1;
    },
  };
}
