import { useEffect, useMemo, useRef, useState, type ReactElement } from "react";

import { isRecord } from "../../api.mjs";
import { Banner, BannerSlot } from "../components/Banner.js";
import { useHash } from "../frame/hooks.mjs";
import { ScreenHeading, focusIfLost } from "../frame/Screen.js";
import { ANCHOR_PREFIX, guideHash, guideTarget, htmlOf, pageModule, parsePages, settledHash, type GuidePage } from "../guide-model.mjs";
import "./GuideScreen.css";

/** Named by a variable so that the module stays beside the script of the window and is not bundled into it. */
const CONTENTS_MODULE = "./generated/guide-contents.mjs";

async function loadContents(): Promise<readonly GuidePage[] | null> {
  try {
    const module: unknown = await import(CONTENTS_MODULE);
    return parsePages(isRecord(module) ? module["pages"] : null);
  } catch {
    return null;
  }
}

async function loadPage(page: GuidePage): Promise<string | null> {
  try {
    return htmlOf(await import(pageModule(page)));
  } catch {
    return null;
  }
}

/** A page of the guide with what it renders to. */
interface Shown {
  readonly page: GuidePage;
  readonly html: string;
}

/**
 * The Guide screen: its contents on one side and a page on the other. The
 * page shown is the one the address of the window names, so a link in a
 * page, the contents and the back of the window all lead through the hash.
 */
export function GuideScreen(): ReactElement {
  const hash = useHash();
  const [pages, setPages] = useState<readonly GuidePage[] | null>(null);
  const [shown, setShown] = useState<Shown | null>(null);
  const [failed, setFailed] = useState(false);
  const heading = useRef<HTMLHeadingElement>(null);
  const main = useRef<HTMLDivElement>(null);
  const article = useRef<HTMLElement>(null);

  useEffect(() => {
    let current = true;
    void loadContents().then((listed) => {
      if (current) {
        setPages(listed);
        setFailed(listed === null);
      }
    });
    return () => {
      current = false;
    };
  }, []);

  const target = useMemo(() => (pages === null ? null : guideTarget(hash, pages)), [hash, pages]);
  const shownSlug = shown?.page.slug ?? null;

  useEffect(() => {
    if (pages === null) {
      return undefined;
    }
    if (target === null) {
      setFailed(true);
      return undefined;
    }
    const settled = settledHash(window.location.hash, target);
    if (settled !== null) {
      // The address is put right in place: going back does not return to one that names no page.
      window.history.replaceState(null, "", settled);
    }
    if (shownSlug === target.page.slug) {
      return undefined;
    }
    // Pages can arrive out of the order they are asked for in; only the newest is shown.
    let current = true;
    void loadPage(target.page).then((html) => {
      if (current) {
        setFailed(html === null);
        setShown(html === null ? null : { page: target.page, html });
      }
    });
    return () => {
      current = false;
    };
  }, [pages, target, shownSlug]);

  const at = !failed && target !== null && shownSlug === target.page.slug ? target : null;
  useEffect(() => {
    if (at === null) {
      if (failed) {
        document.title = "Guide · Belljar";
      }
      return;
    }
    document.title = `${at.page.title} · Guide · Belljar`;
    const anchored = at.anchor === null ? null : document.getElementById(`${ANCHOR_PREFIX}${at.anchor}`);
    if (anchored !== null && article.current?.contains(anchored) === true) {
      anchored.scrollIntoView();
      anchored.focus();
    } else {
      main.current?.scrollTo(0, 0);
      // A followed link leaves with its page, and the focus with it.
      focusIfLost(heading);
    }
  }, [at, failed]);

  // The page is made from the guide's own Markdown when the app is built, with raw HTML
  // escaped, and the policy of the window runs no script a page could carry.
  const html = useMemo(() => ({ __html: failed || shown === null ? "" : shown.html }), [failed, shown]);

  return (
    <div className="screen guide">
      <nav className="guide__contents" aria-label="Guide contents">
        <ul className="guide__list">
          {(pages ?? []).map((page) => (
            <li key={page.slug}>
              <a className="guide__link" href={guideHash(page.slug)} aria-current={target?.page.slug === page.slug ? "page" : undefined}>
                {page.title}
              </a>
            </li>
          ))}
        </ul>
      </nav>
      <div className="guide__main" ref={main}>
        <ScreenHeading headingRef={heading}>{failed || shown === null ? "Guide" : shown.page.title}</ScreenHeading>
        <BannerSlot collapses>{failed ? <Banner kind="error" text="The guide could not be loaded" /> : null}</BannerSlot>
        <article className="guide__page" ref={article} dangerouslySetInnerHTML={html} />
      </div>
    </div>
  );
}
