import { useEffect, useLayoutEffect, useRef, useState, type ReactElement, type RefObject } from "react";

import { StatusMark } from "../components/StatusMark.js";
import type { Thumbnails } from "../review-thumbnails.mjs";
import type { Mark } from "../setup-model.mjs";
import "./ImageList.css";
import "./Review.css";

interface ThumbnailProps {
  readonly thumbnails: Thumbnails | null;
  readonly stem: string;
  readonly ready: boolean;
  /** A count that rises each time the picture is to be drawn again. */
  readonly redrawn: number;
}

/** The picture of one section, which the thumbnails of the row draw and keep. */
function Thumbnail({ thumbnails, stem, ready, redrawn }: ThumbnailProps): ReactElement {
  const host = useRef<HTMLSpanElement>(null);
  const drawn = useRef(redrawn);

  useLayoutEffect(() => {
    if (thumbnails !== null) {
      host.current?.replaceChildren(thumbnails.of(stem, ready));
    }
  }, [thumbnails, stem, ready]);
  useEffect(() => {
    if (thumbnails !== null && drawn.current !== redrawn) {
      drawn.current = redrawn;
      thumbnails.refresh(stem);
    }
  }, [thumbnails, stem, redrawn]);

  return <span className="review-strip__picture" ref={host} />;
}

/** One section of a {@link SectionStrip}. */
export interface StripSection {
  readonly stem: string;
  /** How it stands, as a word of the styles: a section that `waiting` has nothing to show. */
  readonly state: string;
  readonly mark: Mark;
  /** Whether there is something of it to show; one that has nothing cannot be chosen. */
  readonly ready: boolean;
  /** A few words set after its name; null for none. */
  readonly tag: string | null;
  /** A count that rises each time its picture is to be drawn again. */
  readonly redrawn: number;
}

/** The props of {@link SectionStrip}. */
export interface SectionStripProps {
  /** Given the row itself, for what sets its height. */
  readonly rowRef: RefObject<HTMLOListElement | null>;
  /** The project the sections are of; null while none is open. */
  readonly folder: string | null;
  readonly sections: readonly StripSection[];
  readonly selected: string | null;
  /** Called with the stem of the section that is chosen. */
  onSelect(stem: string): void;
  /** Make the thumbnails of the row; the same function for as long as they are to be kept. */
  makeThumbnails(row: HTMLElement): Thumbnails;
}

/**
 * The sections of a review in one row that scrolls sideways, each with its
 * picture, how it stands and its name. Choosing one shows it in the viewer,
 * and the chosen one is kept in view.
 *
 * @remarks The row owns the thumbnails: they are made for the project when
 * the row is put in the page, and let go when it is taken out.
 */
export function SectionStrip({ rowRef, folder, sections, selected, onSelect, makeThumbnails }: SectionStripProps): ReactElement {
  const [thumbnails, setThumbnails] = useState<Thumbnails | null>(null);

  useLayoutEffect(() => {
    const row = rowRef.current;
    if (row === null || folder === null) {
      return undefined;
    }
    const made = makeThumbnails(row);
    made.open(folder);
    setThumbnails(made);
    return () => {
      made.open(null);
      setThumbnails(null);
    };
  }, [rowRef, folder, makeThumbnails]);

  useEffect(() => {
    rowRef.current?.querySelector('[aria-pressed="true"]')?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [rowRef, sections, selected]);

  return (
    <ol className="review-strip" aria-label="Sections" ref={rowRef}>
      {sections.map((section) => (
        <li key={section.stem}>
          <button
            type="button"
            className="review-strip__section"
            data-state={section.state}
            data-tone={section.mark.tone}
            aria-pressed={section.stem === selected}
            aria-disabled={section.ready ? undefined : true}
            onClick={
              section.ready
                ? () => {
                    onSelect(section.stem);
                  }
                : undefined
            }
          >
            <Thumbnail thumbnails={thumbnails} stem={section.stem} ready={section.ready} redrawn={section.redrawn} />
            <StatusMark mark={section.mark} variant="bare" />
            <span className="review-strip__name">
              {section.stem}
              {section.tag === null ? null : <span className="region-tag">{section.tag}</span>}
            </span>
          </button>
        </li>
      ))}
    </ol>
  );
}
