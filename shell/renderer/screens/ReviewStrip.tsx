import { useEffect, useLayoutEffect, useRef, useState, type ReactElement, type RefObject } from "react";

import { StatusMark } from "../components/StatusMark.js";
import { reviewMark, reviewState } from "../alignment-model.mjs";
import { regionTag } from "../positions-model.mjs";
import { createThumbnails, type Thumbnails } from "../review-thumbnails.mjs";
import { useReview, useReviewStores } from "./review-context.js";
import "./ImageList.css";
import "./Review.css";

interface ThumbnailProps {
  readonly thumbnails: Thumbnails | null;
  readonly stem: string;
  readonly aligned: boolean;
  /** Counts the times the picture was to be drawn again. */
  readonly redrawn: number;
}

/** The picture of one section, which the thumbnails of the row draw and keep. */
function Thumbnail({ thumbnails, stem, aligned, redrawn }: ThumbnailProps): ReactElement {
  const host = useRef<HTMLSpanElement>(null);
  const drawn = useRef(redrawn);

  useLayoutEffect(() => {
    if (thumbnails !== null) {
      host.current?.replaceChildren(thumbnails.of(stem, aligned));
    }
  }, [thumbnails, stem, aligned]);
  useEffect(() => {
    if (thumbnails !== null && drawn.current !== redrawn) {
      drawn.current = redrawn;
      thumbnails.refresh(stem);
    }
  }, [thumbnails, stem, redrawn]);

  return <span className="review-strip__picture" ref={host} />;
}

/** The props of {@link ReviewStrip}. */
export interface ReviewStripProps {
  /** Given the row itself, for what sets its height. */
  readonly rowRef: RefObject<HTMLOListElement | null>;
}

/**
 * The sections of a review in one row that scrolls sideways, each with its
 * picture, what was said of it and its name. Choosing one shows it in the
 * viewer, and the chosen one is kept in view.
 *
 * @remarks The row owns the thumbnails: they are made for the project when
 * the row is put in the page, and let go when it is taken out.
 */
export function ReviewStrip({ rowRef }: ReviewStripProps): ReactElement {
  const { shell, outlines } = useReviewStores();
  const folder = useReview((state) => state.folder);
  const sections = useReview((state) => state.sections);
  const selected = useReview((state) => state.selected);
  const redrawn = useReview((state) => state.redrawn);
  const select = useReview((state) => state.select);
  const [thumbnails, setThumbnails] = useState<Thumbnails | null>(null);

  useLayoutEffect(() => {
    const row = rowRef.current;
    if (row === null || folder === null) {
      return undefined;
    }
    const made = createThumbnails(shell, row, (at, stem, maxSize) => outlines.ask(at, stem, maxSize, true));
    made.open(folder);
    setThumbnails(made);
    return () => {
      made.open(null);
      setThumbnails(null);
    };
  }, [rowRef, folder, shell, outlines]);

  useEffect(() => {
    rowRef.current?.querySelector('[aria-pressed="true"]')?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [rowRef, sections, selected]);

  return (
    <ol className="review-strip" aria-label="Sections" ref={rowRef}>
      {sections.map((section) => {
        const mark = reviewMark(section);
        const tag = regionTag(section.region);
        return (
          <li key={section.stem}>
            <button
              type="button"
              className="review-strip__section"
              data-state={reviewState(section)}
              data-tone={mark.tone}
              aria-pressed={section.stem === selected}
              aria-disabled={section.aligned ? undefined : true}
              onClick={
                section.aligned
                  ? () => {
                      void select(section.stem);
                    }
                  : undefined
              }
            >
              <Thumbnail thumbnails={thumbnails} stem={section.stem} aligned={section.aligned} redrawn={redrawn[section.stem] ?? 0} />
              <StatusMark mark={mark} variant="bare" />
              <span className="review-strip__name">
                {section.stem}
                {tag === null ? null : <span className="region-tag">{tag}</span>}
              </span>
            </button>
          </li>
        );
      })}
    </ol>
  );
}
