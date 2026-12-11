import { useCallback, useMemo, type ReactElement, type RefObject } from "react";

import { reviewMark, reviewState } from "../alignment-model.mjs";
import { regionTag } from "../positions-model.mjs";
import { createThumbnails, type Thumbnails } from "../review-thumbnails.mjs";
import { useReview, useReviewStores } from "./review-context.js";
import { SectionStrip, type StripSection } from "./SectionStrip.js";

/** The props of {@link ReviewStrip}. */
export interface ReviewStripProps {
  /** Given the row itself, for what sets its height. */
  readonly rowRef: RefObject<HTMLOListElement | null>;
}

/**
 * The sections of the review of an alignment in one row, each with its
 * picture under the outlines of its labels and what was said of it.
 */
export function ReviewStrip({ rowRef }: ReviewStripProps): ReactElement {
  const { shell, outlines } = useReviewStores();
  const folder = useReview((state) => state.folder);
  const sections = useReview((state) => state.sections);
  const selected = useReview((state) => state.selected);
  const redrawn = useReview((state) => state.redrawn);
  const select = useReview((state) => state.select);

  const makeThumbnails = useCallback(
    (row: HTMLElement): Thumbnails => createThumbnails(shell, row, (at, stem, maxSize) => outlines.ask(at, stem, maxSize, true)),
    [shell, outlines],
  );
  const shown = useMemo(
    () =>
      sections.map(
        (section): StripSection => ({
          stem: section.stem,
          state: reviewState(section),
          mark: reviewMark(section),
          ready: section.aligned,
          tag: regionTag(section.region),
          redrawn: redrawn[section.stem] ?? 0,
        }),
      ),
    [sections, redrawn],
  );

  return (
    <SectionStrip
      rowRef={rowRef}
      folder={folder}
      sections={shown}
      selected={selected}
      makeThumbnails={makeThumbnails}
      onSelect={(stem) => {
        void select(stem);
      }}
    />
  );
}
