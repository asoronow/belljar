import { memo, type ReactElement } from "react";

import { regionTag } from "../positions-model.mjs";
import { IMAGE_MARKS, SECTION_STATE_WORDS, sectionHash, type ImageTold, type SectionEntry } from "../section-model.mjs";
import "./ImageList.css";
import "./SectionMap.css";

function Image({ mark, told }: { readonly mark: string; readonly told: ImageTold | null }): ReactElement {
  return (
    <span className="image-list__image" {...(told === null ? { "data-empty": "" } : {})}>
      <span className="image-list__mark">{mark}</span>
      <span className="image-list__name">{told === null ? IMAGE_MARKS.none : told.name}</span>
      <span className="image-list__size">{[told?.size, told?.notes].filter((part) => part !== undefined && part !== "").join(" · ")}</span>
      {told === null || told.refused === null ? null : (
        <span className="image-list__refused">{told.refused === "" ? "✕ REFUSED" : `✕ REFUSED · ${told.refused}`}</span>
      )}
      {told === null || told.large === null ? null : (
        <span className="image-list__large">{told.large === "" ? "⚠ LARGE" : `⚠ LARGE · ${told.large}`}</span>
      )}
    </span>
  );
}

/** The props of {@link ImageList}. */
export interface ImageListProps {
  readonly folder: string;
  readonly sections: readonly SectionEntry[];
}

/**
 * The sections of a project, one row each that leads to the section, with
 * its state and the images it has: the one it is aligned by and the one its
 * cells are detected in, by the name and the size of the file. The list
 * scrolls inside itself.
 */
export const ImageList = memo(function ImageList({ folder, sections }: ImageListProps): ReactElement {
  return (
    <ol className="image-list" aria-label="Images of the sections">
      {sections.map((section) => {
        const tag = regionTag(section.region);
        return (
          <li key={section.stem}>
            <a className="image-list__row" href={sectionHash(folder, section.stem)}>
              <span className="cell-map__cell" data-state={section.state} title={SECTION_STATE_WORDS[section.state]} />
              <span className="image-list__stem">
                {section.stem}
                {tag === null ? null : <span className="region-tag">{tag}</span>}
              </span>
              <Image mark={IMAGE_MARKS.alignment} told={section.alignment} />
              <Image mark={IMAGE_MARKS.detection} told={section.detection} />
              <span className="image-list__failure">{section.failure ?? ""}</span>
            </a>
          </li>
        );
      })}
    </ol>
  );
});
