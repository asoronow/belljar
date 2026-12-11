import type { ReactElement, ReactNode, Ref } from "react";

import { ProgressBar } from "./ProgressBar.js";

/** How far a run is, in the words and the share {@link SectionProgress} shows. */
export interface RunProgress {
  /** What is being done, to which section of how many. */
  readonly text: string;
  /** The stage the section is at and how long it has been worked on. */
  readonly detail?: string;
  /** The share of the sections done, from 0 to 1; null while it cannot be told. */
  readonly fraction: number | null;
}

/** The props of {@link SectionProgress}. */
export interface SectionProgressProps extends RunProgress {
  /** What stands between the figure and the bar: the way to stop the run. */
  readonly children?: ReactNode;
  /** Given the element of the words, for what measures it. */
  readonly textRef?: Ref<HTMLSpanElement>;
}

/**
 * How far a run is, section by section: its words, its stage, its share as a
 * figure and as a bar. The figure is left to the bar for a reader, who is not
 * told each percent.
 */
export function SectionProgress({ text, detail = "", fraction, children, textRef }: SectionProgressProps): ReactElement {
  return (
    <>
      <span className="banner__text" title={text} ref={textRef}>
        {text}
      </span>
      <span className="banner__detail">{detail}</span>
      <span className="banner__percent" aria-hidden="true">
        {fraction === null ? "" : `${String(Math.floor(fraction * 100))}%`}
      </span>
      {children}
      <ProgressBar fraction={fraction} />
    </>
  );
}
