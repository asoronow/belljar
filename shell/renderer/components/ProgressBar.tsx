import type { ReactElement } from "react";

import "./Banner.css";

/** The props of {@link ProgressBar}. */
export interface ProgressBarProps {
  /** The share of the work done, from 0 to 1; null for work whose share cannot be told. */
  readonly fraction: number | null;
  readonly label?: string;
}

/** A bar that fills with the work done, coloured by the tone of what holds it. */
export function ProgressBar({ fraction, label = "Progress" }: ProgressBarProps): ReactElement {
  return <progress className="banner__bar" max={1} aria-label={label} {...(fraction === null ? {} : { value: fraction })} />;
}
