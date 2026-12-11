import type { ReactElement } from "react";

import "./KeyLegend.css";

/** The keys that do one thing on a screen. */
export interface KeyHint {
  /** The keys as their caps read. */
  readonly keys: readonly string[];
  /** What they do, in one word. */
  readonly label: string;
}

/** The props of {@link KeyLegend}. */
export interface KeyLegendProps {
  readonly hints: readonly KeyHint[];
}

/** The keys a screen answers to, as a row of key caps each with one word. */
export function KeyLegend({ hints }: KeyLegendProps): ReactElement {
  return (
    <ul className="key-legend" aria-label="Keys">
      {hints.map((hint) => (
        <li key={hint.label}>
          {hint.keys.map((key) => (
            <kbd key={key}>{key}</kbd>
          ))}
          {hint.label}
        </li>
      ))}
    </ul>
  );
}
