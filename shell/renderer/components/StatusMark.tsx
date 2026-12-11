import type { ReactElement } from "react";

import type { Mark } from "../setup-model.mjs";
import { Icon } from "./Icon.js";
import "./StatusMark.css";

/** The props of {@link StatusMark}. */
export interface StatusMarkProps {
  readonly mark: Mark;
  /** A chip has a tinted ground; a bare mark stands on the ground of what holds it. */
  readonly variant?: "chip" | "bare";
}

/** A fixed status: an icon and one word, coloured by its tone. */
export function StatusMark({ mark, variant = "chip" }: StatusMarkProps): ReactElement {
  return (
    <span className={`mark mark--${variant}`} data-tone={mark.tone}>
      <Icon name={mark.icon} />
      <span>{mark.word}</span>
    </span>
  );
}
