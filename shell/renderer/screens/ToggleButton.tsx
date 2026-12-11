import type { ReactElement } from "react";

import { Tooltip } from "../components/Tooltip.js";
import "../components/Button.css";

/** The props of {@link ToggleButton}. */
export interface ToggleButtonProps {
  readonly variant: "primary" | "quiet";
  /** Whether what the button stands for is on. */
  readonly pressed: boolean;
  readonly children: string;
  /** Called when the button is pressed; the caller turns what it stands for on or off. */
  readonly onPress: () => void;
  readonly disabled?: boolean;
  /** What the button does, in one line, told beside it while the pointer rests on it or it has the focus. */
  readonly tip?: string;
}

/** A button of a stage bar that stays pressed while what it stands for is on. */
export function ToggleButton({ variant, pressed, children, onPress, disabled = false, tip }: ToggleButtonProps): ReactElement {
  const button = (
    <button type="button" className={`button button--${variant}`} aria-pressed={pressed} onClick={onPress} disabled={disabled}>
      <span>{children}</span>
    </button>
  );
  return tip === undefined ? button : <Tooltip text={tip}>{button}</Tooltip>;
}
