import type { ReactElement } from "react";

import "../components/Button.css";

/** The props of {@link ToggleButton}. */
export interface ToggleButtonProps {
  readonly variant: "primary" | "quiet";
  /** Whether what the button stands for is on. */
  readonly pressed: boolean;
  readonly children: string;
  readonly onPress: () => void;
  readonly disabled?: boolean;
}

/** A button of a stage bar that stays pressed while what it stands for is on. */
export function ToggleButton({ variant, pressed, children, onPress, disabled = false }: ToggleButtonProps): ReactElement {
  return (
    <button type="button" className={`button button--${variant}`} aria-pressed={pressed} onClick={onPress} disabled={disabled}>
      <span>{children}</span>
    </button>
  );
}
