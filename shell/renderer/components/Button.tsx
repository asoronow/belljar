import type { ReactElement, ReactNode } from "react";

import type { IconName } from "../setup-model.mjs";
import { Icon } from "./Icon.js";
import "./Button.css";

/** The props of {@link Button}. */
export interface ButtonProps {
  /**
   * Primary is the one action of a screen; quiet is every other; danger is one
   * that removes something, asked for in a dialog; locked tells of an action
   * that cannot be taken yet, and cannot be pressed.
   */
  readonly variant: "primary" | "quiet" | "danger" | "locked";
  readonly children: ReactNode;
  readonly icon?: IconName;
  readonly size?: "small";
  /** Where the button leads; given, it is a link drawn as a button. */
  readonly href?: string;
  /** Called when the button is pressed; a link takes none. */
  readonly onPress?: () => void;
  readonly disabled?: boolean;
  /** The name read out in place of the label, for a label that needs its row to be understood. */
  readonly label?: string;
}

/** An action, as a button or as a link drawn as one. */
export function Button({ variant, children, icon, size, href, onPress, disabled = false, label }: ButtonProps): ReactElement {
  const className = `button button--${variant}${size === undefined ? "" : ` button--${size}`}`;
  const content = (
    <>
      {icon === undefined ? null : <Icon name={icon} />}
      <span>{children}</span>
    </>
  );
  if (href !== undefined) {
    return (
      <a className={className} href={href} aria-label={label} aria-disabled={disabled || undefined}>
        {content}
      </a>
    );
  }
  return (
    <button type="button" className={className} onClick={onPress} disabled={disabled || variant === "locked"} aria-label={label}>
      {content}
    </button>
  );
}
