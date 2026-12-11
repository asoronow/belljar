import type { ReactElement } from "react";

import "./BackLink.css";

/** The props of {@link BackLink}. */
export interface BackLinkProps {
  readonly href: string;
  /** Where the link leads, in one word. */
  readonly children: string;
  /** Called in place of leaving while there is something the user would lose by it. */
  readonly onHeld?: () => void;
}

/**
 * The way back from a screen to the one above it. It names where it leads
 * and stands before the title, apart from the actions of the screen.
 */
export function BackLink({ href, children, onHeld }: BackLinkProps): ReactElement {
  return (
    <a
      className="way-back"
      href={href}
      onClick={(event) => {
        if (onHeld !== undefined) {
          event.preventDefault();
          onHeld();
        }
      }}
    >
      <span aria-hidden="true">←</span>
      {children}
    </a>
  );
}
