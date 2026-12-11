import { createContext, useContext, useEffect, useRef, type ReactElement, type ReactNode, type RefObject } from "react";

import "./Screen.css";

/** Whether the view on screen was gone to by the user, and not the one the window opened on. */
export const NavigatedContext = createContext(false);

/** The props of {@link ScreenHeading}. */
export interface ScreenHeadingProps {
  readonly children: ReactNode;
  /** Given by a screen that moves the reader back to its heading itself. */
  readonly headingRef?: RefObject<HTMLHeadingElement | null>;
}

/**
 * The heading of a screen. A reader is moved to it when the screen was gone
 * to, so that what is read next is the screen and not the rail.
 */
export function ScreenHeading({ children, headingRef }: ScreenHeadingProps): ReactElement {
  const own = useRef<HTMLHeadingElement>(null);
  const heading = headingRef ?? own;
  const navigated = useContext(NavigatedContext);
  useEffect(() => {
    if (navigated) {
      heading.current?.focus();
    }
  }, [navigated, heading]);
  return (
    <h1 className="screen__heading" tabIndex={-1} ref={heading}>
      {children}
    </h1>
  );
}

/**
 * Move the reader to a heading when the control they were at is gone from
 * the page, so that the focus is at the top of the screen and not nowhere.
 */
export function focusIfLost(heading: RefObject<HTMLHeadingElement | null>): void {
  if (document.activeElement === null || document.activeElement === document.body) {
    heading.current?.focus();
  }
}
