import { useLayoutEffect, useRef, type ReactElement } from "react";

import type { Hosted } from "./legacy.mjs";

/** The props of {@link LegacyScreen}. */
export interface LegacyScreenProps {
  readonly hosted: Hosted;
  /** The hash the window is at: the screen is told again each time it changes. */
  readonly hash: string;
  /** Whether the reader is moved to the heading of the screen when it is put in. */
  readonly moveFocus: boolean;
}

/**
 * A hand-written screen inside the frame: its root element is put in the
 * page, and it is told when it is shown and when it is taken out.
 */
export function LegacyScreen({ hosted, hash, moveFocus }: LegacyScreenProps): ReactElement {
  const host = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const { screen } = hosted;
    host.current?.replaceChildren(screen.element);
    hosted.open();
    screen.shown?.();
    if (moveFocus) {
      screen.heading.focus();
    }
    return () => {
      screen.hidden?.();
    };
    // `hosted` is made anew for each view of one screen; the hash tells the views apart.
  }, [hosted.screen, hash, moveFocus]);
  return <div className="legacy-screen" ref={host} />;
}
