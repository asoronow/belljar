import type { ReactElement } from "react";

import type { IconName } from "../setup-model.mjs";
import "./Icon.css";

/** Outlines on a 16 by 16 grid; each entry is one stroke. */
const ICON_PATHS: Readonly<Record<IconName, readonly string[]>> = {
  check: ["M3 8.5l3.2 3.2L13 5"],
  cross: ["M8 2.5a5.5 5.5 0 100 11 5.5 5.5 0 000-11z", "M6 6l4 4", "M10 6l-4 4"],
  alert: ["M8 2.5l6 10.5H2z", "M8 6.5v3", "M8 11.2v.3"],
  busy: ["M8 2.5a5.5 5.5 0 100 11 5.5 5.5 0 000-11z", "M8 5v3.2l2 1.3"],
  lock: ["M4.5 7.5h7v5.5h-7z", "M6 7.5V5.5a2 2 0 014 0v2"],
  plus: ["M8 3v10", "M3 8h10"],
  ring: ["M8 2.5a5.5 5.5 0 100 11 5.5 5.5 0 000-11z"],
  more: ["M3.5 7.4a.6.6 0 100 1.2.6.6 0 000-1.2z", "M8 7.4a.6.6 0 100 1.2.6.6 0 000-1.2z", "M12.5 7.4a.6.6 0 100 1.2.6.6 0 000-1.2z"],
  half: ["M8 2.5a5.5 5.5 0 100 11 5.5 5.5 0 000-11z", "M8 2.5v11", "M10.5 3.6v8.8", "M12.6 5.4v5.2"],
};

/** The props of {@link Icon}. */
export interface IconProps {
  readonly name: IconName;
  /** The side of the icon in pixels. */
  readonly size?: number;
}

/** A decorative icon: the word beside it carries the meaning. */
export function Icon({ name, size = 14 }: IconProps): ReactElement {
  return (
    <svg aria-hidden="true" className="icon" width={size} height={size} viewBox="0 0 16 16">
      {ICON_PATHS[name].map((d) => (
        <path key={d} d={d} />
      ))}
    </svg>
  );
}
