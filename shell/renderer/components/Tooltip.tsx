import { Tooltip as RadixTooltip } from "radix-ui";
import type { ReactElement } from "react";

import "./Tooltip.css";

/** The props of {@link Tooltip}. */
export interface TooltipProps {
  /** What is told of the control. */
  readonly text: string;
  /** The one control it tells of, which must take a ref and the props it is handed. */
  readonly children: ReactElement;
}

/** A few words shown beside a control while the pointer rests on it or it has the focus. */
export function Tooltip({ text, children }: TooltipProps): ReactElement {
  return (
    <RadixTooltip.Provider delayDuration={400}>
      <RadixTooltip.Root>
        <RadixTooltip.Trigger asChild>{children}</RadixTooltip.Trigger>
        <RadixTooltip.Portal>
          <RadixTooltip.Content className="tooltip" sideOffset={6}>
            {text}
          </RadixTooltip.Content>
        </RadixTooltip.Portal>
      </RadixTooltip.Root>
    </RadixTooltip.Provider>
  );
}
