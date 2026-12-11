import { useId, type ReactElement, type ReactNode } from "react";

import "./Panel.css";

/** The props of {@link Panel}. */
export interface PanelProps {
  /** The words of the header band, in capitals. */
  readonly heading: string;
  readonly children: ReactNode;
}

/** A raised panel under a header band. */
export function Panel({ heading, children }: PanelProps): ReactElement {
  const id = useId();
  return (
    <section className="panel" aria-labelledby={id}>
      <h2 className="panel__heading" id={id}>
        {heading}
      </h2>
      {children}
    </section>
  );
}
