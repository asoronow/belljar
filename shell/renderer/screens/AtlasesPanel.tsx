import type { ReactElement } from "react";

import type { AgeRange, AtlasRow, RowAction } from "../atlases-model.mjs";
import { Button } from "../components/Button.js";
import { Panel } from "../components/Panel.js";
import { StatusMark } from "../components/StatusMark.js";

/** The props of {@link AtlasesPanel}. */
export interface AtlasesPanelProps {
  readonly rows: readonly AtlasRow[];
  /** Take the one thing a row offers. */
  onAction(range: AgeRange, action: RowAction): void;
}

/**
 * The atlases of the age ranges, one row each: whether it is on this
 * machine, how far its download is, and the one thing the row offers.
 */
export function AtlasesPanel({ rows, onAction }: AtlasesPanelProps): ReactElement {
  return (
    <Panel heading="ATLASES">
      <ul className="atlas-list">
        {rows.map((row) => {
          const { action, progress } = row;
          return (
            <li key={row.range} className="atlas-row">
              <span className="atlas-row__mark">
                <StatusMark mark={row.mark} />
              </span>
              <span className="atlas-row__name">{row.label}</span>
              {progress === undefined ? null : (
                <progress className="atlas-row__bar" max={1} aria-label={`${row.label} download`} {...(progress === null ? {} : { value: progress })} />
              )}
              {action === null ? null : (
                <Button
                  variant="quiet"
                  size="small"
                  label={action.name}
                  onPress={() => {
                    onAction(row.range, action.kind);
                  }}
                >
                  {action.label}
                </Button>
              )}
            </li>
          );
        })}
      </ul>
    </Panel>
  );
}
