import type { ReactElement } from "react";

import { Button } from "../components/Button.js";
import { Panel } from "../components/Panel.js";
import { StatusMark } from "../components/StatusMark.js";
import type { FailedSection, RunStep, StepRow } from "../run-model.mjs";
import { IMAGE_MARKS } from "../section-model.mjs";
import "./StepList.css";

/** The props of {@link StepList}. */
export interface StepListProps {
  readonly rows: readonly StepRow[];
  /** Run a step; a step run again does only what remains of it. */
  onRun(step: RunStep): void;
}

/** The steps of a project in the order they are run, each with its state, its count and the one thing it offers. */
export function StepList({ rows, onRun }: StepListProps): ReactElement {
  return (
    <ol className="steps" aria-label="Steps">
      {rows.map((row) => {
        const { action } = row;
        const again = row.state === "failed" ? "Run again" : "Run";
        return (
          <li key={row.key} className="step" data-tone={row.mark.tone} data-state={row.state}>
            <StatusMark mark={row.mark} variant="bare" />
            <span className="step__name">{row.label}</span>
            <span className="step__images">
              {row.images.map((image) => (
                <span key={image} className="image-list__mark">
                  {IMAGE_MARKS[image]}
                </span>
              ))}
            </span>
            <span className="step__count">{row.count}</span>
            {action === null ? null : action.kind === "link" ? (
              <Button variant="quiet" href={action.href} label={`Open: ${row.label}`}>
                Open
              </Button>
            ) : (
              <Button
                variant="quiet"
                label={`${again}: ${row.label}`}
                onPress={() => {
                  onRun(action.step);
                }}
              >
                {again}
              </Button>
            )}
          </li>
        );
      })}
    </ol>
  );
}

/** The props of {@link FailedSections}. */
export interface FailedSectionsProps {
  readonly failed: readonly FailedSection[];
}

/** The sections the last run failed for, each with the reason the server gave; nothing when there is none. */
export function FailedSections({ failed }: FailedSectionsProps): ReactElement | null {
  if (failed.length === 0) {
    return null;
  }
  return (
    <Panel heading="FAILED">
      <ul className="failures">
        {failed.map((section) => (
          <li key={section.section} className="failures__row">
            <span className="failures__name">{section.section}</span>
            <span className="failures__reason">{section.error}</span>
          </li>
        ))}
      </ul>
    </Panel>
  );
}
