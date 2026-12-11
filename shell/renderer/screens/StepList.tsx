import type { ReactElement } from "react";

import { Button } from "../components/Button.js";
import { Panel } from "../components/Panel.js";
import { StatusMark } from "../components/StatusMark.js";
import { Tooltip } from "../components/Tooltip.js";
import type { FailedSection, RunStep, StepRow } from "../run-model.mjs";
import { IMAGE_MARKS } from "../section-model.mjs";
import type { SettingsStep } from "../step-settings-model.mjs";
import "./StepList.css";

/** The props of {@link StepList}. */
export interface StepListProps {
  readonly rows: readonly StepRow[];
  /** Run a step; a step run again does only what remains of it. */
  onRun(step: RunStep): void;
  /** Open the settings of a step. */
  onSettings(step: SettingsStep): void;
  /** The settings of each step that are not what a project starts with, in a few words each. */
  readonly changed: Readonly<Record<SettingsStep, readonly string[]>>;
}

interface SettingsButtonProps {
  /** The name of the step. */
  readonly label: string;
  readonly changed: readonly string[];
  onPress(): void;
}

/**
 * The quiet way to the settings of a step; it is marked, and tells which, while some are not the defaults.
 *
 * @remarks The button is the same element whether or not it is marked, so
 * that the focus the dialog hands back to it after a save finds it.
 */
function SettingsButton({ label, changed, onPress }: SettingsButtonProps): ReactElement {
  return (
    <Tooltip text={changed.join(" · ")} disabled={changed.length === 0}>
      <span>
        <Button variant="quiet" size="small" onPress={onPress} label={`Settings: ${label}${changed.length === 0 ? "" : `, ${changed.join(", ")}`}`}>
          {changed.length === 0 ? "Settings" : `Settings · ${String(changed.length)}`}
        </Button>
      </span>
    </Tooltip>
  );
}

/**
 * The steps of a project in the order they are run, each with its state, its
 * count and the one thing it offers, and beside those the quiet ways to its
 * settings and to what it made.
 */
export function StepList({ rows, onRun, onSettings, changed }: StepListProps): ReactElement {
  return (
    <ol className="steps" aria-label="Steps">
      {rows.map((row) => {
        const { action, settings } = row;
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
            <span className="step__line">
              <span className="step__count">{row.count}</span>
              {row.review === null ? null : (
                <Button variant="quiet" size="small" href={row.review} label={`Review: ${row.label}`}>
                  Review
                </Button>
              )}
            </span>
            {action === null && settings === null ? null : (
              <span className="step__actions">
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
                {settings === null ? null : (
                  <SettingsButton
                    label={row.label}
                    changed={changed[settings]}
                    onPress={() => {
                      onSettings(settings);
                    }}
                  />
                )}
              </span>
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
