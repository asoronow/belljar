import type { ReactElement, ReactNode } from "react";

import { Button } from "./Button.js";
import "./Field.css";
import "./FolderField.css";

/** The props of {@link FolderField}. */
export interface FolderFieldProps {
  /** The words of the legend, in capitals. */
  readonly legend: string;
  /** What the folder is, as it is read out: "Images folder". */
  readonly label: string;
  /** The folder chosen; null while none is. */
  readonly path: string | null;
  /** Let the user choose the folder; left out for a folder that cannot be changed. */
  readonly onChoose?: () => void;
  /** Take the folder away; given only for a folder the screen can do without. */
  readonly onRemove?: () => void;
  /** True while the screen waits for this folder before anything else. */
  readonly needed?: boolean;
  /** What stands in place of the path while no folder is chosen. */
  readonly empty?: string;
  readonly hint?: string;
  /** What else belongs to the folder, under its row. */
  readonly children?: ReactNode;
}

/** A folder the user chooses in a dialog of the system, shown by its path. */
export function FolderField({ legend, label, path, onChoose, onRemove, needed = false, empty = "None chosen", hint, children }: FolderFieldProps): ReactElement {
  const named = label.toLowerCase();
  return (
    <fieldset className="field-panel" {...(needed ? { "data-needed": "" } : {})}>
      <legend className="field-panel__legend">{legend}</legend>
      <div className="field-panel__row">
        <span className="path" role="group" aria-label={label} {...(path === null ? { "data-empty": "" } : {})}>
          {path ?? empty}
        </span>
        {onRemove === undefined || path === null ? null : (
          <Button variant="quiet" onPress={onRemove} label={`Remove the ${named}`}>
            Remove
          </Button>
        )}
        {onChoose === undefined ? null : (
          <Button variant={needed ? "primary" : "quiet"} onPress={onChoose} label={`Choose the ${named}`}>
            Choose
          </Button>
        )}
      </div>
      {children}
      {hint === undefined ? null : <p className="field-panel__hint">{hint}</p>}
    </fieldset>
  );
}
