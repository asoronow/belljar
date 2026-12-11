import { Checkbox as RadixCheckbox } from "radix-ui";
import { useId, type ReactElement } from "react";

import { Icon } from "./Icon.js";
import "./Checkbox.css";
import "./Field.css";

/** The props of {@link Checkbox}. */
export interface CheckboxProps {
  readonly label: string;
  readonly checked: boolean;
  /** Called with the new state each time the user changes it. */
  onChange(checked: boolean): void;
  readonly disabled?: boolean;
  /** The id of what tells more of it, read out after its label. */
  readonly describedBy?: string;
}

/** One thing that is so or is not, with its label beside it. */
export function Checkbox({ label, checked, onChange, disabled = false, describedBy }: CheckboxProps): ReactElement {
  const id = useId();
  return (
    <div className="field__inline">
      <RadixCheckbox.Root
        id={id}
        className="check"
        checked={checked}
        disabled={disabled}
        aria-describedby={describedBy}
        onCheckedChange={(state) => {
          onChange(state === true);
        }}
      >
        <RadixCheckbox.Indicator className="check__mark">
          <Icon name="check" size={16} />
        </RadixCheckbox.Indicator>
      </RadixCheckbox.Root>
      <label className="field__label" htmlFor={id}>
        {label}
      </label>
    </div>
  );
}
