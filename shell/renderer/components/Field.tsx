import { useId, type ReactElement } from "react";

import "./Field.css";

/** The props of {@link Field}. */
export interface FieldProps {
  readonly label: string;
  readonly value: string;
  /** Called with the text of the field at each keystroke. */
  onChange(value: string): void;
  /** A number is typed in a narrow field with the keys of numbers. */
  readonly kind?: "text" | "number";
  /** The unit the value is in, told after the field. */
  readonly unit?: string;
  /** What is read out after the unit and not shown: the values the field takes. */
  readonly unitHint?: string;
  readonly placeholder?: string;
  /** The most characters the field takes. */
  readonly maxLength?: number;
  /** True while the value is one the screen cannot take. */
  readonly invalid?: boolean;
}

/** One typed value under its label. */
export function Field({ label, value, onChange, kind = "text", unit, unitHint, placeholder, maxLength, invalid = false }: FieldProps): ReactElement {
  const id = useId();
  return (
    <div className="field">
      <label className="field__label" htmlFor={id}>
        {label}
      </label>
      <div className="field__inline">
        <input
          id={id}
          className={kind === "number" ? "input input--number" : "input"}
          type="text"
          inputMode={kind === "number" ? "decimal" : "text"}
          autoComplete="off"
          value={value}
          placeholder={placeholder}
          maxLength={maxLength}
          aria-invalid={invalid}
          aria-describedby={unit === undefined ? undefined : `${id}-unit`}
          onChange={(event) => {
            onChange(event.target.value);
          }}
        />
        {unit === undefined ? null : (
          <span className="field__unit" id={`${id}-unit`}>
            {unit}
            {unitHint === undefined ? null : <span className="visually-hidden">{unitHint}</span>}
          </span>
        )}
      </div>
    </div>
  );
}
