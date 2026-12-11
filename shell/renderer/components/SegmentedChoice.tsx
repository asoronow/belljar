import { ToggleGroup } from "radix-ui";
import type { ReactElement } from "react";

import "./SegmentedChoice.css";

/** One of the choices of a {@link SegmentedChoice}. */
export interface ChoiceOption<Value extends string> {
  readonly value: Value;
  readonly label: string;
}

/** The props of {@link SegmentedChoice}. */
export interface SegmentedChoiceProps<Value extends string> {
  /** The id of the element that names the group. */
  readonly labelledBy: string;
  readonly options: readonly ChoiceOption<Value>[];
  readonly value: Value;
  /** Called with the choice the user takes; never for the one already taken. */
  onChange(value: Value): void;
  /** Set the labels in the fixed-width face, for values that are read as codes. */
  readonly mono?: boolean;
}

/** A row of choices of which exactly one is taken; the arrow keys move among them. */
export function SegmentedChoice<Value extends string>({ labelledBy, options, value, onChange, mono = false }: SegmentedChoiceProps<Value>): ReactElement {
  return (
    <ToggleGroup.Root
      type="single"
      className={mono ? "choices choices--mono" : "choices"}
      aria-labelledby={labelledBy}
      value={value}
      onValueChange={(chosen) => {
        // Pressing the taken choice again would leave none taken.
        const option = options.find((candidate) => candidate.value === chosen);
        if (option !== undefined) {
          onChange(option.value);
        }
      }}
    >
      {options.map((option) => (
        <ToggleGroup.Item key={option.value} className="choice" value={option.value}>
          {option.label}
        </ToggleGroup.Item>
      ))}
    </ToggleGroup.Root>
  );
}
