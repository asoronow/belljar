import { useEffect, useRef, type ReactElement } from "react";

import { Button } from "../components/Button.js";
import { Slider } from "../components/Slider.js";
import type { Range } from "../positions-model.mjs";

/** The props of {@link PositionDial}. */
export interface PositionDialProps {
  readonly label: string;
  readonly value: number;
  readonly range: Range;
  /** How far one press of a step button, or one notch of the slider, moves the value. */
  readonly step: number;
  /** The value as it reads beside the label. */
  show(value: number): string;
  /** Called with the value asked for, which can lie outside the range. */
  onChange(value: number): void;
}

/** One number of a position: on a slider, with a step either way and a field to type it in. */
export function PositionDial({ label, value, range, step, show, onChange }: PositionDialProps): ReactElement {
  const [least, most] = range;
  const field = useRef<HTMLInputElement>(null);
  const latest = useRef({ value, onChange });
  latest.current = { value, onChange };

  const write = (): void => {
    if (field.current !== null) {
      field.current.value = String(Math.round(latest.current.value * 10) / 10);
    }
  };

  useEffect(() => {
    // What is being typed is not written over by a change made elsewhere.
    if (document.activeElement !== field.current) {
      write();
    }
  });

  useEffect(() => {
    const input = field.current;
    if (input === null) {
      return undefined;
    }
    // React's onChange answers every keystroke. The field is taken when the browser reports a
    // change: on Enter, on leaving it, or on a step of its own arrows.
    const changed = (): void => {
      if (input.value !== "" && Number.isFinite(Number(input.value))) {
        latest.current.onChange(Number(input.value));
      } else {
        write();
      }
    };
    input.addEventListener("change", changed);
    return () => {
      input.removeEventListener("change", changed);
    };
  }, []);

  return (
    <div className="dial">
      <div className="dial__head">
        <span className="dial__label">{label}</span>
        <span className="dial__value" aria-hidden="true">
          {show(value)}
        </span>
      </div>
      <div className="dial__row">
        <Button
          variant="quiet"
          label={`${label}: less`}
          onPress={() => {
            onChange(value - step);
          }}
        >
          −
        </Button>
        <Slider label={label} value={value} min={least} max={most} step={step} onChange={onChange} />
        <Button
          variant="quiet"
          label={`${label}: more`}
          onPress={() => {
            onChange(value + step);
          }}
        >
          +
        </Button>
        <input type="number" className="dial__field" ref={field} min={least} max={most} step={step} aria-label={label} onBlur={write} />
      </div>
    </div>
  );
}
