import { Slider as RadixSlider } from "radix-ui";
import type { ReactElement } from "react";

import "./Slider.css";

/** The props of {@link Slider}. */
export interface SliderProps {
  /** What the value is, as it is read out. */
  readonly label: string;
  readonly value: number;
  readonly min: number;
  readonly max: number;
  readonly step?: number;
  /** Called with each value the thumb is moved to. */
  onChange(value: number): void;
  readonly disabled?: boolean;
}

/** One number chosen by dragging along a track, or with the arrow keys. */
export function Slider({ label, value, min, max, step = 1, onChange, disabled = false }: SliderProps): ReactElement {
  return (
    <RadixSlider.Root
      className="slider"
      value={[value]}
      min={min}
      max={max}
      step={step}
      disabled={disabled}
      onValueChange={([moved]) => {
        if (moved !== undefined) {
          onChange(moved);
        }
      }}
    >
      <RadixSlider.Track className="slider__track">
        <RadixSlider.Range className="slider__range" />
      </RadixSlider.Track>
      <RadixSlider.Thumb className="slider__thumb" aria-label={label} />
    </RadixSlider.Root>
  );
}
