import { useEffect, useRef, type PointerEvent, type ReactElement } from "react";

import { Button } from "../components/Button.js";
import { Slider } from "../components/Slider.js";
import { StatusMark } from "../components/StatusMark.js";
import { BRUSH, brushText, pointerPoint, type MaskPoint, type Size, type Stroke } from "../mask-model.mjs";
import { UNSAVED } from "../positions-model.mjs";
import { useMask } from "../stores/context.js";
import { isMaskFull, isMaskUnsaved, maskOf, unsavedMasks } from "../stores/mask-store.mjs";
import type { AtlasSlice } from "../stores/positions-store.mjs";
import { ToggleButton } from "./ToggleButton.js";

const PAINT = "rgb(224, 72, 56)";

/** The button that has the pointer paint the mask of the section on its atlas slice. */
export function MaskToggle(): ReactElement {
  const tool = useMask((state) => state.tool);
  const ready = useMask((state) => state.limits !== null);
  const setTool = useMask((state) => state.setTool);
  return (
    <ToggleButton
      variant="quiet"
      pressed={tool}
      disabled={!ready}
      onPress={() => {
        setTool(!tool);
      }}
    >
      Mask
    </ToggleButton>
  );
}

/** The props of {@link MaskBar}. */
export interface MaskBarProps {
  /** The section whose mask is painted. */
  readonly section: string;
}

/**
 * The brush of the mask tool and what is done with the strokes painted:
 * the last taken back, all taken off, or the masks that changed saved, with
 * a mark beside Save while the mask of the section is not saved. Shown while
 * the tool is on.
 */
export function MaskBar({ section }: MaskBarProps): ReactElement | null {
  const tool = useMask((state) => state.tool);
  const brushUm = useMask((state) => state.brushUm);
  const empty = useMask((state) => maskOf(state.now, section).length === 0);
  const full = useMask((state) => isMaskFull(state, section));
  const unsaved = useMask((state) => unsavedMasks(state).length > 0);
  const sectionUnsaved = useMask((state) => isMaskUnsaved(state, section));
  const saving = useMask((state) => state.saving);
  const setBrush = useMask((state) => state.setBrush);
  const undo = useMask((state) => state.undo);
  const clear = useMask((state) => state.clear);
  const save = useMask((state) => state.save);
  if (!tool) {
    return null;
  }
  return (
    <div className="mask-bar">
      <span className="mask-bar__brush">
        <span aria-hidden="true">Brush</span>
        <Slider label="Brush radius in micrometres" value={brushUm} min={BRUSH.least} max={BRUSH.most} step={BRUSH.step} onChange={setBrush} />
        <span className="mask-bar__value" aria-hidden="true">
          {brushText(brushUm)}
        </span>
      </span>
      <Button
        variant="quiet"
        size="small"
        disabled={empty || saving}
        onPress={() => {
          undo(section);
        }}
      >
        Undo
      </Button>
      <Button
        variant="quiet"
        size="small"
        disabled={empty || saving}
        onPress={() => {
          clear(section);
        }}
      >
        Clear
      </Button>
      <Button variant="quiet" size="small" disabled={!unsaved || saving} onPress={() => void save()}>
        Save
      </Button>
      {sectionUnsaved ? <StatusMark mark={UNSAVED} variant="bare" /> : null}
      <span className="mask-bar__note" role="status">
        {full ? "Mask full. Undo or clear to paint." : ""}
      </span>
    </div>
  );
}

/** A plane of the atlas as it stands drawn, with the size of its image in pixels. */
export interface DrawnSlice {
  readonly slice: AtlasSlice;
  readonly size: Size;
}

function drawStrokes(canvas: HTMLCanvasElement, size: Size, strokes: readonly Stroke[], pixelUm: number): void {
  canvas.width = size.width;
  canvas.height = size.height;
  const context = canvas.getContext("2d");
  if (context === null) {
    return;
  }
  context.strokeStyle = PAINT;
  context.lineCap = "round";
  context.lineJoin = "round";
  for (const stroke of strokes) {
    const [first] = stroke.points;
    if (first === undefined) {
      continue;
    }
    context.lineWidth = (2 * stroke.radiusUm) / pixelUm;
    context.beginPath();
    // Begun twice at its first point, a stroke of one point is a line of no length, which the round cap draws as the brush.
    context.moveTo(first[0] / pixelUm, first[1] / pixelUm);
    for (const [x, y] of stroke.points) {
      context.lineTo(x / pixelUm, y / pixelUm);
    }
    context.stroke();
  }
}

/** The props of {@link MaskLayer}. */
export interface MaskLayerProps {
  /** The section whose mask is painted. */
  readonly section: string;
  /** The plane drawn under the layer; null until one is. */
  readonly drawn: DrawnSlice | null;
}

/**
 * What lies over the atlas slice while its mask is painted: it takes the
 * pointer, and shows the strokes at once until the slice under it is drawn
 * with what they erase.
 *
 * @remarks The layer has the size and the fit of the image of the slice, so a
 * place on one is the same place on the other.
 */
export function MaskLayer({ section, drawn }: MaskLayerProps): ReactElement {
  const canvas = useRef<HTMLCanvasElement>(null);
  const painting = useRef(false);
  const strokes = useMask((state) => maskOf(state.now, section));
  const active = useMask((state) => state.tool && !state.saving && !isMaskFull(state, section));
  const begin = useMask((state) => state.begin);
  const extend = useMask((state) => state.extend);
  const pixelUm = drawn?.slice.pixelUm ?? null;

  useEffect(() => {
    if (canvas.current !== null && drawn !== null && pixelUm !== null) {
      drawStrokes(canvas.current, drawn.size, drawn.slice.mask === strokes ? [] : strokes, pixelUm);
    }
  }, [drawn, strokes, pixelUm]);

  const place = (event: PointerEvent<HTMLCanvasElement>): MaskPoint | null => {
    if (drawn === null || pixelUm === null) {
      return null;
    }
    const box = event.currentTarget.getBoundingClientRect();
    return pointerPoint({ x: event.clientX - box.left, y: event.clientY - box.top }, box, drawn.size, pixelUm);
  };
  const stop = (): void => {
    painting.current = false;
  };

  return (
    <canvas
      className="position-pane__mask"
      data-paints={active && pixelUm !== null ? "" : undefined}
      aria-hidden="true"
      ref={canvas}
      onPointerDown={(event) => {
        const point = active && event.button === 0 ? place(event) : null;
        if (point !== null) {
          event.currentTarget.setPointerCapture(event.pointerId);
          painting.current = true;
          begin(section, point);
        }
      }}
      onPointerMove={(event) => {
        const point = painting.current ? place(event) : null;
        if (point !== null) {
          extend(section, point);
        }
      }}
      onPointerUp={stop}
      onPointerCancel={stop}
      onLostPointerCapture={stop}
    />
  );
}
