import type { LabelEdit } from "./label-edits-model.mjs";
import type { Point, Size } from "./viewer-model.mjs";

/** The longer side of the picture the edits are drawn in. */
const DRAWN_SIDE = 2048;
const ERASED = "#f07a62";
const REPAINTED = "#f0a83a";
const DRAWING = "#ece2cc";

/**
 * Draw the edits of the labels of a section into a canvas, which is given
 * the shape of the label map: each area filled and outlined in the colour of
 * its kind, and over them the corners of the outline being drawn. An edit of
 * the whole section has no area and is not drawn.
 *
 * @param size - The size of the label map the areas and the corners are given in.
 */
export function drawLabelEdits(canvas: HTMLCanvasElement, size: Size, edits: readonly LabelEdit[], corners: readonly Point[]): void {
  const scale = DRAWN_SIDE / Math.max(size.width, size.height);
  canvas.width = Math.max(1, Math.round(size.width * scale));
  canvas.height = Math.max(1, Math.round(size.height * scale));
  const context = canvas.getContext("2d");
  if (context === null) {
    return;
  }
  const trace = (points: readonly Point[], close: boolean): void => {
    context.beginPath();
    for (const [index, point] of points.entries()) {
      if (index === 0) {
        context.moveTo(point.x * scale, point.y * scale);
      } else {
        context.lineTo(point.x * scale, point.y * scale);
      }
    }
    if (close) {
      context.closePath();
    }
  };
  context.lineWidth = 3;
  for (const edit of edits) {
    if (edit.kind === "layers_to_parents") {
      continue;
    }
    // An erased area is dashed as well as coloured, so that the two kinds are told apart without the colour.
    context.setLineDash(edit.kind === "erase" ? [12, 8] : []);
    context.strokeStyle = edit.kind === "erase" ? ERASED : REPAINTED;
    context.fillStyle = edit.kind === "erase" ? "rgba(240, 122, 98, 0.3)" : "rgba(240, 168, 58, 0.3)";
    trace(edit.polygon, true);
    context.fill();
    context.stroke();
  }
  if (corners.length > 0) {
    context.setLineDash([]);
    context.strokeStyle = DRAWING;
    context.fillStyle = DRAWING;
    trace(corners, false);
    context.stroke();
    for (const corner of corners) {
      context.fillRect(corner.x * scale - 5, corner.y * scale - 5, 10, 10);
    }
  }
}
