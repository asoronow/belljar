import type { ChannelDetections } from "./detections-model.mjs";
import { toSection, type Affine, type Size, type View } from "./viewer-model.mjs";

/** The colour the boxes are drawn in. */
const BOX_COLOUR = "#f0a83a";
/** The width of the line of a box, in pixels of the screen. */
const BOX_LINE = 1.5;

/**
 * Draw the boxes of a channel that the viewer looks at into a canvas, which
 * is given the size of the viewer, so that the lines are as thin at any zoom.
 *
 * @param section - The size of the section in the viewer; the image the cells were detected in lies over the whole of it.
 * @param density - Pixels of the canvas for each pixel of the screen.
 * @returns Where the canvas lies in the section, as an overlay of the viewer takes it.
 */
export function drawBoxes(canvas: HTMLCanvasElement, detections: ChannelDetections, section: Size, view: View, viewer: Size, density: number): Affine {
  canvas.width = Math.max(1, Math.round(viewer.width * density));
  canvas.height = Math.max(1, Math.round(viewer.height * density));
  const origin = toSection(view, viewer, { x: 0, y: 0 });
  const perPixel = 1 / (view.scale * density);
  const context = canvas.getContext("2d");
  if (context !== null) {
    const [alongX, alongY] = [section.width / detections.width, section.height / detections.height];
    context.clearRect(0, 0, canvas.width, canvas.height);
    context.strokeStyle = BOX_COLOUR;
    context.lineWidth = BOX_LINE * density;
    context.beginPath();
    for (const [left, top, right, bottom] of detections.boxes) {
      const x1 = (left * alongX - origin.x) / perPixel;
      const y1 = (top * alongY - origin.y) / perPixel;
      const x2 = (right * alongX - origin.x) / perPixel;
      const y2 = (bottom * alongY - origin.y) / perPixel;
      if (x2 >= 0 && y2 >= 0 && x1 <= canvas.width && y1 <= canvas.height) {
        context.rect(x1, y1, x2 - x1, y2 - y1);
      }
    }
    context.stroke();
  }
  return [perPixel, 0, 0, perPixel, origin.x, origin.y];
}
