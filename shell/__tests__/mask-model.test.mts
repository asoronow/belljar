// The mask painted on an atlas slice: where the pointer is on the slice, and the list of strokes
// as it grows, is taken back and fills.
import assert from "node:assert/strict";
import { test } from "node:test";

import { NO_STROKES, begun, extended, isFull, pointerPoint, undone, type Stroke } from "../renderer/mask-model.mjs";

test("the pointer is at the same place of the slice, in micrometres, whatever size the slice is shown at", () => {
  // A slice of 11400 by 8000 micrometres, as an image of 456 by 320 and of 228 by 160 pixels.
  const large = { image: { width: 456, height: 320 }, pixelUm: 25 };
  const small = { image: { width: 228, height: 160 }, pixelUm: 50 };
  const fitted = { width: 456, height: 320 };
  // Twice as tall as the image at that width: the image is centred, with 160 pixels above it.
  const tall = { width: 456, height: 640 };

  assert.deepEqual(pointerPoint({ x: 114, y: 80 }, fitted, large.image, large.pixelUm), [2850, 2000]);
  assert.deepEqual(pointerPoint({ x: 114, y: 80 }, fitted, small.image, small.pixelUm), [2850, 2000]);
  assert.deepEqual(pointerPoint({ x: 114, y: 240 }, tall, large.image, large.pixelUm), [2850, 2000]);
  assert.deepEqual(pointerPoint({ x: 500, y: 10 }, tall, large.image, large.pixelUm), [11400, 0]);
});

test("strokes are begun, drawn on and taken back, and nothing is added to a mask that is full", () => {
  const limits = { strokes: 2, points: 3 };

  const one = extended(extended(begun(NO_STROKES, limits, 60, [0, 0]), limits, [5, 0]), limits, [100, 0]);
  const carried = extended(extended(one, limits, [200, 0]), limits, [300, 0]);
  const more = extended(begun(carried, limits, 20, [0, 500]), limits, [400, 0]);

  // The point 5 micrometres on is within a quarter of the brush of the one before it.
  assert.deepEqual(one, [{ radiusUm: 60, points: [[0, 0], [100, 0]] }] satisfies Stroke[]);
  assert.deepEqual(carried, [
    { radiusUm: 60, points: [[0, 0], [100, 0], [200, 0]] },
    { radiusUm: 60, points: [[200, 0], [300, 0]] },
  ] satisfies Stroke[]);
  assert.equal(isFull(carried, limits), true);
  assert.deepEqual(more, [carried[0], { radiusUm: 60, points: [[200, 0], [300, 0], [400, 0]] }]);
  assert.equal(extended(more, limits, [500, 0]), more);
  assert.deepEqual(undone(carried), [carried[0]]);
  assert.equal(undone(one), NO_STROKES);
});
