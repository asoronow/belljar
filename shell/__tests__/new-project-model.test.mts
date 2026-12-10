import assert from "node:assert/strict";
import { test } from "node:test";

import { AGE_RANGES } from "../renderer/ages.mjs";
import {
  AGE_CHOICES,
  EMPTY_FORM,
  createParams,
  creatingText,
  needOf,
  needText,
  pixelSizeOf,
  type NewProjectForm,
} from "../renderer/new-project-model.mjs";

const CHOSEN: NewProjectForm = { ...EMPTY_FORM, images: "/data/raw", folder: "/data/brain" };

test("a form starts with the settings a project has when none are given", () => {
  assert.deepEqual(EMPTY_FORM, {
    images: null,
    folder: null,
    age: "adult",
    pixelSize: "",
    hemispheres: "whole",
    imageType: "auto",
  });
});

test("the ages offered are the six the server knows", () => {
  assert.deepEqual(
    AGE_CHOICES.map((choice) => choice.value).sort(),
    [...AGE_RANGES].sort(),
  );
});

for (const [typed, micrometres] of [
  ["0.65", 0.65],
  [" 1 ", 1],
  ["0,65", 0.65],
  [".5", 0.5],
  ["2.", 2],
] as const) {
  test(`a pixel size typed as "${typed}" is ${String(micrometres)}`, () => {
    assert.deepEqual(pixelSizeOf(typed), { kind: "value", micrometres });
  });
}

for (const typed of ["", "   "]) {
  test(`a pixel size typed as "${typed}" is not set`, () => {
    assert.deepEqual(pixelSizeOf(typed), { kind: "unset" });
  });
}

for (const typed of ["0", "0.0", "-1", "abc", "1e3", "0.6.5", "Infinity", "1 um", "."]) {
  test(`a pixel size typed as "${typed}" is not one`, () => {
    assert.deepEqual(pixelSizeOf(typed), { kind: "invalid" });
  });
}

test("the form needs the images first, then where to save, then a pixel size that reads", () => {
  assert.equal(needOf(EMPTY_FORM), "images");
  assert.equal(needOf({ ...EMPTY_FORM, folder: "/data/brain", pixelSize: "x" }), "images");
  assert.equal(needOf({ ...EMPTY_FORM, images: "/data/raw", pixelSize: "x" }), "folder");
  assert.equal(needOf({ ...CHOSEN, pixelSize: "x" }), "pixelSize");
  assert.equal(needOf(CHOSEN), null);
  assert.equal(needOf({ ...CHOSEN, pixelSize: "0.65" }), null);
});

test("each need is told in one line", () => {
  assert.equal(needText("images"), "Choose the folder of images");
  assert.equal(needText("folder"), "Choose where to save the project");
  assert.equal(needText("pixelSize"), "Pixel size must be a number above 0, or left empty");
});

test("a form that needs something gives no params", () => {
  assert.equal(createParams(EMPTY_FORM), null);
  assert.equal(createParams({ ...CHOSEN, folder: null }), null);
  assert.equal(createParams({ ...CHOSEN, pixelSize: "0" }), null);
});

test("the params carry the folders and every setting, the pixel size null when not set", () => {
  assert.deepEqual(createParams(CHOSEN), {
    folder: "/data/brain",
    images: "/data/raw",
    settings: { pixel_size_um: null, age: "adult", image_type: "auto", hemispheres: "whole" },
  });
  assert.deepEqual(
    createParams({ ...CHOSEN, age: "p7_10", pixelSize: "0,65", hemispheres: "left", imageType: "brightfield" }),
    {
      folder: "/data/brain",
      images: "/data/raw",
      settings: { pixel_size_um: 0.65, age: "p7_10", image_type: "brightfield", hemispheres: "left" },
    },
  );
});

test("the progress names the image being read, counted from 1", () => {
  assert.equal(creatingText(0, 41), "Reading image 1 of 41");
  assert.equal(creatingText(40, 41), "Reading image 41 of 41");
  assert.equal(creatingText(41, 41), "Reading image 41 of 41");
  assert.equal(creatingText(0, 0), "Reading the images");
});
