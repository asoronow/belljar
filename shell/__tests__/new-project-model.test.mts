import assert from "node:assert/strict";
import { test } from "node:test";

import { AGE_RANGES } from "../shared/ages.mjs";
import {
  AGE_CHOICES,
  EMPTY_FORM,
  createParams,
  creatingText,
  importParams,
  importingText,
  needOf,
  needText,
  notImportedOf,
  notImportedText,
  pixelSizeOf,
  type NewProjectForm,
} from "../renderer/new-project-model.mjs";
import { imageNotes } from "../renderer/section-model.mjs";

const CHOSEN: NewProjectForm = { ...EMPTY_FORM, images: "/data/raw", folder: "/data/brain" };

test("a form starts with the settings a project has when none are given", () => {
  assert.deepEqual(EMPTY_FORM, {
    name: null,
    images: null,
    detectionImages: null,
    multichannel: false,
    folder: null,
    age: "adult",
    pixelSize: "",
    detectionPixelSize: "",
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
  assert.equal(needText("images"), "Choose the folder of alignment images");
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
    settings: { pixel_size_um: null, detection_pixel_size_um: null, age: "adult", image_type: "auto", hemispheres: "whole", detection_multichannel: false },
  });
  assert.deepEqual(
    createParams({ ...CHOSEN, age: "p7_10", pixelSize: "0,65", hemispheres: "left", imageType: "brightfield" }),
    {
      folder: "/data/brain",
      images: "/data/raw",
      settings: { pixel_size_um: 0.65, detection_pixel_size_um: null, age: "p7_10", image_type: "brightfield", hemispheres: "left", detection_multichannel: false },
    },
  );
});

test("the progress names the image being read, counted from 1", () => {
  assert.equal(creatingText(0, 41), "Reading image 1 of 41");
  assert.equal(creatingText(40, 41), "Reading image 41 of 41");
  assert.equal(creatingText(41, 41), "Reading image 41 of 41");
  assert.equal(creatingText(0, 0), "Reading the images");
});

test("the params of an import carry the folders that were chosen and the settings of the form", () => {
  assert.equal(importParams(EMPTY_FORM, { max: "/old/max" }), null);
  assert.deepEqual(importParams({ ...CHOSEN, hemispheres: "left" }, { alignment: "/old/align", counts: "/old/counts" }), {
    folder: "/data/brain",
    sources: { images: "/data/raw", alignment: "/old/align", counts: "/old/counts" },
    settings: { pixel_size_um: null, detection_pixel_size_um: null, age: "adult", image_type: "auto", hemispheres: "left", detection_multichannel: false },
  });
});

test("the progress of an import names the images read, then the sections brought in", () => {
  assert.equal(importingText(0, 0, ""), "Reading the images");
  assert.equal(importingText(1, 4, "Reading s2.png"), "Reading image 2 of 4");
  assert.equal(importingText(3, 4, "Importing s4"), "Importing section 4 of 4");
});

test("what an import did not bring in is told in a line each, the first five", () => {
  const unmatched = [
    { source: "alignment", file: "Annotation_other.pkl", section: null, reason: "No image of this name." },
    { source: "max", file: null, section: "s2", reason: "No file for this section." },
    { source: "counts", file: null, section: null, reason: "No count_results.csv in the folder." },
    ...Array.from({ length: 4 }, (_, index) => ({ source: "detections", file: `p${String(index)}.pkl`, section: null, reason: "x" })),
  ];

  const left = notImportedOf({ folder: "/data/brain", import: { imported: {}, unmatched } });

  assert.deepEqual(left.lines.slice(0, 3), [
    "Annotation_other.pkl: No image of this name.",
    "s2, max projections: No file for this section.",
    "Counts: No count_results.csv in the folder.",
  ]);
  assert.equal(left.lines.length, 5);
  assert.equal(left.more, 2);
  assert.equal(notImportedText(7), "Imported. 7 items were not brought in");
  assert.deepEqual(notImportedOf({ folder: "/data/brain" }), { lines: [], more: 0 });
});

test("a second folder of images is passed on as the detection images, with their pixel size when one is typed", () => {
  const paired: NewProjectForm = { ...CHOSEN, detectionImages: "/data/cells", pixelSize: "0.65" };

  assert.equal(createParams(CHOSEN)?.detection_images, undefined);
  assert.equal(createParams({ ...CHOSEN, detectionPixelSize: "x" })?.settings.detection_pixel_size_um, null);
  assert.deepEqual(createParams(paired), {
    folder: "/data/brain",
    images: "/data/raw",
    detection_images: "/data/cells",
    settings: { pixel_size_um: 0.65, detection_pixel_size_um: null, age: "adult", image_type: "auto", hemispheres: "whole", detection_multichannel: false },
  });
  assert.equal(createParams({ ...paired, detectionPixelSize: "0.325" })?.settings.detection_pixel_size_um, 0.325);
  assert.equal(needOf({ ...paired, detectionPixelSize: "0" }), "detectionPixelSize");
  assert.equal(createParams({ ...paired, detectionPixelSize: "0" }), null);
  assert.deepEqual(importParams(paired, { alignment: "/old/alignment" })?.sources, {
    alignment: "/old/alignment",
    images: "/data/raw",
    detection_images: "/data/cells",
  });
});

test("multichannel is sent with detection images and never without them", () => {
  assert.equal(createParams({ ...CHOSEN, detectionImages: "/data/cells", multichannel: true })?.settings.detection_multichannel, true);
  assert.equal(createParams({ ...CHOSEN, multichannel: true })?.settings.detection_multichannel, false);
});

test("an image tells its channels and the planes of each", () => {
  assert.equal(imageNotes({ channels: 3, planes: 12 }), "3 channels · 12 planes");
  assert.equal(imageNotes({ channels: 1, planes: 1 }), "");
});
