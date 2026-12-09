import assert from "node:assert/strict";
import { test } from "node:test";

import {
  buildFailure,
  buildFraction,
  isSuperseded,
  parseSections,
  positionText,
  sectionHash,
  sectionMeta,
  sectionOfHash,
} from "../renderer/section-model.mjs";

test("a section is named in the address by the folder of its project and its name", () => {
  const hash = sectionHash("/data/cohort b/brain#6", "s 01");

  assert.equal(hash, "#section/%2Fdata%2Fcohort%20b%2Fbrain%236/s%2001");
  assert.deepEqual(sectionOfHash(hash), { folder: "/data/cohort b/brain#6", stem: "s 01" });
});

test("an address that names no section is no section", () => {
  for (const hash of ["", "#section", "#section/", "#section/%2Fdata", "#section/%2Fdata/", "#section//s1", "#section/a/b/c", "#section/%E0%A4%A/s1", "#project/%2Fdata"]) {
    assert.equal(sectionOfHash(hash), null, hash);
  }
});

test("the sections of a project are listed with what was read of their images", () => {
  const opened = {
    sections: [
      { stem: "s1", width: 3000, height: 2200, channels: 3 },
      { stem: "s2", width: 3000, height: 2200, channels: 1 },
      { stem: "s3" },
      { stem: "" },
      { width: 10 },
      "s4",
    ],
  };

  assert.deepEqual(parseSections(opened), [
    { stem: "s1", meta: "3000 × 2200 · 3 channels" },
    { stem: "s2", meta: "3000 × 2200 · 1 channel" },
    { stem: "s3", meta: "" },
  ]);
  assert.deepEqual(parseSections({ name: "Brain 6" }), []);
  assert.deepEqual(parseSections(null), []);
  assert.equal(sectionMeta({ width: 10, height: 0, channels: 2 }), "2 channels");
});

test("a build is done for a section that was built or was current", () => {
  assert.equal(buildFailure({ built: ["s1"], current: [], failed: [] }, "s1"), null);
  assert.equal(buildFailure({ built: [], current: ["s1"], failed: [] }, "s1"), null);
});

test("a build that failed for a section tells the error of the server", () => {
  const result = { built: ["s2"], current: [], failed: [{ section: "s1", error: "s1.tif cannot be read as an image" }] };

  assert.equal(buildFailure(result, "s1"), "s1.tif cannot be read as an image");
  assert.equal(buildFailure(result, "s2"), null);
  assert.equal(buildFailure({ failed: [{ section: "s1" }] }, "s1"), "The tiles could not be built");
});

test("an answer that does not name the section is no success", () => {
  assert.equal(buildFailure({ built: ["s2"], current: [], failed: [] }, "s1"), "The tiles could not be built");
  assert.equal(buildFailure({}, "s1"), "The tiles could not be built");
  assert.equal(buildFailure(null, "s1"), "The tiles could not be built");
});

test("a request that was set aside is told apart from one that failed", () => {
  assert.equal(isSuperseded({ ok: false, error: { kind: "failed", code: -32800, message: "Superseded" } }), true);
  assert.equal(isSuperseded({ ok: false, error: { kind: "failed", code: -32603, message: "Broken" } }), false);
  assert.equal(isSuperseded({ ok: false, error: { kind: "unavailable", code: null, message: "Gone" } }), false);
  assert.equal(isSuperseded({ ok: true, result: null }), false);
});

test("the share of a build and the place of the pointer are told plainly", () => {
  assert.equal(buildFraction(1, 4), 0.25);
  assert.equal(buildFraction(9, 4), 1);
  assert.equal(buildFraction(0, 0), null);
  assert.equal(buildFraction(-1, 4), null);
  assert.equal(positionText({ x: 1203, y: 882 }), "X 1203  Y 882");
  assert.equal(positionText(null), "X —  Y —");
});
