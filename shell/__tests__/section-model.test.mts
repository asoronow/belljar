import assert from "node:assert/strict";
import { test } from "node:test";

import { NO_MARKS, type ReviewMarks } from "../renderer/projects-model.mjs";
import {
  IMAGE_MARKS,
  hasDetectionImage,
  buildFailure,
  buildFraction,
  cellText,
  isSuperseded,
  mapDensity,
  mapSummary,
  movedCell,
  parseSections,
  positionText,
  sectionHash,
  sectionMeta,
  sectionOfHash,
  sectionStanding,
  tilesAnswer,
  type SectionEntry,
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

test("the sections of a project are listed with the size of their images", () => {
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

  const none = { detection: null, state: "empty", failure: null, region: "A" };
  assert.deepEqual(parseSections(opened), [
    { stem: "s1", alignment: { name: "", size: "3000 × 2200", notes: "3 channels", large: null, refused: null }, ...none },
    { stem: "s2", alignment: { name: "", size: "3000 × 2200", notes: "", large: null, refused: null }, ...none },
    { stem: "s3", alignment: { name: "", size: "", notes: "", large: null, refused: null }, ...none },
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
  assert.equal(buildFraction(4, 4), 1);
  assert.equal(buildFraction(0, 1), null, "nothing is known of a build before its first section is done");
  assert.equal(buildFraction(0, 0), null);
  assert.equal(buildFraction(-1, 4), null);
  assert.equal(positionText({ x: 1203, y: 882 }), "X 1203  Y 882");
  assert.equal(positionText(null), "X —  Y —");
});

const DONE = { status: "done", summary: {} };
const FAILED = { status: "failed", summary: {} };

test("a section stands by its steps, by what the reviews said of it, and by whether a step is at it", () => {
  const marks = (accepted: boolean, verdict: "accepted" | "flagged" | null): ReviewMarks => ({
    accepted: new Set(accepted ? ["s1"] : []),
    regions: new Map(),
    verdicts: new Map(verdict === null ? [] : [["s1", verdict]]),
  });
  const ALL = { estimate: DONE, align: DONE, detect: DONE, count: DONE };
  const cases: readonly (readonly [string, Record<string, unknown>, ReviewMarks, boolean, string])[] = [
    ["nothing run", {}, NO_MARKS, false, "empty"],
    ["sharpen failed, nothing else run", { sharpen: FAILED }, NO_MARKS, false, "empty"],
    ["sharpen failed then align done", { sharpen: FAILED, estimate: DONE, align: DONE }, marks(true, "accepted"), false, "partial"],
    ["estimated, position not looked at", { estimate: DONE }, NO_MARKS, false, "review"],
    ["align done, not looked at", { estimate: DONE, align: DONE }, marks(true, null), false, "review"],
    ["align done then flagged", { estimate: DONE, align: DONE }, marks(true, "flagged"), false, "flagged"],
    ["align done and accepted", { estimate: DONE, align: DONE }, marks(true, "accepted"), false, "partial"],
    ["every step done and accepted", ALL, marks(true, "accepted"), false, "done"],
    ["align failed", { estimate: DONE, align: FAILED }, marks(true, null), false, "failed"],
    ["align failed, then done again", { estimate: FAILED, align: DONE }, marks(true, "accepted"), false, "partial"],
    ["a step running", { estimate: DONE, align: FAILED }, marks(true, null), true, "running"],
  ];

  for (const [what, steps, said, running, state] of cases) {
    assert.equal(sectionStanding({ stem: "s1", detection: {}, steps }, said, running).state, state, what);
  }
  assert.equal(
    sectionStanding({ stem: "s1", steps: { estimate: DONE, align: DONE } }, marks(true, "accepted")).state,
    "done",
    "a section without a detection image has no cells to detect or count",
  );
  assert.equal(sectionStanding({ stem: "s1", planes: 3, steps: ALL }, marks(true, "accepted")).state, "partial", "a stack has a projection to make");
  assert.equal(
    sectionStanding({ stem: "s1", steps: { align: { status: "failed", summary: { reason: "section_not_found", error: "No section was found in the image." } } } }).failure,
    "Align: No section was found in the image.",
  );
  assert.equal(
    sectionStanding({ stem: "s1", steps: { align: { status: "failed", summary: { reason: "failed", error: "not a TIFF file: header=b'\\x89PNG'." } } } }).failure,
    "Align: The step failed for this section",
  );
});

test("the list of the sections marks the image a section is aligned by and the one its cells are detected in", () => {
  const [both, one] = parseSections({
    sections: [
      { stem: "s1", source: "/raw/dapi/s1.png", width: 1215, height: 1266, detection: { source: "/raw/cells/c1.tif", width: 4860, height: 5064 } },
      { stem: "s2", source: "C:\\raw\\s2.png", width: 1215, height: 1266, detection: null },
    ],
  });

  assert.deepEqual(both?.alignment, { name: "s1.png", size: "1215 × 1266", notes: "", large: null, refused: null });
  assert.deepEqual(both?.detection, { name: "c1.tif", size: "4860 × 5064", notes: "", large: null, refused: null });
  assert.deepEqual([one?.alignment.name, one?.detection], ["s2.png", null]);
  assert.deepEqual(IMAGE_MARKS, { alignment: "ALIGN", detection: "DETECT", none: "NONE" });
});

test("the arrow keys move through the cells of a map by one and by a row, and stay at its edges", () => {
  assert.equal(movedCell(5, "ArrowRight", 25, 10), 6);
  assert.equal(movedCell(5, "ArrowLeft", 25, 10), 4);
  assert.equal(movedCell(5, "ArrowDown", 25, 10), 15);
  assert.equal(movedCell(15, "ArrowUp", 25, 10), 5);
  assert.equal(movedCell(9, "ArrowRight", 25, 10), 10, "past the end of a row is the start of the next");
  assert.equal(movedCell(0, "ArrowLeft", 25, 10), 0);
  assert.equal(movedCell(24, "ArrowRight", 25, 10), 24);
  assert.equal(movedCell(5, "ArrowUp", 25, 10), 5);
  assert.equal(movedCell(17, "ArrowDown", 25, 10), 17, "no cell is below it in the last row");
  assert.equal(movedCell(12, "Home", 25, 10), 0);
  assert.equal(movedCell(12, "End", 25, 10), 24);
  assert.equal(movedCell(3, "ArrowDown", 25, 0), 4, "a map whose rows are not known yet has rows of one");
});

test("a key that is no move of the map is left to the page", () => {
  for (const key of ["Enter", " ", "Tab", "a", "PageDown", "toString"]) {
    assert.equal(movedCell(3, key, 25, 10), null, key);
  }
  assert.equal(movedCell(0, "ArrowRight", 0, 10), null);
});

test("the cells of a map are drawn smaller the more it has", () => {
  assert.equal(mapDensity(40), "roomy");
  assert.equal(mapDensity(240), "roomy");
  assert.equal(mapDensity(2000), "close");
  assert.equal(mapDensity(10_000), "dense");
});

test("a cell tells the name of its section, how it stands and its image", () => {
  const image = { name: "s12.tif", size: "3000 × 2200", notes: "", large: null, refused: null };
  assert.equal(cellText({ stem: "s12", alignment: image, detection: null, state: "partial", failure: null, region: "A" }), "s12 · STEPS LEFT");
  assert.equal(
    cellText({ stem: "s12", alignment: image, detection: null, state: "failed", failure: "Align: The image could not be read.", region: "A" }),
    "s12 · FAILED · Align: The image could not be read.",
  );
});

test("a map is named by the count of its sections of each state", () => {
  const entry = (stem: string, state: SectionEntry["state"]): SectionEntry => ({ stem, alignment: { name: "", size: "", notes: "", large: null, refused: null }, detection: null, state, failure: null, region: "A" });
  const sections = [entry("a", "done"), entry("b", "done"), entry("c", "failed"), entry("d", "empty")];

  assert.equal(mapSummary(sections), "Sections: 2 done, 1 failed, 1 pending");
  assert.equal(mapSummary([]), "Sections: none");
});

test("ten thousand sections are read in well under a tenth of a second", () => {
  const opened = {
    sections: Array.from({ length: 10_000 }, (_section, index) => ({
      stem: `Animal42_s${String(index).padStart(5, "0")}`,
      width: 3000,
      height: 2200,
      channels: 3,
      steps: { max_projection: DONE, sharpen: DONE, estimate: index % 7 === 0 ? FAILED : DONE },
    })),
  };

  const before = performance.now();
  const read = parseSections(opened);
  const summary = mapSummary(read);
  const took = performance.now() - before;

  assert.equal(read.length, 10_000);
  assert.equal(summary, "Sections: 8571 needs review, 1429 failed");
  assert.ok(took < 100, `took ${String(took)} ms`);
});

test("the answer of the tiles of a section is none, ready with its pyramid, or unreadable", () => {
  const meta = {
    version: 1,
    width: 100,
    height: 80,
    channels: 1,
    tile_size: 512,
    levels: [{ width: 100, height: 80 }],
    display_range: [[0, 255]],
  };

  assert.deepEqual(tilesAnswer({ tiles: "none" }), { tiles: "none" });
  assert.equal(tilesAnswer({ tiles: "ready", meta }).tiles, "ready");
  const ready = tilesAnswer({ tiles: "ready", meta });
  assert.equal(ready.tiles === "ready" && ready.pyramid.width, 100);
  for (const answer of [
    { tiles: "unreadable" },
    { tiles: "ready", meta: { ...meta, version: 2 } },
    { tiles: "ready" },
    { tiles: "stale", meta },
    { tiles: "other", meta },
    null,
    meta,
    "none",
  ]) {
    assert.deepEqual(tilesAnswer(answer), { tiles: "unreadable" }, JSON.stringify(answer));
  }
});

test("a section has a second image to show where the server tells of its detection tiles", () => {
  const told = { sections: [{ section: "s1", tiles: "current", detection_tiles: "none" }, { section: "s2", tiles: "current", detection_tiles: null }] };

  assert.equal(hasDetectionImage(told, "s1"), true);
  assert.equal(hasDetectionImage(told, "s2"), false);
  assert.equal(hasDetectionImage(null, "s1"), false);
});
