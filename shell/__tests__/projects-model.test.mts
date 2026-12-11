import assert from "node:assert/strict";
import { test } from "node:test";

import {
  STATUS_FRESH_MS,
  eachLimited,
  folderOfHash,
  freshStanding,
  markOf,
  parseRecent,
  parseSettings,
  parseStatus,
  projectHash,
  projectMeta,
  rowOf,
  standingAfter,
  type ProjectStatus,
} from "../renderer/projects-model.mjs";

const STEPS = ["max_projection", "sharpen", "estimate", "align", "detect", "count"];

/** A status of 10 sections with, for each step in order, the sections done and failed. */
function status(counts: readonly (readonly [number, number])[], sectionCount = 10): ProjectStatus {
  const parsed = parseStatus({
    folder: "/data/brain",
    name: "Brain 6",
    section_count: sectionCount,
    steps: Object.fromEntries(
      STEPS.map((step, index) => {
        const [done, failed] = counts[index] ?? [0, 0];
        return [step, { pending: sectionCount - done - failed, done, failed }];
      }),
    ),
  });
  assert.ok(parsed !== null);
  return parsed;
}

const ALL_DONE = STEPS.map(() => [10, 0] as const);
const RECENT = { folder: "/data/brain", name: "Brain 6", missing: false };

test("the recent projects are read in the order given, with those that are missing marked", () => {
  const recent = parseRecent({
    projects: [
      { folder: "/data/b", name: "B", last_opened: "2026-12-02T10:00:00+00:00", missing: false },
      { folder: "/data/a", name: "A", last_opened: "2026-12-01T10:00:00+00:00", missing: true },
    ],
  });

  assert.deepEqual(recent, [
    { folder: "/data/b", name: "B", missing: false },
    { folder: "/data/a", name: "A", missing: true },
  ]);
});

test("an entry that is no project is left out and an answer that is no list is none", () => {
  assert.deepEqual(parseRecent({ projects: [{ folder: 3, name: "x" }, "text", null] }), []);
  assert.equal(parseRecent({ projects: "none" }), null);
  assert.equal(parseRecent(null), null);
});

test("a status keeps the steps in the order the server gives them, with a label each", () => {
  const parsed = status([[10, 0]]);

  assert.deepEqual(
    parsed.steps.map((step) => step.label),
    ["Max projection", "Sharpen", "Estimate", "Align", "Detect", "Count"],
  );
  assert.deepEqual(parsed.steps[0], { step: "max_projection", label: "Max projection", done: 10, failed: 0, total: 10 });
});

test("a step the app has no label for is shown by its name", () => {
  const parsed = parseStatus({ name: "x", section_count: 1, steps: { tilt_check: { pending: 1, done: 0, failed: 0 } } });

  assert.equal(parsed?.steps[0]?.label, "tilt check");
});

test("a status that tells of collating is read without it, so a project is done after its count", () => {
  const counts = { pending: 0, done: 2, failed: 0 };
  const parsed = parseStatus({ name: "x", section_count: 2, steps: { align: counts, count: counts, collate: { pending: 2, done: 0, failed: 0 } } });

  assert.ok(parsed !== null);
  assert.deepEqual(parsed.steps.map((step) => step.step), ["align", "count"]);
  assert.equal(markOf(parsed).word, "DONE");
});

for (const result of [
  null,
  { name: "x", section_count: 1 },
  { name: "x", section_count: -1, steps: {} },
  { name: "x", section_count: 1, steps: { align: { done: "all", failed: 0 } } },
  { name: 3, section_count: 1, steps: {} },
]) {
  test(`${JSON.stringify(result)} is no status`, () => {
    assert.equal(parseStatus(result), null);
  });
}

test("a project is DONE when every step is done for every section", () => {
  assert.deepEqual(markOf(status(ALL_DONE)), { tone: "good", icon: "check", word: "DONE" });
});

test("a project is FAILED when any section failed, whatever else is done", () => {
  assert.equal(markOf(status([[10, 0], [10, 0], [9, 1]])).word, "FAILED");
  assert.equal(markOf(status([...ALL_DONE.slice(0, 5), [9, 1]])).word, "FAILED");
});

test("a step that applies to no section, and sharpening, tell nothing of the state of a project", () => {
  const flat = parseStatus({
    name: "Brain 6",
    section_count: 10,
    steps: {
      max_projection: { pending: 0, done: 0, failed: 0 },
      sharpen: { pending: 0, done: 0, failed: 10 },
      ...Object.fromEntries(["estimate", "align", "detect", "count"].map((step) => [step, { pending: 0, done: 10, failed: 0 }])),
    },
  });
  assert.ok(flat !== null);

  assert.equal(markOf(flat).word, "DONE");
  assert.deepEqual(rowOf(RECENT, flat).track, ["done", "done", "done", "done"]);
  assert.equal(markOf(status([[10, 0], [0, 0], [10, 0], [10, 0], [10, 0], [10, 0]])).word, "DONE");
});

test("a project is READY while nothing is done", () => {
  assert.deepEqual(markOf(status([])), { tone: "plain", icon: "ring", word: "READY" });
});

test("a project some of which is done is IN PROGRESS, and plain", () => {
  assert.deepEqual(markOf(status([[10, 0], [4, 0]])), { tone: "plain", icon: "half", word: "IN PROGRESS" });
  assert.equal(markOf(status([[1, 0]])).word, "IN PROGRESS");
});

test("a project without sections is not DONE", () => {
  assert.equal(markOf(status([], 0)).word, "READY");
});

test("a row shows the sections, a cell for each step and the step that comes next", () => {
  const row = rowOf(RECENT, status([[10, 0], [10, 0], [4, 0]]));

  assert.equal(row.name, "Brain 6");
  assert.equal(row.meta, "10 sections · Estimate next");
  assert.deepEqual(row.track, ["done", "partial", "empty", "empty", "empty"]);
  assert.equal(row.trackLabel, "1 of 5 steps done");
  assert.equal(row.action, "open");
});

test("a row names no next step for a project that is done, failed or not started", () => {
  assert.equal(rowOf(RECENT, status(ALL_DONE)).meta, "10 sections");
  assert.equal(rowOf(RECENT, status([[9, 1]])).meta, "10 sections");
  assert.equal(rowOf(RECENT, status([], 1)).meta, "1 section");
});

test("a step with a failed section shows as failed in the track", () => {
  assert.deepEqual(rowOf(RECENT, status([[10, 0], [0, 0], [7, 3]])).track.slice(0, 3), ["done", "failed", "empty"]);
});

test("a project that is missing can be removed and not opened", () => {
  for (const row of [rowOf({ ...RECENT, missing: true }, null), rowOf(RECENT, "missing")]) {
    assert.equal(row.mark.word, "MISSING");
    assert.equal(row.action, "remove");
    assert.deepEqual(row.track, []);
  }
});

test("a project that cannot be read says so and can be removed", () => {
  const row = rowOf(RECENT, "unreadable");

  assert.equal(row.mark.word, "UNREADABLE");
  assert.equal(row.action, "remove");
});

test("a project of which nothing could be learned is UNKNOWN, plain, and can still be opened", () => {
  const row = rowOf(RECENT, "unknown");

  assert.deepEqual(row.mark, { tone: "plain", icon: "ring", word: "UNKNOWN" });
  assert.equal(row.action, "open");
});

test("an answer the server refused says the project cannot be read", () => {
  const refused = { ok: false, error: { kind: "failed", code: -32602, message: "cannot be read" } } as const;

  assert.equal(standingAfter(refused), "unreadable");
});

test("an answer that failed otherwise, ran out of time or makes no sense leaves the project unknown", () => {
  const internal = { ok: false, error: { kind: "failed", code: -32603, message: "disk" } } as const;
  const late = { ok: false, error: { kind: "unavailable", code: null, message: "The server did not answer in time" } } as const;

  assert.equal(standingAfter(internal), "unknown");
  assert.equal(standingAfter(late), "unknown");
  assert.equal(standingAfter({ ok: true, result: { name: 3 } }), "unknown");
});

test("an answer with a status gives that status", () => {
  const answered = standingAfter({
    ok: true,
    result: { name: "Brain 6", section_count: 2, steps: { align: { pending: 0, done: 2, failed: 0 } } },
  });

  assert.equal(typeof answered === "object" ? answered.sectionCount : null, 2);
});

test("an answer is shown again for five seconds, and an unknown one is asked anew at once", () => {
  const known = status([]);

  assert.equal(freshStanding({ standing: known, at: 1_000 }, 1_000 + STATUS_FRESH_MS - 1), known);
  assert.equal(freshStanding({ standing: known, at: 1_000 }, 1_000 + STATUS_FRESH_MS), null);
  assert.equal(freshStanding({ standing: "unreadable", at: 1_000 }, 2_000), "unreadable");
  assert.equal(freshStanding({ standing: "unknown", at: 1_000 }, 1_001), null);
  assert.equal(freshStanding(undefined, 1_000), null);
  assert.equal(STATUS_FRESH_MS, 5_000);
});

test("tasks run four at most at a time, each item once, and a slow one holds up no other", async () => {
  const items = Array.from({ length: 11 }, (_item, index) => index);
  const done: number[] = [];
  let running = 0;
  let most = 0;

  await eachLimited(items, 4, async (item) => {
    running += 1;
    most = Math.max(most, running);
    await new Promise((resolve) => setTimeout(resolve, item === 0 ? 40 : 2));
    running -= 1;
    done.push(item);
  });

  assert.equal(most, 4);
  assert.deepEqual([...done].sort((a, b) => a - b), items);
  assert.equal(done.at(-1), 0);
});

test("no task runs for no items", async () => {
  let ran = 0;

  await eachLimited([], 4, async () => {
    ran += 1;
    await Promise.resolve();
  });

  assert.equal(ran, 0);
});

test("a project not yet asked about offers nothing", () => {
  const row = rowOf(RECENT, null);

  assert.equal(row.mark.word, "CHECKING");
  assert.equal(row.action, null);
});

test("a row takes the name the project has now over the one it was listed under", () => {
  assert.equal(rowOf({ ...RECENT, name: "Old name" }, status([])).name, "Brain 6");
});

test("the meta line tells the sections and the settings in words", () => {
  const settings = parseSettings({
    settings: { pixel_size_um: 0.65, age: "p7_10", image_type: "fluorescence", hemispheres: "left" },
  });

  assert.equal(projectMeta(status([]), settings), "10 sections · P7-10 · 0.65 µm / px · Left halves of the image · Fluorescence");
  const paired = (stated: number | null): unknown => ({
    settings: { pixel_size_um: 0.65, detection_pixel_size_um: stated, age: "adult", image_type: "auto", hemispheres: "whole" },
    sections: [{ stem: "s1", width: 1000, detection: { width: 4000 } }],
  });
  assert.match(projectMeta(status([]), parseSettings(paired(null))), /· 0\.65 µm \/ px · Detection 0\.1625 µm \/ px ·/);
  assert.match(projectMeta(status([]), parseSettings(paired(0.2))), /· Detection 0\.2 µm \/ px ·/);
});

test("the meta line says when the pixel size is not set", () => {
  const settings = parseSettings({
    settings: { pixel_size_um: null, age: "adult", image_type: "auto", hemispheres: "whole" },
  });

  assert.equal(
    projectMeta(status([]), settings),
    "10 sections · Adult · Pixel size not set · Whole sections · Automatic image type",
  );
  assert.equal(projectMeta(status([]), null), "10 sections");
});

test("settings that are not all there are none", () => {
  assert.equal(parseSettings({ settings: { age: "adult" } }), null);
  assert.equal(parseSettings({}), null);
});

test("a folder goes into a hash and comes out as it was", () => {
  for (const folder of ["/data/brain 6", "C:\\data\\brain#6", "/data/ü/100%"]) {
    assert.equal(folderOfHash(projectHash(folder)), folder);
  }
});

test("a hash that names no project gives no folder", () => {
  for (const hash of ["", "#projects", "#project", "#project/", "#project/%E0%A4%A"]) {
    assert.equal(folderOfHash(hash), null, hash);
  }
});
