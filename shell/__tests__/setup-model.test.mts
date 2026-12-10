import assert from "node:assert/strict";
import { test } from "node:test";

import { BUILD_STAGES } from "../api.mjs";
import {
  INITIAL_SETUP,
  fetchSucceeded,
  formatBytes,
  formatElapsed,
  fractionOf,
  missingParts,
  parseBuild,
  planOf,
  parseAtlasFiles,
  parseEnvironment,
  parseModelFiles,
  parseSystem,
  systemAfter,
  viewOf,
  type FileRow,
  type SetupState,
} from "../renderer/setup-model.mjs";

const MODELS = {
  models_dir: "/home/someone/.belljar/models",
  files: [
    { name: "sam_vit_b", title: "Segment Anything ViT-B", state: "verified", size: 375_042_383 },
    { name: "dinov2_vit_s14", title: "DINOv2 ViT-S/14", state: "missing", size: 88_240_510 },
    { name: "predictor", state: "verified", size: 170_879_492 },
    { name: "chaosdruid", state: "missing", size: 87_655_273 },
    { name: "ankou", state: "missing", size: 136_759_145 },
  ],
};

function row(label: string, ready: boolean): FileRow {
  return { key: label, label, ready, sizeBytes: 2_000_000 };
}

function ready(change: Partial<SetupState> = {}): SetupState {
  return {
    ...INITIAL_SETUP,
    server: "ready",
    environment: { state: "ready", problem: null },
    models: [row("Section finder", true), row("Feature model", true)],
    atlas: [row("Atlas labels", true), row("Atlas image", true)],
    system: { gpu: true, freeBytes: 412e9 },
    ...change,
  };
}

test("weight files are listed under plain names, ready when they are on disk", () => {
  assert.deepEqual(parseModelFiles(MODELS), [
    { key: "models:sam_vit_b", label: "Section finder", ready: true, sizeBytes: 375_042_383 },
    { key: "models:dinov2_vit_s14", label: "Feature model", ready: false, sizeBytes: 88_240_510 },
    { key: "models:predictor", label: "Position estimator", ready: true, sizeBytes: 170_879_492 },
    { key: "models:chaosdruid", label: "Cell bodies", ready: false, sizeBytes: 87_655_273 },
    { key: "models:ankou", label: "Nuclei", ready: false, sizeBytes: 136_759_145 },
  ]);
});

for (const [state, expected] of [
  ["verified", true],
  ["unverified", true],
  ["wrong_size", false],
  ["missing", false],
  ["something new", false],
] as const) {
  test(`a weight file whose state is ${state} is ${expected ? "ready" : "missing"}`, () => {
    assert.equal(parseModelFiles({ files: [{ name: "sam_vit_b", state, size: 1 }] })?.[0]?.ready, expected);
  });
}

test("an atlas file is ready once it is on disk and decoded", () => {
  const files = [
    { name: "annotation_10", state: "verified", size: 69_514_309, cache_built: true },
    { name: "averaged_nissl_10", state: "verified", size: 479_037_095, cache_built: false },
    { name: "atlas_10", state: "missing", size: 390_208_800, cache_built: false },
  ];

  assert.deepEqual(
    parseAtlasFiles({ files })?.map((file) => [file.label, file.ready]),
    [
      ["Atlas labels", true],
      ["Atlas image", false],
      ["Atlas image", false],
    ],
  );
});

test("a file the screen has no name for is shown as what it is, never under its file name", () => {
  assert.equal(parseModelFiles({ files: [{ name: "future_net_v9", state: "missing", size: 5 }] })?.[0]?.label, "Model");
  assert.equal(parseAtlasFiles({ files: [{ name: "p14_template", state: "missing" }] })?.[0]?.label, "Atlas file");
});

test("a size that is not a number is left out", () => {
  assert.equal(parseModelFiles({ files: [{ name: "sam_vit_b", state: "missing", size: "big" }] })?.[0]?.sizeBytes, null);
});

test("an atlas that keeps its own files has no rows", () => {
  assert.deepEqual(parseAtlasFiles({ atlas_name: "allen_mouse_10um", files: [] }), []);
});

test("the rows of an atlas status are read from its files, whatever else it tells", () => {
  const status = {
    atlas_name: "allen_ccfv3_2022_10um",
    reference_name: "default",
    age_range: "adult",
    selected_atlas_name: "allen_ccfv3_2022_10um",
    selected_reference_name: "averaged_nissl",
    age_ranges: [
      { age_range: "adult", ages: "P56 and older", atlas_name: "allen_ccfv3_2022_10um", on_disk: true },
      { age_range: "p4_6", ages: "P4 to P6", atlas_name: "demba_allen_seg_dev_mouse_p4_20um", on_disk: false },
    ],
    atlas_files_dir: "/home/atlas",
    atlas_cache_dir: "/home/atlas/cache",
    files: [
      { name: "annotation_10", state: "verified", size: 69_514_309, cache_built: true },
      { name: "averaged_nissl_10", state: "missing", size: 479_037_095, cache_built: false },
    ],
  };

  assert.deepEqual(
    parseAtlasFiles(status)?.map((file) => [file.label, file.ready]),
    [
      ["Atlas labels", true],
      ["Atlas image", false],
    ],
  );
});

test("the atlas of a young age range, which keeps its own files, has no rows", () => {
  const status = {
    atlas_name: "allen_ccfv3_2022_10um",
    reference_name: "default",
    age_range: "p4_6",
    selected_atlas_name: "demba_allen_seg_dev_mouse_p4_20um",
    selected_reference_name: "painted",
    age_ranges: [],
    files: [],
  };

  assert.deepEqual(parseAtlasFiles(status), []);
});

for (const notAStatus of [null, "pong", [], {}, { files: "none" }, { files: [null] }, { files: [{ state: "missing" }] }]) {
  test(`${JSON.stringify(notAStatus)} is not a file status`, () => {
    assert.equal(parseModelFiles(notAStatus), null);
    assert.equal(parseAtlasFiles(notAStatus), null);
  });
}

test("the system status tells whether there is a gpu and how much disk is free, and no name", () => {
  assert.deepEqual(
    parseSystem({ gpu: { available: true, name: "Tesla T4" }, disk: { path: "/home/someone/.belljar", free_bytes: 1024 } }),
    { gpu: true, freeBytes: 1024 },
  );
  assert.deepEqual(parseSystem({ gpu: { available: false, name: null }, disk: { path: "/x", free_bytes: null } }), {
    gpu: false,
    freeBytes: null,
  });
  assert.equal(parseSystem({ gpu: true }), null);
  assert.equal(parseSystem(null), null);
});

test("a system status that fails or cannot be read leaves the machine unknown, not being checked", () => {
  const failed = { ok: false, error: { kind: "failed", code: -32603, message: "boom" } } as const;

  assert.equal(systemAfter(failed, null), "unknown");
  assert.equal(systemAfter({ ok: true, result: "pong" }, null), "unknown");
  assert.deepEqual(
    systemAfter({ ok: true, result: { gpu: { available: true, name: "x" }, disk: { free_bytes: 5 } } }, "unknown"),
    { gpu: true, freeBytes: 5 },
  );

  const view = viewOf(ready({ system: "unknown" }));
  assert.deepEqual(view.tiles[1], { label: "GPU", value: "UNKNOWN", note: "", tone: "plain" });
  assert.equal(view.tiles[2]?.value, "—");
  assert.equal(view.banner, null);
});

test("a system status that fails after one that answered leaves what was known", () => {
  const known = { gpu: false, freeBytes: 9 };

  assert.equal(systemAfter({ ok: false, error: { kind: "unavailable", code: null, message: "gone" } }, known), known);
});

test("only a result that says so counts as a fetch that succeeded", () => {
  assert.equal(fetchSucceeded({ success: true, errors: [] }), true);
  assert.equal(fetchSucceeded({ success: false, errors: ["x could not be downloaded"] }), false);
  assert.equal(fetchSucceeded({}), false);
  assert.equal(fetchSucceeded(null), false);
});

test("sizes are written in the largest decimal unit that fits, to two figures below ten", () => {
  assert.equal(formatBytes(375_042_383), "375 MB");
  assert.equal(formatBytes(88_240_510), "88 MB");
  assert.equal(formatBytes(69_514_309), "70 MB");
  assert.equal(formatBytes(1_500_000_000), "1.5 GB");
  assert.equal(formatBytes(412e9), "412 GB");
  assert.equal(formatBytes(3e12), "3 TB");
  assert.equal(formatBytes(5e15), "5000 TB");
  assert.equal(formatBytes(500), "0.5 KB");
  assert.equal(formatBytes(0), "0 KB");
});

test("the share of the work done stays between nothing and all of it", () => {
  assert.equal(fractionOf(25, 100), 0.25);
  assert.equal(fractionOf(120, 100), 1);
  assert.equal(fractionOf(0, 0), null);
  assert.equal(fractionOf(Number.NaN, 10), null);
});

test("a system with everything in place needs nothing of the user", () => {
  const view = viewOf(ready());

  assert.equal(view.banner, null);
  assert.deepEqual(view.summary, { tone: "good", icon: "check", word: "SYSTEM READY" });
  assert.deepEqual(
    view.tiles.map((tile) => [tile.label, tile.value, tile.note, tile.tone]),
    [
      ["ENVIRONMENT", "READY", "", "good"],
      ["GPU", "READY", "", "good"],
      ["FREE DISK", "412 GB", "", "plain"],
    ],
  );
  assert.deepEqual(
    view.files.map((file) => file.label),
    ["Section finder", "Feature model", "Atlas labels", "Atlas image"],
  );
});

test("without a gpu the tile warns that runs will be slow, and nothing is asked of the user", () => {
  const view = viewOf(ready({ system: { gpu: false, freeBytes: null } }));

  assert.deepEqual(view.tiles[1], { label: "GPU", value: "NOT FOUND", note: "RUNS WILL BE SLOW", tone: "warn" });
  assert.equal(view.tiles[2]?.value, "—");
  assert.equal(view.banner, null);
  assert.equal(view.summary.word, "SYSTEM READY");
});

test("one missing file is named in the banner, which offers to fetch it", () => {
  const view = viewOf(ready({ atlas: [row("Atlas labels", true), row("Atlas image", false)] }));

  assert.deepEqual(view.banner, { kind: "action", text: "Setup is needed · 2 MB to download", action: "setup", label: "Set up", waiting: false });
  assert.deepEqual(view.summary, { tone: "fail", icon: "alert", word: "1 FILE MISSING" });
  assert.equal(view.needed, true);
});

test("several missing files are counted", () => {
  const view = viewOf(ready({ models: [row("Section finder", false), { ...row("Feature model", false), sizeBytes: null }] }));

  assert.deepEqual(view.banner, { kind: "action", text: "Setup is needed", action: "setup", label: "Set up", waiting: false }, "a size that is not all known is not told");
  assert.equal(view.summary.word, "2 FILES MISSING");
});

test("only after a fetch that failed does the banner say so and offer to try again", () => {
  const one = viewOf(ready({ fetchFailed: true, atlas: [row("Atlas image", false)] }));
  const two = viewOf(ready({ fetchFailed: true, models: [row("Section finder", false)], atlas: [row("Atlas image", false)] }));

  assert.deepEqual(one.banner, {
    kind: "action",
    text: "Atlas image did not download",
    action: "setup",
    label: "Retry",
    waiting: false,
  });
  assert.deepEqual(two.banner, { kind: "action", text: "2 files did not download", action: "setup", label: "Retry", waiting: false });
});

test("files asked for behind another download keep their banner, whose action waits and cannot be taken again", () => {
  const view = viewOf(ready({ fetchQueued: true, atlas: [row("Atlas image", false)] }));

  assert.deepEqual(view.banner, { kind: "action", text: "Setup is needed · 2 MB to download", action: "setup", label: "Set up", waiting: true });
});

test("while files are fetched the banner shows the progress of the whole run, and how long a part that tells nothing has run", () => {
  const missing = [row("Section finder", false)];

  const models = viewOf(ready({ models: missing, activity: { group: "models", reported: true, fraction: 0.4 } }));
  assert.deepEqual(models.banner, { kind: "progress", text: "Downloading the models", detail: "", fraction: 0.4, cancel: "offered" });
  const second = viewOf(ready({ models: missing, run: ["atlas", "models"], activity: { group: "models", reported: true, fraction: 0.5 } }));
  assert.equal(second.banner?.kind === "progress" && second.banner.fraction, 0.75);
  assert.equal(models.summary.word, "DOWNLOADING");
  const atlas = viewOf(ready({ atlas: missing, activity: { group: "atlas", reported: false, fraction: null }, since: 1000, heard: 1000, now: 66_000 }));
  assert.deepEqual(atlas.banner, { kind: "progress", text: "Preparing the atlas", detail: "1:05", fraction: null, cancel: "offered" });
  assert.deepEqual(atlas.summary, { tone: "run", icon: "busy", word: "PREPARING" });
});

test("a server that is starting asks nothing yet", () => {
  for (const server of ["starting", "restarting"] as const) {
    const view = viewOf({ ...INITIAL_SETUP, server });

    assert.equal(view.banner, null);
    assert.deepEqual(view.tiles[0], { label: "ENVIRONMENT", value: "STARTING", note: "", tone: "run" });
    assert.equal(view.tiles[1]?.value, "CHECKING");
    assert.deepEqual(view.summary, { tone: "run", icon: "busy", word: "STARTING" });
    assert.deepEqual(view.files, []);
  }
});

test("a server that did not start is the one thing asked about, whatever files are missing", () => {
  const view = viewOf(ready({ server: "failed", models: [row("Section finder", false)] }));

  assert.deepEqual(view.banner, {
    kind: "action",
    text: "The environment did not start",
    action: "restart",
    label: "Try again",
    waiting: false,
  });
  assert.deepEqual(view.tiles[0], { label: "ENVIRONMENT", value: "NOT READY", note: "", tone: "fail" });
  assert.deepEqual(view.summary, { tone: "fail", icon: "alert", word: "NOT READY" });
});

test("the environment tile and the banner tell how the build stands, with the one action there is", () => {
  const down = { server: "failed", models: null, atlas: null } as const;
  const tileOf = (state: SetupState): unknown => {
    const [tile] = viewOf(state).tiles;
    return [tile?.value, tile?.tone];
  };

  const needed = ready({ ...down, environment: { state: "needed", problem: null } });
  assert.deepEqual(tileOf(needed), ["NEEDS YOU", "warn"]);
  assert.deepEqual(viewOf(needed).banner, { kind: "action", text: "Setup is needed", action: "setup", label: "Set up", waiting: false });
  assert.equal(viewOf(needed).needed, true);
  assert.deepEqual(viewOf(needed).summary, { tone: "warn", icon: "alert", word: "NEEDS YOU" });

  const building = ready({ ...down, environment: { state: "building", problem: null }, build: { stage: "install", counted: { done: 3, of: 12 }, fraction: 0.5 } });
  assert.deepEqual(tileOf(building), ["BUILDING", "run"]);
  assert.deepEqual(viewOf(building).banner, { kind: "progress", text: "Installing packages", detail: "3 of 12", fraction: 0.5, cancel: "offered" });
  assert.deepEqual(viewOf({ ...building, stopping: true }).banner, { kind: "progress", text: "Installing packages", detail: "3 of 12", fraction: 0.5, cancel: "stopping" });
  for (const stage of BUILD_STAGES) {
    const told = viewOf({ ...building, build: { stage, counted: null, fraction: 0.5 }, now: 5000 }).banner;
    assert.ok(told?.kind === "progress" && told.text !== "" && told.detail === "0:05" && told.fraction === null, `${stage} is named, and shown by how long it has run`);
  }
  assert.equal(viewOf(building).summary.word, "BUILDING");

  const failed = ready({ ...down, environment: { state: "failed", problem: "build" } });
  assert.deepEqual(tileOf(failed), ["FAILED", "fail"]);
  assert.deepEqual(viewOf(failed).banner, { kind: "action", text: "The environment could not be built", action: "setup", label: "Retry", waiting: false });
  const told = viewOf(ready({ ...down, environment: { state: "failed", problem: "build", reason: "Python could not be set up" } })).banner;
  assert.equal(told?.text, "Python could not be set up");
  assert.equal(viewOf(failed).summary.word, "NOT READY");
  const download = viewOf(ready({ ...down, environment: { state: "failed", problem: "download" } })).banner;
  assert.equal(download?.text, "The environment could not be downloaded");

  const unavailable = ready({ ...down, environment: { state: "unavailable", problem: null } });
  assert.deepEqual(tileOf(unavailable), ["NOT AVAILABLE", "fail"]);
  assert.deepEqual(viewOf(unavailable).banner, { kind: "note", text: "The environment cannot be built on this computer yet" });
});

test("an environment that is ready, or cannot be built while the server runs, leaves the screen as it was", () => {
  for (const state of ["ready", "unavailable"] as const) {
    const view = viewOf(ready({ environment: { state, problem: null } }));

    assert.deepEqual(view, viewOf(ready()));
    assert.equal(view.tiles[0]?.value, "READY");
  }
  const stopped = viewOf(ready({ server: "failed", environment: { state: "ready", problem: null } }));
  assert.equal(stopped.banner?.kind === "action" && stopped.banner.action, "restart");
});

test("what is missing is told part by part, and is not known before the environment and its server have told", () => {
  const down = { server: "failed", models: null, atlas: null } as const;
  const lacking = ready({ atlas: [row("Atlas image", false)], models: [row("Nuclei", false)] });

  assert.deepEqual(missingParts(ready()), []);
  assert.deepEqual(missingParts(lacking), ["atlas", "models"]);
  assert.deepEqual(planOf(lacking), ["atlas", "models"]);
  assert.deepEqual(missingParts(ready({ models: [row("Nuclei", false)] })), ["models"]);
  for (const state of ["needed", "failed"] as const) {
    const unbuilt = ready({ ...down, environment: { state, problem: null } });
    assert.deepEqual(missingParts(unbuilt), ["environment"]);
    assert.deepEqual(planOf(unbuilt), ["environment", "atlas", "models"], "what the environment will find missing is planned for");
  }
  assert.equal(missingParts(ready({ environment: null })), null);
  assert.equal(missingParts(ready({ server: "starting" })), null);
  assert.equal(missingParts(ready({ models: null })), null);

  assert.equal(viewOf(ready()).needed, false);
  assert.equal(viewOf(ready({ server: "starting", models: null })).needed, null);
  assert.equal(viewOf(ready({ server: "failed" })).needed, true, "a server that did not start is told of on Setup");
});

test("a report of a build names its stage and what the stage counts, and one that names none is not taken", () => {
  assert.deepEqual(parseBuild({ current: 250, total: 1000, message: "download 5 20" }), { stage: "download", counted: { done: 5, of: 20 }, fraction: 0.25 });
  assert.deepEqual(parseBuild({ current: 900, total: 1000, message: "verify" }), { stage: "verify", counted: null, fraction: 0.9 });
  assert.equal(parseBuild({ current: 0, total: 0, message: "" }), null);
  assert.equal(parseBuild({ current: 1, total: 2, message: "compile 1 2" }), null);
  assert.equal(formatElapsed(754_999), "12:34");
});

test("only an answer that tells a state of the environment is taken as one", () => {
  assert.deepEqual(parseEnvironment({ state: "failed", problem: "download" }), { state: "failed", problem: "download" });
  assert.deepEqual(parseEnvironment({ state: "needed", problem: "other", reason: 4 }), { state: "needed", problem: null });
  assert.deepEqual(parseEnvironment({ state: "failed", problem: "build", reason: "Why" }), { state: "failed", problem: "build", reason: "Why" });
  for (const bad of [null, "ready", {}, { state: "done" }]) {
    assert.equal(parseEnvironment(bad), null);
  }
});
