import assert from "node:assert/strict";
import { test } from "node:test";

import {
  AGE_RANGES,
  INITIAL_ATLASES,
  atlasRows,
  atlasesAfter,
  nextDownload,
  parseAgeRanges,
  type AtlasEvent,
  type AtlasesState,
  type OnDisk,
  type RowsContext,
} from "../renderer/atlases-model.mjs";

const NONE_YOUNG: OnDisk = { adult: true, p4_6: false, p7_10: false, p11_17: false, p18_27: false, p28_55: false };
const READY: RowsContext = { serverReady: true, adult: "idle" };

function after(events: readonly AtlasEvent[], from: AtlasesState = INITIAL_ATLASES): AtlasesState {
  return events.reduce(atlasesAfter, from);
}

function known(onDisk: OnDisk = NONE_YOUNG): AtlasesState {
  return after([{ type: "status", onDisk }]);
}

function words(state: AtlasesState, context = READY): Record<string, string> {
  return Object.fromEntries(atlasRows(state, context).map((row) => [row.range, `${row.mark.word}${row.action === null ? "" : ` / ${row.action.label}`}`]));
}

test("the age ranges of the server are read by their names, whatever order they come in", () => {
  const status = {
    age_range: "adult",
    age_ranges: [
      { age_range: "adult", ages: "P56 and older", atlas_name: "allen_mouse_ccfv3_2022_10um", on_disk: true },
      { age_range: "p28_55", ages: "P28 to P55", atlas_name: "demba_allen_seg_dev_mouse_p28_20um", on_disk: false },
      { age_range: "p4_6", ages: "P4 to P6", atlas_name: "demba_allen_seg_dev_mouse_p4_20um", on_disk: true },
      { age_range: "e18", ages: "before birth", atlas_name: "another", on_disk: true },
    ],
  };

  assert.deepEqual(parseAgeRanges(status), { adult: true, p28_55: false, p4_6: true });
  assert.equal(parseAgeRanges({ files: [] }), null);
  assert.equal(parseAgeRanges({ age_ranges: [{ age_range: "adult", on_disk: "yes" }] }), null);
  assert.equal(parseAgeRanges(null), null);
});

test("there is one row for each age range, in the order of the ages, checking until the server said", () => {
  const rows = atlasRows(INITIAL_ATLASES, READY);

  assert.deepEqual(rows.map((row) => row.label), ["Adult", "P4 to P6", "P7 to P10", "P11 to P17", "P18 to P27", "P28 to P55"]);
  assert.deepEqual(rows.map((row) => row.range), [...AGE_RANGES]);
  assert.ok(rows.every((row) => row.mark.word === "CHECKING" && row.action === null));
});

test("a young atlas that is missing offers its download, and one that is there offers nothing", () => {
  const state = known({ ...NONE_YOUNG, p18_27: true });

  assert.deepEqual(words(state), {
    adult: "READY",
    p4_6: "MISSING / Download",
    p7_10: "MISSING / Download",
    p11_17: "MISSING / Download",
    p18_27: "READY",
    p28_55: "MISSING / Download",
  });
  const [, young] = atlasRows(state, READY);
  assert.equal(young?.mark.tone, "plain", "missing is the ordinary state of a young atlas");
  assert.equal(young?.action?.name, "Download the P4 to P6 atlas");
});

test("the missing adult atlas is marked as a failure and its row offers nothing: the banner does", () => {
  const [adult] = atlasRows(known({ ...NONE_YOUNG, adult: false }), READY);

  assert.deepEqual([adult?.mark.word, adult?.mark.tone, adult?.action], ["MISSING", "fail", null]);
});

test("the adult atlas asked for waits until the server reports on its fetch, and downloads from then", () => {
  const missing = known({ ...NONE_YOUNG, adult: false });
  const word = (adult: RowsContext["adult"]): unknown => atlasRows(missing, { serverReady: true, adult })[0]?.mark.word;

  assert.deepEqual([word("idle"), word("waiting"), word("downloading")], ["MISSING", "WAITING", "DOWNLOADING"]);
  assert.equal(atlasRows(known(), { serverReady: true, adult: "waiting" })[0]?.mark.word, "READY", "what is there waits for nothing");
});

test("nothing is offered while the server does not answer", () => {
  assert.equal(words(known(), { serverReady: false, adult: "idle" })["p4_6"], "MISSING");
});

test("the atlases asked for are sent one at a time, in the order they were asked for", () => {
  let state = after([{ type: "ask", range: "p7_10" }, { type: "ask", range: "p4_6" }, { type: "ask", range: "p7_10" }], known());

  assert.deepEqual(state.waiting, ["p7_10", "p4_6"]);
  assert.equal(nextDownload(state), "p7_10");

  state = after([{ type: "started", range: "p7_10" }], state);
  assert.equal(nextDownload(state), null, "one downloads at a time");
  assert.equal(words(state)["p7_10"], "WAITING / Cancel", "sent, and not reported on by the server yet");
  state = after([{ type: "progress", fraction: null }], state);
  assert.equal(words(state)["p7_10"], "DOWNLOADING / Cancel");
  assert.equal(words(state)["p4_6"], "WAITING / Cancel");
  assert.equal(words(state)["p11_17"], "MISSING / Download");

  state = after([{ type: "ended", range: "p7_10", end: "done" }], state);
  assert.equal(words(state)["p7_10"], "READY");
  assert.equal(nextDownload(state), "p4_6");
});

test("a download tells its share in its row once the server reports on it, and shows no bar before", () => {
  let state = after([{ type: "ask", range: "p4_6" }, { type: "started", range: "p4_6" }], known());
  const row = (): unknown => atlasRows(state, READY).find((made) => made.range === "p4_6")?.progress;

  assert.equal(row(), undefined);
  state = after([{ type: "progress", fraction: null }], state);
  assert.equal(row(), null, "reported on, with a share that cannot be told");
  state = after([{ type: "progress", fraction: 0.4 }], state);
  assert.equal(row(), 0.4);
  assert.equal(atlasRows(state, READY).find((made) => made.range === "p7_10")?.progress, undefined);
  assert.deepEqual(after([{ type: "progress", fraction: 0.4 }], known()), known(), "a report with no download is of no row");
});

test("a download that fails marks its row, which offers another try; the next one still starts", () => {
  let state = after(
    [{ type: "ask", range: "p4_6" }, { type: "ask", range: "p28_55" }, { type: "started", range: "p4_6" }, { type: "ended", range: "p4_6", end: "failed" }],
    known(),
  );

  assert.equal(words(state)["p4_6"], "FAILED / Try again");
  assert.equal(nextDownload(state), "p28_55");

  state = after([{ type: "ask", range: "p4_6" }], state);
  assert.equal(words(state)["p4_6"], "WAITING / Cancel");
  assert.deepEqual(state.failed, []);
});

test("a download the user stopped leaves its row missing, not failed", () => {
  const state = after([{ type: "ask", range: "p4_6" }, { type: "started", range: "p4_6" }, { type: "ended", range: "p4_6", end: "stopped" }], known());

  assert.equal(words(state)["p4_6"], "MISSING / Download");
  assert.equal(state.running, null);
});

test("an atlas that waits can be withdrawn, and the others keep their places", () => {
  const state = after(
    [{ type: "ask", range: "p4_6" }, { type: "ask", range: "p7_10" }, { type: "ask", range: "p11_17" }, { type: "withdraw", range: "p7_10" }],
    known(),
  );

  assert.deepEqual(state.waiting, ["p4_6", "p11_17"]);
  assert.equal(words(state)["p7_10"], "MISSING / Download");
});

test("what is on the disk or not known cannot be asked for, and the end of another download changes nothing", () => {
  const state = known({ ...NONE_YOUNG, p4_6: true });

  assert.deepEqual(after([{ type: "ask", range: "p4_6" }], state), state);
  assert.deepEqual(after([{ type: "ask", range: "p4_6" }]), INITIAL_ATLASES);
  assert.deepEqual(after([{ type: "ended", range: "p7_10", end: "failed" }], state), state);
});

test("a status that finds an atlas takes it out of the waiting and the failed", () => {
  const state = after(
    [
      { type: "ask", range: "p4_6" },
      { type: "started", range: "p4_6" },
      { type: "ended", range: "p4_6", end: "failed" },
      { type: "ask", range: "p7_10" },
      { type: "status", onDisk: { ...NONE_YOUNG, p4_6: true, p7_10: true } },
    ],
    known(),
  );

  assert.deepEqual([state.waiting, state.failed], [[], []]);
  assert.equal(words(state)["p4_6"], "READY");
});
