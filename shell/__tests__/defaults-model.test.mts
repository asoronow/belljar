import assert from "node:assert/strict";
import { test } from "node:test";

import {
  isChanged,
  parseDefaults,
  readEntry,
  readRefusal,
  refusalFor,
  resetParams,
  setParams,
  NOT_SAVED,
  NOT_TAKEN,
  changeOf,
  failureText,
  problemOf,
  shownFields,
} from "../renderer/defaults-model.mjs";
import { DEFAULTS_FIELDS, type NumberField } from "../shared/defaults-fields.mjs";

const DEFAULTS = {
  align: { fetch_weights: true, torch_threads: 4 },
  detection: { confidence_threshold: 0.5, area_threshold: 200, eccentricity_threshold: 0.95, tile_size: 640, overlap_ratio: 0.1, model_name: "chaosdruid.pt" },
};

function answer(change: Record<string, unknown> = {}, values: Record<string, unknown> = {}): Record<string, unknown> {
  return { values, defaults: DEFAULTS, path: "/home/user/.belljar/settings.json", status: "ok", problem: null, ...change };
}

function field(key: string): NumberField {
  const found = DEFAULTS_FIELDS.find((made) => made.key === key);
  assert.ok(found !== undefined && found.kind === "number");
  return found;
}

test("the settings shown are four, each named as the server names it", () => {
  assert.deepEqual(
    DEFAULTS_FIELDS.map((made) => [made.key, made.kind]),
    [
      ["detection.confidence_threshold", "number"],
      ["detection.tile_size", "number"],
      ["align.torch_threads", "number"],
      ["align.fetch_weights", "toggle"],
    ],
  );
});

test("a field holds what the user set, and its default where the user set nothing", () => {
  const read = parseDefaults(answer({}, { detection: { tile_size: 512 } }));

  assert.ok(read !== null);
  assert.equal(read.problem, null);
  assert.deepEqual(read.values, {
    "detection.confidence_threshold": 0.5,
    "detection.tile_size": 512,
    "align.torch_threads": 4,
    "align.fetch_weights": true,
  });
  assert.equal(read.defaults["detection.tile_size"], 640);
  assert.deepEqual(read.kept, ["detection.tile_size"]);
  assert.equal("path" in read, false, "where the file is kept is not carried to the screen");
});

test("a field the user set is told from one that follows its default, whatever its value", () => {
  const read = parseDefaults(answer({}, { align: { fetch_weights: false, torch_threads: 4 } }));
  assert.ok(read !== null);

  assert.equal(isChanged(read, "align.fetch_weights"), true);
  assert.equal(isChanged(read, "align.torch_threads"), true, "set to the value of the default, it follows it no longer");
  assert.equal(isChanged(read, "detection.tile_size"), false);
});

test("a field the server tells no default of, or one of another type, is not shown", () => {
  const read = parseDefaults(answer({ defaults: { align: { fetch_weights: "yes", torch_threads: 4 }, detection: { confidence_threshold: 0.5 } } }));
  assert.ok(read !== null);

  assert.deepEqual(shownFields(read).map((made) => made.key), ["detection.confidence_threshold", "align.torch_threads"]);
});

test("a value of another type than its field takes is passed over for the default", () => {
  const read = parseDefaults(answer({}, { detection: { tile_size: "512" } }));

  assert.equal(read?.values["detection.tile_size"], 640);
  assert.deepEqual(read?.kept, []);
});

test("a field is set to a new value, reset when put back at its default, and left when nothing changes", () => {
  const read = parseDefaults(answer({}, { detection: { tile_size: 512 }, align: { torch_threads: 4 } }));
  assert.ok(read !== null);

  assert.deepEqual(changeOf(read, "detection.tile_size", 256), { method: "settings.set", params: { values: { detection: { tile_size: 256 } } } });
  assert.deepEqual(changeOf(read, "detection.tile_size", 640), { method: "settings.reset", params: { keys: ["detection.tile_size"] } });
  assert.equal(changeOf(read, "detection.tile_size", 512), null);
  assert.equal(changeOf(read, "detection.confidence_threshold", 0.5), null);
  assert.deepEqual(changeOf(read, "align.torch_threads", 4), { method: "settings.reset", params: { keys: ["align.torch_threads"] } });
  assert.deepEqual(changeOf(read, "align.fetch_weights", false), { method: "settings.set", params: { values: { align: { fetch_weights: false } } } });
});

test("what is no answer of the settings is not read", () => {
  for (const result of [null, "settings", {}, { values: {} }, { values: [], defaults: DEFAULTS }]) {
    assert.equal(parseDefaults(result), null);
  }
});

test("a settings file with a problem is told in a sentence of the window's own, by its status", () => {
  assert.equal(problemOf("unreadable"), "The saved settings could not be opened. The defaults are in use.");
  assert.equal(problemOf("malformed"), "The saved settings were damaged. The defaults are in use.");
  assert.equal(problemOf("newer_version"), "The settings were saved by a newer Belljar. The defaults are in use.");
  assert.equal(problemOf("invalid"), "Some saved settings no longer apply. The defaults are in use for those.");
  for (const status of ["another", "", null, 4, undefined]) {
    assert.equal(problemOf(status), "The saved settings could not be used. The defaults are in use.");
  }
});

test("a settings file that is sound, or not there yet, is no problem", () => {
  assert.equal(problemOf("ok"), null);
  assert.equal(problemOf("missing"), null);
});

test("what the server says of the file is not carried to the screen, and the fields are read all the same", () => {
  const read = parseDefaults(answer({ status: "malformed", problem: "The settings file is not JSON (Expecting value: line 1 column 1 (char 0))" }));

  assert.equal(read?.problem, "The saved settings were damaged. The defaults are in use.");
  assert.equal(read?.values["detection.tile_size"], 640);
  assert.equal(parseDefaults(answer({ status: "missing", problem: "anything" }))?.problem, null);
});

test("an entry is held to the bounds of the server: the confidence from 0 to 1", () => {
  const confidence = field("detection.confidence_threshold");

  assert.deepEqual(readEntry(confidence, " 0.9 "), { ok: true, value: 0.9 });
  assert.deepEqual(readEntry(confidence, "0"), { ok: true, value: 0 });
  assert.deepEqual(readEntry(confidence, "1"), { ok: true, value: 1 });
  assert.deepEqual(readEntry(confidence, ".5"), { ok: true, value: 0.5 });
  assert.deepEqual(readEntry(confidence, "0,9"), { ok: true, value: 0.9 }, "a comma is the decimal point of many keyboards");
  for (const text of ["1.01", "-0.1", "", "high", "0,9,1", "1,5", "1e-1", "0x1", "Infinity"]) {
    assert.deepEqual(readEntry(confidence, text), { ok: false, problem: "A number from 0 to 1" }, text);
  }
});

test("a count is a whole number of 1 or more, with no upper bound of the window's own", () => {
  const threads = field("align.torch_threads");
  const tile = field("detection.tile_size");

  assert.deepEqual(readEntry(threads, "1"), { ok: true, value: 1 });
  assert.deepEqual(readEntry(threads, "64"), { ok: true, value: 64 });
  assert.deepEqual(readEntry(tile, "1024"), { ok: true, value: 1024 });
  for (const text of ["0", "-2", "2.5", "2,5", "four", ""]) {
    assert.deepEqual(readEntry(threads, text), { ok: false, problem: "A whole number, 1 or more" }, text);
  }
});

test("a change is sent nested as the server keeps its settings, and a reset by the name of the field", () => {
  assert.deepEqual(setParams("detection.tile_size", 512), { values: { detection: { tile_size: 512 } } });
  assert.deepEqual(setParams("align.fetch_weights", false), { values: { align: { fetch_weights: false } } });
  assert.deepEqual(resetParams("align.torch_threads"), { keys: ["align.torch_threads"] });
});

test("the refusal of the server is sorted by the fields its problems name", () => {
  const keys = DEFAULTS_FIELDS.map((made) => made.key);
  const message =
    "Invalid params for settings.set: detection.tile_size: Input should be a valid integer; align.torch_threads: Input should be greater than or equal to 1";

  assert.deepEqual(readRefusal(message, keys), {
    byField: {
      "detection.tile_size": "Input should be a valid integer",
      "align.torch_threads": "Input should be greater than or equal to 1",
    },
    rest: "",
  });
  assert.deepEqual(readRefusal("detection.tile_size: too small; detection.overlap_ratio: too large", keys), {
    byField: { "detection.tile_size": "Too small" },
    rest: "detection.overlap_ratio: too large",
  });
});

test("the refusal of one field is shown beside it, in the words of the server", () => {
  assert.equal(
    refusalFor("Invalid params for settings.set: detection.tile_size: Value error, this machine cannot use that value", "detection.tile_size"),
    "Value error, this machine cannot use that value",
  );
});

test("a refusal that names another field, or none, is told in a fixed sentence and never in its own words", () => {
  for (const message of [
    "Invalid params for settings.set: align.torch_threads: Input should be greater than or equal to 1",
    "Invalid params for settings.set: values: Field required",
    "The settings file cannot be written",
    "detection.tile_size:",
    "",
  ]) {
    assert.equal(refusalFor(message, "detection.tile_size"), NOT_TAKEN, message);
  }
});

test("only a refusal of the value is told in the words of the server; any other failure is not saved", () => {
  const key = "detection.tile_size";
  const message = "detection.tile_size: Input should be a valid integer";

  assert.equal(failureText({ kind: "failed", code: -32602, message }, key), "Input should be a valid integer");
  assert.equal(failureText({ kind: "refused", code: -32602, message: "detection.tile_size is of another type than the setting takes" }, key), NOT_TAKEN);
  for (const error of [
    { kind: "failed", code: -32603, message: "The settings cannot be written ([Errno 28] No space left on device)" },
    { kind: "failed", code: -32603, message },
    { kind: "failed", code: -32601, message: "Method not found: settings.set" },
    { kind: "unavailable", code: null, message: "The server is not running" },
  ] as const) {
    assert.equal(failureText(error, key), NOT_SAVED, error.message);
  }
});
