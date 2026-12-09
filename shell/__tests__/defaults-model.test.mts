import assert from "node:assert/strict";
import { test } from "node:test";

import {
  DEFAULTS_FIELDS,
  isChanged,
  parseDefaults,
  readEntry,
  readRefusal,
  refusalFor,
  resetParams,
  setParams,
  shownFields,
  type NumberField,
} from "../renderer/defaults-model.mjs";

const DEFAULTS = {
  align: { fetch_weights: true, classical_fallback: true, torch_threads: 4 },
  detection: { confidence_threshold: 0.85, tile_size: 640, overlap_ratio: 0.1 },
};

function answer(change: Record<string, unknown> = {}, values: Record<string, unknown> = DEFAULTS): Record<string, unknown> {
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

test("the values and the defaults of the fields shown are read out of the nested settings", () => {
  const read = parseDefaults(answer({}, { ...DEFAULTS, detection: { ...DEFAULTS.detection, tile_size: 512 } }));

  assert.ok(read !== null);
  assert.equal(read.problem, null);
  assert.deepEqual(read.values, {
    "detection.confidence_threshold": 0.85,
    "detection.tile_size": 512,
    "align.torch_threads": 4,
    "align.fetch_weights": true,
  });
  assert.equal(read.defaults["detection.tile_size"], 640);
  assert.equal("path" in read, false, "where the file is kept is not carried to the screen");
});

test("a value changed from its default is told from one that is not", () => {
  const read = parseDefaults(answer({}, { ...DEFAULTS, align: { ...DEFAULTS.align, fetch_weights: false } }));
  assert.ok(read !== null);

  assert.equal(isChanged(read, "align.fetch_weights"), true);
  assert.equal(isChanged(read, "align.torch_threads"), false);
});

test("a field the server does not tell of, or tells of in another type, is not shown", () => {
  const read = parseDefaults(answer({}, { align: { fetch_weights: "yes", torch_threads: 4 }, detection: { confidence_threshold: 0.85 } }));
  assert.ok(read !== null);

  assert.deepEqual(shownFields(read).map((made) => made.key), ["detection.confidence_threshold", "align.torch_threads"]);
});

test("what is no answer of the settings is not read", () => {
  for (const result of [null, "settings", {}, { values: {} }, { values: [], defaults: {} }]) {
    assert.equal(parseDefaults(result), null);
  }
});

for (const status of ["unreadable", "malformed", "newer_version", "invalid"]) {
  test(`a settings file found ${status} is told in the sentence of the server`, () => {
    assert.equal(parseDefaults(answer({ status, problem: " The file was set aside. " }))?.problem, "The file was set aside.");
    assert.equal(parseDefaults(answer({ status, problem: null }))?.problem, "The settings could not be read");
  });
}

test("a settings file that is not there yet is no problem", () => {
  assert.equal(parseDefaults(answer({ status: "missing", problem: "No settings were saved yet" }))?.problem, null);
});

test("an entry is held to the bounds of the server: the confidence from 0 to 1", () => {
  const confidence = field("detection.confidence_threshold");

  assert.deepEqual(readEntry(confidence, " 0.9 "), { ok: true, value: 0.9 });
  assert.deepEqual(readEntry(confidence, "0"), { ok: true, value: 0 });
  assert.deepEqual(readEntry(confidence, "1"), { ok: true, value: 1 });
  assert.deepEqual(readEntry(confidence, ".5"), { ok: true, value: 0.5 });
  for (const text of ["1.01", "-0.1", "", "high", "0,9", "1e-1", "0x1", "Infinity"]) {
    assert.deepEqual(readEntry(confidence, text), { ok: false, problem: "A number from 0 to 1" }, text);
  }
});

test("a count is a whole number of 1 or more, with no upper bound of the window's own", () => {
  const threads = field("align.torch_threads");
  const tile = field("detection.tile_size");

  assert.deepEqual(readEntry(threads, "1"), { ok: true, value: 1 });
  assert.deepEqual(readEntry(threads, "64"), { ok: true, value: 64 });
  assert.deepEqual(readEntry(tile, "1024"), { ok: true, value: 1024 });
  for (const text of ["0", "-2", "2.5", "four", ""]) {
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
  assert.deepEqual(readRefusal("detection.tile_size: too small\ndetection.overlap_ratio: too large", keys), {
    byField: { "detection.tile_size": "Too small" },
    rest: "detection.overlap_ratio: too large",
  });
  assert.deepEqual(readRefusal("values.detection.tile_size: value error", keys).byField, { "detection.tile_size": "Value error" });
});

test("the refusal of one field is shown beside it, in the words of the server", () => {
  assert.equal(
    refusalFor("Invalid params for settings.set: detection.tile_size: Value error, this machine cannot use that value", "detection.tile_size"),
    "Value error, this machine cannot use that value",
  );
  assert.equal(refusalFor("The settings file cannot be written", "detection.tile_size"), "The settings file cannot be written");
  assert.equal(refusalFor("detection.tile_size:", "detection.tile_size"), "Not a value this setting takes");
  assert.equal(refusalFor("", "detection.tile_size"), "Not a value this setting takes");
});
