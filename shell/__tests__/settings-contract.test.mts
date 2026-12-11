// The answers of the real settings methods, as the server's own test wrote them to the
// fixture, read by the model of the window and compared with those of the stand-in server.
// The Python test of the same fixture fails when the server answers otherwise, so a change on
// that side arrives here.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { test } from "node:test";

import { isRecord } from "../api.mjs";
import { isChanged, parseDefaults, readRefusal, refusalFor, shownFields } from "../renderer/defaults-model.mjs";
import { DEFAULTS_FIELDS } from "../shared/defaults-fields.mjs";

const FIXTURE = join(import.meta.dirname, "fixtures", "settings-contract.json");
const FAKE_SERVER = join(import.meta.dirname, "fake-server.mjs");
const KEYS = DEFAULTS_FIELDS.map((field) => field.key);

async function contract(): Promise<Record<string, Record<string, unknown>>> {
  const read: unknown = JSON.parse(await readFile(FIXTURE, "utf8"));
  assert.ok(isRecord(read));
  const answers: Record<string, Record<string, unknown>> = {};
  for (const [name, answer] of Object.entries(read)) {
    assert.ok(isRecord(answer), name);
    answers[name] = answer;
  }
  return answers;
}

async function answerOf(name: string): Promise<Record<string, unknown>> {
  const answer = (await contract())[name];
  assert.ok(answer !== undefined, name);
  return answer;
}

async function resultOf(name: string): Promise<unknown> {
  const answer = await answerOf(name);
  assert.ok("result" in answer, name);
  return answer["result"];
}

async function refusalOf(name: string): Promise<{ code: unknown; message: string }> {
  const { error } = await answerOf(name);
  assert.ok(isRecord(error) && typeof error["message"] === "string", name);
  return { code: error["code"], message: error["message"] };
}

/** The answers of the stand-in server to requests sent one after the other, without what names the exchange. */
async function fake(requests: readonly (readonly [string, unknown?])[], env: Record<string, string> = {}): Promise<Record<string, unknown>[]> {
  const child = spawn(process.execPath, [FAKE_SERVER], { env: { ...process.env, ...env }, stdio: ["pipe", "pipe", "inherit"] });
  const answers: Record<string, unknown>[] = [];
  const lines = createInterface({ input: child.stdout });
  const done = new Promise<void>((resolve) => {
    lines.on("line", (line) => {
      const frame: unknown = JSON.parse(line);
      if (isRecord(frame) && "id" in frame) {
        const { id: _id, jsonrpc: _version, ...answer } = frame;
        answers.push(answer);
        if (answers.length === requests.length) {
          resolve();
        }
      }
    });
  });
  requests.forEach(([method, params], index) => {
    child.stdin.write(`${JSON.stringify({ jsonrpc: "2.0", id: index + 1, method, ...(params === undefined ? {} : { params }) })}\n`);
  });
  await done;
  child.kill();
  return answers;
}

/** An answer of the settings without where the file is, which is the server's to say. */
function placeless(answer: Record<string, unknown> | undefined): unknown {
  assert.ok(answer !== undefined && isRecord(answer["result"]));
  const { path: _path, ...rest } = answer["result"];
  return rest;
}

test("on a home without settings every field shown has its default and none is changed", async () => {
  const read = parseDefaults(await resultOf("fresh"));

  assert.ok(read !== null);
  assert.equal(read.problem, null);
  assert.deepEqual(shownFields(read).map((field) => field.key), KEYS, "every field of the panel is a setting of the server");
  assert.deepEqual(read.values, {
    "detection.confidence_threshold": 0.5,
    "detection.tile_size": 640,
    "align.torch_threads": 4,
    "align.fetch_weights": true,
  });
  assert.deepEqual(read.kept, []);
});

test("a set is answered with the settings as they then are, and a reset likewise", async () => {
  const set = parseDefaults(await resultOf("set"));
  const reset = parseDefaults(await resultOf("reset"));

  assert.ok(set !== null && reset !== null);
  assert.equal(set.values["detection.tile_size"], 512);
  assert.equal(isChanged(set, "detection.tile_size"), true);
  assert.deepEqual(parseDefaults(await resultOf("kept")), set);
  assert.equal(reset.values["detection.tile_size"], 640);
  assert.equal(isChanged(reset, "detection.tile_size"), false);
});

test("a value out of its range is refused by the name of its field", async () => {
  const refusal = await refusalOf("out_of_range");

  assert.equal(refusal.code, -32602);
  assert.equal(refusalFor(refusal.message, "detection.confidence_threshold"), "Input should be less than or equal to 1");
});

test("two values refused together are each told beside their own field", async () => {
  const refusal = await refusalOf("two_refused");

  assert.deepEqual(readRefusal(refusal.message, KEYS), {
    byField: {
      "align.torch_threads": "Input should be greater than or equal to 1",
      "detection.tile_size": "Input should be a valid integer, got a number with a fractional part",
    },
    rest: "",
  });
});

test("a file the server cannot make sense of is told by its status, with the fields at their defaults", async () => {
  const result = await resultOf("problem_file");
  const read = parseDefaults(result);

  assert.ok(read !== null && isRecord(result));
  assert.equal(result["status"], "malformed");
  assert.equal(read.problem, "The saved settings were damaged. The defaults are in use.");
  assert.deepEqual(shownFields(read).map((field) => field.key), KEYS);
  assert.deepEqual(read.kept, []);
});

test("a set made on a file with a problem is answered without the problem", async () => {
  const set = parseDefaults(await resultOf("set_over_problem"));

  assert.ok(set !== null);
  assert.equal(set.problem, null);
  assert.equal(set.values["detection.tile_size"], 512);
});

test("the stand-in server answers the same requests as the real one did", async () => {
  const real = await contract();

  const [fresh, outOfRange, twoRefused, noSuchSetting] = await fake([
    ["settings.get"],
    ["settings.set", { values: { detection: { confidence_threshold: 1.5 } } }],
    ["settings.set", { values: { align: { torch_threads: 0 }, detection: { tile_size: 2.5 } } }],
    ["settings.reset", { keys: ["detection.tile"] }],
  ]);
  const [set, kept, reset] = await fake([
    ["settings.set", { values: { detection: { tile_size: 512 } } }],
    ["settings.get"],
    ["settings.reset", { keys: ["detection.tile_size"] }],
  ]);
  const [problemFile, setOverProblem] = await fake(
    [["settings.get"], ["settings.set", { values: { detection: { tile_size: 512 } } }]],
    { FAKE_SERVER_SETTINGS_STATUS: "malformed" },
  );

  assert.deepEqual(placeless(fresh), placeless(real["fresh"]));
  assert.deepEqual(placeless(set), placeless(real["set"]));
  assert.deepEqual(placeless(kept), placeless(real["kept"]));
  assert.deepEqual(placeless(reset), placeless(real["reset"]));
  assert.deepEqual(placeless(problemFile), placeless(real["problem_file"]));
  assert.deepEqual(placeless(setOverProblem), placeless(real["set_over_problem"]));
  for (const [answer, name] of [
    [outOfRange, "out_of_range"],
    [twoRefused, "two_refused"],
    [noSuchSetting, "no_such_setting"],
  ] as const) {
    const refusal = await refusalOf(name);
    assert.ok(answer !== undefined && isRecord(answer["error"]), name);
    assert.deepEqual([answer["error"]["code"], answer["error"]["message"]], [refusal.code, refusal.message], name);
  }
});
