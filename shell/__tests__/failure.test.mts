import assert from "node:assert/strict";
import { test } from "node:test";

import { failureSentence } from "../renderer/failure.mjs";

const FALLBACK = "The project could not be read";

test("a refusal of the server is told in its own sentence", () => {
  const message = "/data/brain holds no project: there is no project.json";

  assert.equal(failureSentence({ kind: "failed", code: -32602, message }, FALLBACK), message);
});

test("a server that is not there is told in the words of the shell", () => {
  assert.equal(failureSentence({ kind: "unavailable", code: null, message: "The server is not running" }, FALLBACK), "The server is not running");
  assert.equal(
    failureSentence({ kind: "unavailable", code: null, message: "The server did not answer in time" }, FALLBACK),
    "The server did not answer in time",
  );
});

test("any other error is told in the words the screen has for it", () => {
  for (const error of [
    { kind: "failed", code: -32603, message: "No module named 'brainglobe_atlasapi'" },
    { kind: "failed", code: -32603, message: "averaged_nissl_10.nrrd is not in /home/.belljar/nrrd. Run `belljar atlas fetch`" },
    { kind: "failed", code: -32601, message: "Method not found: project.status" },
    { kind: "failed", code: -32800, message: "Cancelled" },
    { kind: "failed", code: null, message: "Traceback (most recent call last)" },
    { kind: "refused", code: -32602, message: "params must be an object of named values" },
    { kind: "unknown-folder", code: -32602, message: "The window was not shown this folder" },
    { kind: "failed", code: -32602, message: " " },
  ] as const) {
    assert.equal(failureSentence(error, FALLBACK), FALLBACK, error.message);
  }
});
