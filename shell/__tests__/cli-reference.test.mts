import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { test } from "node:test";

import { EXAMPLES, searchReference } from "../renderer/console-model.mjs";
import { parseReference, type ReferenceCommand } from "../shared/cli-reference.mjs";
import { CLI_REFERENCE, cliReferenceText } from "../tools/cli-reference.mjs";
import { buildCliReference } from "../tools/generate.mjs";

const ROOT = join(import.meta.dirname, "..", "..");

function names(commands: readonly ReferenceCommand[]): string[] {
  return commands.map((command) => command.name);
}

test("the reference the console shows is the one the parser of belljar gives", async () => {
  assert.equal(await readFile(CLI_REFERENCE, "utf8"), cliReferenceText(), "write it again with npm run reference:cli");
  assert.ok(parseReference(JSON.parse(cliReferenceText())) !== null);
});

test("every command the console offers to paste is a command of the reference", async () => {
  const listed = names(await buildCliReference(ROOT));

  for (const example of EXAMPLES) {
    assert.ok(listed.includes(example.replace(/ --help$/, "")), example);
  }
});

test("a search finds commands by their name and summary, and options by their words", async () => {
  const reference = await buildCliReference(ROOT);

  assert.deepEqual(searchReference(reference, "  "), reference);
  assert.deepEqual(searchReference(reference, "MODELS status"), [reference.find((command) => command.name === "belljar models status")]);
  const equalize = searchReference(reference, "sharpen equalize");
  assert.deepEqual(names(equalize), ["belljar sharpen"]);
  assert.deepEqual(equalize[0]?.options.map((option) => option.flags), [["--equalize"]]);
  assert.deepEqual(searchReference(reference, "no such thing"), []);
});
