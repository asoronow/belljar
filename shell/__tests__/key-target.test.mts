import assert from "node:assert/strict";
import { test } from "node:test";

import { keepsSpace, type KeyTarget } from "../renderer/key-target.mjs";

function element(tagName: string, attributes: Readonly<Record<string, string>> = {}, parentElement: KeyTarget | null = null, ringed = false): KeyTarget {
  return { tagName, parentElement, getAttribute: (name) => attributes[name] ?? null, matches: (selector) => ringed && selector === ":focus-visible" };
}

test("Space stays with a control reached by keyboard, whatever is focused inside it", () => {
  const button = element("BUTTON", {}, null, true);

  assert.deepEqual(
    [button, element("SPAN", {}, button), element("INPUT", {}, null, true), element("A", { href: "#log" }, null, true), element("SPAN", { role: "slider" }, null, true)].map(keepsSpace),
    [true, true, true, true, true],
  );
});

test("Space is the screen's after a click left the focus on a control, and anywhere else on the page", () => {
  const clicked = element("BUTTON");

  assert.deepEqual(
    [clicked, element("SPAN", {}, clicked), element("DIV", { role: "checkbox" }), element("H1", { tabindex: "-1" }, null, true), element("A", {}, null, true), null].map(keepsSpace),
    [false, false, false, false, false, false],
  );
});
