import assert from "node:assert/strict";
import { test } from "node:test";

import { isInteractive, type KeyTarget } from "../renderer/key-target.mjs";

function element(tagName: string, attributes: Readonly<Record<string, string>> = {}, parentElement: KeyTarget | null = null): KeyTarget {
  return { tagName, parentElement, getAttribute: (name) => attributes[name] ?? null };
}

test("a control that answers keys itself is told from the rest of the page, whatever is focused inside it", () => {
  const button = element("BUTTON");

  assert.deepEqual(
    [
      button,
      element("SPAN", {}, button),
      element("INPUT"),
      element("A", { href: "#log" }),
      element("SPAN", { role: "slider" }),
      element("DIV", { role: "checkbox" }),
    ].map(isInteractive),
    [true, true, true, true, true, true],
  );
  assert.deepEqual([element("H1", { tabindex: "-1" }), element("DIV", { role: "log" }, element("MAIN")), element("A"), null].map(isInteractive), [false, false, false, false]);
});
