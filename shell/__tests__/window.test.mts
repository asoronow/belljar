import assert from "node:assert/strict";
import { test } from "node:test";

import { windowPreferences } from "../main/window.mjs";

test("the page is isolated, sandboxed and without Node, packaged or not", () => {
  for (const isPackaged of [false, true]) {
    const preferences = windowPreferences("/app/shell/preload/preload.cjs", isPackaged);

    assert.equal(preferences.preload, "/app/shell/preload/preload.cjs");
    assert.equal(preferences.contextIsolation, true);
    assert.equal(preferences.nodeIntegration, false);
    assert.equal(preferences.sandbox, true);
  }
});

test("the developer tools open in a development run and not in a packaged app", () => {
  assert.equal(windowPreferences("preload.cjs", false).devTools, true);
  assert.equal(windowPreferences("preload.cjs", true).devTools, false);
});
