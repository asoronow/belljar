import assert from "node:assert/strict";
import { test } from "node:test";

import { renderToStaticMarkup } from "react-dom/server";

import { answeringShell } from "../../__tests__/scripted-shell.mjs";
import { LogView } from "../screens/LogScreen.js";
import { createLogStore } from "../stores/log-store.mjs";

const LOGGED = [
  { level: "INFO", time: "2026-12-11T10:00:00+00:00", message: "Opened the project" },
  { level: "WARNING", time: "2026-12-11T10:00:01+00:00", message: "s2 is larger than the tiles were built for" },
  { level: "ERROR", time: "2026-12-11T10:00:02+00:00", message: "The step failed\nTraceback (most recent call last)" },
];

test("the Log view shows the lines of the session with their marks, the newest last, filters them by level and copies them all", async () => {
  const asked: unknown[] = [];
  const copied: string[] = [];
  const shell = answeringShell((_method, params) => {
    const after = Number(params?.["after"]);
    asked.push(after);
    return Promise.resolve({ ok: true, result: { lines: LOGGED.slice(after), cursor: LOGGED.length } });
  });
  const store = createLogStore(shell, (text) => {
    copied.push(text);
    return true;
  });
  const draw = (): string => renderToStaticMarkup(<LogView store={{ ...store, getInitialState: store.getState }} back="#setup" />);

  const empty = draw();
  await store.getState().refresh();
  await store.getState().refresh();
  const all = draw();
  store.getState().show("warning");
  store.getState().copy();
  const warnings = draw();

  assert.match(empty, /<h1[^>]*>Log<\/h1>.*0 lines.*<button[^>]*disabled=""[^>]*><span>Copy<\/span>.*role="log".*No lines yet/);
  assert.deepEqual(asked, [0, 3]);
  assert.match(all, /href="#setup"[^>]*>.*Back.*3 lines.*data-state="on"[^>]*>All</);
  assert.match(all, /data-tone="plain".*INFO.*\d\d:\d\d:00.*Opened the project.*data-tone="warn".*WARNING.*s2 is larger.*data-tone="fail".*ERROR.*The step failed\nTraceback/s);
  assert.match(warnings, /2 of 3 lines.*data-state="on"[^>]*>Warnings<.*Copied 3 lines/);
  assert.doesNotMatch(warnings, /Opened the project/);
  assert.deepEqual(copied, [
    "2026-12-11T10:00:00+00:00 INFO Opened the project\n2026-12-11T10:00:01+00:00 WARNING s2 is larger than the tiles were built for\n2026-12-11T10:00:02+00:00 ERROR The step failed\nTraceback (most recent call last)",
  ]);
});
