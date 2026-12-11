import assert from "node:assert/strict";
import { test } from "node:test";

import type { ReactElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import type { StoreApi } from "zustand/vanilla";

import contract from "../../__tests__/fixtures/project-contract.json";
import { answeringShell, scriptedShell, type ScriptedShell } from "../../__tests__/scripted-shell.mjs";
import type { ShellApi } from "../../api.mjs";
import { ProjectScreen } from "../screens/ProjectScreen.js";
import { ProjectsScreen } from "../screens/ProjectsScreen.js";
import { createAppStore } from "../stores/app-store.mjs";
import { StoresProvider, type Stores } from "../stores/context.js";
import { createJobsStore } from "../stores/jobs-store.mjs";
import { createPositionsStore } from "../stores/positions-store.mjs";
import { createProjectsStore } from "../stores/projects-store.mjs";
import { createSettingsStore } from "../stores/settings-store.mjs";

const FOLDER = "/fixture/brain";

/** What the server was recorded answering; the project is opened as the answer that lists its sections. */
const ANSWERS: Readonly<Record<string, unknown>> = {
  "projects.recent": contract["projects.recent"],
  "project.status": contract["project.status"],
  "project.open": contract["project.set_detection_images"],
};

/**
 * A store that is drawn from as it stands. Drawn to markup, a component is
 * given the state a store was made with; here that is the state the test
 * brought it to.
 */
function current<State>(store: StoreApi<State>): StoreApi<State> {
  return { ...store, getInitialState: store.getState };
}

/** The stores over a shell that answers calls as recorded and leaves runs to the test. */
function recorded(): { readonly stores: Stores; readonly runs: ScriptedShell } {
  const runs = scriptedShell();
  const calls = answeringShell((method) => Promise.resolve({ ok: true, result: ANSWERS[method] ?? null }));
  const shell: ShellApi = { ...calls, run: runs.shell.run };
  return {
    runs,
    stores: {
      app: current(createAppStore(shell)),
      projects: current(createProjectsStore(shell)),
      settings: current(createSettingsStore(shell)),
      jobs: current(createJobsStore(shell, () => 0)),
      positions: current(createPositionsStore(shell)),
    },
  };
}

function drawn(stores: Stores, screen: ReactElement): string {
  return renderToStaticMarkup(<StoresProvider stores={stores}>{screen}</StoresProvider>);
}

test("the Projects screen lists each recent project with its state and the one thing to do with it", async () => {
  const { stores } = recorded();
  await stores.projects.getState().load();

  const page = drawn(stores, <ProjectsScreen />);

  assert.match(page, /<h1[^>]*>Projects<\/h1>/);
  assert.match(page, /href="#new-project"/);
  assert.match(page, /Brain 6<\/span><span class="project-row__meta">3 sections/);
  assert.match(page, /READY/);
  assert.match(page, /aria-label="Open Brain 6"/);
  assert.match(page, /MISSING/);
  assert.match(page, /aria-label="Remove gone from the list"/);
});

test("the Project screen shows the steps, the next one to run and the sections, and follows a run by its section", async () => {
  const { stores, runs } = recorded();
  const keeper = { keep: () => Promise.resolve(), standing: () => null, onChange: () => () => undefined, shell: { run: stores.jobs.getState().start } };
  await stores.projects.getState().openProject(FOLDER);

  const idle = drawn(stores, <ProjectScreen folder={FOLDER} keeper={keeper} />);

  assert.match(idle, /<h1[^>]*>Brain 6<\/h1>/);
  assert.match(idle, /href="#edit-project\/%2Ffixture%2Fbrain"/);
  assert.match(idle, /class="step"[^>]*data-state="ready"[^>]*>.*Estimate/);
  assert.match(idle, /Run next step/);
  assert.match(idle, /aria-label="s1, [^"]+"/);
  assert.match(idle, /class="image-list__stem">s2/);

  stores.jobs.getState().start("pipeline.estimate", { project: FOLDER });
  runs.asked[0]?.tell({ started: true });
  runs.asked[0]?.tell({ current: 1, total: 3, section: "s2", message: "Estimating s2" });
  const running = drawn(stores, <ProjectScreen folder={FOLDER} keeper={keeper} />);

  assert.match(running, /Estimating 2 \/ 3 · s2/);
  assert.match(running, /data-state="running"[^>]*>.*Estimate/);
  assert.match(running, /Cancel/);
  assert.doesNotMatch(running, /Run next step/);
  assert.match(running, /aria-label="s2, Running"/);
});
