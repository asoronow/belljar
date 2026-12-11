import assert from "node:assert/strict";
import { test } from "node:test";

import { renderToStaticMarkup } from "react-dom/server";

import contract from "../../__tests__/fixtures/project-contract.json";
import { answeringShell, scriptedShell } from "../../__tests__/scripted-shell.mjs";
import { withRegion } from "../positions-model.mjs";
import { PositionsScreen } from "../screens/PositionsScreen.js";
import { createAppStore } from "../stores/app-store.mjs";
import { StoresProvider } from "../stores/context.js";
import { createJobsStore } from "../stores/jobs-store.mjs";
import { createPositionsStore } from "../stores/positions-store.mjs";
import { createProjectFormStore } from "../stores/project-form-store.mjs";
import { createProjectsStore } from "../stores/projects-store.mjs";
import { createSettingsStore } from "../stores/settings-store.mjs";
import { createSetupStore } from "../stores/setup-store.mjs";
import { createStepSettingsStore } from "../stores/step-settings-store.mjs";

const FOLDER = "/fixture/brain";

/** Let the answers given so far be taken. */
const settled = (): Promise<void> => new Promise((resolve) => setImmediate(resolve));

test("the Positions screen shows the section under review, its dials and marks, and tells of a change that is not saved", async () => {
  const shell = answeringShell((method) =>
    Promise.resolve(method === "review.positions.get" ? { ok: true, result: contract["review.positions.get"] } : { ok: true, result: null }),
  );
  const made = createPositionsStore(shell);
  const positions = { ...made, getInitialState: made.getState };
  const stores = {
    app: createAppStore(shell),
    projects: createProjectsStore(shell),
    settings: createSettingsStore(shell),
    jobs: createJobsStore(shell),
    positions,
    setup: createSetupStore(shell),
    newProject: createProjectFormStore(shell, () => undefined),
    editProject: createProjectFormStore(shell, () => undefined, true),
    stepSettings: createStepSettingsStore(shell),
  };
  const keeper = { keep: () => Promise.resolve(), waiting: () => false, onSettled: () => () => undefined, onChange: () => () => undefined, shell };
  const drawn = (): string =>
    renderToStaticMarkup(
      <StoresProvider stores={stores}>
        <PositionsScreen folder={FOLDER} keeper={keeper} />
      </StoresProvider>,
    );
  await made.getState().open(FOLDER);

  const read = drawn();

  assert.match(read, /<h1[^>]*>Positions<\/h1>/);
  assert.match(read, /href="#project\/%2Ffixture%2Fbrain"[^>]*>.*Project<\/a>/);
  assert.match(read, /s1 · 1\/3 · 0 \/ 3 accepted/);
  assert.match(read, /Front to back<\/span><span[^>]*>400</);
  assert.match(read, /Tilt left to right<\/span><span[^>]*>-1\.5°</);
  assert.match(read, /aria-current="true"[^>]*>.*ESTIMATED.*s1/);
  assert.match(read, /<kbd>Space<\/kbd>Accept/);
  assert.doesNotMatch(read, /Unsaved changes/);

  made.getState().edit((before, at) => withRegion(before, at, "C"));
  const edited = drawn();

  assert.match(edited, /Unsaved changes/);
  assert.match(edited, /UNSAVED.*s1<\/span><span class="region-tag">CORTEX/);
  made.getState().close();
});

test("the plane of a section left for another is not shown when it is answered late", async () => {
  const { shell, asked } = scriptedShell();
  const store = createPositionsStore(shell);
  const slices = (): typeof asked => asked.filter((request) => request.method === "view.atlas_slice");
  void store.getState().open(FOLDER);
  asked[0]?.answer({ ok: true, result: contract["review.positions.get"] });
  await settled();

  store.getState().select(1);
  const [first, second] = slices();
  second?.answer({ ok: true, result: { reference_png: "second", outlines_png: "lines" } });
  await settled();
  first?.answer({ ok: true, result: { reference_png: "first", outlines_png: null } });
  await settled();

  assert.deepEqual([first?.params?.["ap"], second?.params?.["ap"]], [400, 450]);
  assert.deepEqual(store.getState().slice, { referencePng: "second", outlinesPng: "lines" });
  store.getState().close();
});
