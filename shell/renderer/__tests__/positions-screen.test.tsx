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
import { createPositionsStore, type PositionsStore } from "../stores/positions-store.mjs";
import { createProjectFormStore } from "../stores/project-form-store.mjs";
import { createProjectsStore } from "../stores/projects-store.mjs";
import { createSettingsStore } from "../stores/settings-store.mjs";
import { createSetupStore } from "../stores/setup-store.mjs";
import { createStepSettingsStore } from "../stores/step-settings-store.mjs";

const FOLDER = "/fixture/brain";

/** Let the answers given so far be taken. */
const settled = (): Promise<void> => new Promise((resolve) => setImmediate(resolve));

const NO_MASK = { strokes: [], strokes_limit: 1, points_limit: 2000 };

const POSITIONS = contract["review.positions.get"];

/** The screen over a server that has the positions of the contract and, of masks, one stroke on s2. */
function screenOver(): { readonly store: PositionsStore; readonly masksRead: unknown[]; drawn(): string } {
  const masksRead: unknown[] = [];
  const shell = answeringShell((method, params) => {
    if (method === "review.positions.get") {
      const sections = POSITIONS.sections.map((row) => ({ ...row, masked: row.section === "s2" }));
      return Promise.resolve({ ok: true, result: { ...POSITIONS, sections } });
    }
    if (method === "review.mask.get") {
      masksRead.push(params?.["section"]);
      const strokes = params?.["section"] === "s2" ? [{ radius_um: 60, points: [[100, 100]] }] : [];
      return Promise.resolve({ ok: true, result: { ...NO_MASK, section: params?.["section"], strokes } });
    }
    return Promise.resolve({ ok: true, result: method === "view.atlas_slice" ? { reference_png: "", outlines_png: null, pixel_um: 25 } : null });
  });
  const store = createPositionsStore(shell);
  const stores = {
    app: createAppStore(shell),
    projects: createProjectsStore(shell),
    settings: createSettingsStore(shell),
    jobs: createJobsStore(shell),
    positions: { ...store, getInitialState: store.getState, mask: { ...store.mask, getInitialState: store.mask.getState } },
    setup: createSetupStore(shell),
    newProject: createProjectFormStore(shell, () => undefined),
    editProject: createProjectFormStore(shell, () => undefined, true),
    stepSettings: createStepSettingsStore(shell),
  };
  const keeper = { keep: () => Promise.resolve(), waiting: () => false, onSettled: () => () => undefined, onChange: () => () => undefined, shell };
  return {
    store,
    masksRead,
    drawn: () =>
      renderToStaticMarkup(
        <StoresProvider stores={stores}>
          <PositionsScreen folder={FOLDER} keeper={keeper} />
        </StoresProvider>,
      ),
  };
}

test("the Positions screen shows the section under review, its dials and marks, and tells of a change that is not saved", async () => {
  const { store: made, drawn } = screenOver();
  await made.getState().open(FOLDER);
  await settled();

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

test("the mask tool takes the place of the dials, offers its brush and one way to save, tags a section that has a mask without reading it, and tells when a mask is full", async () => {
  const { store, masksRead, drawn } = screenOver();
  await store.getState().open(FOLDER);
  await settled();

  store.mask.getState().setTool(true);
  const unpainted = drawn();
  store.mask.getState().begin("s1", [250, 125]);
  const read = drawn();

  assert.match(read, /aria-pressed="true"[^>]*><span>Mask</);
  assert.match(read, /aria-label="Brush radius in micrometres"/);
  assert.match(read, />60 µm</);
  assert.match(read, /Undo<.*Clear<.*Save<\/span><\/button><span class="mark mark--bare" data-tone="warn">.*UNSAVED/);
  assert.doesNotMatch(unpainted, /Save<\/span><\/button><span class="mark/);
  assert.match(read, /Mask full\. Undo or clear to paint\./);
  assert.match(read, /Unsaved changes/);
  assert.doesNotMatch(read, /Save mask|Front to back/);
  assert.match(read, /s2<\/span><span class="region-tag">MASK/);
  assert.doesNotMatch(read, /s1<\/span><span class="region-tag">MASK/);
  assert.deepEqual(masksRead, ["s1"]);

  store.mask.getState().setTool(false);

  assert.match(drawn(), /Unsaved changes.*Save mask.*Front to back/s);
  store.getState().close();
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
  assert.deepEqual([store.getState().slice?.referencePng, store.getState().slice?.outlinesPng], ["second", "lines"]);
  store.getState().close();
});
