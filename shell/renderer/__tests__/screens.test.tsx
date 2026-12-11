import assert from "node:assert/strict";
import { test } from "node:test";

import type { ReactElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import type { StoreApi } from "zustand/vanilla";

import atlasContract from "../../__tests__/fixtures/atlas-contract.json";
import contract from "../../__tests__/fixtures/project-contract.json";
import settingsContract from "../../__tests__/fixtures/settings-contract.json";
import { answeringShell, scriptedShell, type ScriptedShell } from "../../__tests__/scripted-shell.mjs";
import type { ServerStatus, ShellApi } from "../../api.mjs";
import { ProjectFormScreen } from "../screens/ProjectFormScreen.js";
import { DeleteProjectFacts } from "../screens/ProjectMenu.js";
import { ProjectScreen } from "../screens/ProjectScreen.js";
import { ProjectsScreen } from "../screens/ProjectsScreen.js";
import { SetupScreen } from "../screens/SetupScreen.js";
import { createAppStore } from "../stores/app-store.mjs";
import { StoresProvider, type Stores } from "../stores/context.js";
import { createJobsStore } from "../stores/jobs-store.mjs";
import { createProjectFormStore } from "../stores/project-form-store.mjs";
import { createPositionsStore } from "../stores/positions-store.mjs";
import { createProjectsStore } from "../stores/projects-store.mjs";
import { createSettingsStore } from "../stores/settings-store.mjs";
import { createSetupStore } from "../stores/setup-store.mjs";
import { createStepSettingsStore } from "../stores/step-settings-store.mjs";

const FOLDER = "/fixture/brain";

/** The recorded answers of the server; the project is opened as the answer that lists its sections. */
const ANSWERS: Readonly<Record<string, unknown>> = {
  "projects.recent": contract["projects.recent"],
  "project.status": contract["project.status"],
  "project.open": contract["project.set_detection_images"],
  "project.preview": contract["project.preview"],
  "project.preview_edit": contract["project.preview_edit"],
  "shell.environment": { state: "ready", problem: null },
  "models.status": { files: [{ name: "predictor", state: "verified", size: 98_000_000 }] },
  "atlas.status": { ...atlasContract, files: [{ name: "annotation_10", state: "missing", size: 375_000_000 }] },
  "system.status": { gpu: { available: true }, disk: { free_bytes: 500_000_000_000 } },
  "settings.get": settingsContract.fresh.result,
};

/**
 * A store that is drawn from as it stands. Drawn to markup, a component is
 * given the initial state of a store; here that is the state the test
 * brought it to.
 */
function current<Store extends Pick<StoreApi<unknown>, "getState">>(store: Store): Store {
  return { ...store, getInitialState: store.getState };
}

/** The stores over a shell that answers calls as recorded and leaves runs to the test. */
function recorded(server: ServerStatus = "starting"): { readonly stores: Stores; readonly runs: ScriptedShell } {
  const runs = scriptedShell();
  const calls = answeringShell((method) => Promise.resolve({ ok: true, result: ANSWERS[method] ?? null }), {
    onServerState(listener) {
      listener(server);
      return () => undefined;
    },
  });
  const shell: ShellApi = { ...calls, run: runs.shell.run };
  const settings = createSettingsStore(shell);
  return {
    runs,
    stores: {
      app: current(createAppStore(shell)),
      projects: current(createProjectsStore(shell)),
      settings: current(settings),
      jobs: current(createJobsStore(shell, () => 0)),
      setup: current(createSetupStore(shell, { loadSettings: () => settings.getState().load(), now: () => 0 })),
      newProject: current(createProjectFormStore(shell, () => undefined)),
      editProject: current(createProjectFormStore(shell, () => undefined, true)),
      positions: current(createPositionsStore(shell)),
      stepSettings: current(createStepSettingsStore(shell)),
    },
  };
}

/** Wait until something holds, a turn of the loop at a time: the stores ask and are answered in turns of their own. */
async function until(holds: () => boolean): Promise<void> {
  for (let turns = 0; turns < 100 && !holds(); turns += 1) {
    await new Promise((resolve) => setImmediate(resolve));
  }
  assert.ok(holds());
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
  assert.match(page, /Brain 6<\/span><span class="project-row__meta">3 sections<\/span><span class="project-row__folder" title="\/fixture\/brain"><bdi>\/fixture\/brain</);
  assert.match(page, /aria-label="More for Brain 6"/);
  assert.match(page, /READY/);
  assert.match(page, /aria-label="Open Brain 6"/);
  assert.match(page, /MISSING/);
  assert.match(page, /aria-label="Remove gone from the list"/);
});

test("the question before a deletion names the project and its folder, what goes to the trash and what stays", () => {
  const { stores } = recorded();

  const listing = { whole: false, entries: ["tiles", "project.json"], kept: ["logs"] };
  const asked = drawn(stores, <DeleteProjectFacts name="Brain 6" folder={FOLDER} running={false} listing={listing} />);
  const running = drawn(stores, <DeleteProjectFacts name="Brain 6" folder={FOLDER} running listing={null} />);

  assert.match(asked, /Brain 6<\/p><p class="delete-project__folder">\/fixture\/brain</);
  assert.match(asked, /Moved to the trash: the project and its results \(positions, alignments, counts, pictures\)/);
  assert.match(asked, /Kept: the original images/);
  assert.match(asked, /<summary>Details<\/summary>.*To the trash.*<li>tiles<\/li><li>project\.json<\/li>.*Left in place, they hold other files.*<li>logs<\/li>/);
  assert.doesNotMatch(asked, /in progress/);
  assert.doesNotMatch(running, /<summary>/);
  assert.match(running, /A run of this project is in progress/);
});

test("the slot of the banner is in the page with a banner in it and with none", async () => {
  const { stores } = recorded("ready");
  await stores.projects.getState().load();
  await until(() => stores.setup.getState().setup.system !== null);

  const without = drawn(stores, <ProjectsScreen />);
  const withOne = drawn(stores, <SetupScreen />);

  assert.match(without, /<div class="banner-slot" role="status" aria-live="polite"><\/div>/);
  assert.match(withOne, /<div class="banner-slot" role="status" aria-live="polite"><div class="banner" data-tone="warn"/);
});

test("the Project screen shows the steps, the next one to run and the sections, and follows a run by its section", async () => {
  const { stores, runs } = recorded();
  const keeper = { keep: () => Promise.resolve(), standing: () => null, onChange: () => () => undefined, shell: { run: stores.jobs.getState().start } };
  await stores.projects.getState().openProject(FOLDER);

  const idle = drawn(stores, <ProjectScreen folder={FOLDER} keeper={keeper} />);

  assert.match(idle, /<h1[^>]*>Brain 6<\/h1>/);
  assert.match(idle, /href="#edit-project\/%2Ffixture%2Fbrain"/);
  assert.match(idle, /aria-label="More for Brain 6"/);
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

test("the New project screen shows how the images of the folders chosen pair, and unlocks its one action", async () => {
  const { stores } = recorded();
  const form = stores.newProject;

  const empty = drawn(stores, <ProjectFormScreen />);
  form.getState().change({ images: "/fixture/raw", detectionImages: "/fixture/cells", folder: "/fixture/brain" });
  await until(() => form.getState().pairing !== null);
  const paired = drawn(stores, <ProjectFormScreen />);
  form.getState().change({ name: "Brain 6, left" });
  const named = drawn(stores, <ProjectFormScreen />);

  assert.match(empty, /<h1[^>]*>New project<\/h1>/);
  assert.match(empty, /Choose the folder of alignment images/);
  assert.match(empty, /Create project<\/span><span class="visually-hidden"> \(locked\)/);
  assert.match(empty, /01 NAME.*<input[^>]*value=""/);
  assert.match(paired, /<input[^>]*value="brain"/);
  assert.match(named, /<input[^>]*value="Brain 6, left"/);
  assert.doesNotMatch(empty, /04 SECTIONS|Multichannel/);
  assert.match(paired, /04 SECTIONS<\/legend><p class="panel__note">3 sections/);
  assert.match(paired, /class="image-list__stem">s1<.*s1\.png.*c1\.tif/);
  assert.match(paired, /Multichannel/);
  assert.match(paired, /aria-disabled="false"[^>]*><span>Create project<\/span><\/button>/);
});

test("the Edit project screen tells what a change leads to before it can be saved", async () => {
  const { stores } = recorded();
  const form = stores.editProject;
  await form.getState().load(FOLDER);

  const read = drawn(stores, <ProjectFormScreen folder={FOLDER} />);
  form.getState().change({ name: "Left hemispheres" });
  await until(() => form.getState().redo !== null);
  const changed = drawn(stores, <ProjectFormScreen folder={FOLDER} />);

  assert.match(read, /<h1[^>]*>Edit project<\/h1>/);
  assert.match(read, /<input[^>]*value="Brain 6".*06 SAVED IN.*\/fixture\/brain/);
  assert.doesNotMatch(read, /Choose the (alignment images|project) folder/);
  assert.match(read, /Save changes<\/span><span class="visually-hidden"> \(locked\)/);
  assert.match(changed, /No step needs to run again/);
  assert.match(changed, /aria-disabled="false"[^>]*><span>Save changes<\/span><\/button>/);
});

test("the Setup screen tells what is missing with the one action that gets it, the atlases and the settings", async () => {
  const { stores } = recorded("ready");
  await until(() => stores.setup.getState().setup.system !== null);

  const page = drawn(stores, <SetupScreen />);

  assert.match(page, /Setup is needed · 375 MB to download.*>Set up</);
  assert.match(page, /ENVIRONMENT<\/dt><dd class="tile__body"><span class="tile__value">READY/);
  assert.match(page, /MISSING<\/span><\/span><span class="file-row__name">Atlas labels<\/span><span class="file-row__size">375 MB/);
  assert.match(page, /aria-label="Download the P4 to P6 atlas"/);
  assert.match(page, /DEFAULTS.*Detection confidence/);
});
