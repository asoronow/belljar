import assert from "node:assert/strict";
import { test } from "node:test";

import type { ReactElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import type { StoreApi } from "zustand/vanilla";

import contract from "../../__tests__/fixtures/project-contract.json";
import tiles from "../../__tests__/fixtures/tiles-contract.json";
import { answeringShell } from "../../__tests__/scripted-shell.mjs";
import type { InvokeOutcome, Params } from "../../api.mjs";
import { AlignmentReview, createReviewStores } from "../screens/AlignmentScreen.js";
import { DetectionsReview } from "../screens/DetectionsScreen.js";
import { ReviewProvider } from "../screens/review-context.js";
import { SectionView } from "../screens/SectionScreen.js";
import { StepSettingsFields } from "../screens/StepSettingsDialog.js";
import { createAppStore } from "../stores/app-store.mjs";
import { createDetectionsStore } from "../stores/detections-store.mjs";
import { StoresProvider, type Stores } from "../stores/context.js";
import { createJobsStore } from "../stores/jobs-store.mjs";
import { createPositionsStore } from "../stores/positions-store.mjs";
import { createProjectFormStore } from "../stores/project-form-store.mjs";
import { createProjectsStore } from "../stores/projects-store.mjs";
import { createSectionViewStore } from "../stores/section-view-store.mjs";
import { createSettingsStore } from "../stores/settings-store.mjs";
import { createSetupStore } from "../stores/setup-store.mjs";
import { createStepSettingsStore } from "../stores/step-settings-store.mjs";

const FOLDER = "/fixture/brain";
/** The tiles of a section of two channels, as the main process tells them. */
const TWO_CHANNELS = { tiles: "ready", meta: tiles.metas.find((meta) => meta.channels === 2) };

/** A store that is drawn from as it stands, not from its initial state. */
function current<Store extends Pick<StoreApi<unknown>, "getState">>(store: Store): Store {
  return { ...store, getInitialState: store.getState };
}

/** The stores of the window over a shell that answers by method, with a keeper that has nothing to build. */
function windowOver(answers: Readonly<Record<string, (params: Params | undefined) => unknown>>) {
  const shell = answeringShell((method, params): Promise<InvokeOutcome> => Promise.resolve({ ok: true, result: answers[method]?.(params) ?? null }));
  const jobs = createJobsStore(shell, () => 0);
  const settings = createSettingsStore(shell);
  const stores: Stores = {
    app: current(createAppStore(shell)),
    projects: current(createProjectsStore(shell)),
    settings: current(settings),
    jobs: current(jobs),
    setup: current(createSetupStore(shell, { loadSettings: () => settings.getState().load(), now: () => 0 })),
    newProject: current(createProjectFormStore(shell, () => undefined)),
    editProject: current(createProjectFormStore(shell, () => undefined, true)),
    positions: current(createPositionsStore(shell)),
    stepSettings: current(createStepSettingsStore(shell)),
  };
  const keeper = {
    shell: { invoke: shell.invoke, run: jobs.getState().start },
    keep: () => Promise.resolve(),
    waiting: () => false,
    onChange: () => () => undefined,
    onSettled: () => () => undefined,
  };
  return { stores, keeper, jobs };
}

function drawn(stores: Stores, screen: ReactElement): string {
  return renderToStaticMarkup(<StoresProvider stores={stores}>{screen}</StoresProvider>);
}

test("the review shows the first aligned section with its tools and the row of sections, and a flag is told on both", async () => {
  const said: Record<string, unknown> = {};
  const review = (): unknown => ({
    sections: contract["review.alignment.get"].sections.map((section) => ({ ...section, review: said[section.section] ?? null })),
  });
  const { stores, keeper } = windowOver({
    "review.alignment.get": review,
    "review.alignment.set": (params) => {
      Object.assign(said, params?.["sections"]);
      return review();
    },
    "project.status": () => ({ ...contract["project.status"], due: { align: ["s1"] } }),
    "shell.tileMeta": () => TWO_CHANNELS,
  });
  const made = createReviewStores(keeper);
  const held = { ...made, review: current(made.review), edits: current(made.edits) };
  const draw = (): string =>
    drawn(
      stores,
      <ReviewProvider stores={held}>
        <AlignmentReview folder={FOLDER} />
      </ReviewProvider>,
    );
  await made.review.getState().open(FOLDER);

  const first = draw();

  assert.match(first, /<h1[^>]*>Review alignment<\/h1>/);
  assert.match(first, /href="#project\/%2Ffixture%2Fbrain"[^>]*>.*Project/);
  assert.match(first, /0 \/ 1 accepted/);
  assert.match(first, /<div class="stage">/);
  assert.match(first, /aria-pressed="false"[^>]*><span>Accept<\/span>/);
  assert.match(first, /Align again/);
  assert.match(first, /<kbd>Space<\/kbd>Accept/);
  assert.match(first, /data-state="stale"[^>]*aria-pressed="true"[^>]*>.*OUT OF DATE.*s1/);
  assert.match(first, /data-state="waiting"[^>]*aria-disabled="true"[^>]*>.*NOT ALIGNED.*s2/);

  await made.review.getState().say("flagged");
  const flagged = draw();

  assert.match(flagged, /aria-pressed="true"[^>]*><span>Flag<\/span>/);
  assert.match(first, /class="review-bar__kept" hidden=""/);
  assert.match(flagged, /class="review-bar__kept"><a[^>]*href="#positions\/%2Ffixture%2Fbrain"[^>]*>.*Review positions/);
  assert.match(flagged, /0 \/ 1 accepted · 1 flagged/);
  assert.match(flagged, /All sections reviewed/);
});

test("the Section screen shows the section with its channels, and offers its detection image where it has one", async () => {
  const { stores, keeper, jobs } = windowOver({
    "shell.tileMeta": () => TWO_CHANNELS,
    "view.tiles_status": () => ({ sections: [{ section: "s1", tiles: "current", detection_tiles: "current" }] }),
  });
  const store = createSectionViewStore(keeper.shell, keeper, jobs);
  await store.getState().open(FOLDER, "s1");

  const page = drawn(stores, <SectionView folder={FOLDER} stem="s1" store={current(store)} />);

  assert.match(page, /<h1[^>]*>s1<\/h1>/);
  assert.match(page, /513 × 513 · 2 channels/);
  assert.match(page, /href="#project\/%2Ffixture%2Fbrain"/);
  assert.match(page, /aria-labelledby="section-image"[^>]*>.*Alignment.*Detection/);
  assert.match(page, /aria-label="Channel 2"[^>]*aria-pressed="true"/);
  assert.match(page, /aria-label="Tint of channel 1"/);
  assert.match(page, /<div class="stage">/);
});

test("the settings of a step show the values in force, and tell what a change leads to or why it cannot be saved", async () => {
  const previewed: unknown[] = [];
  const { stores } = windowOver({
    "project.open": () => contract["project.open"],
    "project.preview_edit": (params) => {
      previewed.push(params?.["settings"]);
      return { ...contract["project.preview_edit"], redo: ["detect", "count"] };
    },
  });
  const settings = stores.stepSettings.getState();
  await settings.open(FOLDER, "detect");

  const read = drawn(stores, <StepSettingsFields />);
  settings.change("detect", { confidence: "0.7", model: "nuclei" });
  await new Promise((resolve) => setImmediate(resolve));
  const changed = drawn(stores, <StepSettingsFields />);
  settings.change("detect", { model: "custom" });
  const unfit = drawn(stores, <StepSettingsFields />);

  assert.match(read, /Detection model.*data-state="on"[^>]*>Cell bodies<.*Nuclei.*Custom/);
  assert.match(read, /Tile size<\/label>.*value="640".*Confidence<\/label>.*value="0\.5".*Minimum area<\/label>.*value="200".*Maximum eccentricity<\/label>.*value="0\.95"/);
  assert.doesNotMatch(read, /class="banner"|MODEL FILE/);
  assert.deepEqual(previewed, [{ detect: { model: "nuclei", confidence: 0.7 } }]);
  assert.match(changed, /Detect, Count will need to run again/);
  assert.match(unfit, /Choose the model file/);
  assert.match(unfit, /MODEL FILE.*None chosen.*aria-label="Choose the model file"/);
});

test("the Review detections screen shows the cells of a section by channel, their count and the row of sections", async () => {
  const opened = contract["project.set_detection_images"];
  const channel = { width: 64, height: 48, scores: [0.9, 0.8], confidence: 0.5, model: "chaosdruid.pt", picture: null };
  const { keeper } = windowOver({
    "project.open": () => ({ ...opened, sections: opened.sections.map((section) => (section.stem === "s1" ? { ...section, steps: { detect: { status: "done", summary: {} } } } : section)) }),
    "project.status": () => ({ ...contract["project.status"], due: {} }),
    "shell.tileMeta": () => TWO_CHANNELS,
    "review.detections.get": () => ({
      section: "s1",
      count: 3,
      channels: [
        { ...channel, channel: 0, count: 2, boxes: [[1, 2, 10, 12], [20, 20, 30, 31]] },
        { ...channel, channel: 1, count: 1, boxes: [[5, 5, 9, 9]], scores: [0.7] },
      ],
    }),
  });
  const store = createDetectionsStore(keeper.shell, keeper);
  const draw = (): string => renderToStaticMarkup(<DetectionsReview folder={FOLDER} store={current(store)} shell={keeper.shell} />);
  await store.getState().open(FOLDER);

  const first = draw();
  store.getState().showChannel(1);
  const second = draw();

  assert.match(first, /<h1[^>]*>Review detections<\/h1>/);
  assert.match(first, /href="#project\/%2Ffixture%2Fbrain"[^>]*>.*Project/);
  assert.match(first, /1 \/ 3 detected · s1 · 2 cells · 3 in the section/);
  assert.match(first, /<kbd>←<\/kbd><kbd>→<\/kbd>Section/);
  assert.match(first, /<div class="stage">.*Previous.*Next.*Channel.*data-state="on"[^>]*>1</);
  assert.match(first, /data-state="detected"[^>]*aria-pressed="true"[^>]*>.*DETECTED.*s1/);
  assert.match(first, /data-state="waiting"[^>]*aria-disabled="true"[^>]*>.*NOT DETECTED.*s2/);
  assert.match(second, /s1 · 1 cell · 3 in the section/);
});

test("Layers to parents is on while the edits of the section hold it, and what the save warns of is told in the banner", async () => {
  const labels = { section: "s1", width: 300, height: 100, edits_limit: 64, vertices_limit: 256 };
  const saved: unknown[] = [];
  const { stores, keeper } = windowOver({
    "review.alignment.get": () => contract["review.alignment.get"],
    "project.status": () => ({ ...contract["project.status"], due: {} }),
    "shell.tileMeta": () => TWO_CHANNELS,
    "review.labels.get": () => ({ ...labels, edits: [] }),
    "review.labels.set": (params) => {
      saved.push(params?.["edits"]);
      return { ...labels, edits: params?.["edits"], warning: "The pictures of s1 could not be written" };
    },
  });
  const made = createReviewStores(keeper);
  const held = { ...made, review: current(made.review), edits: current(made.edits) };
  const draw = (): string =>
    drawn(
      stores,
      <ReviewProvider stores={held}>
        <AlignmentReview folder={FOLDER} />
      </ReviewProvider>,
    );
  await made.review.getState().open(FOLDER);
  while (made.edits.getState().kept === null) {
    await new Promise((resolve) => setImmediate(resolve));
  }

  const off = draw();
  made.edits.getState().toggleLayers();
  const on = draw();
  made.edits.getState().toggleLayers();
  const offAgain = draw();
  made.edits.getState().toggleLayers();
  await made.review.getState().saveEdits();
  const kept = draw();

  assert.match(off, /aria-pressed="false"[^>]*><span>Layers to parents<\/span>/);
  assert.match(on, /aria-pressed="true"[^>]*><span>Layers to parents<\/span>/);
  assert.match(on, /data-kind="layers_to_parents"><span>Layers to parents<\/span>.*Unsaved changes|Unsaved changes.*data-kind="layers_to_parents"><span>Layers to parents<\/span>/);
  assert.match(offAgain, /aria-pressed="false"[^>]*><span>Layers to parents<\/span>/);
  assert.doesNotMatch(offAgain, /data-kind="layers_to_parents"|Unsaved changes/);
  assert.deepEqual(saved, [[{ kind: "layers_to_parents" }]]);
  assert.match(kept, /class="banner"[^>]*data-tone="warn".*The pictures of s1 could not be written/);
  assert.match(kept, /aria-pressed="true"[^>]*><span>Layers to parents<\/span>/);
});
