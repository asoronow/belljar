// The Project screen's models on the real server: a step that is run, reported and cancelled,
// and the reviews of projects the fixture script made at a later stage of the work. The steps
// that load a model are never run to their end: the home of the server holds no weights.
import assert from "node:assert/strict";
import { after, before, test } from "node:test";

import type { JobProgress } from "../api.mjs";
import {
  acceptAll,
  alignmentHash,
  nextToReview,
  parseOutlines,
  parseReview,
  regionText,
  reviewMark,
  reviewSummary,
  type ReviewSection,
} from "../renderer/alignment-model.mjs";
import { parseDetections } from "../renderer/detections-model.mjs";
import {
  LAYERS_TO_PARENTS,
  closed,
  convertsLayers,
  editText,
  isDirty as editsDirty,
  layersToggled,
  parseLabelEdits,
  parseRegions,
  parseWarning,
  regionNamed,
  saveParams,
} from "../renderer/label-edits-model.mjs";
import { parseLog } from "../renderer/log-model.mjs";
import { redoOf } from "../renderer/new-project-model.mjs";
import { parseMask, strokesParam, type Stroke } from "../renderer/mask-model.mjs";
import { acceptParams, isDirty, parsePositions, parseRepredicted, parseSpacing, predictRefusal, withAp } from "../renderer/positions-model.mjs";
import { parseStatus, type ProjectStatus } from "../renderer/projects-model.mjs";
import { failedSections, lastRun, nextRow, queued, rowsOf, runAfter, runError, runFraction, runText, stepMethod, type RunStep, type Running } from "../renderer/run-model.mjs";
import { isSuperseded } from "../renderer/section-model.mjs";
import { STARTING_FORMS, changedSettings, parseStepSettings, settingsParams } from "../renderer/step-settings-model.mjs";
import { createLogStore } from "../renderer/stores/log-store.mjs";
import { realShell, resultOf, type RealShell } from "./real-shell.mjs";

let shell: RealShell;
/** Three stacks, nothing done. */
let stacks = "";
/** Many stacks, so that a run of them lasts longer than a cancel takes to arrive. */
let many = "";
/** Three images of one plane, nothing done. */
let plain = "";
/** Three sections with estimates. */
let estimated = "";
/** Three sections with estimates, the first two aligned. */
let aligned = "";
/** Three images of one plane, nothing done, with the folder of their images. */
let paired = { project: "", images: "" };

const MANY = 200;
const NONE = new Set<RunStep>();

function projectOf(made: { readonly project: string | null }): string {
  assert.ok(made.project !== null);
  return made.project;
}

before(async () => {
  shell = await realShell();
  stacks = projectOf(await shell.fixture({ stage: "created", planes: 3 }));
  many = projectOf(await shell.fixture({ stage: "created", planes: 2, sections: MANY }));
  plain = projectOf(await shell.fixture({ stage: "created" }));
  estimated = projectOf(await shell.fixture({ stage: "estimated" }));
  aligned = projectOf(await shell.fixture({ stage: "aligned" }));
  const made = await shell.fixture({ stage: "created" });
  paired = { project: projectOf(made), images: made.images };
  await shell.ready();
});

after(async () => {
  await shell.close();
});

async function status(folder: string): Promise<ProjectStatus> {
  const read = parseStatus(resultOf(await shell.api.invoke("project.status", { folder }), "project.status"));
  assert.ok(read !== null);
  return read;
}

function states(folder: string, read: ProjectStatus, running: Running | null = null): string[] {
  return rowsOf(folder, read, running).map((row) => `${row.key}:${row.state}`);
}

test("a step runs for every section of a real project, is told queued until the server takes it up, and is done after", async () => {
  const before = await status(stacks);
  let running: Running = queued("max_projection", 0);
  const told: string[] = [runText(running)];
  assert.deepEqual(states(stacks, before), [
    "max_projection:ready",
    "sharpen:absent",
    "estimate:ready",
    "positions:locked",
    "align:locked",
    "review:locked",
    "detect:absent",
    "count:absent",
  ]);
  assert.equal(nextRow(rowsOf(stacks, before, null), NONE)?.key, "max_projection");
  assert.ok(states(stacks, before, running).includes("max_projection:queued"));

  const run = shell.api.run(stepMethod("max_projection"), { project: stacks });
  run.onProgress((progress) => {
    running = runAfter(running, progress, 1_000);
    told.push(runText(running));
  });
  const result = resultOf(await run.done, "pipeline.max_projection");

  assert.deepEqual([failedSections(result), runError(result)], [[], null]);
  assert.deepEqual(told.slice(0, 4), ["Max projection · Queued", "Projecting", "Projecting 1 / 3 · s1", "Projecting 2 / 3 · s2"]);
  assert.equal(runFraction(running), 1);
  const after = await status(stacks);
  const row = rowsOf(stacks, after, null)[0];
  assert.deepEqual([row?.key, row?.state, row?.count], ["max_projection", "done", "3 / 3"]);
  assert.ok(rowsOf(stacks, after, running).every((shown) => shown.action === null));

  const again = resultOf(await shell.api.run(stepMethod("max_projection"), { project: stacks }).done, "pipeline.max_projection");
  const last = rowsOf(stacks, await status(stacks), null, lastRun("max_projection", again))[0];
  assert.equal(last?.count, "3 / 3 · already done");
});

test("a step the window cancels is answered as set aside, and running it again does what remains", async () => {
  const told: JobProgress[] = [];
  const run = shell.api.run(stepMethod("max_projection"), { project: many });
  run.onProgress((progress) => {
    if (told.push(progress) === 1) {
      run.cancel();
    }
  });

  const outcome = await run.done;

  assert.equal(isSuperseded(outcome), true);
  assert.ok(told.length < MANY, "the run stopped before its last section");
  assert.notEqual(rowsOf(many, await status(many), null)[0]?.state, "done");
  const again = resultOf(await shell.api.run(stepMethod("max_projection"), { project: many }).done, "pipeline.max_projection");
  assert.equal(failedSections(again).length, 0);
  assert.equal(rowsOf(many, await status(many), null)[0]?.count, `${String(MANY)} / ${String(MANY)}`);
});

test("a step whose model is not on the machine tells the sentence of the server, and fails for every section", async () => {
  const result = resultOf(await shell.api.run(stepMethod("estimate"), { project: plain }).done, "pipeline.estimate");

  assert.equal(runError(result), "The model Position estimator is not ready on this machine.");
  assert.deepEqual(failedSections(result).map((failed) => failed.section), ["s1", "s2", "s3"]);
});

test("a step is run only in a project the window was shown", async () => {
  const outcome = await shell.api.run(stepMethod("max_projection"), { project: shell.home }).done;

  assert.deepEqual(outcome.ok ? null : [outcome.error.kind, outcome.error.message], ["refused", "A folder is not one chosen in this window or listed to it"]);
});

test("positions are read, corrected and saved through the real server, and the review needs the user until then", async () => {
  const row = async (): Promise<unknown[]> => {
    const found = rowsOf(estimated, await status(estimated), null).find((candidate) => candidate.key === "positions");
    return [found?.state, found?.count];
  };
  const before = await row();
  const saved = parsePositions(resultOf(await shell.api.invoke("review.positions.get", { folder: estimated }), "review.positions.get"));
  assert.ok(saved !== null);
  const now = withAp(saved, 1, 512);

  const one = parsePositions(resultOf(await shell.api.invoke("review.positions.set", acceptParams(estimated, saved, now, 1)), "review.positions.set"));
  assert.ok(one !== null);
  const all = parsePositions(resultOf(await shell.api.invoke("review.positions.set", acceptParams(estimated, one, one, null)), "review.positions.set"));

  assert.deepEqual(saved.sections.map((position) => position.section), ["s1", "s2", "s3"]);
  assert.deepEqual(one.sections.map((position) => [position.ap, position.edited, position.accepted]), [
    [400, false, false],
    [512, true, true],
    [500, false, false],
  ]);
  assert.equal(isDirty(one, now), false);
  assert.deepEqual(all?.sections.map((position) => position.accepted), [true, true, true]);
  assert.deepEqual([before, await row()], [
    ["needs", "0 / 3 accepted"],
    ["done", "3 / 3 accepted"],
  ]);
});

test("a mask is kept by the real server, and the sections not accepted are predicted from two that are", async () => {
  const folder = projectOf(await shell.fixture({ stage: "estimated" }));
  const section = { project: folder, section: "s1" };
  const strokes: Stroke[] = [{ radiusUm: 60, points: [[1000, 1500], [1400.5, 1500]] }];
  const before = parsePositions(resultOf(await shell.api.invoke("review.positions.get", { folder }), "review.positions.get"));
  assert.ok(before !== null);

  const set = parseMask(resultOf(await shell.api.invoke("review.mask.set", { ...section, strokes: strokesParam(strokes) }), "review.mask.set"));
  const got = parseMask(resultOf(await shell.api.invoke("review.mask.get", section), "review.mask.get"));
  const none = parseMask(resultOf(await shell.api.invoke("review.mask.get", { project: folder, section: "s2" }), "review.mask.get"));
  await shell.api.invoke("project.set_settings", { folder, settings: { section_spacing_um: 50 } });
  const spacing = parseSpacing(resultOf(await shell.api.invoke("project.open", { folder, sections: false }), "project.open"));
  const early = resultOf(await shell.api.invoke("review.positions.repredict", { folder }), "review.positions.repredict");
  const two = parsePositions(resultOf(await shell.api.invoke("review.positions.set", acceptParams(folder, before, withAp(withAp(before, 0, 300), 1, 320), 0)), "review.positions.set"));
  assert.ok(two !== null);
  const answer = resultOf(await shell.api.invoke("review.positions.repredict", { folder }), "review.positions.repredict");
  const predicted = parsePositions(answer);

  assert.deepEqual([set?.strokes, got?.strokes, none?.strokes], [strokes, strokes, []]);
  assert.deepEqual([got?.limits.strokes, got?.limits.points], [200, 2000]);
  assert.equal(spacing, 50);
  assert.deepEqual([predictRefusal(before, before), parseRepredicted(early)], ["Accept two sections first", 0]);
  assert.deepEqual([predictRefusal(two, two), parseRepredicted(answer)], [null, 1]);
  assert.deepEqual(predicted?.sections.map((position) => [position.ap === two.sections[predicted.sections.indexOf(position)]?.ap, position.accepted]), [
    [true, true],
    [true, true],
    [false, false],
  ]);
});

test("a project without estimates has no positions, in the words of the server", async () => {
  const got = await shell.api.invoke("review.positions.get", { folder: stacks });

  assert.deepEqual(got.ok ? null : [got.error.code, got.error.message], [-32602, "The positions of this project have not been estimated"]);
});

async function review(sections?: Record<string, unknown>): Promise<readonly ReviewSection[]> {
  const outcome =
    sections === undefined
      ? await shell.api.invoke("review.alignment.get", { project: aligned })
      : await shell.api.invoke("review.alignment.set", { project: aligned, sections });
  const read = parseReview(resultOf(outcome, "review.alignment"));
  assert.ok(read !== null);
  return read;
}

test("the review lists the sections of a real project, and the aligned ones are accepted or flagged", async () => {
  const rowOf = async (folder: string): Promise<unknown[]> => {
    const found = rowsOf(folder, await status(folder), null).find((candidate) => candidate.key === "review");
    return [found?.state, found?.action?.kind === "link" ? found.action.href : null];
  };
  const before = await review();

  const after = await review({ s1: "flagged" });
  const changes = acceptAll(after);
  const accepted = await review({ ...changes });

  assert.deepEqual(before.map((section) => reviewMark(section).word), ["ALIGNED", "ALIGNED", "NOT ALIGNED"]);
  assert.deepEqual([reviewSummary(before), nextToReview(before, null)], ["0 / 2 accepted", "s1"]);
  assert.deepEqual(after.map((section) => reviewMark(section).word), ["FLAGGED", "ALIGNED", "NOT ALIGNED"]);
  assert.deepEqual(changes, { s2: "accepted" });
  assert.equal(reviewSummary(accepted), "1 / 2 accepted · 1 flagged");
  assert.deepEqual(await review(), accepted);
  assert.deepEqual((await review({ s1: null }))[0]?.review, null);
  assert.deepEqual(await rowOf(aligned), ["needs", alignmentHash(aligned)]);
  assert.deepEqual(await rowOf(estimated), ["locked", null]);
});

test("the outlines of a section, the region under the pointer and an edit of its labels are had from the real server", async () => {
  const section = { project: aligned, section: "s1" };
  const outlines = parseOutlines(resultOf(await shell.api.invoke("view.label_outlines", section), "view.label_outlines"));
  const inside = resultOf(await shell.api.invoke("view.label_at", { ...section, x: 10, y: 10 }), "view.label_at");
  const outside = resultOf(await shell.api.invoke("view.label_at", { ...section, x: 280, y: 10 }), "view.label_at");
  const regions = parseRegions(resultOf(await shell.api.invoke("view.regions", { project: aligned }), "view.regions"));
  const kept = parseLabelEdits(resultOf(await shell.api.invoke("review.labels.get", section), "review.labels.get"));
  assert.ok(outlines !== null && regions !== null && kept !== null);
  const edit = closed("erase", [{ x: 200, y: 0 }, { x: 250, y: 0 }, { x: 250, y: 100 }], null, kept.verticesLimit);
  assert.ok(edit !== null);

  const saved = parseLabelEdits(resultOf(await shell.api.invoke("review.labels.set", saveParams(aligned, "s1", [edit])), "review.labels.set"));
  const again = parseLabelEdits(resultOf(await shell.api.invoke("review.labels.get", section), "review.labels.get"));

  assert.deepEqual([outlines.width, outlines.height, outlines.labels], [300, 100, { width: 300, height: 100 }]);
  assert.equal(Buffer.from(outlines.png, "base64").subarray(1, 4).toString(), "PNG");
  assert.notEqual(regionText(inside), "");
  assert.equal(regionText(outside), "");
  assert.deepEqual([regionNamed(regions, "th")?.id, regionNamed(regions, "TH · Thalamus")?.id, regionNamed(regions, "cortex")], [549, 549, null]);
  assert.deepEqual([kept.edits, kept.size], [[], { width: 300, height: 100 }]);
  assert.equal(editText(edit, regions), "Erase");
  assert.deepEqual(again?.edits, [edit]);
  assert.equal(editsDirty(saved?.edits ?? [], [edit]), false);

  const unaligned = await shell.api.invoke("view.label_outlines", { project: aligned, section: "s3" });
  assert.deepEqual(unaligned.ok ? null : [unaligned.error.code, unaligned.error.message], [-32602, "the section s3 is not aligned"]);
});

test("a step setting saved through the real server makes the step due, as the preview told", async () => {
  const { project } = paired;
  const open = async (): Promise<unknown> => resultOf(await shell.api.invoke("project.open", { folder: project }), "project.open");
  const sharpenRow = async (): Promise<unknown[]> => {
    const row = rowsOf(project, await status(project), null).find((candidate) => candidate.key === "sharpen");
    return [row?.state, row?.count, row?.settings];
  };
  const unpaired = await sharpenRow();
  resultOf(await shell.api.invoke("project.set_detection_images", { folder: project, detection_images: paired.images }), "project.set_detection_images");
  const ran = resultOf(await shell.api.run(stepMethod("sharpen"), { project }).done, "pipeline.sharpen");
  const sharpened = await sharpenRow();
  const forms = parseStepSettings(await open());
  assert.ok(forms !== null);
  const params = settingsParams("sharpen", { forms, reset: false }, { ...forms, sharpen: { ...forms.sharpen, radius: "5" } });
  assert.ok(params !== null);

  const preview = resultOf(await shell.api.invoke("project.preview_edit", { folder: project, settings: params }), "project.preview_edit");
  resultOf(await shell.api.invoke("project.set_settings", { folder: project, settings: params }), "project.set_settings");
  const kept = parseStepSettings(await open());

  assert.deepEqual([failedSections(ran), runError(ran)], [[], null]);
  assert.deepEqual(forms, STARTING_FORMS);
  assert.deepEqual(params, { sharpen: { radius: 5 } });
  assert.deepEqual(redoOf(preview), ["sharpen"]);
  assert.deepEqual([unpaired, sharpened, await sharpenRow()], [
    ["absent", "No detection images", null],
    ["done", "3 / 3", "sharpen"],
    ["optional", "0 / 3", "sharpen"],
  ]);
  assert.deepEqual([...((await status(project)).due.get("sharpen") ?? [])], ["s1", "s2", "s3"]);
  assert.ok(kept !== null);
  assert.deepEqual(changedSettings("sharpen", STARTING_FORMS, kept), ["Radius 5 px"]);
});

test("a section the detect step has not run for has no detections to review, in the words of the server", async () => {
  const detections = await shell.api.invoke("review.detections.get", { project: aligned, section: "s1" });
  const row = rowsOf(aligned, await status(aligned), null).find((candidate) => candidate.key === "detect");

  assert.deepEqual(detections.ok ? null : [detections.error.code, detections.error.message], [-32602, "the section s1 has no detections"]);
  assert.equal(parseDetections(detections.ok ? detections.result : null), null);
  assert.equal(row?.review, null);
});

test("the layers of a section are given to their parents by an edit the real server keeps, and are had back by saving without it", async () => {
  const section = { project: aligned, section: "s2" };
  const kept = parseLabelEdits(resultOf(await shell.api.invoke("review.labels.get", section), "review.labels.get"));
  assert.ok(kept !== null);
  const converted = layersToggled(kept.edits);

  const answer = resultOf(await shell.api.invoke("review.labels.set", saveParams(aligned, "s2", converted)), "review.labels.set");
  const again = parseLabelEdits(resultOf(await shell.api.invoke("review.labels.get", section), "review.labels.get"));
  const undone = parseLabelEdits(resultOf(await shell.api.invoke("review.labels.set", saveParams(aligned, "s2", layersToggled(converted))), "review.labels.set"));

  assert.deepEqual([kept.edits, converted], [[], [LAYERS_TO_PARENTS]]);
  assert.deepEqual([parseLabelEdits(answer)?.edits, parseWarning(answer)], [[LAYERS_TO_PARENTS], null]);
  assert.equal(convertsLayers(again?.edits ?? []), true);
  assert.deepEqual(undone?.edits, []);
});

test("the log of the real server is read through the bridge, and a cursor gives only the lines logged after it", async () => {
  const first = parseLog(resultOf(await shell.api.invoke("log.get"), "log.get"));
  assert.ok(first !== null);
  resultOf(await shell.api.run(stepMethod("estimate"), { project: plain }).done, "pipeline.estimate");

  const next = parseLog(resultOf(await shell.api.invoke("log.get", { after: first.cursor }), "log.get"));
  const rest = parseLog(resultOf(await shell.api.invoke("log.get", { after: next?.cursor ?? 0 }), "log.get"));

  assert.ok(next !== null && next.lines.length > 0);
  assert.equal(next.cursor, first.cursor + next.lines.length);
  assert.ok(next.lines.every((line) => /^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$/.test(line.level) && !Number.isNaN(Date.parse(line.time))));
  assert.deepEqual(rest, { lines: [], cursor: next.cursor });
});

test("a store that follows the log of the real server is sent the lines a step logs, having asked for the log once", async () => {
  const asked: string[] = [];
  let followed: () => void = () => undefined;
  const following = new Promise<void>((resolve) => {
    followed = resolve;
  });
  const store = createLogStore(
    {
      ...shell.api,
      async invoke(method, params) {
        asked.push(method);
        const outcome = await shell.api.invoke(method, params);
        if (method === "log.follow") {
          followed();
        }
        return outcome;
      },
    },
    () => true,
  );

  const unfollow = store.getState().follow();
  await following;
  const before = store.getState().lines.length;
  resultOf(await shell.api.run(stepMethod("estimate"), { project: plain }).done, "pipeline.estimate");
  const logged = parseLog(resultOf(await shell.api.invoke("log.get"), "log.get"));
  assert.ok(logged !== null && logged.cursor > before);
  await new Promise<void>((resolve) => {
    const told = (): void => {
      if (store.getState().lines.length === logged.cursor) {
        resolve();
      }
    };
    store.subscribe(told);
    told();
  });
  unfollow();

  assert.deepEqual(asked, ["log.get", "log.follow", "log.unfollow"]);
  assert.deepEqual(
    store.getState().lines.map(({ level, time, message }) => ({ level, time, message })),
    logged.lines,
  );
});
