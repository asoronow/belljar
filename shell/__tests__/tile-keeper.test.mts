import assert from "node:assert/strict";
import { test } from "node:test";

import type { InvokeOutcome, Method, Params, Progress, ShellApi } from "../api.mjs";
import { createTileKeeper, preparingText, wantingSections } from "../renderer/tile-keeper.mjs";

const FOLDER = "/data/brain";

interface Asked {
  readonly method: Method;
  readonly params: Params | undefined;
  answer(outcome: InvokeOutcome): void;
}

/** A shell whose requests wait to be answered by the test. */
function scripted(): { readonly shell: ShellApi; readonly asked: Asked[]; tell(section: string): void } {
  const asked: Asked[] = [];
  const listeners = new Set<(progress: Progress) => void>();
  return {
    asked,
    shell: {
      invoke: (method, params) =>
        new Promise<InvokeOutcome>((resolve) => {
          asked.push({ method, params, answer: resolve });
        }),
      onProgress(listener) {
        listeners.add(listener);
        return () => {
          listeners.delete(listener);
        };
      },
      onServerState: () => () => undefined,
    },
    tell(section) {
      for (const listener of listeners) {
        listener({ id: 1, method: "view.build_tiles", current: 0, total: 0, message: "", section, etaSeconds: null, started: false });
      }
    },
  };
}

function status(sections: Readonly<Record<string, string>>): InvokeOutcome {
  return { ok: true, result: { sections: Object.entries(sections).map(([section, tiles]) => ({ section, tiles })) } };
}

/** Let what follows an answer run. */
async function settled(): Promise<void> {
  for (let turn = 0; turn < 5; turn++) {
    await Promise.resolve();
  }
}

test("the sections without tiles and those of a changed image are the ones that want tiles", () => {
  const told = status({ s1: "current", s2: "none", s3: "stale", s4: "unreadable", s5: "other" });

  assert.deepEqual(wantingSections(told.ok && told.result), ["s2", "s3"]);
  const paired = [
    { section: "s1", tiles: "current", detection_tiles: "none" },
    { section: "s2", tiles: "current", detection_tiles: "current" },
    { section: "s3", tiles: "current", detection_tiles: null },
  ];
  assert.deepEqual(wantingSections({ sections: paired }), ["s1"]);
  for (const odd of [null, {}, { sections: "s1" }, { sections: [null, { section: 4, tiles: "none" }, { tiles: "none" }] }]) {
    assert.deepEqual(wantingSections(odd), [], JSON.stringify(odd));
  }
});

test("opening a project builds the tiles that are wanted in one job, and tells of each section as it is done", async () => {
  const { shell, asked, tell } = scripted();
  const keeper = createTileKeeper(shell);
  const done: string[] = [];
  const standings: unknown[] = [];
  keeper.onSettled((folder, stem) => done.push(`${folder}:${stem}`));
  keeper.onChange((folder) => standings.push(keeper.standing(folder)));

  const kept = keeper.keep(FOLDER);
  assert.deepEqual(asked.map((request) => [request.method, request.params]), [["view.tiles_status", { folder: FOLDER }]]);
  asked[0]?.answer(status({ s1: "none", s2: "current", s3: "stale" }));
  await kept;
  await settled();

  assert.deepEqual([asked[1]?.method, asked[1]?.params], ["view.build_tiles", { folder: FOLDER, sections: ["s1", "s3"] }]);
  assert.equal(keeper.waiting(FOLDER, "s1"), true);
  assert.equal(keeper.waiting(FOLDER, "s2"), false);
  assert.deepEqual(keeper.standing(FOLDER), { done: 0, total: 2 });

  tell("s1");
  assert.deepEqual(done, [], "a section is named as it is taken up, not when it is done");
  tell("s3");
  assert.deepEqual(done, [`${FOLDER}:s1`]);
  assert.deepEqual(keeper.standing(FOLDER), { done: 1, total: 2 });
  assert.equal(keeper.waiting(FOLDER, "s1"), false);

  asked[1]?.answer({ ok: true, result: { built: ["s1", "s3"], current: [], failed: [] } });
  await settled();
  assert.deepEqual(done, [`${FOLDER}:s1`, `${FOLDER}:s3`]);
  assert.equal(keeper.standing(FOLDER), null);
  assert.equal(asked.length, 2);
  assert.deepEqual(standings.at(-1), null);
});

test("nothing is built for a project whose tiles are current, or whose standing cannot be asked", async () => {
  const { shell, asked } = scripted();
  const keeper = createTileKeeper(shell);

  const first = keeper.keep(FOLDER);
  assert.equal(keeper.keep(FOLDER), first, "one asking at a time");
  asked[0]?.answer(status({ s1: "current" }));
  await first;
  const second = keeper.keep("/data/other");
  asked[1]?.answer({ ok: false, error: { kind: "unavailable", code: null, message: "" } });
  await second;
  await settled();

  assert.deepEqual(asked.map((request) => request.method), ["view.tiles_status", "view.tiles_status"]);
});

test("tiles wait for a step of the pipeline, and are asked of again when it has ended", async () => {
  const { shell, asked } = scripted();
  const keeper = createTileKeeper(shell);

  const running = keeper.shell.invoke("pipeline.sharpen", { project: FOLDER });
  const kept = keeper.keep(FOLDER);
  asked[1]?.answer(status({ s1: "none" }));
  await kept;
  await settled();
  assert.deepEqual(asked.map((request) => request.method), ["pipeline.sharpen", "view.tiles_status"]);
  assert.equal(keeper.waiting(FOLDER, "s1"), true);

  asked[0]?.answer({ ok: true, result: {} });
  assert.deepEqual(await running, { ok: true, result: {} });
  await settled();
  assert.equal(asked[2]?.method, "view.tiles_status");
  asked[2]?.answer(status({ s1: "stale", s2: "stale" }));
  await settled();

  assert.deepEqual([asked[3]?.method, asked[3]?.params], ["view.build_tiles", { folder: FOLDER, sections: ["s1", "s2"] }]);
});

test("a section whose tiles could not be built is not tried again until its image changes", async () => {
  const { shell, asked } = scripted();
  const keeper = createTileKeeper(shell);
  const done: string[] = [];
  keeper.onSettled((_folder, stem) => done.push(stem));

  void keeper.keep(FOLDER);
  asked[0]?.answer(status({ s1: "none", s2: "none" }));
  await settled();
  asked[1]?.answer({ ok: true, result: { built: ["s1"], current: [], failed: [{ section: "s2", error: "not an image" }] } });
  await settled();
  assert.deepEqual(done, ["s1", "s2"]);

  void keeper.keep(FOLDER);
  asked[2]?.answer(status({ s1: "current", s2: "none" }));
  await settled();
  assert.equal(asked.length, 3);
  assert.equal(keeper.waiting(FOLDER, "s2"), false);

  const step = keeper.shell.invoke("pipeline.max_projection", { project: FOLDER });
  asked[3]?.answer({ ok: true, result: {} });
  await step;
  await settled();
  asked[4]?.answer(status({ s1: "stale", s2: "none" }));
  await settled();
  assert.deepEqual(asked[5]?.params, { folder: FOLDER, sections: ["s1", "s2"] });
});

test("a project asked of while its tiles are built is asked of again afterwards", async () => {
  const { shell, asked } = scripted();
  const keeper = createTileKeeper(shell);

  void keeper.keep(FOLDER);
  asked[0]?.answer(status({ s1: "none" }));
  await settled();
  await keeper.keep(FOLDER);
  assert.equal(asked.length, 2);
  asked[1]?.answer({ ok: false, error: { kind: "failed", code: -32800, message: "Cancelled" } });
  await settled();

  assert.equal(asked[2]?.method, "view.tiles_status");
  asked[2]?.answer(status({ s1: "none" }));
  await settled();
  assert.equal(asked.length, 3, "a build that was stopped is not started again by itself");
});

test("the line of the section panel counts the image being made ready", () => {
  assert.equal(preparingText({ done: 0, total: 5 }), "Preparing images · 1 of 5");
  assert.equal(preparingText({ done: 4, total: 5 }), "Preparing images · 5 of 5");
});
