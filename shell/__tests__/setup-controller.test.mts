// What the Setup screen asks of the server and in what order, against the stand-in server.
import assert from "node:assert/strict";
import { afterEach, test } from "node:test";

import type { InvokeOutcome, Progress, ShellApi } from "../api.mjs";
import type { AgeRange } from "../renderer/ages.mjs";
import { createSetupController, type SetupController } from "../renderer/setup-controller.mjs";
import { viewOf } from "../renderer/setup-model.mjs";
import { harness, watcher, type Harness } from "./setup-harness.mjs";

const open: Harness[] = [];

afterEach(async () => {
  for (const made of open.splice(0)) {
    await made.close();
  }
});

interface Setup {
  readonly made: Harness;
  readonly controller: SetupController;
  /** The word of each row each time it changed, by its age range. */
  readonly seen: Record<string, string[]>;
  word(range: AgeRange): string | undefined;
  until(holds: () => boolean, what: string): Promise<void>;
}

function follow(shell: ShellApi): Omit<Setup, "made"> {
  const watch = watcher();
  const seen: Record<string, string[]> = {};
  let controller: SetupController | null = null;
  const note = (): void => {
    for (const row of controller?.rows() ?? []) {
      const words = (seen[row.range] ??= []);
      if (words.at(-1) !== row.mark.word) {
        words.push(row.mark.word);
      }
    }
    watch.changed();
  };
  const created = createSetupController(shell, { onChange: note });
  controller = created;
  note();
  return {
    controller: created,
    seen,
    word: (range) => created.rows().find((row) => row.range === range)?.mark.word,
    until: (holds, what) => watch.until(holds, what),
  };
}

/** A controller on a server that has answered everything the screen asks when it is ready. */
async function setup(env: Record<string, string> = {}): Promise<Setup> {
  const made = harness({ FAKE_SERVER_FETCH_STEP_MS: "20", ...env });
  open.push(made);
  const followed = follow(made.shell);
  made.client.start();
  await followed.until(() => followed.controller.state().system !== null && followed.controller.atlases().onDisk !== null, "the first answers");
  return { made, ...followed };
}

test("the atlases asked for are fetched one at a time, in the order they were asked for", async () => {
  const { made, controller, seen, word, until } = await setup({ FAKE_SERVER_ATLAS_PROGRESS: "1" });

  controller.atlasAction("p7_10", "download");
  controller.atlasAction("p4_6", "download");
  controller.atlasAction("p28_55", "download");
  assert.deepEqual([word("p7_10"), word("p4_6"), word("p28_55"), word("p11_17")], ["WAITING", "WAITING", "WAITING", "MISSING"]);
  await until(() => word("p28_55") === "READY", "the last atlas");

  assert.deepEqual(made.fetches, ["atlas.fetch:p7_10", "atlas.fetch:p4_6", "atlas.fetch:p28_55"]);
  assert.equal(made.mostAtOnce(), 1);
  assert.deepEqual(seen["p7_10"], ["CHECKING", "MISSING", "WAITING", "DOWNLOADING", "READY"]);
  assert.deepEqual([word("p7_10"), word("p4_6"), word("p11_17")], ["READY", "READY", "MISSING"]);
});

test("an atlas whose download the server reports the start of and nothing more is downloading until it is there", async () => {
  const { controller, seen, word, until } = await setup();

  controller.atlasAction("p4_6", "download");
  await until(() => word("p4_6") === "READY", "the atlas");

  assert.deepEqual(seen["p4_6"], ["CHECKING", "MISSING", "WAITING", "DOWNLOADING", "READY"]);
});

test("the files of the banner are fetched before the atlases that wait, and its action waits meanwhile", async () => {
  const { made, controller, seen, word, until } = await setup({ FAKE_SERVER_MISSING: "averaged_nissl_10", FAKE_SERVER_ATLAS_PROGRESS: "1" });
  const banner = (): ReturnType<typeof viewOf>["banner"] => viewOf(controller.state()).banner;
  assert.equal(word("adult"), "MISSING");

  controller.atlasAction("p4_6", "download");
  controller.atlasAction("p7_10", "download");
  controller.fetchFiles();
  controller.fetchFiles();

  const waiting = banner();
  assert.ok(waiting?.kind === "action" && waiting.waiting, "the banner keeps its action, which waits");
  assert.equal(word("adult"), "WAITING");
  await until(() => banner()?.kind === "progress", "the fetch of the files");
  assert.equal(word("p7_10"), "WAITING");
  await until(() => word("p7_10") === "READY", "the last atlas");

  assert.deepEqual(made.fetches, ["atlas.fetch:p4_6", "atlas.fetch", "atlas.fetch:p7_10"]);
  assert.equal(made.mostAtOnce(), 1);
  assert.equal(banner(), null);
  assert.deepEqual(seen["adult"], ["CHECKING", "MISSING", "WAITING", "DOWNLOADING", "READY"]);
});

test("a download that is cancelled goes back to missing, one that waits is withdrawn, and the next one runs", async () => {
  const { made, controller, word, until } = await setup({ FAKE_SERVER_FETCH_STEP_MS: "50", FAKE_SERVER_ATLAS_PROGRESS: "1" });

  controller.atlasAction("p4_6", "download");
  controller.atlasAction("p7_10", "download");
  controller.atlasAction("p11_17", "download");
  await until(() => word("p4_6") === "DOWNLOADING", "the first download");
  controller.atlasAction("p7_10", "cancel");
  assert.equal(word("p7_10"), "MISSING");
  controller.atlasAction("p4_6", "cancel");
  await until(() => word("p11_17") === "READY", "the last atlas");

  assert.deepEqual(made.fetches, ["atlas.fetch:p4_6", "atlas.fetch:p11_17"]);
  assert.deepEqual([word("p4_6"), word("p7_10")], ["MISSING", "MISSING"]);
  assert.deepEqual(controller.atlases().failed, []);
});

test("a server that ends during a download fails that row, and the one that waits is fetched from the next server", async () => {
  const { made, controller, word, until } = await setup({ FAKE_SERVER_FETCH_STEP_MS: "200", FAKE_SERVER_ATLAS_PROGRESS: "1" });

  controller.atlasAction("p4_6", "download");
  controller.atlasAction("p7_10", "download");
  await until(() => word("p4_6") === "DOWNLOADING", "the first download");
  made.client.call("test.crash").catch(() => undefined);
  await until(() => word("p4_6") === "FAILED", "the end of the first download");
  assert.equal(word("p7_10"), "WAITING");
  await until(() => word("p7_10") === "READY", "the atlas that waited");

  assert.deepEqual(made.fetches, ["atlas.fetch:p4_6", "atlas.fetch:p7_10"]);
  assert.equal(controller.state().server, "ready");
  assert.equal(controller.rows().find((row) => row.range === "p4_6")?.action?.kind, "retry");
});

/** A shell without a server behind it, whose fetches end as the test says. */
function scripted(fetch: (method: string, range: unknown) => Promise<InvokeOutcome>): ShellApi {
  const present = new Set<unknown>(["adult"]);
  const status = (): Record<string, unknown> => ({
    files: [{ name: "averaged_nissl_10", state: present.has("adult") ? "verified" : "missing", size: 1, cache_built: present.has("adult") }],
    age_ranges: ["adult", "p4_6", "p7_10"].map((range) => ({ age_range: range, on_disk: present.has(range) })),
  });
  return {
    async invoke(method, params) {
      if (method === "atlas.fetch" || method === "models.fetch") {
        const range = params?.["age_range"];
        const outcome = await fetch(method, range);
        if (outcome.ok) {
          present.add(range);
        }
        return outcome.ok ? { ok: true, result: { success: true, ...status() } } : outcome;
      }
      const results: Partial<Record<string, unknown>> = {
        "atlas.status": status(),
        "models.status": { files: [{ name: "sam_vit_b", state: "missing", size: 1 }] },
        "system.status": { gpu: { available: false }, disk: { free_bytes: 1 } },
      };
      return { ok: true, result: results[method] ?? null };
    },
    onProgress: () => () => undefined,
    onServerState(listener) {
      listener("ready");
      return () => undefined;
    },
  };
}

test("a fetch whose request is rejected fails its row, and the one that waits is fetched all the same", async () => {
  const { controller, word, until } = follow(
    scripted((_method, range) => (range === "p4_6" ? Promise.reject(new Error("the channel is closed")) : Promise.resolve({ ok: true, result: null }))),
  );
  await until(() => controller.state().system !== null, "the first answers");

  controller.atlasAction("p4_6", "download");
  controller.atlasAction("p7_10", "download");
  await until(() => word("p7_10") === "READY", "the atlas that waited");

  assert.equal(word("p4_6"), "FAILED");
  assert.equal(controller.atlases().running, null);
});

test("a fetch of the files whose request is rejected ends as one that failed, and can be tried again", async () => {
  let rejects = true;
  const { controller, until } = follow(
    scripted(() => (rejects ? Promise.reject(new Error("the channel is closed")) : Promise.resolve({ ok: true, result: null }))),
  );
  await until(() => controller.state().system !== null, "the first answers");

  controller.fetchFiles();
  await until(() => controller.state().fetchFailed, "the end of the fetch");

  const banner = viewOf(controller.state()).banner;
  assert.equal(controller.state().activity, null);
  assert.ok(banner?.kind === "action" && banner.label === "Try again" && !banner.waiting);
  rejects = false;
  controller.fetchFiles();
  await until(() => controller.state().activity !== null, "the second fetch");
  await until(() => controller.state().activity === null, "the end of the second fetch");
  assert.equal(controller.state().fetchFailed, false);
});

test("a build is asked for once, shows its progress, can be stopped, and ends as the shell says", async () => {
  const asked: string[] = [];
  let report: (progress: Progress) => void = () => undefined;
  let end: (outcome: InvokeOutcome) => void = () => undefined;
  const shell: ShellApi = {
    invoke(method) {
      asked.push(method);
      if (method === "shell.environment") {
        return Promise.resolve({ ok: true, result: { state: "needed", problem: null } });
      }
      if (method === "shell.buildEnvironment") {
        return new Promise((resolve) => {
          end = resolve;
        });
      }
      return Promise.resolve({ ok: true, result: null });
    },
    onProgress(listener) {
      report = listener;
      return () => undefined;
    },
    onServerState(listener) {
      listener("failed");
      return () => undefined;
    },
  };
  const controller = createSetupController(shell, { onChange: () => undefined });
  const progress = (current: number, total: number): Progress => ({ id: 0, method: "shell.buildEnvironment", current, total, message: "", section: null, etaSeconds: null, started: false });
  const settled = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));
  await settled();
  assert.deepEqual(controller.state().environment, { state: "needed", problem: null });

  report(progress(500, 1000));
  assert.equal(controller.state().buildFraction, null, "no build runs yet");
  controller.buildEnvironment();
  controller.buildEnvironment();
  report(progress(250, 1000));
  assert.deepEqual([controller.state().environment?.state, controller.state().buildFraction], ["building", 0.25]);
  report(progress(0, 0));
  assert.equal(controller.state().buildFraction, null);

  controller.stopBuild();
  controller.stopBuild();
  assert.equal(controller.state().buildStopping, true);
  end({ ok: true, result: { state: "failed", problem: "download" } });
  await settled();

  assert.deepEqual(controller.state().environment, { state: "failed", problem: "download" });
  assert.equal(controller.state().buildStopping, false);
  assert.deepEqual(asked.filter((method) => method.startsWith("shell.")), ["shell.environment", "shell.buildEnvironment", "shell.stopEnvironment"]);
});
