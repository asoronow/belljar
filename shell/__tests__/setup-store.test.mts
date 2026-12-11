// What the Setup screen asks of the server and in what order, against the stand-in server.
import assert from "node:assert/strict";
import { afterEach, test } from "node:test";

import type { InvokeOutcome, JobProgress, ShellApi } from "../api.mjs";
import type { AgeRange } from "../shared/ages.mjs";
import type { AtlasRow, AtlasesState } from "../renderer/atlases-model.mjs";
import { STALL_MS, viewOf, type SetupState } from "../renderer/setup-model.mjs";
import { atlasRowsOf, createSetupStore, type SetupStoreState } from "../renderer/stores/setup-store.mjs";
import { answeringShell } from "./scripted-shell.mjs";
import { harness, watcher, type Harness } from "./setup-harness.mjs";

const open: Harness[] = [];

afterEach(async () => {
  for (const made of open.splice(0)) {
    await made.close();
  }
});

/** The store as the tests ask it: what it holds now, and what it does. */
interface SetupController extends Pick<SetupStoreState, "setUp" | "retry" | "stop" | "tick" | "atlasAction"> {
  state(): SetupState;
  atlases(): AtlasesState;
  rows(): AtlasRow[];
}

interface Setup {
  readonly made: Harness;
  readonly controller: SetupController;
  /** The word of each row each time it changed, by its age range. */
  readonly seen: Record<string, string[]>;
  word(range: AgeRange): string | undefined;
  until(holds: () => boolean, what: string): Promise<void>;
}

function follow(shell: ShellApi, now?: () => number): Omit<Setup, "made"> {
  const watch = watcher();
  const seen: Record<string, string[]> = {};
  const store = createSetupStore(shell, now === undefined ? {} : { now });
  const { setUp, retry, stop, tick, atlasAction } = store.getState();
  const created: SetupController = {
    state: () => store.getState().setup,
    atlases: () => store.getState().atlases,
    rows: () => atlasRowsOf(store.getState()),
    setUp,
    retry,
    stop,
    tick,
    atlasAction,
  };
  const note = (): void => {
    for (const row of created.rows()) {
      const words = (seen[row.range] ??= []);
      if (words.at(-1) !== row.mark.word) {
        words.push(row.mark.word);
      }
    }
    watch.changed();
  };
  store.subscribe(note);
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
  controller.setUp();
  controller.setUp();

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

test("a setup fetches what is missing a part at a time, the atlas first, and stops at the part that fails", async () => {
  const lacking = { FAKE_SERVER_MISSING: "averaged_nissl_10,chaosdruid,ankou" };
  const { made, controller, until } = await setup(lacking);
  assert.equal(viewOf(controller.state()).needed, true);

  controller.setUp();
  assert.deepEqual(controller.state().run, ["atlas", "models"]);
  await until(() => controller.state().run === null, "the end of the setup");

  assert.deepEqual(made.fetches, ["atlas.fetch", "models.fetch"]);
  assert.equal(made.mostAtOnce(), 1);
  assert.deepEqual([viewOf(controller.state()).banner, viewOf(controller.state()).needed], [null, false]);

  const failing = await setup({ ...lacking, FAKE_SERVER_FETCH_FAILS: "1" });
  failing.controller.setUp();
  await failing.until(() => failing.controller.state().run === null, "the end of the setup that fails");

  assert.deepEqual(failing.made.fetches, ["atlas.fetch"]);
  const banner = viewOf(failing.controller.state()).banner;
  assert.deepEqual(banner, { kind: "action", text: "3 files did not download", action: "setup", label: "Retry", waiting: false });
});

/** A shell without a server behind it, whose fetches end as the test says. */
function scripted(fetch: (method: string, range: unknown) => Promise<InvokeOutcome>): ShellApi {
  const present = new Set<unknown>(["adult"]);
  const status = (): Record<string, unknown> => ({
    files: [{ name: "averaged_nissl_10", state: present.has("adult") ? "verified" : "missing", size: 1, cache_built: present.has("adult") }],
    age_ranges: ["adult", "p4_6", "p7_10"].map((range) => ({ age_range: range, on_disk: present.has(range) })),
  });
  return answeringShell(
    async (method, params) => {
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
        "shell.environment": { state: "ready", problem: null },
      };
      return { ok: true, result: results[method] ?? null };
    },
    {
      onServerState(listener) {
        listener("ready");
        return () => undefined;
      },
    },
  );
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

  controller.setUp();
  await until(() => controller.state().fetchFailed, "the end of the fetch");

  const banner = viewOf(controller.state()).banner;
  assert.equal(controller.state().activity, null);
  assert.ok(banner?.kind === "action" && banner.label === "Retry" && !banner.waiting);
  assert.equal(controller.state().run, null);
  rejects = false;
  controller.setUp();
  await until(() => controller.state().activity !== null, "the second fetch");
  await until(() => controller.state().activity === null, "the end of the second fetch");
  assert.equal(controller.state().fetchFailed, false);
});

/** A shell whose environment is to be built, and whose server starts once the test says the build ended well. */
function unbuilt(): {
  readonly shell: ShellApi;
  readonly asked: string[];
  report(message: string, current: number): void;
  /** End the build that runs as the shell would: a build that ended well has the server running. */
  end(state: "ready" | "needed" | "failed", reason?: string): void;
} {
  const asked: string[] = [];
  const missing = new Set(["averaged_nissl_10", "sam_vit_b"]);
  let report: (progress: JobProgress) => void = () => undefined;
  let serve: (status: "ready") => void = () => undefined;
  let end: (outcome: InvokeOutcome) => void = () => undefined;
  let environment: Record<string, unknown> = { state: "needed", problem: null };
  const files = (name: string): Record<string, unknown> => ({
    success: true,
    files: [{ name, state: missing.has(name) ? "missing" : "verified", size: 2_000_000, cache_built: !missing.has(name) }],
    age_ranges: [],
  });
  return {
    asked,
    shell: answeringShell(
      (method) => {
        asked.push(method);
        if (method === "shell.buildEnvironment") {
          return new Promise<InvokeOutcome>((resolve) => {
            end = resolve;
          });
        }
        const group = method.startsWith("atlas.") ? "averaged_nissl_10" : "sam_vit_b";
        if (method.endsWith(".fetch")) {
          missing.delete(group);
        }
        const results: Partial<Record<string, unknown>> = {
          "shell.environment": environment,
          "atlas.status": files(group),
          "atlas.fetch": files(group),
          "models.status": files(group),
          "models.fetch": files(group),
          "system.status": { gpu: { available: false }, disk: { free_bytes: 1 } },
        };
        return Promise.resolve({ ok: true, result: results[method] ?? null });
      },
      {
        onProgress(_method, listener) {
          report = listener;
          return () => undefined;
        },
        onCancel() {
          asked.push("shell.cancelled");
        },
        onServerState(listener) {
          listener("failed");
          serve = listener;
          return () => undefined;
        },
      },
    ),
    report(message, current) {
      report({ current, total: 1000, message, section: null, started: false });
    },
    end(state, reason) {
      environment = { state, problem: state === "failed" ? "build" : null, ...(reason === undefined ? {} : { reason }) };
      if (state === "ready") {
        serve("ready");
      }
      end({ ok: true, result: environment });
    },
  };
}

const settled = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

test("one setup builds the environment, then fetches the atlas, then the models, and tells each stage", async () => {
  const made = unbuilt();
  let clock = 1000;
  const { controller, until } = follow(made.shell, () => clock);
  const line = (): unknown => {
    const banner = viewOf(controller.state()).banner;
    return banner?.kind === "progress" ? [banner.text, banner.detail, banner.fraction] : banner?.kind;
  };
  await settled();
  assert.equal(viewOf(controller.state()).needed, true);

  made.report("install", 500);
  assert.equal(controller.state().build, null, "no build runs yet");
  controller.setUp();
  controller.setUp();
  assert.deepEqual(line(), ["Starting", "0:00", null]);
  made.report("create", 0);
  clock += 7000;
  controller.tick();
  assert.deepEqual(line(), ["Preparing", "0:07", null]);
  made.report("install", 200);
  assert.deepEqual(line(), ["Installing packages", "0:00", null]);

  made.end("ready");
  await until(() => controller.state().run === null, "the end of the setup");

  assert.deepEqual(made.asked.filter((method) => method.endsWith(".fetch") || method === "shell.buildEnvironment"), ["shell.buildEnvironment", "atlas.fetch", "models.fetch"]);
  const done = viewOf(controller.state());
  assert.deepEqual([done.banner, done.needed, done.summary.word], [null, false, "SYSTEM READY"]);
});

test("a build that tells nothing for too long has stalled, and a retry stops it and takes it up again", async () => {
  const made = unbuilt();
  let clock = 0;
  const { controller } = follow(made.shell, () => clock);
  await settled();
  controller.setUp();
  made.report("install", 600);

  clock += STALL_MS;
  controller.tick();
  assert.equal(viewOf(controller.state()).banner?.kind, "progress");
  clock += 1;
  controller.tick();
  assert.deepEqual(viewOf(controller.state()).banner, { kind: "stalled", text: "Setup has stalled" });
  assert.equal(viewOf(controller.state()).summary.word, "STALLED");
  made.report("install", 610);
  assert.equal(viewOf(controller.state()).banner?.kind, "progress", "a build that is heard of again has not stalled");

  controller.retry();
  controller.retry();
  const stopping = viewOf(controller.state()).banner;
  assert.ok(stopping?.kind === "progress" && stopping.cancel === "stopping");
  made.end("needed");
  await settled();

  assert.equal(controller.state().environment?.state, "building");
  assert.deepEqual(made.asked.filter((method) => method.startsWith("shell.")), ["shell.environment", "shell.buildEnvironment", "shell.cancelled", "shell.buildEnvironment"]);
});

test("a build that fails ends the setup with its reason, and one that is stopped leaves it to be asked for again", async () => {
  const made = unbuilt();
  const { controller } = follow(made.shell);
  await settled();

  controller.setUp();
  made.end("failed", "The packages could not be installed: No matching distribution found for torch==9");
  await settled();
  assert.deepEqual(viewOf(controller.state()).banner, {
    kind: "action",
    text: "The packages could not be installed: No matching distribution found for torch==9",
    action: "setup",
    label: "Retry",
    waiting: false,
  });

  controller.setUp();
  controller.stop();
  controller.stop();
  made.end("needed");
  await settled();
  assert.deepEqual(viewOf(controller.state()).banner, { kind: "action", text: "Setup is needed", action: "setup", label: "Set up", waiting: false });
  assert.deepEqual([controller.state().run, controller.state().stopping], [null, false]);
  assert.equal(made.asked.filter((method) => method === "shell.cancelled").length, 1);
  assert.equal(made.asked.some((method) => method.endsWith(".fetch")), false);
});
