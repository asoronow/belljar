import assert from "node:assert/strict";
import { createServer, type Server } from "node:http";
import { after, before, test } from "node:test";

import {
  createUpdater,
  handleSquirrelStartup,
  isNewer,
  newerIn,
  squirrelEvent,
  type BackgroundUpdater,
  type UpdaterOptions,
} from "../main/updates.mjs";
import { AFTER_THE_JOB, updateNotice } from "../renderer/update-model.mjs";
import { invoke, targets } from "./bridge-targets.mjs";

/** What the local feed answers for each path; a path it has not is answered 404. */
const served = new Map<string, string>();
const asked: string[] = [];
let server: Server;
let releasesUrl = "";

before(async () => {
  server = createServer((request, response) => {
    asked.push(request.url ?? "");
    const body = served.get(request.url ?? "");
    response.writeHead(body === undefined ? 404 : 200, { "content-type": "application/json" });
    response.end(body ?? "");
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const address = server.address();
  assert.ok(address !== null && typeof address === "object");
  releasesUrl = `http://127.0.0.1:${String(address.port)}/releases`;
});

after(async () => {
  await new Promise((resolve) => server.close(resolve));
});

function options(extra: Partial<UpdaterOptions> = {}): UpdaterOptions & { readonly opened: string[]; readonly logged: string[] } {
  const opened: string[] = [];
  const logged: string[] = [];
  return {
    platform: "darwin",
    arch: "arm64",
    version: "12.0.0",
    releasesUrl,
    background: null,
    open: (url) => opened.push(url),
    log: (line) => logged.push(line),
    opened,
    logged,
    ...extra,
  };
}

class FakeBackground implements BackgroundUpdater {
  readonly calls: string[] = [];
  private readonly listeners = new Map<string, (error: Error) => void>();
  failing = false;

  setFeedURL(given: { url: string }): void {
    this.calls.push(`feed ${given.url}`);
  }

  checkForUpdates(): void {
    this.calls.push("check");
    if (this.failing) {
      throw new Error("Can not find Squirrel");
    }
  }

  quitAndInstall(): void {
    this.calls.push("install");
  }

  on(event: "update-downloaded" | "error", listener: (() => void) | ((error: Error) => void)): this {
    this.listeners.set(event, listener);
    return this;
  }

  emit(event: "update-downloaded" | "error", error = new Error("the feed cannot be reached")): void {
    this.listeners.get(event)?.(error);
  }
}

test("a version is newer by its three numbers and by nothing else", () => {
  assert.equal(isNewer("12.0.1", "12.0.0"), true);
  assert.equal(isNewer("12.10.0", "12.9.9"), true);
  assert.equal(isNewer("v13.0.0", "12.9.9"), true);
  for (const [candidate, than] of [
    ["12.0.0", "12.0.0"],
    ["11.9.9", "12.0.0"],
    ["12.1", "12.0.0"],
    ["13.0.0-beta.1", "12.0.0"],
    ["latest", "12.0.0"],
    ["13.0.0", "dev"],
  ] as const) {
    assert.equal(isNewer(candidate, than), false, `${candidate} over ${than}`);
  }
});

test("a latest.json is taken only when it points into the folder it was read from", () => {
  const folder = "https://example.org/releases/darwin-arm64";
  assert.deepEqual(newerIn({ version: "12.1.0", url: `${folder}/Belljar-12.1.0-arm64.dmg` }, "12.0.0", folder), {
    version: "12.1.0",
    url: `${folder}/Belljar-12.1.0-arm64.dmg`,
  });
  for (const latest of [
    { version: "12.0.0", url: `${folder}/Belljar.dmg` },
    { version: "12.1.0", url: "https://elsewhere.example/Belljar.dmg" },
    { version: "12.1.0", url: `${folder}/../other/Belljar.dmg` },
    { version: "12.1.0", url: `${folder}/` },
    { version: "12.1.0", url: `${folder}/a/b.dmg` },
    { version: "12.1.0", url: `${folder}/x.dmg?to=elsewhere` },
    { version: "12.1.0" },
    { version: 13, url: `${folder}/Belljar.dmg` },
    null,
    "12.1.0",
  ]) {
    assert.equal(newerIn(latest, "12.0.0", folder), null, JSON.stringify(latest));
  }
});

test("where nothing updates in the background, a newer version of the feed is offered as a download", async () => {
  const given = options();
  const updater = createUpdater(given);
  const dmg = `${releasesUrl}/darwin-arm64/Belljar-12.1.0-arm64.dmg`;
  served.set("/releases/darwin-arm64/latest.json", JSON.stringify({ version: "12.1.0", url: dmg }));

  assert.deepEqual(updater.status(), { state: "none" });
  updater.apply();
  assert.deepEqual(given.opened, []);

  assert.deepEqual(await updater.check(), { state: "available" });
  assert.equal(asked.at(-1), "/releases/darwin-arm64/latest.json");
  updater.apply();
  assert.deepEqual(given.opened, [dmg]);
  assert.deepEqual(given.logged, []);

  served.set("/releases/darwin-arm64/latest.json", JSON.stringify({ version: "12.0.0", url: dmg }));
  assert.deepEqual(await updater.check(), { state: "none" }, "a feed that no longer tells of a newer one takes the offer back");
});

test("a feed that is not there, is not JSON or is too large is as if there were no update, and is logged", async () => {
  const given = options({ platform: "linux", arch: "x64" });
  const updater = createUpdater(given);

  assert.deepEqual(await updater.check(), { state: "none" });
  served.set("/releases/linux-x64/latest.json", "not json");
  assert.deepEqual(await updater.check(), { state: "none" });
  served.set("/releases/linux-x64/latest.json", JSON.stringify({ version: "99.0.0", url: "x".repeat(20_000) }));
  assert.deepEqual(await updater.check(), { state: "none" });

  assert.equal(given.logged.length, 3);
  assert.ok(given.logged.every((line) => line.startsWith("update: ")));
  assert.deepEqual(given.opened, []);
});

test("an update downloaded in the background is ready, and is installed when it is applied", async () => {
  const background = new FakeBackground();
  const given = options({ platform: "win32", arch: "x64", background });
  const updater = createUpdater(given);
  const before = asked.length;

  assert.deepEqual(await updater.check(), { state: "none" });
  assert.deepEqual(await updater.check(), { state: "none" });
  assert.deepEqual(background.calls, [`feed ${releasesUrl}/win32-x64`, "check", "check"]);
  assert.equal(asked.length, before, "the feed is read by the updater of the platform, not by the app");
  updater.apply();
  assert.deepEqual(background.calls.includes("install"), false);

  background.emit("update-downloaded");
  assert.deepEqual(updater.status(), { state: "ready" });
  updater.apply();
  assert.equal(background.calls.at(-1), "install");
  assert.deepEqual(given.opened, []);
});

test("a background update that fails stays silent but for the log", async () => {
  const background = new FakeBackground();
  background.failing = true;
  const given = options({ platform: "win32", arch: "x64", background });
  const updater = createUpdater(given);

  assert.deepEqual(await updater.check(), { state: "none" });
  background.emit("error");

  assert.deepEqual(given.logged, ["update: Can not find Squirrel", "update: the feed cannot be reached"]);
  assert.deepEqual(updater.status(), { state: "none" });
});

test("the starts the Windows installer makes are answered with its shortcuts, and no other start is", async () => {
  const exe = "C:\\Users\\a\\AppData\\Local\\belljar\\app-12.0.0\\Belljar.exe";
  const update = "C:\\Users\\a\\AppData\\Local\\belljar\\Update.exe";
  const ran: [string, readonly string[]][] = [];
  const startup = (platform: NodeJS.Platform, ...argv: string[]): Promise<boolean> =>
    handleSquirrelStartup({
      platform,
      argv: [exe, ...argv],
      execPath: exe,
      run: (command, args) => {
        ran.push([command, args]);
        return command === "fails" ? Promise.reject(new Error("no")) : Promise.resolve();
      },
    });

  assert.equal(await startup("win32"), false);
  assert.equal(await startup("win32", "--squirrel-firstrun"), false);
  assert.equal(await startup("win32", "C:\\data\\brain"), false);
  assert.equal(await startup("darwin", "--squirrel-install"), false);
  assert.deepEqual(ran, []);
  assert.equal(squirrelEvent("win32", [exe, "--squirrel-updated", "12.0.0"]), "--squirrel-updated");

  assert.equal(await startup("win32", "--squirrel-install", "12.0.0"), true);
  assert.equal(await startup("win32", "--squirrel-updated", "12.0.1"), true);
  assert.equal(await startup("win32", "--squirrel-uninstall", "12.0.1"), true);
  assert.equal(await startup("win32", "--squirrel-obsolete", "12.0.0"), true);
  assert.deepEqual(ran, [
    [update, ["--createShortcut", "Belljar.exe"]],
    [update, ["--createShortcut", "Belljar.exe"]],
    [update, ["--removeShortcut", "Belljar.exe"]],
  ]);
});

test("the window asks of updates through the bridge, and none is applied while a job runs", async () => {
  const calls: string[] = [];
  let finish: (value: unknown) => void = () => undefined;
  const server = {
    ...targets(() => new Promise((resolve) => (finish = resolve))),
    updates: {
      status: () => ({ state: "ready" as const }),
      check: () => {
        calls.push("check");
        return Promise.resolve({ state: "ready" as const });
      },
      apply: () => {
        calls.push("apply");
      },
    },
  };
  const { createBridge } = await import("../main/bridge.mjs");
  const bridge = createBridge(server);

  assert.deepEqual(await bridge("shell.update", undefined), { ok: true, result: { state: "ready" } });
  assert.deepEqual(calls, []);
  assert.deepEqual(await bridge("shell.update", { check: true }), { ok: true, result: { state: "ready" } });
  assert.deepEqual(calls, ["check"]);
  assert.equal((await bridge("shell.update", { check: "yes" })).ok, false);

  const job = bridge("models.fetch", undefined);
  const refused = await bridge("shell.applyUpdate", undefined);
  assert.equal(!refused.ok && refused.error.kind, "refused");
  assert.deepEqual(calls, ["check"]);
  finish("done");
  await job;
  assert.deepEqual(await bridge("shell.applyUpdate", undefined), { ok: true, result: null });
  assert.deepEqual(calls, ["check", "apply"]);

  assert.deepEqual(await invoke(targets(), "shell.update", { check: true }), { ok: true, result: { state: "none" } });
});

test("the window names an update by how it is come by", () => {
  assert.deepEqual(updateNotice({ state: "ready" }), { text: "An update is ready", action: "Restart to update" });
  assert.deepEqual(updateNotice({ state: "available" }), { text: "A new version is available", action: "Download" });
  for (const none of [{ state: "none" }, { state: "other" }, null, "ready"]) {
    assert.equal(updateNotice(none), null);
  }
  assert.notEqual(AFTER_THE_JOB, "");
});
