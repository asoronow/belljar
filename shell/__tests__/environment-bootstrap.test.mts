// The building of the environment, with scripts in place of `uv` and of the interpreter.
// Nothing here reaches the network or the home of the user.
import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, readFile, readdir, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, test } from "node:test";
import { pathToFileURL } from "node:url";

import type { EnvironmentStatus } from "../api.mjs";
import { bundledDir, createBootstrap, interpreterSource, uvPath, type Bootstrap, type BuildProgress } from "../main/environment/bootstrap.mjs";
import { hasNvidia } from "../main/environment/gpu.mjs";
import { currentPython, layoutOf, readState } from "../main/environment/layout.mjs";
import type { Manifest } from "../main/environment/manifest.mjs";
import { run } from "../main/environment/run.mjs";
import { environmentPython, isOverridden, serverCommand } from "../main/server-command.mjs";
import { APP_ROOT, fixturePython } from "../tools/fixture.mjs";
import { ARCHIVE_FILE, FAKE_PYTHON, FAKE_UV, LOCK_TEXT, manifestOf } from "./environment-fixtures.mjs";

const POSIX = process.platform !== "win32";
const READY: EnvironmentStatus = { state: "ready", problem: null };
const BASE_URL = "https://files.example/environment";

let scratch = "";
let count = 0;

before(async () => {
  scratch = await realpath(await mkdtemp(join(tmpdir(), "belljar-environment-")));
});

after(async () => {
  await rm(scratch, { recursive: true, force: true });
});

interface Scene {
  readonly home: string;
  readonly env: NodeJS.ProcessEnv;
  bootstrap(manifest?: Manifest, nvidia?: boolean): Bootstrap;
  /** The calls of `uv` so far, one line of arguments each. */
  calls(): Promise<string[]>;
}

async function scene(): Promise<Scene> {
  const folder = join(scratch, String(++count));
  const home = join(folder, "home");
  const locks = join(folder, "locks");
  await mkdir(home, { recursive: true });
  await mkdir(locks);
  await writeFile(join(locks, "default.txt"), LOCK_TEXT);
  await writeFile(join(folder, "uv"), FAKE_UV, { mode: 0o755 });
  await writeFile(join(folder, "python"), FAKE_PYTHON, { mode: 0o755 });
  const log = join(folder, "calls.log");
  const env: NodeJS.ProcessEnv = {
    PATH: process.env["PATH"],
    FAKE_UV_LOG: log,
    FAKE_PYTHON: join(folder, "python"),
    REAL_PYTHON: fixturePython(),
    HOME: home,
    PYTHONPATH: "/somewhere/else",
  };
  return {
    home,
    env,
    bootstrap: (manifest = manifestOf(), nvidia = false) =>
      createBootstrap({
        homeDir: home,
        platform: "linux",
        arch: "x64",
        appRoot: APP_ROOT,
        manifest,
        locksDir: locks,
        baseUrl: BASE_URL,
        bundledDir: join(folder, "bundled"),
        env,
        uv: join(folder, "uv"),
        hasNvidia: () => Promise.resolve(nvidia),
        verifyTimeoutMs: 20_000,
      }),
    calls: async () => (existsSync(log) ? (await readFile(log, "utf8")).trim().split("\n") : []),
  };
}

test("an environment is built stage by stage and becomes the one the server runs from", { skip: !POSIX }, async () => {
  const made = await scene();
  const bootstrap = made.bootstrap();
  const told: BuildProgress[] = [];

  assert.deepEqual(await bootstrap.status(), { state: "needed", problem: null });
  assert.equal(currentPython(made.home, "linux"), null);
  const building = bootstrap.build((progress) => told.push(progress));
  assert.deepEqual(await bootstrap.status(), { state: "building", problem: null });
  assert.deepEqual(await building, READY);

  const root = join(made.home, ".belljar", "environment");
  const python = join(root, "1", "env", "bin", "python3");
  assert.equal(currentPython(made.home, "linux"), python);
  assert.deepEqual((await readdir(root)).sort(), ["1", "current.json", "state.json"]);
  assert.deepEqual(await readState(layoutOf(made.home)), { version: "1", lastError: null });
  assert.deepEqual(
    (await made.calls()).map((call) => call.replaceAll(root, "<root>").replace(/ \S+default\.txt$/, " <lock>")),
    ["venv <root>/1/env --python 3.12.16 --no-project --clear", "pip sync --python <root>/1/env/bin/python3 --require-hashes --only-binary :all: <lock>"],
  );
  const listed: unknown = JSON.parse(await readFile(join(root, "1", "python-downloads.json"), "utf8"));
  assert.partialDeepStrictEqual(listed, {
    "cpython-3.12.16-linux-x86_64-gnu": { url: `${BASE_URL}/${encodeURIComponent(ARCHIVE_FILE)}`, sha256: "a".repeat(64) },
  });
  assert.deepEqual(told[0], { stage: "create", fraction: 0 });
  assert.deepEqual(told.at(-1), { stage: "verify", fraction: 1 });
  assert.deepEqual([...new Set(told.map((progress) => progress.stage))], ["create", "install", "verify"]);

  const command = serverCommand({ platform: "linux", homeDir: made.home, appRoot: "/app", env: {}, allowOverrides: false, builtPython: currentPython(made.home, "linux") });
  assert.equal(command.command, python);
  assert.deepEqual(await bootstrap.build(), READY);
  assert.equal((await made.calls()).length, 2, "what is ready is not built again");
});

test("the uv that builds is the pinned one: the resource of a packaged app, the vendored one of a checkout", () => {
  assert.equal(uvPath({ resourcesPath: null, appRoot: "/repo", platform: "darwin", arch: "arm64" }), join("/repo", "vendor", "uv", "darwin-arm64", "uv"));
  assert.equal(uvPath({ resourcesPath: "/app/Resources", appRoot: "/app/Resources/app", platform: "win32", arch: "x64" }), join("/app/Resources", "uv.exe"));
});

test("the interpreter is the archive that came with the app, and with none there the one of the bucket", async () => {
  assert.equal(bundledDir({ resourcesPath: null, appRoot: "/repo", platform: "darwin", arch: "arm64" }), join("/repo", "vendor", "python", "darwin-arm64"));
  assert.equal(bundledDir({ resourcesPath: "/app/Resources", appRoot: "/app/Resources/app", platform: "win32", arch: "x64" }), "/app/Resources");

  const folder = join(scratch, String(++count));
  const from = { bundledDir: folder, baseUrl: BASE_URL };
  assert.equal(interpreterSource(ARCHIVE_FILE, from), `${BASE_URL}/${encodeURIComponent(ARCHIVE_FILE)}`);
  await mkdir(folder);
  await writeFile(join(folder, ARCHIVE_FILE), "");
  assert.equal(interpreterSource(ARCHIVE_FILE, from), pathToFileURL(join(folder, ARCHIVE_FILE)).href);
});

test("without a built environment the server is run from the one kept before, and overrides come first", () => {
  const input = { platform: "linux" as const, homeDir: "/home/u", appRoot: "/app", env: {}, allowOverrides: true };

  assert.equal(serverCommand({ ...input, builtPython: null }).command, environmentPython("linux", "/home/u"));
  assert.equal(serverCommand(input).command, "/home/u/.belljar/benv/bin/python3");
  assert.equal(serverCommand({ ...input, env: { BELLJAR_PYTHON: "/dev/python" }, builtPython: "/built/python3" }).command, "/dev/python");
  assert.equal(isOverridden({ BELLJAR_PYTHON: "/dev/python" }, true), true);
  assert.equal(isOverridden({ BELLJAR_SERVER_COMMAND: '["node","x.mjs"]' }, true), true);
  assert.equal(isOverridden({ BELLJAR_PYTHON: "/dev/python" }, false), false);
  assert.equal(isOverridden({ BELLJAR_PYTHON: "" }, true), false);
});

test("the wheels of the machine's GPU are installed from their index, resolved as the lock was", { skip: !POSIX }, async () => {
  const made = await scene();

  assert.deepEqual(await made.bootstrap(manifestOf({ cuda: true }), true).build(), READY);

  const sync = (await made.calls()).find((call) => call.startsWith("pip sync"));
  assert.match(sync ?? "", /--only-binary :all: --extra-index-url https:\/\/wheels\.example\/cu --index-strategy unsafe-best-match \S+$/);
});

test("an interpreter that cannot be fetched is told as a failed download", { skip: !POSIX }, async () => {
  const made = await scene();
  made.env["FAKE_UV_VENV"] = "fails";

  assert.deepEqual(await made.bootstrap().build(), { state: "failed", problem: "download", reason: "Python could not be set up" });
  assert.equal(currentPython(made.home, "linux"), null);
});

test("a new version whose installation fails leaves the working one in use, and one that builds replaces it", { skip: !POSIX }, async () => {
  const made = await scene();
  assert.deepEqual(await made.bootstrap().build(), READY);
  const first = currentPython(made.home, "linux");
  const next = made.bootstrap(manifestOf({ version: "2" }));

  made.env["FAKE_UV_SYNC"] = "fails";
  assert.deepEqual(await next.status(), { state: "needed", problem: null });
  assert.deepEqual(await next.build(), {
    state: "failed",
    problem: "build",
    reason: "The packages could not be installed: No matching distribution found for torch==9",
  });
  assert.equal((await readState(layoutOf(made.home))).lastError?.stage, "install");
  assert.equal(currentPython(made.home, "linux"), first);

  delete made.env["FAKE_UV_SYNC"];
  assert.deepEqual(await next.build(), READY);
  assert.equal(currentPython(made.home, "linux"), join(made.home, ".belljar", "environment", "2", "env", "bin", "python3"));
  assert.equal(existsSync(first ?? ""), true);
  assert.equal((await readState(layoutOf(made.home))).lastError, null);
});

test("an environment whose server does not answer is not switched to", { skip: !POSIX }, async () => {
  const made = await scene();
  made.env["FAKE_PYTHON_BROKEN"] = "1";

  assert.deepEqual(await made.bootstrap().build(), { state: "failed", problem: "build", reason: "The new environment did not start" });
  assert.equal(currentPython(made.home, "linux"), null);
});

test("a build that is stopped records no failure and can be run again", { skip: !POSIX }, async () => {
  const made = await scene();
  const bootstrap = made.bootstrap();
  made.env["FAKE_UV_SYNC_WAIT"] = "30";

  const building = bootstrap.build();
  while (!(await made.calls()).some((call) => call.startsWith("pip sync"))) {
    await new Promise((resolve) => setTimeout(resolve, 20));
  }
  bootstrap.stop();
  assert.deepEqual(await building, { state: "needed", problem: null });
  assert.equal((await readState(layoutOf(made.home))).lastError, null);

  delete made.env["FAKE_UV_SYNC_WAIT"];
  assert.deepEqual(await bootstrap.build(), READY);
});

test("a list of packages that was changed is not installed", { skip: !POSIX }, async () => {
  const made = await scene();
  await writeFile(join(made.home, "..", "locks", "default.txt"), `${LOCK_TEXT}evil==1.0\n`);

  assert.deepEqual(await made.bootstrap().build(), {
    state: "failed",
    problem: "build",
    reason: "The packages could not be installed: the list of packages is not the one of the manifest",
  });
  assert.equal((await made.calls()).some((call) => call.startsWith("pip sync")), false);
});

test("nothing can be built from a manifest that is not published, or for another machine", async () => {
  const made = await scene();
  const unpublished = made.bootstrap(manifestOf({ published: false }));
  const elsewhere = createBootstrap({
    homeDir: made.home,
    platform: "darwin",
    arch: "x64",
    appRoot: made.home,
    manifest: manifestOf(),
    locksDir: made.home,
    baseUrl: BASE_URL,
    bundledDir: join(scratch, "bundled"),
    env: made.env,
    uv: join(made.home, "..", "uv"),
    hasNvidia: () => Promise.resolve(false),
  });

  for (const bootstrap of [unpublished, elsewhere]) {
    assert.deepEqual(await bootstrap.status(), { state: "unavailable", problem: null });
    assert.deepEqual(await bootstrap.build(), { state: "unavailable", problem: null });
  }
  assert.deepEqual(await made.calls(), []);
  assert.equal(existsSync(join(made.home, ".belljar")), false);
});

test("a state or a pointer that cannot be read counts as none", async () => {
  const made = await scene();
  const root = join(made.home, ".belljar", "environment");
  await mkdir(root, { recursive: true });
  for (const [state, current] of [
    ["not json", "not json"],
    ['{"schema":1,"version":"../../x","last_error":null}', '{"schema":1,"version":"../../x"}'],
    ['{"schema":9}', '{"schema":1,"version":"1"}'],
  ] as const) {
    await writeFile(join(root, "state.json"), state);
    await writeFile(join(root, "current.json"), current);

    assert.deepEqual(await readState(layoutOf(made.home)), { version: null, lastError: null });
    assert.equal(currentPython(made.home, "linux"), null);
  }
});

test("a command is run with its arguments as they are, and its end is told", { skip: !POSIX }, async () => {
  const env = { PATH: process.env["PATH"] };

  const echoed = await run("/bin/echo", ["$(id)", "; ls", "`x`", "a b"], { env });
  const failed = await run("/bin/sh", ["-c", "echo out; echo err >&2; exit 4"], { env });
  const missing = await run(join(scratch, "no-such-command"), [], { env });
  const slow = await run("/bin/sleep", ["30"], { env, timeoutMs: 100 });

  assert.deepEqual(echoed, { status: 0, tail: "$(id) ; ls `x` a b\n" });
  assert.equal(failed.status, 4);
  assert.match(failed.tail, /out/);
  assert.match(failed.tail, /err/);
  assert.equal(missing.status, null);
  assert.equal(slow.status, null);
});

test("an NVIDIA GPU is one its driver lists, and is only asked for where its wheels are", { skip: !POSIX }, async () => {
  const folder = join(scratch, String(++count));
  await mkdir(folder);
  const lists = join(folder, "lists");
  const fails = join(folder, "fails");
  await writeFile(lists, '#!/bin/sh\necho "GPU 0: NVIDIA GeForce RTX 4090 (UUID: GPU-0)"\n', { mode: 0o755 });
  await writeFile(fails, '#!/bin/sh\necho "NVIDIA-SMI has failed"\nexit 9\n', { mode: 0o755 });
  const env = { PATH: process.env["PATH"] };

  assert.equal(await hasNvidia("linux", env, lists), true);
  assert.equal(await hasNvidia("win32", env, lists), true);
  assert.equal(await hasNvidia("darwin", env, lists), false);
  assert.equal(await hasNvidia("linux", env, fails), false);
  assert.equal(await hasNvidia("linux", env, join(folder, "absent")), false);
});
