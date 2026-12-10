// The building of the environment, against archives served from this machine and a script in
// place of the interpreter. Nothing here reaches the network or the home of the user.
import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, readFile, readdir, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, afterEach, before, test } from "node:test";

import type { EnvironmentStatus } from "../api.mjs";
import { createBootstrap, packagesAfter, packagesIn, type Bootstrap, type BuildProgress } from "../main/environment/bootstrap.mjs";
import { hasNvidia } from "../main/environment/gpu.mjs";
import { currentPython, layoutOf, readState } from "../main/environment/layout.mjs";
import type { Manifest } from "../main/environment/manifest.mjs";
import { run } from "../main/environment/run.mjs";
import { environmentPython, isOverridden, serverCommand } from "../main/server-command.mjs";
import { FAKE_SERVER, LOCK_TEXT, interpreterArchive, manifestOf, serveFiles, type FileServer } from "./environment-fixtures.mjs";

const POSIX = process.platform !== "win32";
const READY: EnvironmentStatus = { state: "ready", problem: null };
const ARCHIVE = interpreterArchive();
const FILE = "/environment/cpython-3.12+test-install_only.tar.gz";

let scratch = "";
let count = 0;
const servers: FileServer[] = [];

before(async () => {
  scratch = await realpath(await mkdtemp(join(tmpdir(), "belljar-environment-")));
});

after(async () => {
  await rm(scratch, { recursive: true, force: true });
});

afterEach(async () => {
  for (const server of servers.splice(0)) {
    await server.close();
  }
});

interface Scene {
  readonly home: string;
  readonly log: string;
  readonly server: FileServer;
  readonly env: NodeJS.ProcessEnv;
  bootstrap(manifest?: Manifest, change?: { nvidia?: boolean; archive?: Buffer }): Bootstrap;
  /** The calls of the interpreter so far, one line of arguments each. */
  calls(): Promise<string[]>;
}

async function scene(archive: Buffer = ARCHIVE): Promise<Scene> {
  const folder = join(scratch, String(++count));
  const home = join(folder, "home");
  const locks = join(folder, "locks");
  await mkdir(home, { recursive: true });
  await mkdir(locks);
  await writeFile(join(locks, "default.txt"), LOCK_TEXT);
  const server = await serveFiles(new Map([[FILE, archive]]));
  servers.push(server);
  const log = join(folder, "calls.log");
  const env: NodeJS.ProcessEnv = {
    PATH: process.env["PATH"],
    FAKE_PYTHON_LOG: log,
    FAKE_NODE: process.execPath,
    FAKE_SERVER_PATH: FAKE_SERVER,
    PYTHONPATH: "/somewhere/else",
    PIP_INDEX_URL: "https://elsewhere.example/simple",
  };
  return {
    home,
    log,
    server,
    env,
    bootstrap: (manifest = manifestOf(archive), change = {}) =>
      createBootstrap({
        homeDir: home,
        platform: "linux",
        arch: "x64",
        appRoot: folder,
        manifest,
        locksDir: locks,
        baseUrl: server.url,
        env,
        hasNvidia: () => Promise.resolve(change.nvidia ?? false),
        verifyTimeoutMs: 20_000,
      }),
    calls: async () => (existsSync(log) ? (await readFile(log, "utf8")).trim().split("\n") : []),
  };
}

test("an environment is built step by step and becomes the one the server runs from", { skip: !POSIX }, async () => {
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
  assert.deepEqual((await readdir(root)).sort(), ["1", "current.json", "downloads", "state.json"]);
  assert.deepEqual((await readdir(join(root, "1"))).sort(), ["env", "python"]);
  assert.deepEqual(await readState(layoutOf(made.home)), {
    version: "1",
    steps: ["download", "unpack", "create", "install", "verify", "switch"],
    lastError: null,
    created: ["1"],
  });
  const calls = await made.calls();
  assert.deepEqual(
    calls.map((call) => call.replaceAll(root, "<root>").replace(/ -r .*$/, " -r <lock>")),
    [
      "-I -m venv <root>/1/env",
      "-m pip --isolated install --no-input --disable-pip-version-check --progress-bar raw --require-hashes --only-binary :all: -r <lock>",
      "-m belljar.server",
    ],
  );
  assert.deepEqual(told[0], { stage: "download", counted: null, fraction: 0 });
  assert.deepEqual(told.at(-1), { stage: "switch", counted: null, fraction: 1 });
  assert.deepEqual([...new Set(told.map((progress) => progress.stage))], ["download", "unpack", "create", "install", "verify", "switch"]);
  const fractions = told.map((progress) => progress.fraction);
  assert.deepEqual(fractions, [...fractions].sort((a, b) => a - b));
  assert.ok(told.some((progress) => progress.stage === "download" && progress.counted?.of === ARCHIVE.length), "the download counts its bytes");
  const installing = told.filter((progress) => progress.stage === "install").map((progress) => progress.counted);
  assert.deepEqual(installing, [null, { done: 0, of: 1 }, { done: 1, of: 1 }, null], "the install counts its packages, then writes them");

  const command = serverCommand({ platform: "linux", homeDir: made.home, appRoot: "/app", env: {}, allowOverrides: false, builtPython: currentPython(made.home, "linux") });
  assert.equal(command.command, python);
  assert.deepEqual(await bootstrap.build(), READY);
  assert.equal((await made.calls()).length, 3, "what is ready is not built again");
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

test("the wheels of the machine's GPU are installed from their index", { skip: !POSIX }, async () => {
  const made = await scene();

  assert.deepEqual(await made.bootstrap(manifestOf(ARCHIVE, { cuda: true }), { nvidia: true }).build(), READY);

  const install = (await made.calls()).find((call) => call.includes("-m pip"));
  assert.match(install ?? "", /--only-binary :all: --extra-index-url https:\/\/wheels\.example\/cu -r /);
});

test("with a folder of wheels that holds everything, nothing is fetched for the installation", { skip: !POSIX }, async () => {
  const made = await scene();
  const wheels = join(made.home, ".belljar", "environment", "wheels");
  await mkdir(wheels, { recursive: true });
  made.env["FAKE_WHEELS"] = "complete";

  assert.deepEqual(await made.bootstrap(manifestOf(ARCHIVE, { cuda: true }), { nvidia: true }).build(), READY);

  const installs = (await made.calls()).filter((call) => call.includes("-m pip"));
  assert.equal(installs.length, 2);
  assert.match(installs[0] ?? "", new RegExp(`--no-index --find-links ${wheels} -r \\S+ --dry-run$`));
  assert.match(installs[1] ?? "", new RegExp(`--no-index --find-links ${wheels} -r \\S+$`));
  assert.equal(existsSync(join(wheels, "..", "1")), true);
});

test("a folder of wheels that lacks one is passed over", { skip: !POSIX }, async () => {
  const made = await scene();
  await mkdir(join(made.home, ".belljar", "environment", "wheels"), { recursive: true });

  assert.deepEqual(await made.bootstrap().build(), READY);

  const installs = (await made.calls()).filter((call) => call.includes("-m pip"));
  assert.equal(installs.length, 2);
  assert.doesNotMatch(installs[1] ?? "", /--no-index/);
});

test("the packages of an install are counted from the list, less those pip leaves out for this machine", () => {
  const of = packagesIn("# made by a tool\nnumpy==2.0.0 \\\n    --hash=sha256:00\ncolorama==0.4.6 ; sys_platform == 'win32' \\\n    --hash=sha256:11\ntorch[opt]==2.9.0\n");
  const lines = ["Ignoring colorama: markers 'sys_platform == \"win32\"' don't match your environment", "Collecting numpy==2.0.0", "  Downloading numpy.whl (5 MB)", "Progress 10 of 20", "Collecting torch==2.9.0", "Collecting more"];

  assert.equal(of, 3);
  assert.deepEqual(lines.reduce(packagesAfter, { done: 0, of }), { done: 2, of: 2 });
});

test("an archive that is not the one of the manifest is refused before anything is unpacked", { skip: !POSIX }, async () => {
  const made = await scene();
  const bootstrap = made.bootstrap(manifestOf(ARCHIVE, { sha256: "0".repeat(64) }));

  assert.partialDeepStrictEqual(await bootstrap.build(), { state: "failed", problem: "download" });

  const state = await readState(layoutOf(made.home));
  assert.deepEqual([state.steps, state.lastError?.step, state.lastError?.reason], [[], "download", "mismatch"]);
  assert.deepEqual(await readdir(join(made.home, ".belljar", "environment", "1")), []);
  assert.deepEqual(await made.calls(), []);
  assert.deepEqual(await bootstrap.status(), { state: "failed", problem: "download", reason: "The download is not the file that was expected" });
});

test("an archive that would write outside its folder fails the build and leaves nothing", { skip: !POSIX }, async () => {
  const archive = interpreterArchive([{ name: "python/../../../escaped", data: "x" }]);
  const made = await scene(archive);

  assert.partialDeepStrictEqual(await made.bootstrap(manifestOf(archive)).build(), { state: "failed", problem: "build" });

  const state = await readState(layoutOf(made.home));
  assert.deepEqual([state.steps, state.lastError?.step, state.lastError?.reason], [["download"], "unpack", "archive"]);
  assert.deepEqual(await readdir(join(made.home, ".belljar", "environment", "1")), []);
  assert.equal(existsSync(join(made.home, ".belljar", "escaped")), false);
  assert.equal(existsSync(join(made.home, "escaped")), false);
});

test("a failed installation is taken up at the installation, with what was done before kept", { skip: !POSIX }, async () => {
  const made = await scene();
  const bootstrap = made.bootstrap();
  made.env["FAKE_PIP"] = "fails";

  assert.deepEqual(await bootstrap.build(), {
    state: "failed",
    problem: "build",
    reason: "The packages could not be installed: No matching distribution found for torch==9",
  });
  const failed = await readState(layoutOf(made.home));
  assert.deepEqual([failed.steps, failed.lastError?.step, failed.lastError?.reason], [["download", "unpack", "create"], "install", "command"]);
  assert.match(failed.lastError?.detail ?? "", /No matching distribution found/);
  assert.equal(currentPython(made.home, "linux"), null);

  delete made.env["FAKE_PIP"];
  assert.deepEqual(await bootstrap.build(), READY);

  const calls = await made.calls();
  assert.equal(calls.filter((call) => call.includes("-m venv")).length, 1);
  assert.equal(calls.filter((call) => call.includes("-m pip")).length, 2);
  assert.equal(made.server.requests.length, 1, "the archive is not fetched twice");
  assert.equal((await readState(layoutOf(made.home))).lastError, null);
});

test("an environment whose server does not answer is not switched to", { skip: !POSIX }, async () => {
  const made = await scene();
  made.env["FAKE_SERVER"] = "broken";

  assert.partialDeepStrictEqual(await made.bootstrap().build(), { state: "failed", problem: "build" });

  const state = await readState(layoutOf(made.home));
  assert.deepEqual([state.steps.at(-1), state.lastError?.step, state.lastError?.reason], ["install", "verify", "verify"]);
  assert.equal(currentPython(made.home, "linux"), null);
});

test("a new version that fails leaves the working one in use, and one that builds replaces it", { skip: !POSIX }, async () => {
  const made = await scene();
  assert.deepEqual(await made.bootstrap().build(), READY);
  const first = currentPython(made.home, "linux");
  const next = made.bootstrap(manifestOf(ARCHIVE, { version: "2" }));

  made.env["FAKE_PIP"] = "fails";
  assert.deepEqual(await next.status(), { state: "needed", problem: null });
  assert.partialDeepStrictEqual(await next.build(), { state: "failed", problem: "build" });
  assert.equal(currentPython(made.home, "linux"), first);

  delete made.env["FAKE_PIP"];
  assert.deepEqual(await next.build(), READY);
  assert.equal(currentPython(made.home, "linux"), join(made.home, ".belljar", "environment", "2", "env", "bin", "python3"));
  assert.equal(existsSync(first ?? ""), true);
  assert.deepEqual((await readState(layoutOf(made.home))).created, ["1", "2"]);
});

test("a build that is stopped records no failure and is taken up where it stopped", { skip: !POSIX }, async () => {
  const made = await scene();
  const bootstrap = made.bootstrap();
  made.env["FAKE_PIP_WAIT"] = "30";

  const building = bootstrap.build();
  while (!(await made.calls()).some((call) => call.includes("-m pip") && !call.includes("--dry-run"))) {
    await new Promise((resolve) => setTimeout(resolve, 20));
  }
  bootstrap.stop();
  assert.deepEqual(await building, { state: "needed", problem: null });
  const stopped = await readState(layoutOf(made.home));
  assert.deepEqual([stopped.steps, stopped.lastError], [["download", "unpack", "create"], null]);

  delete made.env["FAKE_PIP_WAIT"];
  assert.deepEqual(await bootstrap.build(), READY);
  assert.equal((await made.calls()).filter((call) => call.includes("-m venv")).length, 1);
});

test("a step whose work is gone is done again, and those after it", { skip: !POSIX }, async () => {
  const made = await scene();
  const bootstrap = made.bootstrap();
  made.env["FAKE_SERVER"] = "broken";
  await bootstrap.build();
  await rm(join(made.home, ".belljar", "environment", "1", "python"), { recursive: true });

  delete made.env["FAKE_SERVER"];
  assert.deepEqual(await bootstrap.build(), READY);

  const calls = await made.calls();
  assert.equal(calls.filter((call) => call.includes("-m venv")).length, 2);
  assert.equal(calls.filter((call) => call.includes("-m pip")).length, 2);
});

test("a list of packages that was changed is not installed", { skip: !POSIX }, async () => {
  const made = await scene();
  await writeFile(join(made.home, "..", "locks", "default.txt"), `${LOCK_TEXT}evil==1.0\n`);

  assert.partialDeepStrictEqual(await made.bootstrap().build(), { state: "failed", problem: "build" });

  assert.equal((await readState(layoutOf(made.home))).lastError?.reason, "mismatch");
  assert.equal((await made.calls()).some((call) => call.includes("-m pip")), false);
});

test("a download that fails is told as one, and the next build takes it up", { skip: !POSIX }, async () => {
  const made = await scene();
  const bootstrap = made.bootstrap();
  made.server.cutAfter = 300;

  assert.partialDeepStrictEqual(await bootstrap.build(), { state: "failed", problem: "download" });
  assert.deepEqual(await bootstrap.build(), READY);

  assert.match(made.server.requests[1]?.[1] ?? "", /^bytes=\d+-$/);
});

test("nothing can be built from a manifest that is not published, or for another machine", async () => {
  const made = await scene();
  const unpublished = made.bootstrap(manifestOf(ARCHIVE, { published: false }));
  const elsewhere = createBootstrap({
    homeDir: made.home,
    platform: "darwin",
    arch: "x64",
    appRoot: made.home,
    manifest: manifestOf(ARCHIVE),
    locksDir: made.home,
    baseUrl: made.server.url,
    env: made.env,
    hasNvidia: () => Promise.resolve(false),
  });

  for (const bootstrap of [unpublished, elsewhere]) {
    assert.deepEqual(await bootstrap.status(), { state: "unavailable", problem: null });
    assert.deepEqual(await bootstrap.build(), { state: "unavailable", problem: null });
  }
  assert.deepEqual(made.server.requests, []);
  assert.equal(existsSync(join(made.home, ".belljar")), false);
});

test("a reset removes what was built here and nothing else", { skip: !POSIX }, async () => {
  const made = await scene();
  const bootstrap = made.bootstrap();
  await bootstrap.build();
  const belljar = join(made.home, ".belljar");
  await mkdir(join(belljar, "benv", "bin"), { recursive: true });
  await writeFile(join(belljar, "benv", "bin", "python3"), "old");
  await mkdir(join(belljar, "environment", "mine"));
  await writeFile(join(belljar, "environment", "mine", "kept"), "kept");
  await mkdir(join(belljar, "environment", "wheels"));

  await bootstrap.reset();

  assert.deepEqual((await readdir(join(belljar, "environment"))).sort(), ["downloads", "mine", "state.json", "wheels"]);
  assert.equal(await readFile(join(belljar, "benv", "bin", "python3"), "utf8"), "old");
  assert.equal(currentPython(made.home, "linux"), null);
  assert.deepEqual(await bootstrap.status(), { state: "needed", problem: null });
  assert.equal(serverCommand({ platform: "linux", homeDir: made.home, appRoot: "/app", env: {}, allowOverrides: false, builtPython: currentPython(made.home, "linux") }).command, join(belljar, "benv", "bin", "python3"));
});

test("a state or a pointer that cannot be read counts as none", async () => {
  const made = await scene();
  const root = join(made.home, ".belljar", "environment");
  await mkdir(root, { recursive: true });
  for (const [state, current] of [
    ["not json", "not json"],
    ['{"schema":1,"version":"../../x","steps":[],"last_error":null,"created":["../.."]}', '{"schema":1,"version":"../../x"}'],
    ['{"schema":9}', '{"schema":1,"version":"1"}'],
  ] as const) {
    await writeFile(join(root, "state.json"), state);
    await writeFile(join(root, "current.json"), current);

    assert.deepEqual(await readState(layoutOf(made.home)), { version: null, steps: [], lastError: null, created: [] });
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
