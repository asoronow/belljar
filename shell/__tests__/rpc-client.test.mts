// The client of the main process on the real server, each server in a home of the test's own.
import assert from "node:assert/strict";
import { mkdir, mkdtemp, realpath, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, afterEach, before, test } from "node:test";

import { isRecord, type JobProgress, type ServerStatus } from "../api.mjs";
import { RpcClient, RpcError, RpcTimeoutError, ServerGoneError, type RpcClientOptions } from "../main/rpc-client.mjs";
import type { ServerCommand } from "../main/server-command.mjs";
import { fixtureServer, makeFixtureProject, type FixtureProject } from "../tools/fixture.mjs";

const TIME_LIMIT_MS = 20_000;
/** Enough images that making a project of them takes far longer than the time limit a test gives it. */
const MANY = 300;

let scratch = "";
let home = "";
let server: ServerCommand;
let few: FixtureProject;
let many: FixtureProject;
/** One client the tests that only call share. */
let shared: RpcClient;
const sharedStatuses: ServerStatus[] = [];
const started: RpcClient[] = [];

function client(options: Partial<RpcClientOptions> = {}): RpcClient {
  const made = new RpcClient({ ...server, restartDelayMs: 5, ...options });
  started.push(made);
  return made;
}

function reached(of: RpcClient, wanted: ServerStatus): Promise<void> {
  return new Promise((resolve, reject) => {
    if (of.status === wanted) {
      resolve();
      return;
    }
    const limit = setTimeout(() => {
      reject(new Error(`the server was never ${wanted}; it is ${of.status}`));
    }, TIME_LIMIT_MS);
    const listener = (status: ServerStatus): void => {
      if (status === wanted) {
        clearTimeout(limit);
        of.off("status", listener);
        resolve();
      }
    };
    of.on("status", listener);
  });
}

function statuses(of: RpcClient): ServerStatus[] {
  const seen: ServerStatus[] = [];
  of.on("status", (status) => seen.push(status));
  return seen;
}

function isRunning(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

/** End the server of a client as a crash does, and wait for the client to have seen it. */
async function crash(of: RpcClient): Promise<void> {
  const pid = of.pid;
  assert.ok(pid !== null);
  process.kill(pid, "SIGKILL");
  await reached(of, "restarting");
}

before(async () => {
  scratch = await realpath(await mkdtemp(join(tmpdir(), "belljar-client-")));
  home = join(scratch, "home");
  await mkdir(home);
  server = fixtureServer(home);
  few = makeFixtureProject(server, home, join(scratch, "few"), { stage: "created" });
  many = makeFixtureProject(server, home, join(scratch, "many"), { stage: "images", sections: MANY });
  shared = new RpcClient(server);
  shared.on("status", (status) => sharedStatuses.push(status));
  shared.start();
  await reached(shared, "ready");
});

afterEach(async () => {
  for (const made of started.splice(0)) {
    made.killNow();
    await made.stop();
  }
});

after(async () => {
  await shared.stop();
  await rm(scratch, { recursive: true, force: true });
});

test("the server is starting until it answers a ping, then ready, and a call resolves with the result of its request", async () => {
  assert.deepEqual(sharedStatuses, ["starting", "ready"]);
  assert.equal(await shared.call("ping"), "pong");
});

test("an error response rejects the call with its code, message and data", async () => {
  const refused = "detection.confidence_threshold: Input should be less than or equal to 1";

  await assert.rejects(shared.call("settings.set", { values: { detection: { confidence_threshold: 1.5 } } }), (error) => {
    assert.ok(error instanceof RpcError);
    assert.deepEqual([error.code, error.message, error.data], [-32602, `Invalid params for settings.set: ${refused}`, refused]);
    return true;
  });
  await assert.rejects(shared.call("no.such.method"), (error) => error instanceof RpcError && error.code === -32601);
  assert.equal(await shared.call("ping"), "pong");
});

test("the progress of a request is told to that request, before its result", async () => {
  const events: (JobProgress | string)[] = [];

  const request = shared.request("view.build_tiles", { folder: few.project, sections: ["s1"] }, { onProgress: (progress) => events.push(progress) });
  events.push(JSON.stringify(await request.result));

  assert.deepEqual(events, [
    { current: 0, total: 0, message: "Started", section: null, started: true },
    { current: 0, total: 1, message: "Building the tiles of s1", section: "s1", started: false },
    { current: 1, total: 1, message: "Done", section: null, started: false },
    JSON.stringify({ built: ["s1"], current: [], failed: [] }),
  ]);
});

test("a frame far longer than one read of the pipe is put together whole", async () => {
  const answer = await shared.call("view.regions", { project: few.project });

  assert.ok(isRecord(answer) && Array.isArray(answer["regions"]));
  assert.ok(JSON.stringify(answer).length > 65_536);
});

test("a call given a time limit is rejected when the limit passes, and the server goes on", async () => {
  const pid = shared.pid;
  const folder = join(scratch, "late");

  await assert.rejects(shared.call("project.create", { folder, images: many.images }, { timeoutMs: 1 }), RpcTimeoutError);

  assert.equal(await shared.call("ping", undefined, { timeoutMs: TIME_LIMIT_MS }), "pong");
  // Jobs run one at a time, so this one is answered after the creation ended.
  await shared.call("view.build_tiles", { folder: few.project, sections: ["s2"] });
  const opened = await shared.call("project.open", { folder });
  assert.ok(isRecord(opened) && Array.isArray(opened["sections"]) && opened["sections"].length === MANY, "the request went on to its end");
  assert.deepEqual([shared.pid, shared.status], [pid, "ready"]);
});

test("a call made while no server is running is rejected", async () => {
  const rpc = client();

  await assert.rejects(rpc.call("ping"), ServerGoneError);
});

test("a server that dies rejects the calls in flight and is started again, however often outside the window", async () => {
  const rpc = client({ maxRestarts: 1, restartWindowMs: 1 });
  const seen = statuses(rpc);
  rpc.start();
  await reached(rpc, "ready");
  const first = rpc.pid;

  const inFlight = rpc.call("project.create", { folder: join(scratch, "never"), images: many.images });
  await Promise.all([assert.rejects(inFlight, ServerGoneError), crash(rpc)]);
  await reached(rpc, "ready");
  await crash(rpc);
  await reached(rpc, "ready");

  assert.deepEqual(seen, ["starting", "ready", "restarting", "ready", "restarting", "ready"]);
  assert.notEqual(rpc.pid, first);
  assert.equal(await rpc.call("ping"), "pong");
});

test("a process that keeps ending is given up after the allowed restarts", async () => {
  const rpc = client({ args: ["-c", "raise SystemExit(1)"], maxRestarts: 2 });
  const seen = statuses(rpc);

  rpc.start();
  await reached(rpc, "failed");

  assert.deepEqual(seen, ["starting", "restarting", "failed"]);
  assert.equal(rpc.pid, null);
  await assert.rejects(rpc.call("ping"), ServerGoneError);
});

test("a command that cannot be run fails without a restart, and the command is asked for anew at the next start", async () => {
  let command = join(tmpdir(), "belljar-no-such-interpreter");
  const rpc = client({ commandNow: () => ({ ...server, command }), maxRestarts: 0 });
  const seen = statuses(rpc);

  rpc.start();
  await reached(rpc, "failed");
  command = server.command;
  rpc.start();
  await reached(rpc, "ready");

  assert.deepEqual(seen, ["starting", "failed", "starting", "ready"]);
  assert.equal(await rpc.call("ping", undefined, { timeoutMs: TIME_LIMIT_MS }), "pong");
});

test("stop has the server shut down and waits for its process to end, and it is started again only on request", async () => {
  const rpc = client();
  const seen = statuses(rpc);
  const logged: string[] = [];
  rpc.on("log", (line) => logged.push(line));
  rpc.start();
  await reached(rpc, "ready");
  const pid = rpc.pid;
  assert.ok(pid !== null);

  await rpc.stop();

  assert.ok(logged.some((line) => line.endsWith("Belljar server shut down")), logged.join("\n"));
  assert.deepEqual([rpc.status, rpc.pid, isRunning(pid)], ["stopped", null, false]);
  await assert.rejects(rpc.call("ping"), ServerGoneError);
  rpc.start();
  await reached(rpc, "ready");
  assert.deepEqual(seen, ["starting", "ready", "stopped", "starting", "ready"]);
});

test("a server killed outright is not started again, by a restart or on request", async () => {
  const rpc = client();
  const seen = statuses(rpc);
  rpc.start();
  await reached(rpc, "ready");
  const pid = rpc.pid;
  assert.ok(pid !== null);

  rpc.killNow();
  await reached(rpc, "stopped");
  rpc.start();

  assert.deepEqual(seen, ["starting", "ready", "stopped"]);
  assert.deepEqual([rpc.pid, isRunning(pid)], [null, false]);
  await assert.rejects(rpc.call("ping"), ServerGoneError);
});
