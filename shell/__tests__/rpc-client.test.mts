import assert from "node:assert/strict";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, test } from "node:test";

import type { Progress, ServerStatus } from "../api.mjs";
import {
  RpcClient,
  RpcError,
  RpcTimeoutError,
  ServerGoneError,
  type RpcClientOptions,
} from "../main/rpc-client.mjs";

const FAKE_SERVER = join(import.meta.dirname, "fake-server.mjs");
const TIME_LIMIT_MS = 10_000;

const started: RpcClient[] = [];

function client(env: Record<string, string> = {}, options: Partial<RpcClientOptions> = {}): RpcClient {
  const made = new RpcClient({
    command: process.execPath,
    args: [FAKE_SERVER],
    env: { ...process.env, ...env },
    restartDelayMs: 5,
    ...options,
  });
  started.push(made);
  return made;
}

afterEach(async () => {
  for (const made of started.splice(0)) {
    made.killNow();
    await made.stop();
  }
});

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

test("a call resolves with the result of its request", async () => {
  const rpc = client();
  rpc.start();

  assert.equal(await rpc.call("ping"), "pong");
  assert.deepEqual(await rpc.call("test.echo", { input_dir: "/data/µm", count: 2 }), {
    input_dir: "/data/µm",
    count: 2,
  });
});

test("the server is starting until it answers a ping, then ready", async () => {
  const rpc = client();
  const seen = statuses(rpc);
  assert.equal(rpc.status, "stopped");

  rpc.start();
  await reached(rpc, "ready");

  assert.deepEqual(seen, ["starting", "ready"]);
});

test("responses are routed by id, in whatever order they arrive", async () => {
  const rpc = client();
  rpc.start();

  const slow = rpc.call("test.delayed", { ms: 60, value: "slow" });
  const fast = rpc.call("test.delayed", { ms: 1, value: "fast" });
  const order: unknown[] = [];
  await Promise.all([slow.then((value) => order.push(value)), fast.then((value) => order.push(value))]);

  assert.deepEqual(order, ["fast", "slow"]);
  assert.equal(await slow, "slow");
  assert.equal(await fast, "fast");
});

test("an error response rejects the call with its code, message and data", async () => {
  const rpc = client();
  rpc.start();

  await assert.rejects(rpc.call("test.fail"), (error) => {
    assert.ok(error instanceof RpcError);
    assert.equal(error.code, -32602);
    assert.equal(error.message, "Invalid params for test.fail");
    assert.equal(error.data, "x: field required");
    return true;
  });
  await assert.rejects(rpc.call("no.such.method"), (error) => error instanceof RpcError && error.code === -32601);
  assert.equal(await rpc.call("ping"), "pong");
});

test("progress notifications are emitted with the method of their request, before its result", async () => {
  const rpc = client();
  const events: (Progress | string)[] = [];
  rpc.on("progress", (progress) => events.push(progress));
  rpc.start();

  const request = rpc.request("test.progress");
  events.push(String(await request.result));

  assert.deepEqual(events, [
    { id: request.id, method: "test.progress", current: 0, total: 2, message: "first", section: null, etaSeconds: null, started: false },
    { id: request.id, method: "test.progress", current: 1, total: 2, message: "second", section: "s01", etaSeconds: 1.5, started: false },
    "done",
  ]);
});

test("lines that are not frames, and answers nobody waits for, are passed over", async () => {
  const rpc = client();
  const logged: string[] = [];
  rpc.on("log", (line) => logged.push(line));
  rpc.start();

  assert.equal(await rpc.call("test.noise"), "after the noise");
  assert.deepEqual(logged, ["Not a frame: this line is not JSON", "Not a frame: [1, 2]"]);
});

test("a frame that arrives in pieces, cut inside a character, is read whole", async () => {
  const rpc = client();
  rpc.start();

  assert.equal(await rpc.call("test.split"), "é in two writes");
});

test("a server that dies rejects the calls in flight and is started again", async () => {
  const rpc = client();
  const seen = statuses(rpc);
  rpc.start();
  await reached(rpc, "ready");
  const first = rpc.pid;

  const hanging = rpc.call("test.hang");
  const crashing = rpc.call("test.crash");
  await assert.rejects(hanging, ServerGoneError);
  await assert.rejects(crashing, ServerGoneError);
  await reached(rpc, "ready");

  assert.deepEqual(seen, ["starting", "ready", "restarting", "ready"]);
  assert.notEqual(rpc.pid, first);
  assert.equal(await rpc.call("ping"), "pong");
});

test("a call made while no server is running is rejected", async () => {
  const rpc = client();

  await assert.rejects(rpc.call("ping"), ServerGoneError);
});

test("a server that keeps dying is given up after the allowed restarts", async () => {
  const rpc = client({ FAKE_SERVER_NEEDS_FILE: join(tmpdir(), "belljar-no-such-file") }, { maxRestarts: 2 });
  const seen = statuses(rpc);

  rpc.start();
  await reached(rpc, "failed");

  assert.deepEqual(seen, ["starting", "restarting", "failed"]);
  assert.equal(rpc.pid, null);
  await assert.rejects(rpc.call("ping"), ServerGoneError);
});

test("restarts outside the window do not count against the limit", async () => {
  const rpc = client({}, { maxRestarts: 1, restartWindowMs: 1 });
  rpc.start();

  for (let round = 0; round < 3; round++) {
    await reached(rpc, "ready");
    await assert.rejects(rpc.call("test.crash"), ServerGoneError);
    await reached(rpc, "restarting");
  }
  await reached(rpc, "ready");
});

test("a failed server is started again on request, with its restarts renewed", async () => {
  const directory = await mkdtemp(join(tmpdir(), "belljar-shell-test-"));
  try {
    const marker = join(directory, "may-start");
    const rpc = client({ FAKE_SERVER_NEEDS_FILE: marker }, { maxRestarts: 1 });
    rpc.start();
    await reached(rpc, "failed");

    await writeFile(marker, "");
    rpc.start();
    await reached(rpc, "ready");

    assert.equal(await rpc.call("ping"), "pong");
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test("a command that cannot be run fails without a restart", async () => {
  const rpc = new RpcClient({ command: join(tmpdir(), "belljar-no-such-interpreter"), args: [], restartDelayMs: 5 });
  started.push(rpc);
  const seen = statuses(rpc);

  rpc.start();
  await reached(rpc, "failed");

  assert.deepEqual(seen, ["starting", "failed"]);
});

test("stop sends shutdown, waits for the process to end and rejects the calls in flight", async () => {
  const rpc = client();
  const logged: string[] = [];
  rpc.on("log", (line) => logged.push(line));
  rpc.start();
  await reached(rpc, "ready");
  const pid = rpc.pid;
  assert.ok(pid !== null);
  const hanging = rpc.call("test.hang");

  const [, outcome] = await Promise.all([rpc.stop(), hanging.then(() => "resolved", (error: unknown) => error)]);

  assert.ok(outcome instanceof ServerGoneError);
  assert.deepEqual(logged, ["shutdown received"]);
  assert.equal(rpc.status, "stopped");
  assert.equal(rpc.pid, null);
  assert.equal(isRunning(pid), false);
  await assert.rejects(rpc.call("ping"), ServerGoneError);
});

test("stop kills a server that neither shuts down nor terminates", async () => {
  const rpc = client({ FAKE_SERVER_IGNORE_SHUTDOWN: "1" }, { shutdownGraceMs: 100, killGraceMs: 100 });
  rpc.start();
  await reached(rpc, "ready");
  const pid = rpc.pid;
  assert.ok(pid !== null);

  await rpc.stop();

  assert.equal(rpc.status, "stopped");
  assert.equal(isRunning(pid), false);
});

test("a stopped server is not started again by itself, and can be started on request", async () => {
  const rpc = client();
  const seen = statuses(rpc);
  rpc.start();
  await reached(rpc, "ready");

  await rpc.stop();
  await new Promise((resolve) => setTimeout(resolve, 30));
  assert.deepEqual(seen, ["starting", "ready", "stopped"]);

  rpc.start();
  await reached(rpc, "ready");
});

test("a call given a time limit is rejected when the limit passes, and the server goes on", async () => {
  const rpc = client();
  const logged: string[] = [];
  rpc.on("log", (line) => logged.push(line));
  rpc.start();
  await reached(rpc, "ready");
  const pid = rpc.pid;

  await assert.rejects(rpc.call("test.hang", undefined, { timeoutMs: 30 }), RpcTimeoutError);
  await assert.rejects(rpc.call("test.delayed", { ms: 80, value: "late" }, { timeoutMs: 20 }), RpcTimeoutError);
  await new Promise((resolve) => setTimeout(resolve, 120));

  assert.equal(await rpc.call("ping", undefined, { timeoutMs: TIME_LIMIT_MS }), "pong");
  assert.equal(rpc.pid, pid);
  assert.equal(rpc.status, "ready");
  assert.deepEqual(logged, []);
});

test("a call given no time limit waits as long as its job takes", async () => {
  const rpc = client({}, { startTimeoutMs: 2_000 });
  rpc.start();

  assert.equal(await rpc.call("test.delayed", { ms: 150, value: "a long job" }), "a long job");
});

test("a server that does not answer its first ping is killed and started again within the bound", async () => {
  const rpc = client({ FAKE_SERVER_SILENT: "1" }, { startTimeoutMs: 150, maxRestarts: 1 });
  const seen = statuses(rpc);
  const pids = new Set<number | null>();
  rpc.on("status", () => pids.add(rpc.pid));

  rpc.start();
  const first = rpc.pid;
  assert.ok(first !== null);
  await reached(rpc, "failed");

  assert.deepEqual(seen, ["starting", "restarting", "failed"]);
  assert.equal(isRunning(first), false);
  assert.equal(rpc.pid, null);
});

test("a call whose request cannot be written is rejected and does not wait for ever", async () => {
  const rpc = client();
  rpc.start();
  await reached(rpc, "ready");
  assert.equal(await rpc.call("test.close-input"), "input closed");

  const outcomes = await Promise.all(
    [1, 2, 3].map(async () => {
      await new Promise((resolve) => setTimeout(resolve, 50));
      return rpc.call("ping", undefined, { timeoutMs: 2_000 }).then(
        () => "answered",
        (error: unknown) => error,
      );
    }),
  );

  assert.ok(outcomes.every((outcome) => outcome instanceof ServerGoneError), String(outcomes));
});

test("a line that does not end within the limit is dropped, and the frames after it are read", async () => {
  const rpc = client({}, { maxLineLength: 1_000 });
  const logged: string[] = [];
  rpc.on("log", (line) => logged.push(line));
  rpc.start();

  assert.equal(await rpc.call("test.long", { length: 300_000 }), "after the long line");
  assert.deepEqual(logged, ["A line of the server's output is longer than 1000 characters and is dropped"]);
  assert.equal(await rpc.call("ping"), "pong");
});

test("a frame far longer than one read of the pipe is put together whole", async () => {
  const rpc = client();
  rpc.start();
  const text = "µ".repeat(400_000);

  assert.deepEqual(await rpc.call("test.echo", { text }), { text });
});

async function wait(ms: number): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, ms));
}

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
  await wait(60);

  assert.deepEqual(seen, ["starting", "ready", "stopped"]);
  assert.equal(rpc.pid, null);
  assert.equal(isRunning(pid), false);
  await assert.rejects(rpc.call("ping"), ServerGoneError);
});

test("killing outright while a restart is due calls the restart off", async () => {
  const rpc = client({}, { restartDelayMs: 40 });
  const seen = statuses(rpc);
  rpc.start();
  await reached(rpc, "ready");
  await assert.rejects(rpc.call("test.crash"), ServerGoneError);
  await reached(rpc, "restarting");

  rpc.killNow();
  await wait(120);

  assert.deepEqual(seen, ["starting", "ready", "restarting", "stopped"]);
  assert.equal(rpc.pid, null);
});

test("stopping while a restart is due calls the restart off", async () => {
  const rpc = client({}, { restartDelayMs: 40 });
  const seen = statuses(rpc);
  rpc.start();
  await reached(rpc, "ready");
  await assert.rejects(rpc.call("test.crash"), ServerGoneError);
  await reached(rpc, "restarting");

  await rpc.stop();
  await wait(120);

  assert.deepEqual(seen, ["starting", "ready", "restarting", "stopped"]);
  assert.equal(rpc.pid, null);
});

test("the command is asked for at each start, so that a server started again runs from what is current then", async () => {
  let command = join(tmpdir(), "belljar-no-such-interpreter");
  const made = client({}, { commandNow: () => ({ command, args: [FAKE_SERVER], env: process.env }), maxRestarts: 0 });

  made.start();
  await reached(made, "failed");
  command = process.execPath;
  await made.stop();
  made.start();
  await reached(made, "ready");

  assert.equal(await made.call("ping", undefined, { timeoutMs: TIME_LIMIT_MS }), "pong");
});
