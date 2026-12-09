import assert from "node:assert/strict";
import { test } from "node:test";

import { SERVER_METHODS, type Params } from "../api.mjs";
import { invoke, type BridgeTargets } from "../main/bridge.mjs";
import { RpcError, ServerGoneError } from "../main/rpc-client.mjs";

interface Recorded {
  readonly calls: [string, Params | undefined][];
  restarts: number;
}

function targets(answer: (method: string) => Promise<unknown> = () => Promise.resolve("answered")): BridgeTargets & Recorded {
  const recorded: BridgeTargets & Recorded = {
    calls: [],
    restarts: 0,
    call(method, params) {
      recorded.calls.push([method, params]);
      return answer(method);
    },
    restartServer() {
      recorded.restarts += 1;
    },
  };
  return recorded;
}

test("the window reaches the status and fetch methods and no step of the pipeline", () => {
  assert.deepEqual(
    [...SERVER_METHODS],
    ["ping", "config.get", "models.status", "atlas.status", "system.status", "models.fetch", "atlas.fetch"],
  );
});

test("an allowed method is passed on with its named params and its result returned", async () => {
  const server = targets();

  assert.deepEqual(await invoke(server, "models.status", undefined), { ok: true, result: "answered" });
  assert.deepEqual(await invoke(server, "models.fetch", { only: "missing" }), { ok: true, result: "answered" });
  assert.deepEqual(server.calls, [
    ["models.status", undefined],
    ["models.fetch", { only: "missing" }],
  ]);
});

for (const method of ["shutdown", "cancel", "config.set", "pipeline.align", "constructor", "", 7, null, ["ping"]]) {
  test(`${JSON.stringify(method)} is refused without reaching the server`, async () => {
    const server = targets();

    const outcome = await invoke(server, method, {});

    assert.deepEqual(outcome, {
      ok: false,
      error: { kind: "refused", code: -32601, message: "This method is not open to the window" },
    });
    assert.deepEqual(server.calls, []);
    assert.equal(server.restarts, 0);
  });
}

for (const params of [["a"], "text", 3, null]) {
  test(`params ${JSON.stringify(params)} are refused: they are named or left out`, async () => {
    const server = targets();

    const outcome = await invoke(server, "ping", params);

    assert.equal(outcome.ok, false);
    assert.deepEqual(server.calls, []);
  });
}

test("an error of the server comes back as its code and message, without its data", async () => {
  const server = targets(() =>
    Promise.reject(new RpcError(-32603, "disk full", { type: "OSError", traceback: "File \"/internal/path.py\"" })),
  );

  assert.deepEqual(await invoke(server, "atlas.fetch", undefined), {
    ok: false,
    error: { kind: "failed", code: -32603, message: "disk full" },
  });
});

test("a call the server was not there for comes back as unavailable", async () => {
  const server = targets(() => Promise.reject(new ServerGoneError("The server ended (exit status 1)")));

  assert.deepEqual(await invoke(server, "ping", undefined), {
    ok: false,
    error: { kind: "unavailable", code: null, message: "The server is not running" },
  });
});

test("restarting the server is done here and not asked of the server", async () => {
  const server = targets();

  assert.deepEqual(await invoke(server, "shell.restartServer", undefined), { ok: true, result: null });
  assert.equal(server.restarts, 1);
  assert.deepEqual(server.calls, []);
});
