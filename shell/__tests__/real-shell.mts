import assert from "node:assert/strict";
import { once } from "node:events";
import { mkdir, mkdtemp, realpath, rename, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";

import { CHANNELS, type InvokeOutcome, type ProgressFrame, type ShellApi, type StampedStatus } from "../api.mjs";
import { createBridge, type Bridge } from "../main/bridge.mjs";
import { RpcClient, type RpcClientOptions } from "../main/rpc-client.mjs";
import type { ServerCommand } from "../main/server-command.mjs";
import { readTileMeta } from "../main/tiles.mjs";
import { fixtureServer, makeFixtureProject, type FixtureOptions, type FixtureProject } from "../tools/fixture.mjs";
import { loadPreload } from "./preload-harness.mjs";

/**
 * The shell as the window has it, on the real server: the preload as built,
 * the bridge and the client of the main process wired as the main process
 * wires them, and `python -m belljar.server` with a home of its own in a
 * scratch folder.
 */
export interface RealShell {
  /** What the window is given: every call and run goes through the preload and the bridge. */
  readonly api: ShellApi;
  readonly bridge: Bridge;
  readonly client: RpcClient;
  /** How the server is run. */
  readonly server: ServerCommand;
  /** The folder everything of this shell is made in, removed by `close`. */
  readonly scratch: string;
  /** The home of the server; its files are in `.belljar` under it. */
  readonly home: string;
  /** The folder of the scratch that stands for the trash of the system: what is trashed is moved into it. */
  readonly trash: string;
  /** Every report the bridge sent to the window, with the token of its run. */
  readonly frames: ProgressFrame[];
  /** Choose a folder in the dialog, as the user does, so that the bridge passes requests that name it. */
  choose(folder: string): Promise<void>;
  /** Make a fixture project in a new folder of the scratch and choose its folders. */
  fixture(options: FixtureOptions): Promise<FixtureProject>;
  /** Wait until the server answers. */
  ready(): Promise<void>;
  close(): Promise<void>;
}

/** What a test sets of a {@link realShell}. */
export interface RealShellOptions {
  /** Called with the home before the server is started in it. */
  readonly prepare?: (home: string) => Promise<void>;
  readonly client?: Partial<RpcClientOptions>;
}

/** Start a real server in a home of its own and give the shell the window has on it. */
export async function realShell(options: RealShellOptions = {}): Promise<RealShell> {
  const scratch = await realpath(await mkdtemp(join(tmpdir(), "belljar-shell-")));
  const home = join(scratch, "home");
  await mkdir(home);
  await options.prepare?.(home);
  const server = fixtureServer(home);
  const client = new RpcClient({ ...server, restartDelayMs: 10, ...options.client });
  const { electron, api } = loadPreload();
  const frames: ProgressFrame[] = [];
  const chosen: string[] = [];
  const trash = join(scratch, "trash");
  await mkdir(trash);
  let fixtures = 0;
  let trashed = 0;
  const bridge = createBridge({
    request: (method, params, callOptions) => client.request(method, params, callOptions),
    cancel: (id) => client.call("cancel", { id }, { timeoutMs: 30_000 }),
    report: (frame) => {
      frames.push(frame);
      electron.push(CHANNELS.progress, frame);
    },
    restartServer: () => {
      client.start();
    },
    chooseFolder: () => Promise.resolve(chosen.shift() ?? null),
    trash: (path) => rename(path, join(trash, `${String(++trashed)}-${basename(path)}`)),
    readTileMeta: (folder, stem, image) => readTileMeta(folder, stem, (asked) => bridge.knowsFolder(asked), image),
  });
  let stamped: StampedStatus = { sequence: 0, status: client.status };
  client.on("status", (status) => {
    stamped = { sequence: stamped.sequence + 1, status };
    electron.push(CHANNELS.serverState, stamped);
  });
  client.on("serverLog", (answer) => {
    electron.push(CHANNELS.log, answer);
  });
  electron.main = (channel, [first, second, third]) => {
    switch (channel) {
      case CHANNELS.invoke:
        return bridge(first, second);
      case CHANNELS.run:
        return bridge.run(first, second, third);
      case CHANNELS.cancel:
        return bridge.cancel(first);
      default:
        return Promise.resolve(stamped);
    }
  };
  client.start();

  async function choose(folder: string): Promise<void> {
    chosen.push(folder);
    assert.deepEqual(await api.invoke("shell.chooseFolder", { purpose: "project" }), { ok: true, result: folder });
  }

  return {
    api,
    bridge,
    client,
    server,
    scratch,
    home,
    trash,
    frames,
    choose,
    async fixture(asked) {
      const made = makeFixtureProject(server, home, join(scratch, `fixture-${String(++fixtures)}`), asked);
      await choose(made.images);
      if (made.project !== null) {
        await choose(made.project);
      }
      return made;
    },
    async ready() {
      while (client.status !== "ready") {
        const [status] = await once(client, "status");
        assert.notEqual(status, "failed", "The server did not start");
      }
    },
    async close() {
      await client.stop();
      await rm(scratch, { recursive: true, force: true });
    },
  };
}

/** The result of a call or a run that must not have failed. */
export function resultOf(outcome: InvokeOutcome, what: string): unknown {
  assert.ok(outcome.ok, `${what}: ${outcome.ok ? "" : outcome.error.message}`);
  return outcome.result;
}
