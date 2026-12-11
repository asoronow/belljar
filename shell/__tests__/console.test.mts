import assert from "node:assert/strict";
import { mkdir, mkdtemp, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";

import { CONSOLE_PYTHON, consoleEnv, createConsole, type Console } from "../main/console.mjs";

const ROOT = join(import.meta.dirname, "..", "..");
const ptyLoads = await import("node-pty").then(
  () => true,
  () => false,
);

const scratch: string[] = [];
const started: Console[] = [];
after(async () => {
  for (const console of started) {
    console.kill();
  }
  for (const directory of scratch) {
    await rm(directory, { recursive: true, force: true });
  }
});

/** A home and an environment with an interpreter file, in a folder of their own. */
async function machine(): Promise<{ home: string; bin: string; python: string }> {
  const root = await realpath(await mkdtemp(join(tmpdir(), "belljar-console-")));
  scratch.push(root);
  const home = join(root, "home");
  const bin = join(root, "env", "bin");
  await mkdir(home);
  await mkdir(bin, { recursive: true });
  const python = join(bin, "python");
  await writeFile(python, "");
  return { home, bin, python };
}

test("the shell is given the app's environment with the interpreter's folder first on the path", () => {
  const server = { command: "/home/u/.belljar/environment/1/env/bin/python3", args: [], env: { PYTHONPATH: "/app/python/src" } };
  const env = consoleEnv({ platform: "linux", env: { PATH: "/usr/bin:/bin", LANG: "C" }, server, commands: "/app/shell/console-bin" });

  assert.deepEqual(env, {
    PATH: "/home/u/.belljar/environment/1/env/bin:/app/shell/console-bin:/usr/bin:/bin",
    LANG: "C",
    PYTHONPATH: "/app/python/src",
    [CONSOLE_PYTHON]: server.command,
  });
});

test("on Windows the path keeps the spelling of its name and is joined the Windows way", () => {
  const server = { command: "C:\\Users\\u\\.belljar\\environment\\1\\env\\Scripts\\python.exe", args: [], env: {} };
  const env = consoleEnv({ platform: "win32", env: { Path: "C:\\Windows" }, server, commands: "C:\\app\\shell\\console-bin" });

  assert.equal(env["Path"], "C:\\Users\\u\\.belljar\\environment\\1\\env\\Scripts;C:\\app\\shell\\console-bin;C:\\Windows");
  assert.equal("PATH" in env, false);
});

test("no shell is started while the environment's interpreter is not there", async () => {
  const { home, bin } = await machine();
  const console = createConsole({
    platform: process.platform,
    homeDir: home,
    env: { HOME: home },
    appRoot: ROOT,
    server: () => ({ command: join(bin, "absent"), args: [], env: {} }),
    onData: () => undefined,
    onExit: () => undefined,
  });

  assert.equal(await console.start(null), "unavailable");
});

test("the shell starts in the home with the environment first on its path, and answers what is typed", { skip: process.platform === "win32" || !ptyLoads }, async () => {
  const { home, bin, python } = await machine();
  let written = "";
  let wrote: () => void = () => undefined;
  const console = createConsole({
    platform: process.platform,
    homeDir: home,
    env: { HOME: home, SHELL: "/bin/sh", PATH: process.env["PATH"] },
    appRoot: ROOT,
    server: () => ({ command: python, args: [], env: {} }),
    onData: (data) => {
      written += data;
      wrote();
    },
    onExit: () => undefined,
  });
  started.push(console);
  const answer = `first=${bin} in=${home}`;

  // Wide, so that the answer is written on one line.
  assert.equal(await console.start({ cols: 1000, rows: 24 }), "running");
  console.write('echo "first=${PATH%%:*} in=$PWD"\r');
  await new Promise<void>((resolve) => {
    wrote = () => {
      if (written.includes(answer)) {
        resolve();
      }
    };
    wrote();
  });

  assert.ok(written.includes(answer));
});
