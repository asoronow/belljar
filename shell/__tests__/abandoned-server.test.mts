import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";

const PARENT = join(import.meta.dirname, "abandoning-parent.mjs");
const TIME_LIMIT_MS = 10_000;

function isRunning(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

async function ended(pid: number): Promise<boolean> {
  const deadline = Date.now() + TIME_LIMIT_MS;
  while (isRunning(pid)) {
    if (Date.now() > deadline) {
      return false;
    }
    await new Promise((resolve) => setTimeout(resolve, 20));
  }
  return true;
}

// The server shuts down at the end of its standard input, which is what the end of the
// process holding the other side of that pipe amounts to, however the process ends.
for (const [how, argument] of [
  ["exits", "exit"],
  ["is killed", "stay"],
] as const) {
  test(`a server whose parent ${how} without stopping it does not outlive the parent`, async () => {
    const home = await mkdtemp(join(tmpdir(), "belljar-abandoned-"));
    const parent = spawn(process.execPath, [PARENT, argument, home], { stdio: ["ignore", "pipe", "inherit"] });
    try {
      const [line] = await once(parent.stdout, "data");
      const serverPid = Number(String(line).trim());
      assert.ok(Number.isInteger(serverPid) && serverPid > 0, String(line));
      assert.equal(isRunning(serverPid), true);

      if (argument === "stay") {
        parent.kill("SIGKILL");
      }
      if (parent.exitCode === null && parent.signalCode === null) {
        await once(parent, "exit");
      }

      assert.equal(await ended(serverPid), true, "the server is still running");
    } finally {
      parent.kill("SIGKILL");
      await rm(home, { recursive: true, force: true });
    }
  });
}
