/**
 * Open the window on the real server with a home and projects of their own,
 * to check a screen by hand: `npm run start:fixture`.
 *
 * A scratch folder is made in the system's temporary directory. It holds the
 * home the server runs in, so the settings, the recent projects, the models
 * and the atlases of the user are neither read nor written, and three small
 * synthetic projects listed as recent: `created` (stacks, nothing done),
 * `estimated` (every section has a position to review) and `aligned`
 * (every section but the last has labels to review). No model and no atlas
 * is in that home, so the steps that load one answer that it is not ready.
 *
 * The server is run with the interpreter `BELLJAR_PYTHON` names, or else a
 * `python3` or `python` on the path that can import it. The scratch folder is printed, and
 * removed when the window is closed; `--keep` leaves it in place.
 */
import { spawn } from "node:child_process";
import { once } from "node:events";
import { mkdir, mkdtemp, realpath, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { RpcClient } from "../main/rpc-client.mjs";
import { APP_ROOT, fixtureServer, makeFixtureProject, type FixtureOptions } from "./fixture.mjs";

const PROJECTS: Readonly<Record<string, FixtureOptions>> = {
  created: { stage: "created", planes: 3, width: 512, height: 384 },
  estimated: { stage: "estimated", width: 512, height: 384 },
  aligned: { stage: "aligned", width: 300, height: 100 },
};

const keep = process.argv.includes("--keep");
const scratch = await realpath(await mkdtemp(join(tmpdir(), "belljar-fixture-")));
const home = join(scratch, "home");
await mkdir(home);
const server = fixtureServer(home);

// A project is listed as recent once the server of that home has opened it.
const client = new RpcClient({ ...server, maxRestarts: 0 });
client.start();
for (const [name, options] of Object.entries(PROJECTS)) {
  const made = makeFixtureProject(server, home, join(scratch, name), options);
  if (made.project !== null) {
    await client.call("project.open", { folder: made.project });
  }
}
await client.stop();

console.log(`The home and the projects of this window are in ${scratch}`);
const forge = join(APP_ROOT, "node_modules", ".bin", process.platform === "win32" ? "electron-forge.cmd" : "electron-forge");
const window = spawn(forge, ["start"], {
  cwd: APP_ROOT,
  stdio: "inherit",
  shell: process.platform === "win32",
  env: server.env,
});
const [code] = await once(window, "exit");
if (!keep) {
  await rm(scratch, { recursive: true, force: true });
}
process.exitCode = typeof code === "number" ? code : 1;
