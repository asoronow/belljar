// Runs after `npm install`: makes the helper node-pty starts a shell through runnable.
//
// The binaries node-pty 1.1.0 ships for macOS carry the helper without its executable bit,
// and starting a shell fails with "posix_spawnp failed" until it has one.

import { chmodSync, existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = dirname(dirname(fileURLToPath(import.meta.url)));
const helper = join(root, "node_modules", "node-pty", "prebuilds", `${process.platform}-${process.arch}`, "spawn-helper");

if (process.platform !== "win32" && existsSync(helper)) {
	chmodSync(helper, 0o755);
}
