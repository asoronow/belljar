// Fetches the standalone Python the app builds its environment from, for one platform, into
// vendor/python/<platform>-<arch>/, unless the archive of shell/environment.json is there
// already. The archive is kept packed, as `uv` unpacks it itself, and is checked against the
// hash of the manifest.
// Usage: node scripts/vendor-python.mjs [platform] [arch]
import { createHash } from "node:crypto";
import { mkdir, readFile, rename, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";

// The address of ENVIRONMENT_URL in shell/main/environment/manifest.mts.
const BASE_URL = "https://storage.googleapis.com/belljar_updates/environment";

const [platform = process.platform, arch = process.arch] = process.argv.slice(2);
const root = join(import.meta.dirname, "..");
const manifest = JSON.parse(await readFile(join(root, "shell", "environment.json"), "utf8"));
const interpreter = manifest.platforms[`${platform}-${arch}`]?.interpreter;
if (interpreter === undefined) {
  throw new Error(`No Python is pinned for ${platform}-${arch}`);
}
const target = join(root, "vendor", "python", `${platform}-${arch}`);
const kept = join(target, interpreter.file);
const pinned = (data) => createHash("sha256").update(data).digest("hex") === interpreter.sha256;

if (!pinned(await readFile(kept).catch(() => ""))) {
  const response = await fetch(`${BASE_URL}/${encodeURIComponent(interpreter.file)}`);
  if (!response.ok) {
    throw new Error(`${interpreter.file} could not be fetched: ${response.status}`);
  }
  const archive = Buffer.from(await response.arrayBuffer());
  if (!pinned(archive)) {
    throw new Error(`${interpreter.file} is not the file that is pinned`);
  }
  await rm(target, { recursive: true, force: true });
  await mkdir(target, { recursive: true });
  await writeFile(`${kept}.part`, archive);
  await rename(`${kept}.part`, kept);
}
console.log(`${interpreter.file} is in ${target}`);
