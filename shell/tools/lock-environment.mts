// Write the lists of pinned packages the app builds its environment from, out of the runtime
// dependencies of python/pyproject.toml, and record their hashes in the manifest.
// Run it with `npm run lock:environment`; it needs `uv` on the path.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import { isRecord } from "../api.mjs";

const ROOT = join(import.meta.dirname, "..", "..");
const MANIFEST = join(ROOT, "shell", "environment.json");
const LOCKS = join("shell", "environment");
const PYTHON = "3.12";

/** How each lock is resolved; a lock for one platform is resolved against the wheels of its index too. */
const RESOLUTIONS: Readonly<Record<string, readonly string[]>> = {
  "default.txt": ["--universal"],
  "cuda-windows.txt": ["--python-platform", "x86_64-pc-windows-msvc", "--index-strategy", "unsafe-best-match"],
};

function compile(file: string, index: string | null): void {
  execFileSync(
    "uv",
    [
      "pip",
      "compile",
      join("python", "pyproject.toml"),
      "--python-version",
      PYTHON,
      "--generate-hashes",
      "--only-binary",
      ":all:",
      "--no-annotate",
      "--no-header",
      "--no-emit-index-url",
      ...(RESOLUTIONS[file] ?? []),
      ...(index === null ? [] : ["--extra-index-url", index]),
      "-o",
      join(LOCKS, file),
    ],
    { cwd: ROOT, stdio: ["ignore", "ignore", "inherit"] },
  );
}

const manifest: unknown = JSON.parse(readFileSync(MANIFEST, "utf8"));
if (!isRecord(manifest) || !isRecord(manifest["platforms"])) {
  throw new Error(`${MANIFEST} is not a manifest`);
}
const hashes = new Map<string, string>();
for (const entry of Object.values(manifest["platforms"])) {
  const locks = isRecord(entry) && isRecord(entry["locks"]) ? Object.values(entry["locks"]) : [];
  for (const lock of locks) {
    if (!isRecord(lock) || typeof lock["file"] !== "string") {
      continue;
    }
    const { file } = lock;
    if (!hashes.has(file)) {
      compile(file, typeof lock["index"] === "string" ? lock["index"] : null);
      hashes.set(file, createHash("sha256").update(readFileSync(join(ROOT, LOCKS, file))).digest("hex"));
    }
    lock["sha256"] = hashes.get(file);
  }
}
writeFileSync(MANIFEST, `${JSON.stringify(manifest, null, 2)}\n`);
console.log(`Locked ${[...hashes.keys()].join(", ")}`);
