// The files an environment is built from: the manifest and the lists of packages it names.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { test } from "node:test";

import { BUCKET_URL, ENVIRONMENT_URL, archiveUrl, interpreterListing, parseManifest, planOf } from "../main/environment/manifest.mjs";
import { sha256 } from "./environment-fixtures.mjs";

const REPO = join(import.meta.dirname, "..", "..");
async function readManifest(): Promise<unknown> {
  return JSON.parse(await readFile(join(REPO, "shell", "environment.json"), "utf8"));
}

test("the manifest of the app is read, and its locks are the files beside it", async () => {
  const manifest = parseManifest(await readManifest());
  assert.ok(manifest !== null);

  for (const [platform, entry] of Object.entries(manifest.platforms)) {
    assert.match(entry.interpreter.file, /^cpython-3\.12\.\d+\+\d+-[a-z0-9_-]+-install_only\.tar\.gz$/, platform);
    for (const lock of [entry.locks.default, entry.locks.cuda]) {
      if (lock !== null) {
        assert.equal(sha256(await readFile(join(REPO, "shell", "environment", lock.file))), lock.sha256, `${platform}: ${lock.file}`);
      }
    }
  }
  assert.equal(manifest.platforms["win32-x64"]?.locks.cuda?.index?.startsWith("https://download.pytorch.org/whl/cu"), true);
  assert.equal(manifest.platforms["darwin-arm64"]?.locks.cuda, null);
});

test("the locks pin every package to a version and its hashes", async () => {
  for (const file of ["default.txt", "cuda-windows.txt"]) {
    const text = await readFile(join(REPO, "shell", "environment", file), "utf8");
    const requirements = text.split(/\n(?=\S)/).filter((block) => block.trim() !== "" && !block.startsWith("#"));

    assert.ok(requirements.length > 50, file);
    for (const requirement of requirements) {
      assert.match(requirement, /^[A-Za-z0-9_.-]+==\S+( ;[^\\]+)? \\\n {4}--hash=sha256:[0-9a-f]{64}/, requirement.slice(0, 80));
    }
    assert.match(text, /^brainglobe-atlasapi==/m);
    assert.match(text, /^torch==/m);
    assert.doesNotMatch(text, /^(pytest|ruff|pyright|wandb|napari|pyqt6|pytorch-msssim)==/m, "only what the package needs to run");
  }
});

test("the archives are in the bucket the package fetches its files from", async () => {
  const files = await readFile(join(REPO, "python", "src", "belljar", "atlas", "files.py"), "utf8");

  assert.ok(files.includes(`"${BUCKET_URL}/atlas"`));
  assert.equal(ENVIRONMENT_URL, `${BUCKET_URL}/environment`);
  assert.equal(archiveUrl(`${ENVIRONMENT_URL}/`, "cpython-3.12.16+20261208-x.tar.gz"), `${ENVIRONMENT_URL}/cpython-3.12.16%2B20261208-x.tar.gz`);
});

test("nothing is planned until the archives are published, or for a machine the manifest has not", () => {
  const archive = { file: "a.tar.gz", sha256: "a".repeat(64) };
  const plain = { file: "default.txt", sha256: "b".repeat(64), index: null };
  const cuda = { file: "cuda.txt", sha256: "c".repeat(64), index: "https://wheels.example/cu" };
  const platforms = { "linux-x64": { interpreter: archive, locks: { default: plain, cuda } }, "darwin-arm64": { interpreter: archive, locks: { default: plain, cuda: null } } };
  const published = { version: "7", published: true, platforms };

  assert.deepEqual(planOf({ ...published, published: false }, "linux", "x64", true), { kind: "unavailable", reason: "unpublished" });
  assert.deepEqual(planOf(published, "darwin", "x64", false), { kind: "unavailable", reason: "unsupported" });
  assert.deepEqual(planOf(published, "__proto__", "x", false), { kind: "unavailable", reason: "unsupported" });
  assert.deepEqual(planOf(published, "linux", "x64", true), { kind: "build", version: "7", interpreter: archive, lock: cuda });
  assert.deepEqual(planOf(published, "linux", "x64", false), { kind: "build", version: "7", interpreter: archive, lock: plain });
  assert.deepEqual(planOf(published, "darwin", "arm64", true), { kind: "build", version: "7", interpreter: archive, lock: plain });
});

test("a manifest with anything out of place is no manifest", async () => {
  const good = await readManifest();
  const changed = (change: (manifest: Record<string, Record<string, Record<string, Record<string, Record<string, unknown>>>>>) => void): unknown => {
    const copy = structuredClone(good);
    change(copy as Record<string, Record<string, Record<string, Record<string, Record<string, unknown>>>>>);
    return copy;
  };
  const interpreter = (value: Record<string, unknown>) => (manifest: Parameters<Parameters<typeof changed>[0]>[0]): void => {
    Object.assign(manifest["platforms"]?.["win32-x64"]?.["interpreter"] ?? {}, value);
  };
  const cuda = (value: Record<string, unknown>) => (manifest: Parameters<Parameters<typeof changed>[0]>[0]): void => {
    Object.assign(manifest["platforms"]?.["win32-x64"]?.["locks"]?.["cuda"] ?? {}, value);
  };

  assert.ok(parseManifest(good) !== null);
  for (const [what, bad] of [
    ["a version that is a path", { ...(good as object), version: "../1" }],
    ["a version of dots", { ...(good as object), version: ".." }],
    ["no word on publication", { ...(good as object), published: "yes" }],
    ["another schema", { ...(good as object), schema: 2 }],
    ["an archive in a folder", changed(interpreter({ file: "x/python.tar.gz" }))],
    ["an archive above", changed(interpreter({ file: "..%2Fpython.tar.gz" }))],
    ["a short hash", changed(interpreter({ sha256: "abc" }))],
    ["a hash in capitals", changed(interpreter({ sha256: "A".repeat(64) }))],
    ["an archive named as no standalone build is", changed(interpreter({ file: "python.tar.gz" }))],
    ["an index without https", changed(cuda({ index: "http://download.pytorch.org/whl/cu132" }))],
    ["an index with a password", changed(cuda({ index: "https://user:pass@wheels.example/" }))],
    ["a lock in another folder", changed(cuda({ file: "../default.txt" }))],
    ["nothing", null],
  ] as const) {
    assert.equal(parseManifest(bad), null, what);
  }
});

test("an archive is listed for uv as the one download of its interpreter, at its address and with its hash", () => {
  const archive = { file: "cpython-3.12.16+20261208-x86_64-unknown-linux-gnu-install_only.tar.gz", sha256: "a".repeat(64) };

  assert.deepEqual(interpreterListing(archive, "https://files.example/python.tar.gz"), {
    version: "3.12.16",
    listing: {
      "cpython-3.12.16-linux-x86_64-gnu": {
        name: "cpython",
        arch: { family: "x86_64", variant: null },
        os: "linux",
        libc: "gnu",
        major: 3,
        minor: 12,
        patch: 16,
        prerelease: "",
        url: "https://files.example/python.tar.gz",
        sha256: "a".repeat(64),
        variant: null,
        build: "20261208",
      },
    },
  });
  assert.throws(() => interpreterListing({ ...archive, file: "python.tar.gz" }, "https://files.example/python.tar.gz"));
});
