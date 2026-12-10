import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { join } from "node:path";
import { test } from "node:test";

const require = createRequire(import.meta.url);

function ignorePatterns(): RegExp[] {
  const config: unknown = require(join(import.meta.dirname, "..", "..", "forge.config.js"));
  assert.ok(typeof config === "object" && config !== null && "packagerConfig" in config);
  const packager = config.packagerConfig;
  assert.ok(typeof packager === "object" && packager !== null && "ignore" in packager);
  const ignore = packager.ignore;
  assert.ok(Array.isArray(ignore) && ignore.length > 0);
  return ignore.map((pattern: unknown) => {
    assert.ok(pattern instanceof RegExp, "a pattern given as text matches anywhere in a path");
    return pattern;
  });
}

function isPackaged(path: string): boolean {
  return !ignorePatterns().some((pattern) => pattern.test(path));
}

for (const kept of [
  "/python/src/belljar/server.py",
  "/python/src/belljar/__init__.py",
  "/shell/main/index.mjs",
  "/shell/preload/preload.cjs",
  "/shell/renderer/index.html",
  "/shell/renderer/fonts/space-grotesk-OFL.txt",
  "/shell/renderer/generated/guide-contents.mjs",
  "/shell/renderer/generated/guide/align.mjs",
  "/shell/renderer/generated/credits.mjs",
  "/shell/renderer/vendor/openseadragon.min.js",
  "/shell/environment.json",
  "/shell/environment/default.txt",
  "/shell/environment/cuda-windows.txt",
  "/assets/icons/icon.png",
  "/entry.js",
  "/package.json",
]) {
  test(`${kept} goes into the packaged app`, () => {
    assert.equal(isPackaged(kept), true);
  });
}

for (const dropped of [
  "/src",
  "/src/main.ts",
  "/src/entry.ts",
  "/py",
  "/py/map.py",
  "/python/tests/test_server.py",
  "/python/pyproject.toml",
  "/python/src/belljar.egg-info/PKG-INFO",
  "/python/src/belljar/__pycache__/server.cpython-312.pyc",
  "/csv/structure_map.pkl",
  "/legacy_atlas.nrrd",
  "/scripts/vendor-fonts.mjs",
  "/docs/belljar_guide.pdf",
  "/.github/workflows/ci.yml",
  "/.claude",
  "/.gitignore",
  "/shell/__tests__/fake-server.mjs",
  "/shell/tools/generate.mjs",
  "/docs/guide/align.md",
  "/tsconfig.json",
  "/forge.config.js",
  "/package-lock.json",
  "/yarn.lock",
  "/.env",
  "/.env.test",
  "/README.md",
  "/LICENSE",
]) {
  test(`${dropped} stays out of the packaged app`, () => {
    assert.equal(isPackaged(dropped), false);
  });
}
