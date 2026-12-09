// Copies the font files the shell uses, and the licence each ships under, out of the
// @fontsource packages into shell/renderer/fonts. The copies are committed: the packaged
// app loads them from there and leaves the licence files of node_modules out.
import { copyFile, mkdir } from "node:fs/promises";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";

const require = createRequire(import.meta.url);
const target = join(import.meta.dirname, "..", "shell", "renderer", "fonts");
const WEIGHTS = [400, 500, 600];
const FAMILIES = ["space-grotesk", "ibm-plex-mono"];

await mkdir(target, { recursive: true });
for (const family of FAMILIES) {
  const root = dirname(require.resolve(`@fontsource/${family}/package.json`));
  for (const weight of WEIGHTS) {
    const name = `${family}-latin-${weight}-normal.woff2`;
    await copyFile(join(root, "files", name), join(target, name));
  }
  await copyFile(join(root, "LICENSE"), join(target, `${family}-OFL.txt`));
}
