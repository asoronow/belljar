import { join } from "node:path";

import { build } from "esbuild";

/**
 * Make the two files Electron loads into the window: its script, with the
 * viewer library in it, and the preload, which a sandboxed page runs as one
 * file. The script stays beside the generated modules it imports by address.
 */
const shell = join(import.meta.dirname, "..");

await build({
  entryPoints: [join(shell, "renderer", "app.mts")],
  outfile: join(shell, "renderer", "app.js"),
  bundle: true,
  format: "esm",
  target: "es2023",
  logLevel: "warning",
});

await build({
  entryPoints: [join(shell, "preload", "preload.mts")],
  outfile: join(shell, "preload", "preload.cjs"),
  bundle: true,
  platform: "node",
  format: "cjs",
  target: "es2023",
  external: ["electron"],
  logLevel: "warning",
});
