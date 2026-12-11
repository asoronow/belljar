import { readdir } from "node:fs/promises";
import { join } from "node:path";

import { build } from "esbuild";

/**
 * Make the files Electron loads into the window: its script with the
 * libraries in it, the stylesheet of the components the script imports, and
 * the preload, which a sandboxed page runs as one file. The script stays
 * beside the generated modules it imports by address.
 *
 * The render tests of the window are bundled too, each into one module that
 * `node --test` runs.
 */
const shell = join(import.meta.dirname, "..");
const renderTests = join(shell, "renderer", "__tests__");

await build({
  entryPoints: [join(shell, "renderer", "app.tsx")],
  outfile: join(shell, "renderer", "app.js"),
  bundle: true,
  format: "esm",
  target: "es2023",
  jsx: "automatic",
  define: { "process.env.NODE_ENV": '"production"' },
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

// What the check of the running window loads into it.
await build({
  entryPoints: [join(renderTests, "window-check.tsx")],
  outfile: join(renderTests, "window-check.js"),
  bundle: true,
  format: "esm",
  target: "es2023",
  jsx: "automatic",
  define: { "process.env.NODE_ENV": '"production"' },
  logLevel: "warning",
});

await build({
  entryPoints: (await readdir(renderTests)).filter((name) => name.endsWith(".test.tsx")).map((name) => join(renderTests, name)),
  outdir: renderTests,
  outExtension: { ".js": ".mjs" },
  bundle: true,
  platform: "node",
  format: "esm",
  target: "es2023",
  jsx: "automatic",
  loader: { ".css": "empty" },
  // The libraries are CommonJS, which asks for `require` where a module has none.
  banner: { js: 'import { createRequire } from "node:module"; const require = createRequire(import.meta.url);' },
  logLevel: "warning",
});
