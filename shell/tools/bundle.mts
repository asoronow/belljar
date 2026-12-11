import { existsSync } from "node:fs";
import { readdir } from "node:fs/promises";
import { join, resolve } from "node:path";

import { build, type Plugin } from "esbuild";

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

/**
 * Resolve a relative `.mjs` import to the TypeScript source beside it.
 *
 * @remarks esbuild takes an existing `.mjs` file before the `.mts` it was compiled from, so
 * a compiled file left in the tree by another build would be bundled in place of its source.
 */
const sourceFirst: Plugin = {
  name: "source-first",
  setup(builder) {
    builder.onResolve({ filter: /^\.{1,2}\/.*\.mjs$/ }, (args) => {
      const stem = resolve(args.resolveDir, args.path).slice(0, -".mjs".length);
      const source = [`${stem}.mts`, `${stem}.tsx`].find((path) => existsSync(path));
      return source === undefined ? undefined : { path: source };
    });
  },
};
const renderTests = join(shell, "renderer", "__tests__");

await build({
  entryPoints: [join(shell, "renderer", "app.tsx")],
  outfile: join(shell, "renderer", "app.js"),
  bundle: true,
  format: "esm",
  target: "es2023",
  jsx: "automatic",
  define: { "process.env.NODE_ENV": '"production"' },
  plugins: [sourceFirst],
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
  plugins: [sourceFirst],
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
  plugins: [sourceFirst],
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
  plugins: [sourceFirst],
  logLevel: "warning",
});
