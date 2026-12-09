import assert from "node:assert/strict";
import { readdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import { test } from "node:test";

import { resolveAsset } from "../main/assets.mjs";

const RENDERER = join(import.meta.dirname, "..", "renderer");
const PAGE = "belljar://app/";

async function filesUnder(directory: string, extension: string): Promise<string[]> {
  const entries = await readdir(directory, { recursive: true });
  return entries.filter((entry) => entry.endsWith(extension)).map((entry) => join(directory, entry));
}

function references(text: string, pattern: RegExp): string[] {
  return [...text.matchAll(pattern)].flatMap((match) => (match[1] === undefined ? [] : [match[1]]));
}

async function assertServed(from: string, specifiers: readonly string[]): Promise<void> {
  for (const specifier of specifiers) {
    const url = new URL(specifier, from).href;
    const asset = resolveAsset(RENDERER, url);
    assert.ok(asset !== null, `${specifier} in ${from} is not a file the window is served`);
    await assert.doesNotReject(readFile(asset.path), `${specifier} in ${from} does not exist`);
  }
}

function urlOf(file: string): string {
  return new URL(file.slice(RENDERER.length + 1).replaceAll("\\", "/"), PAGE).href;
}

// The window is served the files under renderer/ and nothing above it, so a script that
// imports a value from elsewhere in the shell compiles and then fails to load.
test("every module the window loads imports only modules the window is served", async () => {
  const modules = await filesUnder(RENDERER, ".mjs");
  assert.ok(modules.length > 0);
  for (const module of modules) {
    const source = await readFile(module, "utf8");
    await assertServed(urlOf(module), references(source, /^\s*(?:import|export)\s[^"'=(;]*["']([^"']+)["'];?\s*$/gm));
  }
});

test("the page lists the library of the viewer before the module that draws with it", async () => {
  const page = await readFile(join(RENDERER, "index.html"), "utf8");
  const scripts = [...page.matchAll(/<script\b([^>]*)>/g)].map((script) => script[1] ?? "");
  const library = scripts.findIndex((attributes) => attributes.includes('src="./vendor/openseadragon.min.js"'));
  const module = scripts.findIndex((attributes) => /\btype="module"/.test(attributes));

  assert.ok(library !== -1 && module !== -1);
  assert.ok(library < module, "deferred scripts and modules run in the order the page lists them");
  assert.match(scripts[library] ?? "", /\bdefer\b/);
  assert.doesNotMatch(scripts[library] ?? "", /\basync\b/);
});

test("the page loads only files the window is served, and nothing inline", async () => {
  const page = await readFile(join(RENDERER, "index.html"), "utf8");

  await assertServed(PAGE, references(page, /(?:src|href)="([^"]+)"/g));
  assert.equal(/<style|style=|<script(?![^>]*\bsrc=)|\son\w+=/.test(page), false);
});

test("every stylesheet loads only files the window is served", async () => {
  for (const sheet of await filesUnder(join(RENDERER, "styles"), ".css")) {
    const source = await readFile(sheet, "utf8");
    await assertServed(urlOf(sheet), references(source, /url\(\s*["']?([^"')]+)["']?\s*\)/g));
  }
});

test("each vendored font family comes with its licence", async () => {
  const fonts = await readdir(join(RENDERER, "fonts"));

  for (const family of ["space-grotesk", "ibm-plex-mono"]) {
    assert.equal(fonts.filter((name) => name.startsWith(`${family}-latin-`) && name.endsWith(".woff2")).length, 3);
    const licence = await readFile(join(RENDERER, "fonts", `${family}-OFL.txt`), "utf8");
    assert.match(licence, /SIL OPEN FONT LICENSE Version 1\.1/);
  }
});

function rule(sheet: string, selector: string): string {
  const start = sheet.indexOf(`${selector} {`);
  assert.ok(start >= 0, `no rule for ${selector}`);
  return sheet.slice(start, sheet.indexOf("}", start));
}

test("the focus ring has an outline for forced colours to paint, and no rule takes it from a control", async () => {
  const base = await readFile(join(RENDERER, "styles", "base.css"), "utf8");
  const components = await readFile(join(RENDERER, "styles", "components.css"), "utf8");

  assert.match(rule(base, "\n:focus-visible"), /outline: 2px solid transparent;/);
  const removals = [...`${base}\n${components}`.matchAll(/([^{}]+)\{[^}]*outline: (?:none|0);/g)].map((match) =>
    (match[1] ?? "").replace(/\/\*[^]*?\*\//g, "").trim(),
  );
  assert.deepEqual(removals, [".screen__heading:focus,\n.screen__heading:focus-visible"]);
});
