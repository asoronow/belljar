import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import { pathToFileURL } from "node:url";

import { packagedPackages, parseCredits as parseWritten } from "../tools/credits.mjs";
import { buildCredits } from "../tools/generate.mjs";
import {
  LICENCE_NOT_RECORDED,
  SOURCE_NOT_RECORDED,
  kindLabel,
  licenceText,
  parseCredits,
  sourceText,
} from "../renderer/credits-model.mjs";

const ROOT = join(import.meta.dirname, "..", "..");
const FONTS = join(ROOT, "shell", "renderer", "fonts");
const EMAIL = /[^\s@"]+@[^\s@"]+\.[a-z]{2,}/i;

const scratch: string[] = [];
after(async () => {
  for (const directory of scratch) {
    await rm(directory, { recursive: true, force: true });
  }
});

async function installed(root: string, path: string, manifest: Record<string, unknown>): Promise<void> {
  await mkdir(join(root, path), { recursive: true });
  await writeFile(join(root, path, "package.json"), JSON.stringify(manifest));
}

async function tree(): Promise<string> {
  const root = await mkdtemp(join(tmpdir(), "belljar-credits-"));
  scratch.push(root);
  await installed(root, "node_modules/first", { name: "first", version: "1.0.0", license: "MIT", dependencies: { shared: "^2", quiet: "*" } });
  await installed(root, "node_modules/first/node_modules/shared", { name: "shared", version: "2.0.0", license: { type: "ISC" } });
  await installed(root, "node_modules/shared", { name: "shared", version: "1.0.0", licenses: [{ type: "MIT" }, { type: "Apache-2.0" }] });
  await installed(root, "node_modules/quiet", { name: "quiet", version: "0.1.0" });
  await installed(root, "node_modules/second", { name: "second", version: "3.0.0", license: "BSD-3-Clause", dependencies: { shared: "^1" } });
  await installed(root, "node_modules/runtime", { name: "runtime", version: "9.0.0", license: "MIT", dependencies: { fetcher: "*" } });
  await installed(root, "node_modules/fetcher", { name: "fetcher", version: "1.0.0", license: "MIT" });
  await installed(root, "node_modules/unused", { name: "unused", version: "1.0.0", license: "MIT" });
  return root;
}

test("the packages of the app are those it depends on, all the way down, with the licence each states", async () => {
  const packages = await packagedPackages(await tree(), ["first", "second"], ["runtime"]);

  assert.deepEqual(packages, [
    { name: "first", version: "1.0.0", licence: "MIT" },
    { name: "quiet", version: "0.1.0", licence: null },
    { name: "runtime", version: "9.0.0", licence: "MIT" },
    { name: "second", version: "3.0.0", licence: "BSD-3-Clause" },
    { name: "shared", version: "1.0.0", licence: "MIT or Apache-2.0" },
    { name: "shared", version: "2.0.0", licence: "ISC" },
  ]);
});

test("a package that is depended on and not installed stops the build", async () => {
  await assert.rejects(packagedPackages(await tree(), ["absent"]), /absent is depended on and not installed/);
  await assert.rejects(packagedPackages(await tree(), [], ["absent"]), /absent is not installed/);
});

test("credits with an email address, a missing name or an id given twice are refused", () => {
  const entry = { id: "a", kind: "atlas", title: "A", source: null, licence: null, credit: null };

  assert.deepEqual(parseWritten({ people: [], data: [entry], fonts: [] }).data, [entry]);
  assert.throws(() => parseWritten({ people: [{ name: "A Person <person@example.org>", role: "Author" }], data: [], fonts: [] }), /email address/);
  assert.throws(() => parseWritten({ people: [{ role: "Author" }], data: [], fonts: [] }), /name of person 1/);
  assert.throws(() => parseWritten({ people: [], data: [entry, entry], fonts: [] }), /credited twice/);
  assert.throws(() => parseWritten({ people: [], data: [{ ...entry, kind: "font" }], fonts: [] }), /atlas or model/);
  assert.throws(() => parseWritten({ people: [], data: [{ ...entry, licence: "" }], fonts: [] }), /licence of a/);
  assert.throws(() => parseWritten({ people: [], data: [] }), /fonts must be a list/);
});

test("the credits of the app name its people without an address, and its fonts with their licences", async () => {
  const credits = await buildCredits(ROOT);

  assert.ok(credits.people.length > 0);
  assert.equal(EMAIL.test(JSON.stringify(credits)), false);
  assert.deepEqual(credits.fonts.map((font) => font.name).sort(), ["IBM Plex Mono", "Space Grotesk"]);
  for (const font of credits.fonts) {
    const licence = await readFile(join(FONTS, font.licenceFile), "utf8");
    assert.ok(licence.startsWith(font.copyright), `${font.name}: ${font.copyright}`);
    assert.match(licence, /SIL OPEN FONT LICENSE Version 1\.1/);
    assert.equal(font.licence, "SIL Open Font License, Version 1.1");
  }
});

test("the credits name the library bundled into the window, at the version that is bundled", async () => {
  const credits = await buildCredits(ROOT);
  const vendor = join(ROOT, "shell", "renderer", "vendor");
  const installedAt = join(ROOT, "node_modules", "openseadragon");
  const manifest: unknown = JSON.parse(await readFile(join(ROOT, "package.json"), "utf8"));
  const pinned = typeof manifest === "object" && manifest !== null && "devDependencies" in manifest ? manifest.devDependencies : null;
  const library = credits.libraries.find((listed) => listed.name === "OpenSeadragon");
  assert.ok(library !== undefined);

  assert.ok(typeof pinned === "object" && pinned !== null && "openseadragon" in pinned);
  assert.equal(pinned.openseadragon, library.version, "the package that is bundled is pinned to the same version");
  const licence = await readFile(join(vendor, library.licenceFile), "utf8");
  assert.equal(licence, await readFile(join(installedAt, "LICENSE.txt"), "utf8"));
  for (const holder of library.copyright.split("; ")) {
    assert.ok(licence.includes(holder), holder);
  }
  assert.match(licence, /Neither the name of CodePlex Foundation nor the names of its contributors\s+may be used to endorse/);
  assert.equal(library.licence, "BSD 3-Clause License");
});

test("the credits name the uv that builds the environment, at the version that is fetched, with its licence", async () => {
  const credits = await buildCredits(ROOT);
  const uv = credits.libraries.find((listed) => listed.name === "uv");
  assert.ok(uv !== undefined);

  const fetched = /const VERSION = "([^"]+)";/.exec(await readFile(join(ROOT, "scripts", "vendor-uv.mjs"), "utf8"));
  assert.equal(uv.version, fetched?.[1]);
  const licence = await readFile(join(ROOT, "shell", "renderer", "vendor", uv.licenceFile), "utf8");
  assert.ok(licence.includes(uv.copyright), uv.copyright);
  assert.equal(uv.licence, "MIT License or Apache License 2.0");
});

test("credits that name a library licence the window does not carry are not built", async () => {
  const root = await mkdtemp(join(tmpdir(), "belljar-credits-"));
  scratch.push(root);
  const library = { name: "A Library", version: "1.2.3", copyright: "Copyright", licence: "A licence", licenceFile: "a-library-LICENSE.txt" };
  await mkdir(join(root, "shell", "renderer", "vendor"), { recursive: true });
  await writeFile(join(root, "shell", "credits.json"), JSON.stringify({ people: [], data: [], fonts: [], libraries: [library] }));
  await writeFile(join(root, "package.json"), JSON.stringify({ name: "app", version: "1.0.0", dependencies: {} }));
  await installed(root, "node_modules/electron", { name: "electron", version: "1.0.0", license: "MIT" });

  await assert.rejects(buildCredits(root), /a-library-LICENSE\.txt, the licence of A Library, is not among the libraries/);
  await writeFile(join(root, "shell", "renderer", "vendor", "a-library-LICENSE.txt"), "A licence\n");
  assert.deepEqual((await buildCredits(root)).libraries, [library]);
  assert.throws(() => parseWritten({ people: [], data: [], fonts: [], libraries: [{ ...library, version: "^1.2.3" }] }), /one exact version/);
  assert.throws(() => parseWritten({ people: [], data: [], fonts: [], libraries: "none" }), /libraries must be a list/);
  assert.deepEqual(parseWritten({ people: [], data: [], fonts: [] }).libraries, []);
});

test("the credits list every package the app depends on, and Electron", async () => {
  const credits = await buildCredits(ROOT);
  const manifest: unknown = JSON.parse(await readFile(join(ROOT, "package.json"), "utf8"));
  assert.ok(typeof manifest === "object" && manifest !== null);
  const dependencies = "dependencies" in manifest && typeof manifest.dependencies === "object" && manifest.dependencies !== null ? Object.keys(manifest.dependencies) : [];
  const names = credits.packages.map((listed) => listed.name);

  for (const name of [...dependencies, "electron"]) {
    assert.ok(names.includes(name), `${name} is not credited`);
  }
  assert.deepEqual(names, [...names].sort((a, b) => a.localeCompare(b)));
  for (const name of ["markdown-it", "typescript"]) {
    assert.equal(names.includes(name), false, `${name} is no part of the app`);
  }
});

test("the window reads the credits the app was built with", async () => {
  const module: unknown = await import(pathToFileURL(join(ROOT, "shell", "renderer", "generated", "credits.mjs")).href);
  assert.ok(typeof module === "object" && module !== null && "credits" in module);
  const built = await buildCredits(ROOT);
  const read = parseCredits(module.credits);

  assert.deepEqual(read?.people, built.people);
  assert.deepEqual(read?.data, built.data);
  assert.deepEqual(read?.packages, built.packages);
  assert.deepEqual(
    read?.fonts,
    built.fonts.map(({ name, copyright, licence }) => ({ name, copyright, licence })),
  );
  assert.deepEqual(
    read?.libraries,
    built.libraries.map(({ name, version, copyright, licence }) => ({ name, version, copyright, licence })),
  );
  assert.equal(EMAIL.test(JSON.stringify(module.credits)), false);
});

test("credits that name a font licence the window does not carry are not built", async () => {
  const root = await mkdtemp(join(tmpdir(), "belljar-credits-"));
  scratch.push(root);
  const font = { name: "A Font", copyright: "Copyright", licence: "A licence", licenceFile: "a-font-OFL.txt" };
  await mkdir(join(root, "shell", "renderer", "fonts"), { recursive: true });
  await writeFile(join(root, "shell", "credits.json"), JSON.stringify({ people: [], data: [], fonts: [font] }));
  await writeFile(join(root, "package.json"), JSON.stringify({ name: "app", version: "1.0.0", dependencies: {} }));
  await installed(root, "node_modules/electron", { name: "electron", version: "1.0.0", license: "MIT" });

  await assert.rejects(buildCredits(root), /a-font-OFL\.txt, the licence of A Font, is not among the fonts/);
  await writeFile(join(root, "shell", "renderer", "fonts", "a-font-OFL.txt"), "A licence\n");
  assert.deepEqual((await buildCredits(root)).fonts, [font]);
});

test("a kind the credits do not know is shown as written, and no name of an object is a kind", () => {
  assert.equal(kindLabel("dataset"), "DATASET");
  assert.equal(kindLabel("constructor"), "CONSTRUCTOR");
  assert.equal(kindLabel("toString"), "TOSTRING");
});

test("what the repository does not record is said so, and never filled in", () => {
  assert.equal(sourceText(null), SOURCE_NOT_RECORDED);
  assert.equal(licenceText(null), LICENCE_NOT_RECORDED);
  assert.equal(sourceText("Meta AI"), "Meta AI");
  assert.equal(licenceText("Apache-2.0"), "Apache-2.0");
  assert.equal(kindLabel("atlas"), "ATLAS");
  assert.equal(kindLabel("model"), "MODEL");

  const read = parseCredits({
    people: [{ name: "A Person", role: "Author" }, { role: "nameless" }, "text"],
    data: [{ id: "a", kind: "atlas", title: "A", source: "", licence: null }, { title: "no id" }],
    fonts: "none",
    packages: [{ name: "p", version: "1.0.0" }],
  });
  assert.deepEqual(read, {
    people: [{ name: "A Person", role: "Author" }],
    data: [{ id: "a", kind: "atlas", title: "A", source: null, licence: null, credit: null }],
    fonts: [],
    libraries: [],
    packages: [{ name: "p", version: "1.0.0", licence: null }],
  });
  assert.equal(parseCredits("credits"), null);
});
