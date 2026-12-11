import { copyFile, mkdir, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

import { parseReference, type ReferenceCommand } from "../shared/cli-reference.mjs";
import { packagedPackages, parseCredits, type Credits } from "./credits.mjs";
import { brokenLinks, moduleOf, renderPage, type RenderedPage } from "./guide.mjs";

/**
 * Write what the window loads of the guide, the credits and the command line
 * reference, as modules under `shell/renderer/generated`: the window is given
 * scripts of its own origin and cannot fetch a file, so each page is a module
 * that exports its HTML.
 */

/** The rendered guide. */
export interface Guide {
  readonly pages: readonly RenderedPage[];
  /** The files of the images folder that the pages show. */
  readonly images: readonly string[];
}

async function filesIn(directory: string): Promise<string[]> {
  try {
    return await readdir(directory);
  } catch {
    return [];
  }
}

/**
 * Render the guide of a folder, in the order of its `contents.json`.
 *
 * @throws When the contents name a page that is not there, a page is not in
 *   the contents, a page does not render, or a link between pages leads nowhere.
 */
export async function buildGuide(guideDir: string): Promise<Guide> {
  const contents: unknown = JSON.parse(await readFile(join(guideDir, "contents.json"), "utf8"));
  if (!Array.isArray(contents) || !contents.every((file): file is string => typeof file === "string")) {
    throw new Error("contents.json must be a list of the files of the pages, in order");
  }
  const written = (await readdir(guideDir)).filter((file) => file.endsWith(".md"));
  const unlisted = written.filter((file) => !contents.includes(file));
  if (unlisted.length > 0) {
    throw new Error(`${unlisted.join(", ")} is not in contents.json`);
  }
  if (new Set(contents).size !== contents.length) {
    throw new Error("contents.json names a page twice");
  }
  const context = { files: contents, images: await filesIn(join(guideDir, "images")) };
  const pages: RenderedPage[] = [];
  for (const file of contents) {
    let markdown: string;
    try {
      markdown = await readFile(join(guideDir, file), "utf8");
    } catch {
      throw new Error(`contents.json names ${file}, which is not in ${guideDir}`);
    }
    pages.push(renderPage({ file, markdown }, context));
  }
  const broken = brokenLinks(pages);
  if (broken.length > 0) {
    throw new Error(broken.join("; "));
  }
  return { pages, images: [...new Set(pages.flatMap((page) => page.images))] };
}

/** Electron goes into the app as itself: what its package depends on only fetches it. */
const RUNTIME = ["electron"];

/**
 * Read the credits of a checkout: those written by hand, and the packages that go into the app.
 *
 * @throws When a licence file the credits name is not among the files of the window.
 */
export async function buildCredits(appRoot: string): Promise<Credits> {
  const written = parseCredits(JSON.parse(await readFile(join(appRoot, "shell", "credits.json"), "utf8")));
  for (const font of written.fonts) {
    try {
      await readFile(join(appRoot, "shell", "renderer", "fonts", font.licenceFile));
    } catch {
      throw new Error(`${font.licenceFile}, the licence of ${font.name}, is not among the fonts of the window`);
    }
  }
  for (const library of written.libraries) {
    try {
      await readFile(join(appRoot, "shell", "renderer", "vendor", library.licenceFile));
    } catch {
      throw new Error(`${library.licenceFile}, the licence of ${library.name}, is not among the libraries of the window`);
    }
  }
  const manifest: unknown = JSON.parse(await readFile(join(appRoot, "package.json"), "utf8"));
  const dependencies =
    typeof manifest === "object" && manifest !== null && "dependencies" in manifest && typeof manifest.dependencies === "object" && manifest.dependencies !== null
      ? Object.keys(manifest.dependencies)
      : [];
  return { ...written, packages: await packagedPackages(appRoot, dependencies, RUNTIME) };
}

/**
 * Read the command line reference kept in the repository.
 *
 * @throws When the file is not a reference.
 */
export async function buildCliReference(appRoot: string): Promise<readonly ReferenceCommand[]> {
  const reference = parseReference(JSON.parse(await readFile(join(appRoot, "shell", "cli-reference.json"), "utf8")));
  if (reference === null) {
    throw new Error("shell/cli-reference.json is not a command line reference; write it again with npm run reference:cli");
  }
  return reference;
}

/** Write the generated modules of a checkout, replacing those that are there. */
export async function generate(appRoot: string): Promise<void> {
  const guideDir = join(appRoot, "docs", "guide");
  const out = join(appRoot, "shell", "renderer", "generated");
  const guide = await buildGuide(guideDir);
  const credits = await buildCredits(appRoot);
  const reference = await buildCliReference(appRoot);

  await rm(out, { recursive: true, force: true });
  await mkdir(join(out, "guide"), { recursive: true });
  await writeFile(
    join(out, "guide-contents.mjs"),
    moduleOf(
      "pages",
      guide.pages.map((page) => ({ slug: page.slug, title: page.title })),
    ),
  );
  for (const page of guide.pages) {
    await writeFile(join(out, "guide", `${page.slug}.mjs`), moduleOf("html", page.html));
  }
  if (guide.images.length > 0) {
    await mkdir(join(out, "guide-images"), { recursive: true });
    for (const image of guide.images) {
      await copyFile(join(guideDir, "images", image), join(out, "guide-images", image));
    }
  }
  await writeFile(join(out, "credits.mjs"), moduleOf("credits", credits));
  await writeFile(join(out, "cli-reference.mjs"), moduleOf("commands", reference));
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  await generate(join(import.meta.dirname, "..", ".."));
}
