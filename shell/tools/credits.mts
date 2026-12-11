import { readFile } from "node:fs/promises";
import { dirname, join } from "node:path";

/**
 * The credits as the window shows them: the people, data, models, fonts and
 * the libraries kept among the files of the window, written by hand in
 * `shell/credits.json`, and the packages that go into the app with the
 * licence each states of itself.
 */

/** Someone the app credits, with what they did. */
export interface Person {
  readonly name: string;
  readonly role: string;
}

/** An atlas or a model the app uses, with where it comes from. */
export interface DataCredit {
  readonly id: string;
  readonly kind: "atlas" | "model";
  readonly title: string;
  /** Null where the repository records no source. */
  readonly source: string | null;
  /** Null where the repository records no licence. */
  readonly licence: string | null;
  readonly credit: string | null;
}

/** A font of the window, with the licence file kept beside it. */
export interface FontCredit {
  readonly name: string;
  readonly copyright: string;
  readonly licence: string;
  readonly licenceFile: string;
}

/** A library kept as a file among the files of the window, with its licence beside it. */
export interface LibraryCredit {
  readonly name: string;
  readonly version: string;
  readonly copyright: string;
  readonly licence: string;
  readonly licenceFile: string;
}

/** A package that goes into the app, with the licence it states of itself. */
export interface PackageCredit {
  readonly name: string;
  readonly version: string;
  /** Null where the package states no licence. */
  readonly licence: string | null;
}

/** The credits written by hand in `shell/credits.json`. */
export interface WrittenCredits {
  readonly people: readonly Person[];
  readonly data: readonly DataCredit[];
  readonly fonts: readonly FontCredit[];
  readonly libraries: readonly LibraryCredit[];
}

/** Everything the Credits screen shows. */
export interface Credits extends WrittenCredits {
  readonly packages: readonly PackageCredit[];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function text(value: unknown, what: string): string {
  if (typeof value !== "string" || value.trim() === "") {
    throw new Error(`${what} must be some text`);
  }
  if (/[^\s@]+@[^\s@]+\.[^\s@]+/.test(value)) {
    throw new Error(`${what} holds an email address, which the credits do not show`);
  }
  return value;
}

function textOrNull(value: unknown, what: string): string | null {
  return value === null ? null : text(value, what);
}

function list(value: unknown, what: string): readonly unknown[] {
  if (!Array.isArray(value)) {
    throw new Error(`${what} must be a list`);
  }
  return value;
}

/**
 * Read the credits written by hand, refusing what the screen cannot show.
 *
 * @throws When a part is missing or malformed, a text holds an email address, or an id is credited twice.
 */
export function parseCredits(value: unknown): WrittenCredits {
  if (!isRecord(value)) {
    throw new Error("the credits must be an object");
  }
  const people = list(value["people"], "people").map((entry, index): Person => {
    const person = isRecord(entry) ? entry : {};
    return { name: text(person["name"], `the name of person ${String(index + 1)}`), role: text(person["role"], `the role of person ${String(index + 1)}`) };
  });
  const data = list(value["data"], "data").map((entry): DataCredit => {
    const item = isRecord(entry) ? entry : {};
    const id = text(item["id"], "the id of an atlas or model");
    const kind = item["kind"];
    if (kind !== "atlas" && kind !== "model") {
      throw new Error(`the kind of ${id} must be atlas or model`);
    }
    return {
      id,
      kind,
      title: text(item["title"], `the title of ${id}`),
      source: textOrNull(item["source"], `the source of ${id}`),
      licence: textOrNull(item["licence"], `the licence of ${id}`),
      credit: textOrNull(item["credit"], `the credit of ${id}`),
    };
  });
  const fonts = list(value["fonts"], "fonts").map((entry): FontCredit => {
    const font = isRecord(entry) ? entry : {};
    const name = text(font["name"], "the name of a font");
    return {
      name,
      copyright: text(font["copyright"], `the copyright of ${name}`),
      licence: text(font["licence"], `the licence of ${name}`),
      licenceFile: text(font["licenceFile"], `the licence file of ${name}`),
    };
  });
  const libraries = list(value["libraries"] ?? [], "libraries").map((entry): LibraryCredit => {
    const library = isRecord(entry) ? entry : {};
    const name = text(library["name"], "the name of a library");
    const version = text(library["version"], `the version of ${name}`);
    if (!/^\d+\.\d+\.\d+$/.test(version)) {
      throw new Error(`the version of ${name} must be one exact version`);
    }
    return {
      name,
      version,
      copyright: text(library["copyright"], `the copyright of ${name}`),
      licence: text(library["licence"], `the licence of ${name}`),
      licenceFile: text(library["licenceFile"], `the licence file of ${name}`),
    };
  });
  const ids = data.map((item) => item.id);
  const twice = ids.find((id, index) => ids.indexOf(id) !== index);
  if (twice !== undefined) {
    throw new Error(`${twice} is credited twice`);
  }
  return { people, data, fonts, libraries };
}

interface Manifest {
  readonly name: string;
  readonly version: string;
  readonly licence: string | null;
  readonly dependencies: readonly string[];
}

function licenceOf(manifest: Record<string, unknown>): string | null {
  const { license, licenses } = manifest;
  if (typeof license === "string" && license.trim() !== "") {
    return license;
  }
  if (isRecord(license) && typeof license["type"] === "string") {
    return license["type"];
  }
  if (Array.isArray(licenses)) {
    const types = licenses.flatMap((entry) => (isRecord(entry) && typeof entry["type"] === "string" ? [entry["type"]] : []));
    return types.length > 0 ? types.join(" or ") : null;
  }
  return null;
}

async function manifestAt(directory: string): Promise<Manifest | null> {
  let read: unknown;
  try {
    read = JSON.parse(await readFile(join(directory, "package.json"), "utf8"));
  } catch {
    return null;
  }
  if (!isRecord(read) || typeof read["name"] !== "string" || typeof read["version"] !== "string") {
    return null;
  }
  const dependencies = isRecord(read["dependencies"]) ? Object.keys(read["dependencies"]) : [];
  return { name: read["name"], version: read["version"], licence: licenceOf(read), dependencies };
}

/** Find a package as Node would from a folder: in its node_modules, then in those above. */
async function resolvePackage(name: string, from: string): Promise<{ directory: string; manifest: Manifest } | null> {
  for (let directory = from; ; directory = dirname(directory)) {
    const candidate = join(directory, "node_modules", name);
    const manifest = await manifestAt(candidate);
    if (manifest !== null) {
      return { directory: candidate, manifest };
    }
    if (dirname(directory) === directory) {
      return null;
    }
  }
}

/**
 * The packages that go into the app: those named, the packages they depend
 * on, and so on down, each once for every version of it that is installed,
 * in the order of their names. A package named in `alone` is listed without
 * what it depends on.
 *
 * @throws When a package that is depended on is not installed.
 */
export async function packagedPackages(
  appRoot: string,
  names: readonly string[],
  alone: readonly string[] = [],
): Promise<PackageCredit[]> {
  const found = new Map<string, PackageCredit>();
  for (const name of alone) {
    const resolved = await resolvePackage(name, appRoot);
    if (resolved === null) {
      throw new Error(`${name} is not installed; run npm install`);
    }
    const { version, licence } = resolved.manifest;
    found.set(`${name}@${version}`, { name, version, licence });
  }
  const waiting = names.map((name) => ({ name, from: appRoot }));
  for (let next = waiting.pop(); next !== undefined; next = waiting.pop()) {
    const resolved = await resolvePackage(next.name, next.from);
    if (resolved === null) {
      throw new Error(`${next.name} is depended on and not installed; run npm install`);
    }
    const { name, version, licence, dependencies } = resolved.manifest;
    const key = `${name}@${version}`;
    if (!found.has(key)) {
      found.set(key, { name, version, licence });
      waiting.push(...dependencies.map((dependency) => ({ name: dependency, from: resolved.directory })));
    }
  }
  return [...found.values()].sort((a, b) => a.name.localeCompare(b.name) || a.version.localeCompare(b.version));
}
