import { isRecord } from "../api.mjs";

/** Someone the app is credited to. */
export interface Person {
  readonly name: string;
  readonly role: string;
}

/** The credit of an atlas or a model the app downloads. */
export interface DataCredit {
  readonly id: string;
  readonly kind: string;
  readonly title: string;
  readonly source: string | null;
  readonly licence: string | null;
  readonly credit: string | null;
}

/** The credit of a font of the window. */
export interface FontCredit {
  readonly name: string;
  readonly copyright: string;
  readonly licence: string;
}

/** The credit of a library that ships inside the window. */
export interface LibraryCredit {
  readonly name: string;
  readonly version: string;
  readonly copyright: string;
  readonly licence: string;
}

/** A package the app depends on, with the licence it declares. */
export interface PackageCredit {
  readonly name: string;
  readonly version: string;
  readonly licence: string | null;
}

/** Everything the Credits screen lists. */
export interface Credits {
  readonly people: readonly Person[];
  readonly data: readonly DataCredit[];
  readonly fonts: readonly FontCredit[];
  readonly libraries: readonly LibraryCredit[];
  readonly packages: readonly PackageCredit[];
}

/** Said in place of a source the credits do not hold. */
export const SOURCE_NOT_RECORDED = "Source not recorded";
/** Said in place of a licence the credits do not hold. */
export const LICENCE_NOT_RECORDED = "Licence not recorded";

const KIND_LABELS: ReadonlyMap<string, string> = new Map([
  ["atlas", "ATLAS"],
  ["model", "MODEL"],
]);

function text(value: unknown): string | null {
  return typeof value === "string" && value !== "" ? value : null;
}

function each<Item>(value: unknown, read: (entry: Record<string, unknown>) => Item | null): Item[] {
  return Array.isArray(value) ? value.flatMap((entry) => (isRecord(entry) ? (read(entry) ?? []) : [])) : [];
}

/** Read the credits the app was built with; an entry that lacks its name is left out. */
export function parseCredits(value: unknown): Credits | null {
  if (!isRecord(value)) {
    return null;
  }
  return {
    people: each(value["people"], (entry) => {
      const name = text(entry["name"]);
      const role = text(entry["role"]);
      return name === null || role === null ? null : { name, role };
    }),
    data: each(value["data"], (entry) => {
      const id = text(entry["id"]);
      const title = text(entry["title"]);
      return id === null || title === null
        ? null
        : {
            id,
            title,
            kind: text(entry["kind"]) ?? "",
            source: text(entry["source"]),
            licence: text(entry["licence"]),
            credit: text(entry["credit"]),
          };
    }),
    fonts: each(value["fonts"], (entry) => {
      const name = text(entry["name"]);
      const copyright = text(entry["copyright"]);
      const licence = text(entry["licence"]);
      return name === null || copyright === null || licence === null ? null : { name, copyright, licence };
    }),
    libraries: each(value["libraries"], (entry) => {
      const name = text(entry["name"]);
      const version = text(entry["version"]);
      const copyright = text(entry["copyright"]);
      const licence = text(entry["licence"]);
      return name === null || version === null || copyright === null || licence === null ? null : { name, version, copyright, licence };
    }),
    packages: each(value["packages"], (entry) => {
      const name = text(entry["name"]);
      const version = text(entry["version"]);
      return name === null || version === null ? null : { name, version, licence: text(entry["licence"]) };
    }),
  };
}

/** The tag a data credit carries for its kind. */
export function kindLabel(kind: string): string {
  return KIND_LABELS.get(kind) ?? kind.toUpperCase();
}

/** The source of a credit, or the words that stand for one not recorded. */
export function sourceText(source: string | null): string {
  return source ?? SOURCE_NOT_RECORDED;
}

/** The licence of a credit, or the words that stand for one not recorded. */
export function licenceText(licence: string | null): string {
  return licence ?? LICENCE_NOT_RECORDED;
}
