import type { Failure } from "../api.mjs";
import { isRecord } from "./json.mjs";

/**
 * The few settings of the server a user changes from the Setup screen. Each
 * is named as the server names it, by its section and its field. The bounds
 * are those of the server, but for the least size of a tile: the server sets
 * none, and the window takes no tile under one pixel.
 */

interface FieldBase {
  /** The section and the field, joined by a dot, as the server names the setting. */
  readonly key: string;
  readonly label: string;
}

export interface NumberField extends FieldBase {
  readonly kind: "number";
  readonly least: number;
  /** Null where the server sets no upper bound. */
  readonly most: number | null;
  readonly whole: boolean;
  readonly unit: string | null;
}

export interface ToggleField extends FieldBase {
  readonly kind: "toggle";
}

export type DefaultsField = NumberField | ToggleField;
export type FieldValue = number | boolean;

export const DEFAULTS_FIELDS: readonly DefaultsField[] = [
  { key: "detection.confidence_threshold", label: "Detection confidence", kind: "number", least: 0, most: 1, whole: false, unit: null },
  { key: "detection.tile_size", label: "Detection tile", kind: "number", least: 1, most: null, whole: true, unit: "px" },
  { key: "align.torch_threads", label: "Alignment threads", kind: "number", least: 1, most: null, whole: true, unit: null },
  { key: "align.fetch_weights", label: "Download missing files when a run needs them", kind: "toggle" },
];

/** How the server found the file of the settings; anything but these two is a problem with it. */
const SOUND_STATUSES = new Set<unknown>(["ok", "missing"]);

/** What is told of a file with a problem, by the status the server gives it. */
const PROBLEM_SENTENCES: Readonly<Record<string, string>> = {
  unreadable: "The saved settings could not be opened. The defaults are in use.",
  malformed: "The saved settings were damaged. The defaults are in use.",
  newer_version: "The settings were saved by a newer Belljar. The defaults are in use.",
  invalid: "Some saved settings no longer apply. The defaults are in use for those.",
};
const UNKNOWN_PROBLEM = "The saved settings could not be used. The defaults are in use.";

/** The sentence for the status of the settings file; null when nothing is wrong with it. */
export function problemOf(status: unknown): string | null {
  if (SOUND_STATUSES.has(status)) {
    return null;
  }
  return (typeof status === "string" ? PROBLEM_SENTENCES[status] : undefined) ?? UNKNOWN_PROBLEM;
}

export interface Defaults {
  /** What is wrong with the file of the settings, as the window words it; null when nothing is. */
  readonly problem: string | null;
  /** The value in force and the default of each field shown, by its key. */
  readonly values: Readonly<Record<string, FieldValue>>;
  readonly defaults: Readonly<Record<string, FieldValue>>;
  /** The keys of the fields the user set, which no longer follow their defaults. */
  readonly kept: readonly string[];
}

function at(nested: unknown, key: string): unknown {
  let value = nested;
  for (const part of key.split(".")) {
    if (!isRecord(value)) {
      return undefined;
    }
    value = value[part];
  }
  return value;
}

function valueOf(field: DefaultsField, nested: unknown): FieldValue | null {
  const value = at(nested, field.key);
  if (field.kind === "toggle") {
    return typeof value === "boolean" ? value : null;
  }
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/**
 * What the answer of a settings method says of the fields shown; null when it
 * is not one. The server tells only the values the user set, and the default
 * of every setting: a field it tells no default of is left out and not shown.
 */
export function parseDefaults(result: unknown): Defaults | null {
  if (!isRecord(result) || !isRecord(result["values"]) || !isRecord(result["defaults"])) {
    return null;
  }
  const values: Record<string, FieldValue> = {};
  const defaults: Record<string, FieldValue> = {};
  const kept: string[] = [];
  for (const field of DEFAULTS_FIELDS) {
    const value = valueOf(field, result["values"]);
    const initial = valueOf(field, result["defaults"]);
    if (initial !== null) {
      values[field.key] = value ?? initial;
      defaults[field.key] = initial;
      if (value !== null) {
        kept.push(field.key);
      }
    }
  }
  return { problem: problemOf(result["status"]), values, defaults, kept };
}

/** The fields to show: those the server told the default of. */
export function shownFields(defaults: Defaults): DefaultsField[] {
  return DEFAULTS_FIELDS.filter((field) => field.key in defaults.defaults);
}

/** Whether the user set a field, which is what the reset of the field undoes. */
export function isChanged(defaults: Defaults, key: string): boolean {
  return defaults.kept.includes(key);
}

/**
 * The request that makes a field hold a value, or null when it holds it
 * already. A field put back at its default is reset and not set, so that it
 * follows the default again.
 */
export function changeOf(
  defaults: Defaults,
  key: string,
  value: FieldValue,
): { method: "settings.set" | "settings.reset"; params: Readonly<Record<string, unknown>> } | null {
  if (value === defaults.defaults[key]) {
    return isChanged(defaults, key) ? { method: "settings.reset", params: resetParams(key) } : null;
  }
  return value === defaults.values[key] ? null : { method: "settings.set", params: setParams(key, value) };
}

/** A number as it stands in its field. */
export function entryText(value: number): string {
  return String(value);
}

export type Entry = { readonly ok: true; readonly value: number } | { readonly ok: false; readonly problem: string };

function boundsText(field: NumberField): string {
  const kind = field.whole ? "A whole number" : "A number";
  return field.most === null ? `${kind}, ${String(field.least)} or more` : `${kind} from ${String(field.least)} to ${String(field.most)}`;
}

/** Read what was typed into a field, by the bounds of the field. A comma is read as the decimal point. */
export function readEntry(field: NumberField, text: string): Entry {
  const trimmed = text.trim().replace(",", ".");
  const value = /^[+-]?(?:\d+\.?\d*|\.\d+)$/.test(trimmed) ? Number(trimmed) : Number.NaN;
  const inBounds = value >= field.least && (field.most === null || value <= field.most);
  if (!Number.isFinite(value) || !inBounds || (field.whole && !Number.isSafeInteger(value))) {
    return { ok: false, problem: boundsText(field) };
  }
  return { ok: true, value };
}

/** The params of `settings.set` for one field: its value, nested as the server keeps its settings. */
export function setParams(key: string, value: FieldValue): { values: Record<string, Record<string, FieldValue>> } {
  const [section = "", field = ""] = key.split(".");
  return { values: { [section]: { [field]: value } } };
}

/** The params of `settings.reset` for one field. */
export function resetParams(key: string): { keys: string[] } {
  return { keys: [key] };
}

export interface Refusal {
  /** What the server said of each field it named, by the key of the field. */
  readonly byField: Readonly<Record<string, string>>;
  /** What it said that names none of the fields; empty when every problem found its field. */
  readonly rest: string;
}

const INVALID_PARAMS_LEAD = /^Invalid params for [\w.]+:\s*/;

/**
 * Sort the refusal of `settings.set` by the fields it names. The server
 * joins its problems with semicolons, each led by the name of its setting,
 * the fields joined by dots, and a colon.
 */
export function readRefusal(message: string, keys: readonly string[]): Refusal {
  const byField: Record<string, string> = {};
  const rest: string[] = [];
  for (const problem of message.replace(INVALID_PARAMS_LEAD, "").split(/;\s+/)) {
    if (problem === "") {
      continue;
    }
    const key = keys.find((name) => problem.startsWith(`${name}:`));
    if (key === undefined) {
      rest.push(problem);
    } else if (!(key in byField)) {
      byField[key] = sentence(problem.slice(key.length + 1));
    }
  }
  return { byField, rest: rest.join("; ") };
}

export const NOT_TAKEN = "Not a value this setting takes";
export const NOT_SAVED = "Not saved";
const INVALID_PARAMS = -32602;

function sentence(text: string): string {
  const trimmed = text.trim();
  return trimmed === "" ? NOT_TAKEN : trimmed.charAt(0).toUpperCase() + trimmed.slice(1);
}

/**
 * What the refusal of a change to one field is shown as, beside that field:
 * what the server said of that field, and a fixed sentence when it named
 * another or none.
 */
export function refusalFor(message: string, key: string): string {
  return readRefusal(message, [key]).byField[key] ?? NOT_TAKEN;
}

/**
 * What is shown beside a field whose change came to nothing. Only a refusal
 * of the value is told in the words of the server; anything else that went
 * wrong is not of the field, and its message is not for the screen.
 */
export function failureText(error: Failure, key: string): string {
  return error.code === INVALID_PARAMS ? refusalFor(error.message, key) : NOT_SAVED;
}
