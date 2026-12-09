import { isRecord } from "./json.mjs";

/**
 * The few settings of the server a user changes from the Setup screen. Each
 * is named as the server names it, by its section and its field, and held to
 * the bounds the server holds it to, so that what the window lets through is
 * what the server takes.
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

/** How the server found the file of the settings; anything but the first two is a problem with it. */
const SOUND_STATUSES = new Set<unknown>(["ok", "missing"]);

export interface Defaults {
  /** What is wrong with the file of the settings, in the words of the server; null when nothing is. */
  readonly problem: string | null;
  /** The value in force and the default of each field shown, by its key. */
  readonly values: Readonly<Record<string, FieldValue>>;
  readonly defaults: Readonly<Record<string, FieldValue>>;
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
 * What a `settings.get` result says of the fields shown; null when it is not
 * one. A field the server does not tell of is left out and not shown.
 */
export function parseDefaults(result: unknown): Defaults | null {
  if (!isRecord(result) || !isRecord(result["values"]) || !isRecord(result["defaults"])) {
    return null;
  }
  const values: Record<string, FieldValue> = {};
  const defaults: Record<string, FieldValue> = {};
  for (const field of DEFAULTS_FIELDS) {
    const value = valueOf(field, result["values"]);
    const initial = valueOf(field, result["defaults"]);
    if (value !== null && initial !== null) {
      values[field.key] = value;
      defaults[field.key] = initial;
    }
  }
  const told = result["problem"];
  const problem = SOUND_STATUSES.has(result["status"])
    ? null
    : typeof told === "string" && told.trim() !== ""
      ? told.trim()
      : "The settings could not be read";
  return { problem, values, defaults };
}

/** The fields to show: those the server told the value and the default of. */
export function shownFields(defaults: Defaults): DefaultsField[] {
  return DEFAULTS_FIELDS.filter((field) => field.key in defaults.values);
}

/** Whether a value is another than the default, which is what the reset of a field undoes. */
export function isChanged(defaults: Defaults, key: string): boolean {
  return defaults.values[key] !== defaults.defaults[key];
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

/** Read what was typed into a field, by the bounds the server holds the setting to. */
export function readEntry(field: NumberField, text: string): Entry {
  const trimmed = text.trim();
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
 * writes one problem to a line or between semicolons, each led by the name of
 * its field and a colon.
 */
export function readRefusal(message: string, keys: readonly string[]): Refusal {
  const byField: Record<string, string> = {};
  const rest: string[] = [];
  for (const problem of message.replace(INVALID_PARAMS_LEAD, "").split(/\s*[\n;]\s*/)) {
    if (problem === "") {
      continue;
    }
    const key = keys.find((name) => problem.startsWith(`${name}:`) || problem.startsWith(`values.${name}:`));
    if (key === undefined) {
      rest.push(problem);
    } else if (!(key in byField)) {
      byField[key] = sentence(problem.slice(problem.indexOf(`${key}:`) + key.length + 1));
    }
  }
  return { byField, rest: rest.join("; ") };
}

function sentence(text: string): string {
  const trimmed = text.trim();
  return trimmed === "" ? "Not a value this setting takes" : trimmed.charAt(0).toUpperCase() + trimmed.slice(1);
}

/** What the refusal of a change to one field is shown as, beside that field. */
export function refusalFor(message: string, key: string): string {
  const refusal = readRefusal(message, [key]);
  return refusal.byField[key] ?? sentence(refusal.rest);
}
