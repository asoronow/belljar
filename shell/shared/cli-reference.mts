/** One option or argument of a command of `belljar`. */
export interface ReferenceOption {
  /** The spellings that give it; the name of the argument when it is given by position. */
  readonly flags: readonly string[];
  /** The kind of value it takes; `flag` for one that takes none. */
  readonly value: string;
  /** The values it accepts, when it accepts only some. */
  readonly choices: readonly string[];
  /** The value used when it is left out; null when there is none to tell. */
  readonly default: string | null;
  readonly required: boolean;
  readonly help: string;
}

/** One command of `belljar`, as the command line reference tells it. */
export interface ReferenceCommand {
  /** The words that call it, `belljar atlas fetch`. */
  readonly name: string;
  readonly summary: string;
  /** How it is called, on one line. */
  readonly usage: string;
  readonly options: readonly ReferenceOption[];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isTexts(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((text) => typeof text === "string");
}

function optionOf(value: unknown): ReferenceOption | null {
  if (!isRecord(value)) {
    return null;
  }
  const { flags, value: kind, choices, default: fallback, required, help } = value;
  if (!isTexts(flags) || typeof kind !== "string" || !isTexts(choices) || typeof required !== "boolean" || typeof help !== "string") {
    return null;
  }
  if (fallback !== null && typeof fallback !== "string") {
    return null;
  }
  return { flags, value: kind, choices, default: fallback, required, help };
}

/**
 * Read the command line reference as `python/scripts/cli_reference.py` writes
 * it; null when it is anything else.
 */
export function parseReference(value: unknown): readonly ReferenceCommand[] | null {
  if (!isRecord(value) || !Array.isArray(value["commands"])) {
    return null;
  }
  const commands: ReferenceCommand[] = [];
  for (const entry of value["commands"]) {
    if (!isRecord(entry) || !Array.isArray(entry["options"])) {
      return null;
    }
    const { name, summary, usage } = entry;
    if (typeof name !== "string" || typeof summary !== "string" || typeof usage !== "string") {
      return null;
    }
    const options = entry["options"].map(optionOf);
    const read = options.filter((option) => option !== null);
    if (read.length !== options.length) {
      return null;
    }
    commands.push({ name, summary, usage, options: read });
  }
  return commands;
}
