import { isRecord } from "../api.mjs";
import type { Mark } from "./setup-model.mjs";

/** The hash of the Log view. */
export const LOG_HASH = "#log";

/** One line the server logged, as it gave it, numbered in the order the window took the lines. */
export interface LogLine {
  readonly id: number;
  /** The level as the server names it: `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL`. */
  readonly level: string;
  /** When the line was logged, in ISO 8601 with its offset. */
  readonly time: string;
  readonly message: string;
}

/** What `log.get` answered: the lines after the cursor it was asked with, and the cursor after them. */
export interface LogAnswer {
  readonly lines: readonly Omit<LogLine, "id">[];
  readonly cursor: number;
}

/** The lines a view of the log shows: all of them, or those of a level and above. */
export type LogFilter = "all" | "warning" | "error";

/** The filters of the log, in the order they are offered. */
export const LOG_FILTERS: readonly { readonly value: LogFilter; readonly label: string }[] = [
  { value: "all", label: "All" },
  { value: "warning", label: "Warnings" },
  { value: "error", label: "Errors" },
];

const MARKS: Readonly<Record<string, Mark>> = {
  DEBUG: { tone: "plain", icon: "half", word: "DEBUG" },
  INFO: { tone: "plain", icon: "ring", word: "INFO" },
  WARNING: { tone: "warn", icon: "alert", word: "WARNING" },
  ERROR: { tone: "fail", icon: "cross", word: "ERROR" },
  CRITICAL: { tone: "fail", icon: "cross", word: "CRITICAL" },
};

const SHOWN: Readonly<Record<LogFilter, readonly string[] | null>> = {
  all: null,
  warning: ["WARNING", "ERROR", "CRITICAL"],
  error: ["ERROR", "CRITICAL"],
};

/** What the server answered of its log, or null when it is not written as that. */
export function parseLog(result: unknown): LogAnswer | null {
  if (!isRecord(result) || !Array.isArray(result["lines"])) {
    return null;
  }
  const cursor = result["cursor"];
  if (typeof cursor !== "number" || !Number.isInteger(cursor) || cursor < 0) {
    return null;
  }
  const lines: Omit<LogLine, "id">[] = [];
  for (const line of result["lines"]) {
    if (!isRecord(line) || typeof line["level"] !== "string" || typeof line["time"] !== "string" || typeof line["message"] !== "string") {
      return null;
    }
    lines.push({ level: line["level"], time: line["time"], message: line["message"] });
  }
  return { lines, cursor };
}

/** The fixed mark of the level of a line. */
export function levelMark(level: string): Mark {
  return MARKS[level] ?? { tone: "plain", icon: "ring", word: level };
}

/** The lines a filter leaves, in their order. */
export function linesShown(lines: readonly LogLine[], filter: LogFilter): readonly LogLine[] {
  const levels = SHOWN[filter];
  return levels === null ? lines : lines.filter((line) => levels.includes(line.level));
}

/** The time of day a line was logged at, on the clock of this machine, as `14:03:27`; the time as given when it is not a time. */
export function clockOf(time: string): string {
  const at = new Date(time);
  if (Number.isNaN(at.getTime())) {
    return time;
  }
  return [at.getHours(), at.getMinutes(), at.getSeconds()].map((part) => String(part).padStart(2, "0")).join(":");
}

/** The lines as plain text, one after another, each with its time, its level and its message as the server gave them. */
export function logText(lines: readonly LogLine[]): string {
  return lines.map((line) => `${line.time} ${line.level} ${line.message}`).join("\n");
}

/** How many lines there are, in words. */
export function linesText(count: number): string {
  return count === 1 ? "1 line" : `${String(count)} lines`;
}
