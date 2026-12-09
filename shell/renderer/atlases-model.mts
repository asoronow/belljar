import { isRecord } from "./json.mjs";
import type { Mark } from "./setup-model.mjs";

/**
 * The atlases of the age ranges: which are on this machine, which were asked
 * for, and which is being downloaded. The server makes one atlas ready at a
 * time, so the ones asked for meanwhile wait here, in the order they were
 * asked for, and are sent one by one.
 */

export const AGE_RANGES = ["adult", "p4_6", "p7_10", "p11_17", "p18_27", "p28_55"] as const;
export type AgeRange = (typeof AGE_RANGES)[number];

export const AGE_RANGE_LABELS: Readonly<Record<AgeRange, string>> = {
  adult: "Adult",
  p4_6: "P4 to P6",
  p7_10: "P7 to P10",
  p11_17: "P11 to P17",
  p18_27: "P18 to P27",
  p28_55: "P28 to P55",
};

export function isAgeRange(value: unknown): value is AgeRange {
  return AGE_RANGES.some((range) => range === value);
}

export type OnDisk = Readonly<Partial<Record<AgeRange, boolean>>>;

export interface AtlasDownload {
  readonly range: AgeRange;
  /** The share of the download done, from 0 to 1; null while it cannot be told. */
  readonly fraction: number | null;
}

export interface AtlasesState {
  /** Whether the atlas of each age range is on this machine; null until the server said. */
  readonly onDisk: OnDisk | null;
  /** The age ranges asked for and not sent to the server yet, the next one first. */
  readonly waiting: readonly AgeRange[];
  readonly running: AtlasDownload | null;
  /** The age ranges whose last download did not come through. */
  readonly failed: readonly AgeRange[];
}

export const INITIAL_ATLASES: AtlasesState = { onDisk: null, waiting: [], running: null, failed: [] };

/** How a download ended: with the atlas, without it, or stopped by the user. */
export type DownloadEnd = "done" | "failed" | "stopped";

export type AtlasEvent =
  | { readonly type: "status"; readonly onDisk: OnDisk }
  | { readonly type: "ask"; readonly range: AgeRange }
  | { readonly type: "withdraw"; readonly range: AgeRange }
  | { readonly type: "started"; readonly range: AgeRange }
  | { readonly type: "progress"; readonly fraction: number | null }
  | { readonly type: "ended"; readonly range: AgeRange; readonly end: DownloadEnd };

/** The age ranges an `atlas.status` or `atlas.fetch` result tells of; null when it tells of none. */
export function parseAgeRanges(result: unknown): OnDisk | null {
  if (!isRecord(result) || !Array.isArray(result["age_ranges"])) {
    return null;
  }
  const onDisk: Partial<Record<AgeRange, boolean>> = {};
  for (const entry of result["age_ranges"]) {
    if (!isRecord(entry) || typeof entry["on_disk"] !== "boolean") {
      return null;
    }
    const range = entry["age_range"];
    // An age range this window has no row for is passed over, not a reason to show none.
    if (isAgeRange(range)) {
      onDisk[range] = entry["on_disk"];
    }
  }
  return onDisk;
}

function without(ranges: readonly AgeRange[], range: AgeRange): readonly AgeRange[] {
  return ranges.includes(range) ? ranges.filter((other) => other !== range) : ranges;
}

export function atlasesAfter(state: AtlasesState, event: AtlasEvent): AtlasesState {
  switch (event.type) {
    case "status":
      return {
        ...state,
        onDisk: event.onDisk,
        // What is there now needs no download, and its earlier failure is of no account.
        waiting: state.waiting.filter((range) => event.onDisk[range] !== true),
        failed: state.failed.filter((range) => event.onDisk[range] !== true),
      };
    case "ask":
      if (state.onDisk?.[event.range] !== false || state.running?.range === event.range || state.waiting.includes(event.range)) {
        return state;
      }
      return { ...state, waiting: [...state.waiting, event.range], failed: without(state.failed, event.range) };
    case "withdraw":
      return { ...state, waiting: without(state.waiting, event.range) };
    case "started":
      return { ...state, waiting: without(state.waiting, event.range), running: { range: event.range, fraction: null } };
    case "progress":
      return state.running === null ? state : { ...state, running: { ...state.running, fraction: event.fraction } };
    case "ended": {
      if (state.running?.range !== event.range) {
        return state;
      }
      const ended = { ...state, running: null };
      if (event.end === "done") {
        return { ...ended, onDisk: { ...state.onDisk, [event.range]: true } };
      }
      return event.end === "failed" ? { ...ended, failed: [...without(state.failed, event.range), event.range] } : ended;
    }
  }
}

/** The age range to send to the server next; null while one is downloading or none waits. */
export function nextDownload(state: AtlasesState): AgeRange | null {
  return state.running === null ? (state.waiting[0] ?? null) : null;
}

export type RowAction = "download" | "retry" | "cancel";

export interface AtlasRow {
  readonly range: AgeRange;
  readonly label: string;
  readonly mark: Mark;
  /** The one thing the row offers, or null when it offers nothing. */
  readonly action: { readonly kind: RowAction; readonly label: string; readonly name: string } | null;
  /** Set while the row downloads: the share done, or null while it cannot be told. */
  readonly progress?: number | null;
}

export interface RowsContext {
  /** Whether the server answers: nothing is offered while it does not. */
  readonly serverReady: boolean;
  /** Whether the files of the adult atlas are being fetched, which the banner of the screen tells. */
  readonly adultBusy: boolean;
}

const MARKS = {
  checking: { tone: "plain", icon: "ring", word: "CHECKING" },
  ready: { tone: "good", icon: "check", word: "READY" },
  // Nothing runs without the adult atlas; a young one is only missed by a project of that age.
  missingAdult: { tone: "fail", icon: "cross", word: "MISSING" },
  missing: { tone: "plain", icon: "ring", word: "MISSING" },
  downloading: { tone: "run", icon: "busy", word: "DOWNLOADING" },
  waiting: { tone: "plain", icon: "half", word: "WAITING" },
  failed: { tone: "fail", icon: "cross", word: "FAILED" },
} as const satisfies Record<string, Mark>;

function action(kind: RowAction, label: string): AtlasRow["action"] {
  const names: Readonly<Record<RowAction, string>> = {
    download: `Download the ${label} atlas`,
    retry: `Try the ${label} atlas again`,
    cancel: `Cancel the ${label} atlas`,
  };
  const labels: Readonly<Record<RowAction, string>> = { download: "Download", retry: "Try again", cancel: "Cancel" };
  return { kind, label: labels[kind], name: names[kind] };
}

function rowOf(range: AgeRange, state: AtlasesState, context: RowsContext): AtlasRow {
  const label = AGE_RANGE_LABELS[range];
  const here = state.onDisk?.[range];
  if (range === "adult") {
    // The adult atlas is fetched with the files of the screen, through its banner.
    const mark = context.adultBusy ? MARKS.downloading : here === undefined ? MARKS.checking : here ? MARKS.ready : MARKS.missingAdult;
    return { range, label, mark, action: null };
  }
  if (state.running?.range === range) {
    return { range, label, mark: MARKS.downloading, action: action("cancel", label), progress: state.running.fraction };
  }
  if (state.waiting.includes(range)) {
    return { range, label, mark: MARKS.waiting, action: action("cancel", label) };
  }
  if (here === undefined) {
    return { range, label, mark: MARKS.checking, action: null };
  }
  if (here) {
    return { range, label, mark: MARKS.ready, action: null };
  }
  const failed = state.failed.includes(range);
  return {
    range,
    label,
    mark: failed ? MARKS.failed : MARKS.missing,
    action: context.serverReady ? action(failed ? "retry" : "download", label) : null,
  };
}

/** One row for each age range, in the order of the ages. */
export function atlasRows(state: AtlasesState, context: RowsContext): AtlasRow[] {
  return AGE_RANGES.map((range) => rowOf(range, state, context));
}
