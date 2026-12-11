import { AGE_RANGES, isAgeRange, type AgeRange } from "../shared/ages.mjs";
import { isRecord } from "../api.mjs";
import type { Mark } from "./setup-model.mjs";

export { AGE_RANGES, isAgeRange, type AgeRange };

/** What each age range is called on screen. */
export const AGE_RANGE_LABELS: Readonly<Record<AgeRange, string>> = {
  adult: "Adult",
  p4_6: "P4 to P6",
  p7_10: "P7 to P10",
  p11_17: "P11 to P17",
  p18_27: "P18 to P27",
  p28_55: "P28 to P55",
};

/** Whether the atlas of each age range is on this machine. */
export type OnDisk = Readonly<Partial<Record<AgeRange, boolean>>>;

/** The download of the atlas of one age range, under way. */
export interface AtlasDownload {
  readonly range: AgeRange;
  /**
   * Whether the server reported on the download. It says nothing when it
   * starts a job, so until its first report the request may still wait behind
   * another job.
   */
  readonly reported: boolean;
  /** The share of the download done, from 0 to 1; null while it cannot be told. */
  readonly fraction: number | null;
}

/**
 * The atlases of the age ranges: which are on this machine, which are asked
 * for, and which is being downloaded.
 *
 * @remarks The server makes one atlas ready at a time, so the ones asked for
 * meanwhile wait in `waiting`, in the order of asking, and are sent one by one.
 */
export interface AtlasesState {
  /** Whether the atlas of each age range is on this machine; null until the server said. */
  readonly onDisk: OnDisk | null;
  /** The age ranges asked for and not sent to the server yet, the next one first. */
  readonly waiting: readonly AgeRange[];
  readonly running: AtlasDownload | null;
  /** The age ranges whose last download did not come through. */
  readonly failed: readonly AgeRange[];
}

/** The atlases before the server said anything of them. */
export const INITIAL_ATLASES: AtlasesState = { onDisk: null, waiting: [], running: null, failed: [] };

/** How a download ended: with the atlas, without it, or stopped by the user. */
export type DownloadEnd = "done" | "failed" | "stopped";

/** Something that changes how the atlases stand. */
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

/** How the atlases stand after an event. */
export function atlasesAfter(state: AtlasesState, event: AtlasEvent): AtlasesState {
  switch (event.type) {
    case "status":
      return {
        ...state,
        onDisk: event.onDisk,
        // An atlas on this machine needs no download, and an earlier failure of it is of no account.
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
      return { ...state, waiting: without(state.waiting, event.range), running: { range: event.range, reported: false, fraction: null } };
    case "progress":
      return state.running === null ? state : { ...state, running: { ...state.running, reported: true, fraction: event.fraction } };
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

/** What a row of an atlas offers. */
export type RowAction = "download" | "retry" | "cancel";

/** One age range as the Setup screen lists it. */
export interface AtlasRow {
  readonly range: AgeRange;
  readonly label: string;
  readonly mark: Mark;
  /** The one thing the row offers, or null when it offers nothing. */
  readonly action: { readonly kind: RowAction; readonly label: string; readonly name: string } | null;
  /** Set while the row downloads: the share done, or null while it cannot be told. */
  readonly progress?: number | null;
}

/** What the rows of the atlases depend on besides the atlases themselves. */
export interface RowsContext {
  /** Whether the server answers: nothing is offered while it does not. */
  readonly serverReady: boolean;
  /**
   * How the fetch of the files of the adult atlas stands, which the banner of
   * the screen tells: not asked for, asked for and not reported on by the
   * server yet, or reported on.
   */
  readonly adult: "idle" | "waiting" | "downloading";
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
    const fetched = { idle: null, waiting: MARKS.waiting, downloading: MARKS.downloading }[context.adult];
    const mark = here === undefined ? MARKS.checking : here ? MARKS.ready : (fetched ?? MARKS.missingAdult);
    return { range, label, mark, action: null };
  }
  if (state.running?.range === range) {
    return state.running.reported
      ? { range, label, mark: MARKS.downloading, action: action("cancel", label), progress: state.running.fraction }
      : { range, label, mark: MARKS.waiting, action: action("cancel", label) };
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
