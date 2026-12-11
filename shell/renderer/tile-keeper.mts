import { type InvokeOutcome, isRecord, type Params, type RunMethod, type ShellApi, type Unsubscribe } from "../api.mjs";

const BUILD = "view.build_tiles";
const STATUS = "view.tiles_status";
/** The steps that leave a section a better image than the one its tiles were made of. */
const BETTER_IMAGE: readonly string[] = ["pipeline.max_projection"];
/** A build names its sections up to this many; a longer one is asked for the whole project. */
const NAMED_LIMIT = 10_000;

function wants(tiles: unknown): boolean {
  return tiles === "none" || tiles === "stale";
}

/**
 * The sections the server says have no tiles, or tiles of an image that has
 * changed since, in the order it tells them.
 *
 * @remarks A section with a detection image wants tiles while either of its
 * two lacks them. Tiles the server cannot read are left to the user, who is
 * told of them where they would be shown.
 */
export function wantingSections(result: unknown): readonly string[] {
  const told = isRecord(result) && Array.isArray(result["sections"]) ? result["sections"] : [];
  return told.flatMap((entry: unknown) =>
    isRecord(entry) && typeof entry["section"] === "string" && (wants(entry["tiles"]) || wants(entry["detection_tiles"])) ? [entry["section"]] : [],
  );
}

/** The sections a build answered without having built them or found them current. */
function notBuilt(outcome: InvokeOutcome, asked: readonly string[]): readonly string[] {
  if (!outcome.ok || !isRecord(outcome.result)) {
    return asked;
  }
  const { built, current } = outcome.result;
  const done = [built, current].flatMap((list: unknown) => (Array.isArray(list) ? list : []));
  return asked.filter((stem) => !done.includes(stem));
}

/** How far the building of the tiles of a project is. */
export interface TilesStanding {
  /** How many of the sections that wanted tiles have them. */
  readonly done: number;
  readonly total: number;
}

/** The one line that tells of the images being made ready to show. */
export function preparingText(standing: TilesStanding): string {
  return `Preparing images · ${String(Math.min(standing.done + 1, standing.total))} of ${String(standing.total)}`;
}

/** Keeps the tiles of the sections of the open projects built, without being asked. */
export interface TileKeeper {
  /**
   * The shell as the screens are given it: the one handed in, watched for the
   * steps of the pipeline.
   *
   * @remarks Tiles are not built while a step runs, and are looked at again
   * once one that changes the images ends.
   */
  readonly shell: ShellApi;
  /**
   * See that the sections of a project have tiles of their current images,
   * building the ones that want them. Answered once it is known which
   * sections wait.
   */
  keep(folder: string): Promise<void>;
  /** Whether the tiles of a section are about to be built or are being built. */
  waiting(folder: string, stem: string): boolean;
  /** How far the tiles of a project are, or null when none are wanted. */
  standing(folder: string): TilesStanding | null;
  /** Call a listener whenever how the tiles of a project stand changes. */
  onChange(listener: (folder: string) => void): Unsubscribe;
  /** Call a listener when the tiles of a section are built, or will not be. */
  onSettled(listener: (folder: string, stem: string) => void): Unsubscribe;
}

interface Kept {
  wanting: string[];
  total: number;
  asking: Promise<void> | null;
  /** Set when the project is asked for again during a build of its tiles. */
  again: boolean;
  /** The sections a build could not make tiles of; they are not tried again until their images change. */
  readonly failed: Set<string>;
}

/**
 * Make the keeper of the tiles over a shell.
 *
 * @param base - The shell the builds are run through and the requests of the screens are passed to.
 */
export function createTileKeeper(base: ShellApi): TileKeeper {
  const kept = new Map<string, Kept>();
  const changeListeners = new Set<(folder: string) => void>();
  const settledListeners = new Set<(folder: string, stem: string) => void>();
  let steps = 0;
  let building: { readonly folder: string; section: string | null } | null = null;

  function of(folder: string): Kept {
    let entry = kept.get(folder);
    if (entry === undefined) {
      entry = { wanting: [], total: 0, asking: null, again: false, failed: new Set() };
      kept.set(folder, entry);
    }
    return entry;
  }

  function changed(folder: string): void {
    for (const listener of changeListeners) {
      listener(folder);
    }
  }

  function settle(folder: string, stems: readonly string[]): void {
    const entry = of(folder);
    entry.wanting = entry.wanting.filter((stem) => !stems.includes(stem));
    changed(folder);
    for (const stem of stems) {
      for (const listener of settledListeners) {
        listener(folder, stem);
      }
    }
  }

  async function build(folder: string): Promise<void> {
    const entry = of(folder);
    const asked = [...entry.wanting];
    const built: { readonly folder: string; section: string | null } = { folder, section: null };
    building = built;
    const job = base.run(BUILD, asked.length > NAMED_LIMIT ? { folder } : { folder, sections: asked });
    job.onProgress((progress) => {
      if (progress.section === null || progress.section === built.section) {
        return;
      }
      const before = built.section;
      built.section = progress.section;
      // The server names a section as it takes it up, so the one named before it is done.
      if (before !== null && entry.wanting.includes(before)) {
        settle(folder, [before]);
      }
    });
    const outcome = await job.done;
    building = null;
    for (const stem of notBuilt(outcome, asked)) {
      entry.failed.add(stem);
    }
    settle(
      folder,
      asked.filter((stem) => entry.wanting.includes(stem)),
    );
    if (entry.again) {
      entry.again = false;
      void keep(folder);
    }
    next();
  }

  function next(): void {
    if (building !== null || steps > 0) {
      return;
    }
    for (const [folder, entry] of kept) {
      if (entry.wanting.length > 0 && entry.asking === null) {
        void build(folder);
        return;
      }
    }
  }

  function keep(folder: string): Promise<void> {
    const entry = of(folder);
    if (building?.folder === folder) {
      entry.again = true;
      return Promise.resolve();
    }
    entry.asking ??= (async () => {
      const answer = await base.invoke(STATUS, { folder });
      entry.asking = null;
      if (answer.ok && building?.folder !== folder) {
        entry.wanting = wantingSections(answer.result).filter((stem) => !entry.failed.has(stem));
        entry.total = entry.wanting.length;
        changed(folder);
      }
      next();
    })();
    return entry.asking;
  }

  function stepEnded(method: RunMethod, params: Params | undefined): void {
    steps -= 1;
    const folder = params?.["project"];
    if (typeof folder === "string" && BETTER_IMAGE.includes(method)) {
      of(folder).failed.clear();
    }
    // The step may have changed what the server tells of any project asked of before it ended.
    for (const known of kept.keys()) {
      void keep(known);
    }
    next();
  }

  return {
    shell: {
      invoke: (method, params) => base.invoke(method, params),
      run(method, params) {
        const job = base.run(method, params);
        if (method.startsWith("pipeline.")) {
          steps += 1;
          void job.done.finally(() => {
            stepEnded(method, params);
          });
        }
        return job;
      },
      onServerState: (listener) => base.onServerState(listener),
      onLog: (listener) => base.onLog(listener),
    },
    keep,
    waiting: (folder, stem) => kept.get(folder)?.wanting.includes(stem) === true,
    standing(folder) {
      const entry = kept.get(folder);
      return entry === undefined || entry.wanting.length === 0 ? null : { done: entry.total - entry.wanting.length, total: entry.total };
    },
    onChange(listener) {
      changeListeners.add(listener);
      return () => {
        changeListeners.delete(listener);
      };
    },
    onSettled(listener) {
      settledListeners.add(listener);
      return () => {
        settledListeners.delete(listener);
      };
    },
  };
}
