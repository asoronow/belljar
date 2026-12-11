/**
 * Loading the images of one tile: one image for each channel shown, all had
 * before the tile counts as loaded. Loading an image is handed in, so nothing
 * here knows of the page.
 */

/** A load under way that can be given up. */
export interface Loading<Value> {
  readonly done: Promise<Value>;
  /** Give the load up; `done` is then refused and is not looked at. */
  cancel(): void;
}

/**
 * How long to wait before each further try of a tile that does not load.
 *
 * @remarks A tile can be gone for the moment in which the tiles of its
 * section are being replaced, so it is tried again before it is given up.
 */
export const RETRY_DELAYS_MS: readonly number[] = [150, 400, 1000];

/** What {@link loadTile} loads a tile with. */
export interface TileLoadOptions<Image> {
  /** The addresses of the images of the tile, for a try counted from 0. */
  urls(attempt: number): readonly string[];
  /** Start loading the image at an address. */
  load(url: string): Loading<Image>;
  /** A wait that can be given up, which ends it at once. */
  wait?(ms: number): Loading<void>;
  /** How long to wait before each further try. */
  retryDelaysMs?: readonly number[];
}

/**
 * Load the images of a tile, in the order of their addresses. When one does
 * not load, the others are given up and the tile is tried again whole, so
 * that its images are never of two buildings of the tiles.
 */
export function loadTile<Image>(options: TileLoadOptions<Image>): Loading<readonly Image[]> {
  const delays = options.retryDelaysMs ?? RETRY_DELAYS_MS;
  const wait = options.wait ?? pause;
  let cancelled = false;
  let current: readonly Loading<Image>[] = [];
  let waiting: Loading<void> | null = null;

  async function run(): Promise<readonly Image[]> {
    for (let attempt = 0; ; attempt++) {
      if (cancelled) {
        throw new Error("The tile is not wanted any more");
      }
      current = options.urls(attempt).map((url) => options.load(url));
      try {
        return await Promise.all(current.map((loading) => loading.done));
      } catch {
        for (const loading of current) {
          loading.cancel();
        }
        // Each is waited for, so that none is refused with nobody listening.
        await Promise.allSettled(current.map((loading) => loading.done));
      }
      const delay = delays[attempt];
      if (delay === undefined) {
        throw new Error("The tile did not load");
      }
      waiting = wait(delay);
      await waiting.done;
      waiting = null;
    }
  }

  return {
    done: run(),
    cancel() {
      cancelled = true;
      for (const loading of current) {
        loading.cancel();
      }
      waiting?.cancel();
    },
  };
}

/** A wait on a timer, which giving it up clears. */
function pause(ms: number): Loading<void> {
  let end: () => void = () => undefined;
  const done = new Promise<void>((resolve) => {
    end = resolve;
  });
  const timer = setTimeout(end, ms);
  return {
    done,
    cancel() {
      clearTimeout(timer);
      end();
    },
  };
}

/**
 * The loads of the tiles of one layer of the viewer: one showing of a
 * section with one choice of channels. A layer that is dropped stops what it
 * was loading, and what those loads come to afterwards counts for nothing.
 */
export interface LayerLoads {
  readonly loading: number;
  /** How many tiles of the layer could not be had. */
  readonly missing: number;
  readonly dropped: boolean;
  /**
   * Count a load that starts; `stop` is called if the layer is dropped while
   * it runs. The answer ends the load, with the name of its tile when the
   * tile could not be had, and says whether the layer still wanted it.
   */
  begin(stop: () => void): (missing?: string) => boolean;
  /** Stop every load of the layer and count none of them from then on. */
  drop(): void;
}

/**
 * Make the count of the loads of one layer.
 *
 * @param changed - Called whenever what the layer counts changes.
 */
export function createLayerLoads(changed: () => void): LayerLoads {
  const running = new Set<() => void>();
  const missing = new Set<string>();
  let dropped = false;
  return {
    get loading() {
      return running.size;
    },
    get missing() {
      return missing.size;
    },
    get dropped() {
      return dropped;
    },
    begin(stop) {
      if (dropped) {
        return () => false;
      }
      running.add(stop);
      changed();
      return (name) => {
        if (!running.delete(stop)) {
          return false;
        }
        if (name !== undefined) {
          missing.add(name);
        }
        changed();
        return true;
      };
    },
    drop() {
      if (dropped) {
        return;
      }
      dropped = true;
      const stops = [...running];
      running.clear();
      missing.clear();
      for (const stop of stops) {
        stop();
      }
      changed();
    },
  };
}
