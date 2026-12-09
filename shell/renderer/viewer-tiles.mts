/**
 * Loading the images of one tile: one image for each channel shown, all had
 * before the tile counts as loaded. Loading an image is handed in, so nothing
 * here knows of the page.
 */

export interface Loading<Value> {
  readonly done: Promise<Value>;
  /** Give the load up; `done` is then refused and is not looked at. */
  cancel(): void;
}

/**
 * A tile can be gone for the moment in which the tiles of its section are
 * being replaced, so one that does not load is tried again before it is
 * given up.
 */
export const RETRY_DELAYS_MS: readonly number[] = [150, 400, 1000];

export interface TileLoadOptions<Image> {
  /** The addresses of the images of the tile, for a try counted from 0. */
  urls(attempt: number): readonly string[];
  load(url: string): Loading<Image>;
  wait?(ms: number): Promise<void>;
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
  const wait = options.wait ?? ((ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms)));
  let cancelled = false;
  let current: readonly Loading<Image>[] = [];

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
      await wait(delay);
    }
  }

  return {
    done: run(),
    cancel() {
      cancelled = true;
      for (const loading of current) {
        loading.cancel();
      }
    },
  };
}
