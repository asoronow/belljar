/**
 * The tiles a viewer holds: the ones it has loaded, the ones on their way,
 * and the ones that could not be had. Loading is handed in, so the store
 * knows nothing of images or of the page.
 */

/** A value kept while it is among the most recently used; the oldest is dropped past the limit. */
export class LruCache<Value> {
  readonly #limit: number;
  readonly #entries = new Map<string, Value>();

  constructor(limit: number) {
    this.#limit = Math.max(1, limit);
  }

  get size(): number {
    return this.#entries.size;
  }

  has(key: string): boolean {
    return this.#entries.has(key);
  }

  /** The value of a key, which counts as a use of it. */
  get(key: string): Value | undefined {
    const value = this.#entries.get(key);
    if (value !== undefined) {
      this.#entries.delete(key);
      this.#entries.set(key, value);
    }
    return value;
  }

  /**
   * Keep a value, and answer with the keys dropped to make room for it. A key
   * that is `held` is never dropped, and `limit` can raise the limit for this
   * once.
   */
  set(key: string, value: Value, held: (key: string) => boolean = () => false, limit = this.#limit): string[] {
    this.#entries.delete(key);
    this.#entries.set(key, value);
    const dropped: string[] = [];
    const most = Math.max(this.#limit, limit);
    for (const oldest of this.#entries.keys()) {
      if (this.#entries.size <= most) {
        break;
      }
      if (oldest !== key && !held(oldest)) {
        this.#entries.delete(oldest);
        dropped.push(oldest);
      }
    }
    return dropped;
  }

  clear(): void {
    this.#entries.clear();
  }
}

export interface Loading<Image> {
  readonly done: Promise<Image>;
  /** Give the load up; `done` then settles either way and is not looked at. */
  cancel(): void;
}

export interface TileStoreOptions<Image> {
  /** Start loading a tile; `attempt` counts from 0. */
  load(key: string, attempt: number): Loading<Image>;
  /** Called when a tile has loaded or is given up as missing, so it can be drawn. */
  settled(): void;
  wait?(ms: number): Promise<void>;
  /** How many tiles are kept once loaded, where the view does not want more. */
  limit?: number;
  /** How many tiles are kept beside the wanted ones, whatever the limit. */
  slack?: number;
  /** How many tiles load at a time. */
  concurrent?: number;
  /** How long to wait before each further try of a tile that did not load. */
  retryDelaysMs?: readonly number[];
}

export type TileState = "loaded" | "loading" | "missing" | "absent";

export const DEFAULT_LIMIT = 384;
export const DEFAULT_CONCURRENT = 6;
/** A small move of a view that wants more than the limit does not load again what it just showed. */
export const DEFAULT_SLACK = 32;
/**
 * A tile can be gone for the moment in which the tiles of its section are
 * being replaced, so one that does not load is tried again before it is
 * given up.
 */
export const RETRY_DELAYS_MS: readonly number[] = [150, 400, 1000];

interface Pending<Image> {
  current: Loading<Image> | null;
  wanted: boolean;
}

/**
 * Loads the tiles a view wants and keeps the most recently used. A tile the
 * view no longer wants is dropped from the queue, and its load is cancelled.
 * A tile the view wants is kept however many are wanted: dropping one would
 * load it again, which would drop another, without end.
 */
export class TileStore<Image> {
  readonly #options: TileStoreOptions<Image>;
  readonly #loaded: LruCache<Image>;
  readonly #missing = new Set<string>();
  readonly #pending = new Map<string, Pending<Image>>();
  #queue: string[] = [];
  #wanted: ReadonlySet<string> = new Set<string>();
  #generation = 0;

  constructor(options: TileStoreOptions<Image>) {
    this.#options = options;
    this.#loaded = new LruCache<Image>(options.limit ?? DEFAULT_LIMIT);
  }

  get loading(): number {
    return this.#pending.size;
  }

  get(key: string): Image | undefined {
    return this.#loaded.get(key);
  }

  state(key: string): TileState {
    if (this.#loaded.has(key)) {
      return "loaded";
    }
    if (this.#missing.has(key)) {
      return "missing";
    }
    return this.#pending.has(key) || this.#queue.includes(key) ? "loading" : "absent";
  }

  /**
   * Say which tiles are wanted now, the most wanted first. The ones not held
   * are loaded in that order; a load for a tile that is not named any more is
   * cancelled.
   */
  want(keys: readonly string[]): void {
    const wanted = new Set(keys);
    this.#wanted = wanted;
    for (const [key, pending] of this.#pending) {
      if (!wanted.has(key)) {
        pending.wanted = false;
        pending.current?.cancel();
        this.#pending.delete(key);
      }
    }
    this.#queue = keys.filter((key) => !this.#loaded.has(key) && !this.#missing.has(key) && !this.#pending.has(key));
    this.#fill();
  }

  /** Forget every tile: the ones held, the ones given up, and the ones on their way. */
  clear(): void {
    this.#generation += 1;
    for (const pending of this.#pending.values()) {
      pending.wanted = false;
      pending.current?.cancel();
    }
    this.#pending.clear();
    this.#queue = [];
    this.#wanted = new Set<string>();
    this.#loaded.clear();
    this.#missing.clear();
  }

  #fill(): void {
    const concurrent = this.#options.concurrent ?? DEFAULT_CONCURRENT;
    while (this.#pending.size < concurrent) {
      const key = this.#queue.shift();
      if (key === undefined) {
        return;
      }
      const pending: Pending<Image> = { current: null, wanted: true };
      this.#pending.set(key, pending);
      void this.#load(key, pending, this.#generation);
    }
  }

  async #load(key: string, pending: Pending<Image>, generation: number): Promise<void> {
    const delays = this.#options.retryDelaysMs ?? RETRY_DELAYS_MS;
    const wait = this.#options.wait ?? ((ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms)));
    const live = (): boolean => pending.wanted && generation === this.#generation;
    let image: Image | null = null;
    for (let attempt = 0; attempt <= delays.length && live(); attempt++) {
      if (attempt > 0) {
        await wait(delays[attempt - 1] ?? 0);
        if (!live()) {
          return;
        }
      }
      pending.current = this.#options.load(key, attempt);
      try {
        image = await pending.current.done;
        break;
      } catch {
        image = null;
      }
    }
    if (!live()) {
      return;
    }
    this.#pending.delete(key);
    if (image === null) {
      this.#missing.add(key);
    } else {
      this.#loaded.set(key, image, (held) => this.#wanted.has(held), this.#wanted.size + (this.#options.slack ?? DEFAULT_SLACK));
    }
    this.#fill();
    this.#options.settled();
  }
}
