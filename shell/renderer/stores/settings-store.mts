import { createStore, type StoreApi } from "zustand/vanilla";

import type { ShellApi } from "../../api.mjs";
import type { FieldValue } from "../../shared/defaults-fields.mjs";
import { NOT_SAVED, changeOf, failureText, parseDefaults, type Defaults } from "../defaults-model.mjs";

/** How the change of a field ended: saved, not needed, or not made, with what to tell beside the field. */
export type Settled = { readonly kind: "saved" } | { readonly kind: "unchanged" } | { readonly kind: "failed"; readonly problem: string };

/** The settings a user changes from the Setup screen, as the server keeps them. */
export interface SettingsState {
  /** The settings as the server last told them; null until it did. */
  readonly defaults: Defaults | null;
  /** Ask the server for the settings; whether it told them. */
  load(): Promise<boolean>;
  /** Make a field hold a value, or its default again. */
  hold(key: string, value: FieldValue | "default"): Promise<Settled>;
}

/** The store of the settings every run starts from. */
export type SettingsStore = StoreApi<SettingsState>;

/**
 * Make the store of the settings.
 *
 * @remarks What is asked of the server is asked one thing after the other,
 * so that each change is decided from the settings as the one before it left
 * them, and a reading never writes over the answer of a change made after it
 * was asked for.
 */
export function createSettingsStore(shell: Pick<ShellApi, "invoke">): SettingsStore {
  let last: Promise<unknown> = Promise.resolve();

  /** Do one thing after what was asked before it, whether that came through or not. */
  function queue<Result>(work: () => Promise<Result>, failed: Result): Promise<Result> {
    const done = last.then(work).catch(() => failed);
    last = done;
    return done;
  }

  return createStore<SettingsState>()((set, get) => {
    async function read(): Promise<boolean> {
      const outcome = await shell.invoke("settings.get");
      const defaults = outcome.ok ? parseDefaults(outcome.result) : null;
      if (defaults === null) {
        return false;
      }
      set({ defaults });
      return true;
    }

    return {
      defaults: null,
      load: () => queue(read, false),
      hold: (key, value) =>
        queue<Settled>(
          async () => {
            const { defaults } = get();
            if (defaults === null) {
              return { kind: "failed", problem: NOT_SAVED };
            }
            // Whether this is a set, a reset or nothing is decided when its turn in the queue comes, not when it is asked for.
            const wanted = value === "default" ? defaults.defaults[key] : value;
            const change = wanted === undefined ? null : changeOf(defaults, key, wanted);
            if (change === null) {
              return { kind: "unchanged" };
            }
            const outcome = await shell.invoke(change.method, change.params);
            if (!outcome.ok) {
              return { kind: "failed", problem: failureText(outcome.error, key) };
            }
            // A change is answered with the settings as they then are.
            const answered = parseDefaults(outcome.result);
            if (answered === null) {
              await read();
            } else {
              set({ defaults: answered });
            }
            return { kind: "saved" };
          },
          { kind: "failed", problem: NOT_SAVED },
        ),
    };
  });
}
