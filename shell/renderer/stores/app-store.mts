import { createStore, type StoreApi } from "zustand/vanilla";

import type { ServerStatus, ShellApi } from "../../api.mjs";
import type { Mark } from "../setup-model.mjs";
import { updateNotice, type UpdateNotice } from "../update-model.mjs";

/** How the app as a whole stands: its server, what Setup found, and whether a newer version waits. */
export interface AppState {
  readonly server: ServerStatus;
  /** The one-word state of the system; null until Setup has told it. */
  readonly summary: Mark | null;
  /** Whether the app lacks something it needs to run a step; null while that is being found out. */
  readonly setupNeeded: boolean | null;
  /** What there is to say of a newer version; null while there is none. */
  readonly update: UpdateNotice | null;
  /** True once an update was asked for and refused because a job runs. */
  readonly updateWaits: boolean;
  /** Take what Setup found of the system. */
  setSetup(summary: Mark, needed: boolean | null): void;
  /** Ask whether a newer version is known of. */
  askUpdate(): Promise<void>;
  /** Restart into the update, or open where it is downloaded. */
  applyUpdate(): Promise<void>;
}

/** The store of what the frame tells of the app: its setup and an update. */
export type AppStore = StoreApi<AppState>;

/** Make the store of the state of the app; it follows the server from the moment it is made. */
export function createAppStore(shell: Pick<ShellApi, "invoke" | "onServerState">): AppStore {
  const store = createStore<AppState>()((set, get) => ({
    server: "starting",
    summary: null,
    setupNeeded: null,
    update: null,
    updateWaits: false,
    setSetup(summary, needed) {
      if (get().summary?.word !== summary.word || get().setupNeeded !== needed) {
        set({ summary, setupNeeded: needed });
      }
    },
    async askUpdate() {
      const outcome = await shell.invoke("shell.update");
      const update = outcome.ok ? updateNotice(outcome.result) : null;
      if (update?.text !== get().update?.text) {
        set({ update, updateWaits: false });
      }
    },
    async applyUpdate() {
      const outcome = await shell.invoke("shell.applyUpdate");
      set({ updateWaits: !outcome.ok && outcome.error.kind === "refused" });
    },
  }));
  shell.onServerState((server) => {
    store.setState({ server });
  });
  return store;
}
