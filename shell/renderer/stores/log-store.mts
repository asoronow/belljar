import { createStore, type StoreApi } from "zustand/vanilla";

import type { ShellApi, Unsubscribe } from "../../api.mjs";
import { logText, parseLog, type LogAnswer, type LogFilter, type LogLine } from "../log-model.mjs";

/** How many of the latest lines the window keeps: as many as the server does. */
const LINES_KEPT = 5_000;

/** The log of the server for the session, as the Log view shows it. */
export interface LogState {
  /** The lines taken so far, oldest first. */
  readonly lines: readonly LogLine[];
  readonly filter: LogFilter;
  /** Whether the server did not answer with its log when it was last asked. */
  readonly unread: boolean;
  /** How many lines the last copy put on the clipboard, or that it was refused; null until one is asked for. */
  readonly copied: number | "refused" | null;
  /** Ask for the lines logged since the last answer. */
  refresh(): Promise<void>;
  /**
   * Take the lines logged so far and then each line as the server logs it,
   * anew from every server that starts, until what is returned is called.
   */
  follow(): Unsubscribe;
  /** Choose which of the lines the view shows. */
  show(filter: LogFilter): void;
  /** Put every line taken on the clipboard, whatever the filter. */
  copy(): void;
}

/** The store of the log of the server. */
export type LogStore = StoreApi<LogState>;

/**
 * Make the store of the log of the server.
 *
 * @param copyText - Puts a text on the clipboard, and tells whether it was taken.
 */
export function createLogStore(shell: Pick<ShellApi, "invoke" | "onLog" | "onServerState">, copyText: (text: string) => boolean): LogStore {
  let cursor = 0;
  let taken = 0;
  let asking = false;
  let following = false;

  return createStore<LogState>()((set, get) => {
    function take(read: LogAnswer): void {
      cursor = read.cursor;
      if (read.lines.length > 0 || get().unread) {
        const lines = read.lines.map((line) => ({ ...line, id: ++taken }));
        set({ lines: [...get().lines, ...lines].slice(-LINES_KEPT), unread: false });
      }
    }

    async function refresh(): Promise<void> {
      if (asking) {
        return;
      }
      asking = true;
      const outcome = await shell.invoke("log.get", { after: cursor });
      asking = false;
      const read = outcome.ok ? parseLog(outcome.result) : null;
      if (read === null) {
        set({ unread: true });
        return;
      }
      if (read.cursor < cursor) {
        // A server started since counts its lines from 1 again: all it kept are new.
        cursor = 0;
        await refresh();
        return;
      }
      take(read);
    }

    async function followServer(): Promise<void> {
      await refresh();
      if (!following || get().unread) {
        return;
      }
      const outcome = await shell.invoke("log.follow", { after: cursor });
      if (!outcome.ok) {
        set({ unread: true });
      }
    }

    return {
      lines: [],
      filter: "all",
      unread: false,
      copied: null,
      refresh,
      follow() {
        following = true;
        const stopLines = shell.onLog((answer) => {
          const read = parseLog(answer);
          // The lines up to the cursor were taken when the log was read.
          if (read !== null && read.cursor > cursor) {
            take(read);
          }
        });
        const stopStates = shell.onServerState((status) => {
          if (status === "ready") {
            void followServer();
          } else {
            set({ unread: true });
          }
        });
        return () => {
          following = false;
          stopStates();
          stopLines();
          void shell.invoke("log.unfollow");
        };
      },
      show(filter) {
        set({ filter });
      },
      copy() {
        const { lines } = get();
        set({ copied: copyText(logText(lines)) ? lines.length : "refused" });
      },
    };
  });
}
