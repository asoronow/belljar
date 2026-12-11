import { FitAddon } from "@xterm/addon-fit";
import { Terminal, type ITheme } from "@xterm/xterm";
import { createStore, type StoreApi } from "zustand/vanilla";

import type { ConsoleApi, ConsoleSize, ConsoleState } from "../api.mjs";
import { styleNonce } from "./style-nonce.mjs";

/**
 * How the shell of the console stands: not asked for yet, as the main
 * process answered, or ended by itself.
 */
export type ConsoleStatus = "idle" | ConsoleState | "ended";

/** What the Console view draws of the terminal besides the terminal itself. */
export interface ConsoleTerminalState {
  readonly status: ConsoleStatus;
}

/**
 * The terminal of the console: one for the life of the window, shown in the
 * Console view while that is on screen.
 *
 * @remarks The terminal and what it scrolled back stay when the view is
 * left; the shell is asked for the first time the terminal is shown.
 */
export interface ConsoleTerminal {
  readonly store: StoreApi<ConsoleTerminalState>;
  /**
   * Put the terminal in an element, at its size, until what is returned is called.
   *
   * @param leave - Called when the keys that leave the terminal are pressed in it.
   */
  show(host: HTMLElement, leave: () => void): () => void;
  /** Type a text into the shell without entering it. */
  paste(text: string): void;
  /** End the shell and start another in a cleared terminal. */
  restart(): void;
}

function themeOf(page: Document): ITheme {
  const tokens = getComputedStyle(page.documentElement);
  const token = (name: string): string => tokens.getPropertyValue(name).trim();
  return {
    background: token("--well"),
    foreground: token("--cream"),
    cursor: token("--amber"),
    cursorAccent: token("--well"),
    selectionBackground: token("--quiet-line"),
    black: token("--ground"),
    brightBlack: token("--dim"),
    red: token("--coral"),
    brightRed: token("--coral"),
    green: token("--teal"),
    brightGreen: token("--teal"),
    yellow: token("--amber"),
    brightYellow: token("--amber-hover"),
    blue: token("--blue"),
    brightBlue: token("--blue"),
    white: token("--band-text"),
    brightWhite: token("--cream"),
  };
}

/**
 * Open a terminal in an element of the page.
 *
 * xterm adds its style elements while it opens and takes no nonce for them,
 * and the policy of the page lets in only a style element that carries one:
 * each is given the nonce as xterm makes it.
 */
function openUnderPolicy(terminal: Terminal, mount: HTMLElement): void {
  const page = mount.ownerDocument;
  const nonce = styleNonce(page);
  const create = page.createElement.bind(page);
  Object.defineProperty(page, "createElement", {
    configurable: true,
    value: (tag: string, options?: ElementCreationOptions): HTMLElement => {
      const made = create(tag, options);
      if (made instanceof HTMLStyleElement) {
        made.nonce = nonce;
      }
      return made;
    },
  });
  try {
    terminal.open(mount);
  } finally {
    Reflect.deleteProperty(page, "createElement");
  }
}

/** Make the terminal of the console over the shell the main process keeps; nothing is drawn or started until it is shown. */
export function createConsoleTerminal(api: ConsoleApi, page: Document): ConsoleTerminal {
  const store = createStore<ConsoleTerminalState>()(() => ({ status: "idle" }));
  const fit = new FitAddon();
  let opened: { readonly terminal: Terminal; readonly mount: HTMLElement } | null = null;
  let leaveNow: () => void = () => undefined;

  function sizeOf(terminal: Terminal): ConsoleSize {
    return { cols: terminal.cols, rows: terminal.rows };
  }

  function open(host: HTMLElement): { readonly terminal: Terminal; readonly mount: HTMLElement } {
    const mount = page.createElement("div");
    mount.className = "console-terminal";
    host.append(mount);
    const tokens = getComputedStyle(page.documentElement);
    const terminal = new Terminal({
      fontFamily: tokens.getPropertyValue("--font-mono").trim(),
      fontSize: 13,
      scrollback: 5000,
      cursorBlink: !page.defaultView?.matchMedia("(prefers-reduced-motion: reduce)").matches,
      theme: themeOf(page),
    });
    terminal.loadAddon(fit);
    openUnderPolicy(terminal, mount);
    terminal.attachCustomKeyEventHandler((event) => {
      if (event.type === "keydown" && event.key === "Escape" && event.shiftKey) {
        leaveNow();
        return false;
      }
      return true;
    });
    terminal.onData((data) => {
      api.write(data);
    });
    terminal.onResize((size) => {
      api.resize(size);
    });
    api.onData((data) => {
      terminal.write(data);
    });
    api.onExit(() => {
      store.setState({ status: "ended" });
    });
    return { terminal, mount };
  }

  async function ask(how: "start" | "restart", terminal: Terminal): Promise<void> {
    let status: ConsoleState;
    try {
      status = await api[how](sizeOf(terminal));
    } catch {
      status = "failed";
    }
    store.setState({ status });
  }

  return {
    store,
    show(host, leave) {
      if (opened === null) {
        opened = open(host);
      } else {
        host.append(opened.mount);
      }
      const { terminal, mount } = opened;
      leaveNow = leave;
      fit.fit();
      const resized = new ResizeObserver(() => {
        fit.fit();
      });
      resized.observe(host);
      const { status } = store.getState();
      if (status === "idle" || status === "unavailable") {
        void ask("start", terminal);
      }
      if (status === "idle" || status === "running") {
        terminal.focus();
      }
      return () => {
        resized.disconnect();
        mount.remove();
      };
    },
    paste(text) {
      if (opened !== null && store.getState().status === "running") {
        opened.terminal.paste(text);
        opened.terminal.focus();
      }
    },
    restart() {
      if (opened !== null) {
        opened.terminal.reset();
        opened.terminal.focus();
        void ask("restart", opened.terminal);
      }
    },
  };
}
