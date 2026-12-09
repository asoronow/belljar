import { readFile } from "node:fs/promises";
import { join } from "node:path";

import { app, BrowserWindow, dialog, ipcMain, protocol, session, type OpenDialogOptions } from "electron";

import { CHANNELS, type FolderPurpose, type InvokeOutcome, type StampedStatus } from "../api.mjs";
import { APP_ORIGIN, APP_SCHEME, CONTENT_SECURITY_POLICY, isAppUrl, resolveAsset } from "./assets.mjs";
import { createBridge } from "./bridge.mjs";
import { RpcClient } from "./rpc-client.mjs";
import { serverCommand } from "./server-command.mjs";
import { isTileUrl, parseTileUrl, readTileMeta, tileFile } from "./tiles.mjs";
import { windowPreferences } from "./window.mjs";

const SHELL_ROOT = join(import.meta.dirname, "..");
const RENDERER_ROOT = join(SHELL_ROOT, "renderer");
const PRELOAD = join(SHELL_ROOT, "preload", "preload.cjs");
const GROUND = "#0E141A";
const CANCEL_TIME_LIMIT_MS = 30_000;

const FOLDER_DIALOGS: Readonly<Record<FolderPurpose, OpenDialogOptions>> = {
  images: { title: "Images folder", buttonLabel: "Choose", properties: ["openDirectory"] },
  // The folder of a project may be one made on the spot.
  project: {
    title: "Save the project to",
    buttonLabel: "Choose",
    properties: ["openDirectory", "createDirectory", "promptToCreate"],
  },
};

async function served(file: { readonly path: string; readonly contentType: string } | null, more: Readonly<Record<string, string>> = {}): Promise<Response> {
  if (file === null) {
    return new Response(null, { status: 404 });
  }
  let body: Uint8Array<ArrayBuffer>;
  try {
    body = new Uint8Array(await readFile(file.path));
  } catch {
    return new Response(null, { status: 404 });
  }
  return new Response(body, {
    headers: {
      "content-type": file.contentType,
      "content-security-policy": CONTENT_SECURITY_POLICY,
      "x-content-type-options": "nosniff",
      ...more,
    },
  });
}

function serveAsset(request: Request): Promise<Response> {
  return served(resolveAsset(RENDERER_ROOT, request.url));
}

/** Tiles are written again when a section is built again, so none is kept by the window's cache. */
async function serveTile(request: Request, knows: (folder: string) => boolean): Promise<Response> {
  const named = parseTileUrl(request.url);
  return served(named === null ? null : await tileFile(named, knows), { "cache-control": "no-store" });
}

function createWindow(): BrowserWindow {
  const window = new BrowserWindow({
    width: 1360,
    height: 860,
    minWidth: 720,
    minHeight: 520,
    backgroundColor: GROUND,
    autoHideMenuBar: true,
    show: false,
    webPreferences: windowPreferences(PRELOAD, app.isPackaged),
  });
  window.once("ready-to-show", () => {
    window.show();
  });
  window.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  window.webContents.on("will-navigate", (event) => {
    event.preventDefault();
  });
  void window.loadURL(`${APP_ORIGIN}/`);
  return window;
}

/**
 * Run the one-window shell: the server as a child process, and a sandboxed
 * window that reaches it only through the methods of the allowlist.
 *
 * Called before the app is ready, since the scheme of the window has to be
 * registered by then.
 */
export function startShell(): void {
  protocol.registerSchemesAsPrivileged([
    { scheme: APP_SCHEME, privileges: { standard: true, secure: true } },
  ]);
  if (!app.requestSingleInstanceLock()) {
    app.quit();
    return;
  }

  const client = new RpcClient(
    serverCommand({
      platform: process.platform,
      homeDir: app.getPath("home"),
      appRoot: join(SHELL_ROOT, ".."),
      env: process.env,
      allowOverrides: !app.isPackaged,
    }),
  );
  let window: BrowserWindow | null = null;

  const toWindow = (channel: string, payload: unknown): void => {
    if (window !== null && !window.isDestroyed()) {
      window.webContents.send(channel, payload);
    }
  };
  let stamped: StampedStatus = { sequence: 0, status: client.status };
  client.on("progress", (progress) => {
    toWindow(CHANNELS.progress, progress);
  });
  client.on("status", (status) => {
    stamped = { sequence: stamped.sequence + 1, status };
    toWindow(CHANNELS.serverState, stamped);
  });
  client.on("log", (line) => {
    console.error(line);
  });

  const bridge = createBridge({
    request: (allowed, named, options) => client.request(allowed, named, options),
    cancel: (id) => client.call("cancel", { id }, { timeoutMs: CANCEL_TIME_LIMIT_MS }),
    restartServer: () => {
      client.start();
    },
    chooseFolder: async (purpose) => {
      if (window === null || window.isDestroyed()) {
        return null;
      }
      const chosen = await dialog.showOpenDialog(window, FOLDER_DIALOGS[purpose]);
      return chosen.canceled ? null : (chosen.filePaths[0] ?? null);
    },
    readTileMeta: (folder, stem) => readTileMeta(folder, stem, (asked) => bridge.knowsFolder(asked)),
  });
  ipcMain.handle(CHANNELS.invoke, (event, method: unknown, params: unknown): Promise<InvokeOutcome> => {
    if (!isAppUrl(event.senderFrame?.url)) {
      return Promise.resolve({
        ok: false,
        error: { kind: "refused", code: null, message: "Requests are taken from the window only" },
      });
    }
    return bridge(method, params);
  });
  ipcMain.handle(CHANNELS.serverState, (): StampedStatus => stamped);

  app.on("second-instance", () => {
    if (window !== null && !window.isDestroyed()) {
      if (window.isMinimized()) {
        window.restore();
      }
      window.focus();
    }
  });
  app.on("window-all-closed", () => {
    app.quit();
  });

  let serverStopped = false;
  app.on("before-quit", (event) => {
    if (serverStopped) {
      return;
    }
    event.preventDefault();
    void client.stop().finally(() => {
      serverStopped = true;
      app.quit();
    });
  });
  process.on("exit", () => {
    client.killNow();
  });

  void app.whenReady().then(() => {
    protocol.handle(APP_SCHEME, (request) =>
      isTileUrl(request.url) ? serveTile(request, (folder) => bridge.knowsFolder(folder)) : serveAsset(request),
    );
    session.defaultSession.setPermissionRequestHandler((_contents, _permission, decide) => {
      decide(false);
    });
    session.defaultSession.setPermissionCheckHandler(() => false);
    client.start();
    window = createWindow();
    window.on("closed", () => {
      window = null;
    });
  });
}
