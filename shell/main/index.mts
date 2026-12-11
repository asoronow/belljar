import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";

import { spawn } from "node:child_process";

import { app, autoUpdater, BrowserWindow, dialog, ipcMain, protocol, session, shell, type OpenDialogOptions } from "electron";

import { CHANNELS, type ConsoleState, type FolderPurpose, type InvokeOutcome, type JobProgress, type StampedStatus } from "../api.mjs";
import { APP_ORIGIN, APP_SCHEME, isAppUrl } from "./assets.mjs";
import { createBridge, type EnvironmentTarget } from "./bridge.mjs";
import { consoleSize, createConsole } from "./console.mjs";
import { bundledDir, createBootstrap, uvPath } from "./environment/bootstrap.mjs";
import { hasNvidia } from "./environment/gpu.mjs";
import { currentPython } from "./environment/layout.mjs";
import { ENVIRONMENT_URL, parseManifest } from "./environment/manifest.mjs";
import { RpcClient } from "./rpc-client.mjs";
import { isOverridden, serverCommand } from "./server-command.mjs";
import { createServe } from "./serve.mjs";
import { readTileMeta } from "./tiles.mjs";
import { RELEASES_URL, createUpdater, handleSquirrelStartup, squirrelEvent } from "./updates.mjs";
import { windowPreferences } from "./window.mjs";

const SHELL_ROOT = join(import.meta.dirname, "..");
const RENDERER_ROOT = join(SHELL_ROOT, "renderer");
const PRELOAD = join(SHELL_ROOT, "preload", "preload.cjs");
const GROUND = "#0E141A";
const MANIFEST = join(SHELL_ROOT, "environment.json");
const LOCKS = join(SHELL_ROOT, "environment");
/** Progress is told in thousandths of the whole build. */
const BUILD_PARTS = 1000;
const CANCEL_TIME_LIMIT_MS = 30_000;
// Squirrel still holds the files of the app for a moment after it has installed it.
const FIRST_UPDATE_CHECK_MS = 15_000;
const UPDATE_CHECK_EVERY_MS = 6 * 60 * 60 * 1000;

const NOT_THE_WINDOW: InvokeOutcome = {
  ok: false,
  error: { kind: "refused", code: null, message: "Requests are taken from the window only" },
};

const FOLDER_DIALOGS: Readonly<Record<FolderPurpose, OpenDialogOptions>> = {
  images: { title: "Images folder", buttonLabel: "Choose", properties: ["openDirectory"] },
  legacy: { title: "Folder of the older version", buttonLabel: "Choose", properties: ["openDirectory"] },
  model: { title: "Detection model", buttonLabel: "Choose", properties: ["openFile"] },
  // The folder of a project may be one made on the spot.
  project: {
    title: "Save the project to",
    buttonLabel: "Choose",
    properties: ["openDirectory", "createDirectory", "promptToCreate"],
  },
};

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

interface EnvironmentWiring {
  readonly homeDir: string;
  readonly appRoot: string;
  readonly allowOverrides: boolean;
  /** The `uv` command the environment is built with. */
  readonly uv: string;
  /** The folder the interpreter archive that ships with the app is in. */
  readonly bundledDir: string;
  /** Start the server anew, from the environment that is current. */
  restartServer(): Promise<void>;
}

/**
 * The environment the app builds, as the window asks about it; null when the
 * server is run from something else, or the manifest of this app cannot be
 * read.
 */
function environmentOf(wiring: EnvironmentWiring): EnvironmentTarget | null {
  if (isOverridden(process.env, wiring.allowOverrides)) {
    return null;
  }
  // A checkout can be pointed at a manifest and an address of its own, to try a build without the bucket.
  const manifestPath = (wiring.allowOverrides ? process.env["BELLJAR_ENVIRONMENT_MANIFEST"] : undefined) ?? MANIFEST;
  const baseUrl = (wiring.allowOverrides ? process.env["BELLJAR_ENVIRONMENT_URL"] : undefined) ?? ENVIRONMENT_URL;
  let manifest: ReturnType<typeof parseManifest>;
  try {
    manifest = parseManifest(JSON.parse(readFileSync(manifestPath, "utf8")));
  } catch {
    manifest = null;
  }
  if (manifest === null) {
    return null;
  }
  const bootstrap = createBootstrap({
    homeDir: wiring.homeDir,
    platform: process.platform,
    arch: process.arch,
    appRoot: wiring.appRoot,
    manifest,
    locksDir: manifestPath === MANIFEST ? LOCKS : join(dirname(manifestPath), "environment"),
    baseUrl,
    bundledDir: wiring.bundledDir,
    env: process.env,
    uv: wiring.uv,
    hasNvidia: () => hasNvidia(process.platform, process.env),
  });
  // A build asked for while one runs is that one, and is told of its progress.
  const following = new Set<(progress: JobProgress) => void>();
  return {
    status: () => bootstrap.status(),
    async build(onProgress) {
      following.add(onProgress);
      try {
        const before = await bootstrap.status();
        const after = await bootstrap.build(({ stage, fraction }) => {
          for (const told of following) {
            told({ current: Math.round(fraction * BUILD_PARTS), total: BUILD_PARTS, message: stage, section: null, started: false });
          }
        });
        if (before.state !== "ready" && after.state === "ready") {
          await wiring.restartServer();
        }
        return after;
      } finally {
        following.delete(onProgress);
      }
    },
    stop: () => {
      bootstrap.stop();
    },
  };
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
  if (squirrelEvent(process.platform, process.argv) !== null) {
    void handleSquirrelStartup({
      platform: process.platform,
      argv: process.argv,
      execPath: process.execPath,
      run: (command, args) =>
        new Promise<void>((resolve, reject) => {
          spawn(command, [...args], { stdio: "ignore" }).once("error", reject).once("close", () => {
            resolve();
          });
        }),
    }).finally(() => {
      app.quit();
    });
    return;
  }
  if (!app.requestSingleInstanceLock()) {
    app.quit();
    return;
  }

  const homeDir = app.getPath("home");
  const appRoot = join(SHELL_ROOT, "..");
  const allowOverrides = !app.isPackaged;
  // Asked at each start: the server is run from the environment that is current by then.
  const commandNow = (): ReturnType<typeof serverCommand> =>
    serverCommand({
      platform: process.platform,
      homeDir,
      appRoot,
      env: process.env,
      allowOverrides,
      builtPython: currentPython(homeDir, process.platform),
    });
  const client = new RpcClient({ ...commandNow(), commandNow });
  let window: BrowserWindow | null = null;

  const toWindow = (channel: string, payload: unknown): void => {
    if (window !== null && !window.isDestroyed()) {
      window.webContents.send(channel, payload);
    }
  };
  let stamped: StampedStatus = { sequence: 0, status: client.status };
  client.on("status", (status) => {
    stamped = { sequence: stamped.sequence + 1, status };
    toWindow(CHANNELS.serverState, stamped);
  });
  client.on("log", (line) => {
    console.error(line);
  });
  client.on("serverLog", (answer) => {
    toWindow(CHANNELS.log, answer);
  });

  const shipped = { resourcesPath: app.isPackaged ? process.resourcesPath : null, appRoot, platform: process.platform, arch: process.arch };
  const environment = environmentOf({
    homeDir,
    appRoot,
    allowOverrides,
    uv: uvPath(shipped),
    bundledDir: bundledDir(shipped),
    restartServer: async () => {
      await client.stop();
      client.start();
    },
  });
  // A checkout looks for no updates unless it is pointed at releases of its own.
  const releasesUrl = app.isPackaged ? RELEASES_URL : process.env["BELLJAR_RELEASES_URL"];
  const updates =
    releasesUrl === undefined
      ? null
      : createUpdater({
          platform: process.platform,
          arch: process.arch,
          version: app.getVersion(),
          releasesUrl,
          background: app.isPackaged && process.platform === "win32" ? autoUpdater : null,
          open: (url) => {
            void shell.openExternal(url);
          },
          log: (line) => {
            console.error(line);
          },
        });
  if (updates !== null) {
    setTimeout(() => void updates.check(), FIRST_UPDATE_CHECK_MS).unref();
    setInterval(() => void updates.check(), UPDATE_CHECK_EVERY_MS).unref();
  }
  const bridge = createBridge({
    ...(environment === null ? {} : { environment }),
    ...(updates === null ? {} : { updates }),
    request: (allowed, named, options) => client.request(allowed, named, options),
    cancel: (id) => client.call("cancel", { id }, { timeoutMs: CANCEL_TIME_LIMIT_MS }),
    report: (frame) => {
      toWindow(CHANNELS.progress, frame);
    },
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
    trash: (path) => shell.trashItem(path),
    readTileMeta: (folder, stem, image) => readTileMeta(folder, stem, (asked) => bridge.knowsFolder(asked), image),
  });
  ipcMain.handle(CHANNELS.invoke, (event, method: unknown, params: unknown): Promise<InvokeOutcome> => {
    return isAppUrl(event.senderFrame?.url) ? bridge(method, params) : Promise.resolve(NOT_THE_WINDOW);
  });
  ipcMain.handle(CHANNELS.run, (event, token: unknown, method: unknown, params: unknown): Promise<InvokeOutcome> => {
    return isAppUrl(event.senderFrame?.url) ? bridge.run(token, method, params) : Promise.resolve(NOT_THE_WINDOW);
  });
  ipcMain.handle(CHANNELS.cancel, (event, token: unknown): Promise<void> => {
    return isAppUrl(event.senderFrame?.url) ? bridge.cancel(token) : Promise.resolve();
  });
  ipcMain.handle(CHANNELS.serverState, (): StampedStatus => stamped);

  const terminal = createConsole({
    platform: process.platform,
    homeDir,
    env: process.env,
    appRoot,
    server: commandNow,
    onData: (data) => {
      toWindow(CHANNELS.consoleData, data);
    },
    onExit: () => {
      toWindow(CHANNELS.consoleExit, null);
    },
  });
  ipcMain.handle(CHANNELS.consoleStart, (event, size: unknown): Promise<ConsoleState> => {
    return isAppUrl(event.senderFrame?.url) ? terminal.start(consoleSize(size)) : Promise.resolve("failed");
  });
  ipcMain.handle(CHANNELS.consoleRestart, (event, size: unknown): Promise<ConsoleState> => {
    return isAppUrl(event.senderFrame?.url) ? terminal.restart(consoleSize(size)) : Promise.resolve("failed");
  });
  ipcMain.on(CHANNELS.consoleWrite, (event, data: unknown) => {
    if (isAppUrl(event.senderFrame?.url) && typeof data === "string") {
      terminal.write(data);
    }
  });
  ipcMain.on(CHANNELS.consoleResize, (event, asked: unknown) => {
    const size = consoleSize(asked);
    if (isAppUrl(event.senderFrame?.url) && size !== null) {
      terminal.resize(size);
    }
  });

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
    terminal.kill();
    void client.stop().finally(() => {
      serverStopped = true;
      app.quit();
    });
  });
  process.on("exit", () => {
    terminal.kill();
    client.killNow();
  });

  void app.whenReady().then(() => {
    protocol.handle(
      APP_SCHEME,
      createServe({ rendererRoot: RENDERER_ROOT, knowsFolder: (folder) => bridge.knowsFolder(folder) }),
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
