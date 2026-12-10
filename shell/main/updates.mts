import { win32 } from "node:path";

import { isRecord, type UpdateStatus } from "../api.mjs";

import { BUCKET_URL } from "./environment/manifest.mjs";

/**
 * How the app learns of a newer version of itself.
 *
 * Each platform has a folder under the releases of the bucket, named
 * `<platform>-<arch>`. On Windows that folder is a Squirrel feed (`RELEASES`
 * and the packages it names): the update is downloaded in the background and
 * is installed when the app restarts. Elsewhere the folder holds a
 * `latest.json` of `{"version": str, "url": str}`, the url being that of the
 * installer under the same folder: the app only tells that there is a newer
 * version, and opens that address when asked to.
 *
 * Nothing here interrupts the user: a check that fails is written to the log
 * and is otherwise as if there were no update.
 */

export const RELEASES_URL = `${BUCKET_URL}/releases`;
export const LATEST_NAME = "latest.json";
const LATEST_SIZE_LIMIT = 16 * 1024;
const FETCH_TIME_LIMIT_MS = 15_000;

/** What is used of the updater Electron has for an app Squirrel installed. */
export interface BackgroundUpdater {
  setFeedURL(options: { url: string }): void;
  checkForUpdates(): void;
  quitAndInstall(): void;
  on(event: "update-downloaded", listener: () => void): unknown;
  on(event: "error", listener: (error: Error) => void): unknown;
}

export interface UpdaterOptions {
  readonly platform: NodeJS.Platform;
  readonly arch: string;
  /** The version of the running app. */
  readonly version: string;
  /** The releases of every platform; the folder of this one is looked up under it. */
  readonly releasesUrl: string;
  /** The updater that downloads in the background; null where there is none. */
  readonly background: BackgroundUpdater | null;
  /** Open an address outside the app. */
  open(url: string): void;
  log(line: string): void;
}

export interface Updater {
  status(): UpdateStatus;
  /** Look for a newer version; answered with how things stand once that is known. */
  check(): Promise<UpdateStatus>;
  /** Restart into the update that is ready, or open where the newer version is downloaded. */
  apply(): void;
}

function numbers(version: string): readonly [number, number, number] | null {
  const parts = /^v?(\d+)\.(\d+)\.(\d+)$/.exec(version);
  return parts === null ? null : [Number(parts[1]), Number(parts[2]), Number(parts[3])];
}

/** Whether a version is a later one than another; one that is not written as three numbers is not. */
export function isNewer(candidate: string, than: string): boolean {
  const theirs = numbers(candidate);
  const ours = numbers(than);
  if (theirs === null || ours === null) {
    return false;
  }
  for (const [index, part] of theirs.entries()) {
    const own = ours[index] ?? 0;
    if (part !== own) {
      return part > own;
    }
  }
  return false;
}

export function platformFolder(platform: string, arch: string): string {
  return `${platform}-${arch}`;
}

/**
 * The newer version a `latest.json` tells of, or null: when it is not
 * written as one, names no later version, or points anywhere but into the
 * folder it was read from.
 */
export function newerIn(latest: unknown, version: string, folderUrl: string): { readonly version: string; readonly url: string } | null {
  if (!isRecord(latest)) {
    return null;
  }
  const { version: told, url } = latest;
  if (typeof told !== "string" || typeof url !== "string" || !isNewer(told, version)) {
    return null;
  }
  const name = url.startsWith(`${folderUrl}/`) ? url.slice(folderUrl.length + 1) : "";
  return /^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(name) ? { version: told, url } : null;
}

async function readLatest(url: string): Promise<unknown> {
  const response = await fetch(url, { signal: AbortSignal.timeout(FETCH_TIME_LIMIT_MS), redirect: "error", cache: "no-store" });
  if (!response.ok) {
    throw new Error(`${url} answered ${String(response.status)}`);
  }
  const text = await response.text();
  if (text.length > LATEST_SIZE_LIMIT) {
    throw new Error(`${url} is larger than a ${LATEST_NAME} can be`);
  }
  const latest: unknown = JSON.parse(text);
  return latest;
}

export function createUpdater(options: UpdaterOptions): Updater {
  const folderUrl = `${options.releasesUrl}/${platformFolder(options.platform, options.arch)}`;
  let ready = false;
  let download: string | null = null;
  let fed = false;

  const status = (): UpdateStatus => ({ state: ready ? "ready" : download !== null ? "available" : "none" });

  options.background?.on("update-downloaded", () => {
    ready = true;
  });
  options.background?.on("error", (error) => {
    options.log(`update: ${error.message}`);
  });

  async function check(): Promise<UpdateStatus> {
    try {
      if (options.background !== null) {
        if (!fed) {
          options.background.setFeedURL({ url: folderUrl });
          fed = true;
        }
        options.background.checkForUpdates();
      } else {
        const newer = newerIn(await readLatest(`${folderUrl}/${LATEST_NAME}`), options.version, folderUrl);
        download = newer?.url ?? null;
      }
    } catch (error) {
      options.log(`update: ${error instanceof Error ? error.message : String(error)}`);
    }
    return status();
  }

  return {
    status,
    check,
    apply() {
      if (ready) {
        options.background?.quitAndInstall();
      } else if (download !== null) {
        options.open(download);
      }
    },
  };
}

/** The switch the Windows installer started the app with, or null when the app is to open as usual. */
export function squirrelEvent(platform: NodeJS.Platform, argv: readonly string[]): string | null {
  const event = platform === "win32" ? argv[1] : undefined;
  return event === undefined || !event.startsWith("--squirrel-") || event === "--squirrel-firstrun" ? null : event;
}

export interface SquirrelStartup {
  readonly platform: NodeJS.Platform;
  readonly argv: readonly string[];
  readonly execPath: string;
  /** Run a program with its arguments, and answer when it has ended. */
  run(command: string, args: readonly string[]): Promise<void>;
}

/**
 * What the Windows installer asks of the app when it starts it: Squirrel
 * runs the app with one of its own switches as it installs, updates and
 * removes it, to have the shortcuts made or taken away. Answered true when
 * the start was such a one, after which the app is to quit without opening.
 */
export async function handleSquirrelStartup(startup: SquirrelStartup): Promise<boolean> {
  const event = squirrelEvent(startup.platform, startup.argv);
  if (event === null) {
    return false;
  }
  const updateExe = win32.join(startup.execPath, "..", "..", "Update.exe");
  const program = win32.basename(startup.execPath);
  try {
    if (event === "--squirrel-install" || event === "--squirrel-updated") {
      await startup.run(updateExe, ["--createShortcut", program]);
    } else if (event === "--squirrel-uninstall") {
      await startup.run(updateExe, ["--removeShortcut", program]);
    }
  } catch {
    // The installer goes on without its shortcuts.
  }
  return true;
}
