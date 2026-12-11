import { win32 } from "node:path";

import { isRecord, type UpdateStatus } from "../api.mjs";

import { BUCKET_URL } from "./environment/manifest.mjs";

/**
 * How the app learns of a newer version of itself.
 *
 * Each platform has a folder `<platform>-<arch>` under the releases of the
 * bucket. On Windows it is a Squirrel feed, downloaded in the background and
 * installed when the app restarts. Elsewhere it holds a `latest.json` of
 * `{"version": str}` beside the installer of that version, which the app
 * opens when asked to. A check that fails is logged and reads as no update.
 */

/** Where the releases of every platform are published. */
export const RELEASES_URL = `${BUCKET_URL}/releases`;
/** The file that names the latest version of a platform without a Squirrel feed. */
export const LATEST_NAME = "latest.json";
const LATEST_SIZE_LIMIT = 16 * 1024;
const FETCH_TIME_LIMIT_MS = 15_000;

/** What is used of the updater Electron has for an app Squirrel installs. */
export interface BackgroundUpdater {
  /** Name the feed updates are looked for in. */
  setFeedURL(options: { url: string }): void;
  /** Look for an update and download one that is there. */
  checkForUpdates(): void;
  /** Restart the app into the downloaded update. */
  quitAndInstall(): void;
  /** Hear that an update is downloaded. */
  on(event: "update-downloaded", listener: () => void): unknown;
  /** Hear that looking for an update failed. */
  on(event: "error", listener: (error: Error) => void): unknown;
}

/** What an {@link Updater} is made over. */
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
  /** Record a line about a check that failed. */
  log(line: string): void;
}

/** What looks for a newer version of the app and applies it. */
export interface Updater {
  /** Whether a newer version is known of. */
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

/** Whether a version is newer than another; one that is not written as three numbers is not. */
export function isNewer(candidate: string, than: string): boolean {
  const theirs = numbers(candidate);
  const ours = numbers(than);
  return theirs !== null && ours !== null && theirs.join(".").localeCompare(ours.join("."), undefined, { numeric: true }) > 0;
}

/** The name of the folder of a platform under the releases. */
export function platformFolder(platform: string, arch: string): string {
  return `${platform}-${arch}`;
}

/** The name of the installer of a version in the folder of its platform. */
export function installerName(platform: string, arch: string, version: string): string {
  return `Belljar-${version}-${arch}${platform === "darwin" ? ".dmg" : ".deb"}`;
}

/** The newer version a `latest.json` tells of, as three numbers; null when it tells of none. */
export function newerIn(latest: unknown, version: string): string | null {
  const told = isRecord(latest) ? latest["version"] : null;
  return typeof told === "string" && isNewer(told, version) ? (numbers(told)?.join(".") ?? null) : null;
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

/** Make the updater; it looks for nothing until `check` is called. */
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
        const newer = newerIn(await readLatest(`${folderUrl}/${LATEST_NAME}`), options.version);
        download = newer === null ? null : `${folderUrl}/${installerName(options.platform, options.arch, newer)}`;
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

/** The switch the Windows installer starts the app with, or null when the app is to open as usual. */
export function squirrelEvent(platform: NodeJS.Platform, argv: readonly string[]): string | null {
  const event = platform === "win32" ? argv[1] : undefined;
  return event === undefined || !event.startsWith("--squirrel-") || event === "--squirrel-firstrun" ? null : event;
}

/** What {@link handleSquirrelStartup} reads of the start of the app. */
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
 * the start is such a one, after which the app is to quit without opening.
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
