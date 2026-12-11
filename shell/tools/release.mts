// Build the installer of this platform and lay out what goes into its folder of the
// releases in the bucket. Nothing is uploaded: the commands that would are printed.
import { spawn } from "node:child_process";
import { copyFile, mkdir, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { basename, join } from "node:path";
import { pathToFileURL } from "node:url";

import { LATEST_NAME, installerName, platformFolder } from "../main/updates.mjs";

const BUCKET_RELEASES = "gs://belljar_updates/releases";

/** One file of the folder of a platform in the releases. */
export interface FeedFile {
  /** The file as the build made it, or null for one that is written here. */
  readonly from: string | null;
  /** Its name in the folder of the platform. */
  readonly name: string;
  readonly content?: string;
  /** Whether the app reads it to learn of a version, so that it is uploaded last and never cached. */
  readonly feed: boolean;
}

function only(made: readonly string[], test: (name: string) => boolean, what: string): string {
  const found = made.filter((path) => test(basename(path)));
  const [first] = found;
  if (first === undefined || found.length !== 1) {
    throw new Error(`Expected one ${what} among the files made, found ${String(found.length)}`);
  }
  return first;
}

/**
 * What the folder of a platform holds after a release, of the files a build
 * makes. On Windows it is the feed Squirrel writes; elsewhere the installer
 * under a name that carries its version, and the `latest.json` that tells
 * the app of that version.
 *
 * @throws When the build did not make exactly one of a file that is needed.
 */
export function feedFiles(platform: string, arch: string, version: string, made: readonly string[]): readonly FeedFile[] {
  if (platform === "win32") {
    return [
      ...made.filter((path) => path.endsWith(".nupkg")).map((path) => ({ from: path, name: basename(path), feed: false })),
      { from: only(made, (name) => name.endsWith("Setup.exe"), "Setup.exe"), name: "BelljarSetup.exe", feed: false },
      { from: only(made, (name) => name === "RELEASES", "RELEASES"), name: "RELEASES", feed: true },
    ];
  }
  const name = installerName(platform, arch, version);
  const extension = name.slice(name.lastIndexOf("."));
  return [
    { from: only(made, (file) => file.endsWith(extension), extension), name, feed: false },
    { from: null, name: LATEST_NAME, content: `${JSON.stringify({ version }, null, 2)}\n`, feed: true },
  ];
}

/** The commands that put the files of a folder into the bucket, the one the app reads last. */
export function uploadCommands(folder: string, directory: string, files: readonly FeedFile[]): readonly string[] {
  return [...files]
    .sort((a, b) => Number(a.feed) - Number(b.feed))
    .map((file) => `gcloud storage cp ${file.feed ? "--cache-control=no-store " : ""}"${join(directory, file.name)}" ${BUCKET_RELEASES}/${folder}/${file.name}`);
}

async function filesUnder(directory: string): Promise<string[]> {
  const entries = await readdir(directory, { withFileTypes: true, recursive: true });
  return entries.filter((entry) => entry.isFile()).map((entry) => join(entry.parentPath, entry.name));
}

function run(command: string, args: readonly string[], cwd: string): Promise<void> {
  return new Promise((resolve, reject) => {
    spawn(command, [...args], { cwd, stdio: "inherit" })
      .once("error", reject)
      .once("close", (code) => {
        if (code === 0) {
          resolve();
        } else {
          reject(new Error(`${basename(command)} ended with ${String(code)}`));
        }
      });
  });
}

async function main(): Promise<void> {
  const root = join(import.meta.dirname, "..", "..");
  const manifest: unknown = JSON.parse(await readFile(join(root, "package.json"), "utf8"));
  if (typeof manifest !== "object" || manifest === null || !("version" in manifest) || typeof manifest.version !== "string") {
    throw new Error("package.json names no version");
  }
  const outDir = process.env["BELLJAR_OUT_DIR"] ?? join(root, "out");
  await rm(join(outDir, "make"), { recursive: true, force: true });
  await run(process.execPath, [join(root, "node_modules", "@electron-forge", "cli", "dist", "electron-forge.js"), "make"], root);

  const folder = platformFolder(process.platform, process.arch);
  const directory = join(outDir, "release", folder);
  const files = feedFiles(process.platform, process.arch, manifest.version, await filesUnder(join(outDir, "make")));
  await rm(directory, { recursive: true, force: true });
  await mkdir(directory, { recursive: true });
  for (const file of files) {
    if (file.from !== null) {
      await copyFile(file.from, join(directory, file.name));
    } else {
      await writeFile(join(directory, file.name), file.content ?? "");
    }
  }
  console.log(`\nRelease ${manifest.version} for ${folder} is laid out in ${directory}. To publish it:\n`);
  console.log(uploadCommands(folder, directory, files).join("\n"));
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  await main();
}
