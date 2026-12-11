import { isRecord } from "../../api.mjs";

/**
 * Where the files of the app are published. The models and the atlas files
 * are fetched from the same bucket by the Python package.
 */
export const BUCKET_URL = "https://storage.googleapis.com/belljar_updates";
/** Where the interpreter archives of the environment are published. */
export const ENVIRONMENT_URL = `${BUCKET_URL}/environment`;

/** An archive of an interpreter, named as the standalone builds of Python name theirs. */
export interface Archive {
  readonly file: string;
  readonly sha256: string;
}

/** A file of pinned requirements an environment is installed from. */
export interface Lock {
  /** The file of pinned requirements, beside the manifest in the folder of the locks. */
  readonly file: string;
  readonly sha256: string;
  /** A second index of wheels the lock is resolved against, or null for the default one alone. */
  readonly index: string | null;
}

/** What is built on one platform: its interpreter and its locks, with and without an NVIDIA GPU. */
export interface PlatformEntry {
  readonly interpreter: Archive;
  readonly locks: { readonly default: Lock; readonly cuda: Lock | null };
}

/** The environments the app builds, by platform. */
export interface Manifest {
  /** Names the folder an environment is built in; a change of it has every installation build anew. */
  readonly version: string;
  /** Whether the archives are in the bucket; no environment can be built while they are not. */
  readonly published: boolean;
  /** By `<platform>-<arch>`, as Node names them. */
  readonly platforms: Readonly<Record<string, PlatformEntry>>;
}

const VERSION = /^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$/;
const FILE_NAME = /^[A-Za-z0-9][A-Za-z0-9._+-]{0,199}$/;
const SHA256 = /^[0-9a-f]{64}$/;

const ARCHIVE_NAME = /^cpython-(\d+)\.(\d+)\.(\d+)\+(\d+)-(aarch64|x86_64)-[a-z]+-(darwin|linux|windows)(?:-[a-z]+)?-install_only\.tar\.gz$/;

/** Whether a value names a version: one path segment of plain characters. */
export function isVersion(value: unknown): value is string {
  return typeof value === "string" && VERSION.test(value) && !value.includes("..");
}

function fileName(value: unknown): string | null {
  return typeof value === "string" && FILE_NAME.test(value) && !value.includes("..") ? value : null;
}

function sha256(value: unknown): string | null {
  return typeof value === "string" && SHA256.test(value) ? value : null;
}

function archive(raw: unknown): Archive | null {
  if (!isRecord(raw)) {
    return null;
  }
  const file = fileName(raw["file"]);
  const hash = sha256(raw["sha256"]);
  return file === null || hash === null || !ARCHIVE_NAME.test(file) ? null : { file, sha256: hash };
}

function wheelIndex(value: unknown): string | null | undefined {
  if (value === null || value === undefined) {
    return null;
  }
  if (typeof value !== "string") {
    return undefined;
  }
  try {
    const url = new URL(value);
    return url.protocol === "https:" && url.username === "" && url.password === "" ? value : undefined;
  } catch {
    return undefined;
  }
}

function lock(raw: unknown): Lock | null {
  if (!isRecord(raw)) {
    return null;
  }
  const file = fileName(raw["file"]);
  const hash = sha256(raw["sha256"]);
  const index = wheelIndex(raw["index"]);
  return file === null || hash === null || index === undefined ? null : { file, sha256: hash, index };
}

function platformEntry(raw: unknown): PlatformEntry | null {
  if (!isRecord(raw) || !isRecord(raw["locks"])) {
    return null;
  }
  const interpreter = archive(raw["interpreter"]);
  const plain = lock(raw["locks"]["default"]);
  const rawCuda = raw["locks"]["cuda"];
  const cuda = rawCuda === undefined || rawCuda === null ? null : lock(rawCuda);
  if (interpreter === null || plain === null || (cuda === null && rawCuda !== undefined && rawCuda !== null)) {
    return null;
  }
  return { interpreter, locks: { default: plain, cuda } };
}

/** The manifest a JSON text holds, or null when any part of it is not as a manifest is written. */
export function parseManifest(raw: unknown): Manifest | null {
  if (!isRecord(raw) || raw["schema"] !== 1 || !isVersion(raw["version"]) || typeof raw["published"] !== "boolean" || !isRecord(raw["platforms"])) {
    return null;
  }
  const platforms: Record<string, PlatformEntry> = {};
  for (const [name, entry] of Object.entries(raw["platforms"])) {
    const parsed = platformEntry(entry);
    if (parsed === null) {
      return null;
    }
    platforms[name] = parsed;
  }
  return { version: raw["version"], published: raw["published"], platforms };
}

/** What {@link planOf} answers: the build of a machine, or why it has none. */
export type Plan =
  | { readonly kind: "build"; readonly version: string; readonly interpreter: Archive; readonly lock: Lock }
  | { readonly kind: "unavailable"; readonly reason: "unpublished" | "unsupported" };

/**
 * What is built on a machine. The wheels of a second index are those of
 * torch for an NVIDIA GPU, where the default ones do not carry it.
 */
export function planOf(manifest: Manifest, platform: string, arch: string, nvidia: boolean): Plan {
  const entry = Object.hasOwn(manifest.platforms, `${platform}-${arch}`) ? manifest.platforms[`${platform}-${arch}`] : undefined;
  if (entry === undefined) {
    return { kind: "unavailable", reason: "unsupported" };
  }
  if (!manifest.published) {
    return { kind: "unavailable", reason: "unpublished" };
  }
  const lockOf = nvidia && entry.locks.cuda !== null ? entry.locks.cuda : entry.locks.default;
  return { kind: "build", version: manifest.version, interpreter: entry.interpreter, lock: lockOf };
}

/** The address of an archive under a base address, its name written as one segment. */
export function archiveUrl(baseUrl: string, file: string): string {
  return `${baseUrl.replace(/\/+$/, "")}/${encodeURIComponent(file)}`;
}

/**
 * An archive as `uv` is told of an interpreter it may download: the version
 * to ask it for, and the list that holds this one download at its address.
 *
 * @throws When the file is not named as a standalone build is.
 */
export function interpreterListing(archive: Archive, url: string): { readonly version: string; readonly listing: Readonly<Record<string, unknown>> } {
  const [, major, minor, patch, build, family, os] = ARCHIVE_NAME.exec(archive.file) ?? [];
  if (major === undefined || family === undefined || os === undefined) {
    throw new Error(`${archive.file} is not named as an interpreter archive is`);
  }
  const version = `${major}.${String(minor)}.${String(patch)}`;
  const libc = os === "linux" ? "gnu" : "none";
  return {
    version,
    listing: {
      [`cpython-${version}-${os}-${family}-${libc}`]: {
        name: "cpython",
        arch: { family, variant: null },
        os,
        libc,
        major: Number(major),
        minor: Number(minor),
        patch: Number(patch),
        prerelease: "",
        url,
        sha256: archive.sha256,
        variant: null,
        build,
      },
    },
  };
}
