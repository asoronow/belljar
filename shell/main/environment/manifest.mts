import { isRecord } from "../../api.mjs";

/**
 * Where the files of the app are published. The models and the atlas files
 * are fetched from the same bucket by the Python package.
 */
export const BUCKET_URL = "https://storage.googleapis.com/belljar_updates";
export const ENVIRONMENT_URL = `${BUCKET_URL}/environment`;

/** The largest interpreter archive that is downloaded. */
export const ARCHIVE_SIZE_LIMIT = 512 * 1024 * 1024;

export interface Archive {
  readonly file: string;
  readonly size: number;
  readonly sha256: string;
}

export interface Lock {
  /** The file of pinned requirements, beside the manifest in the folder of the locks. */
  readonly file: string;
  readonly sha256: string;
  /** A second index of wheels the lock was resolved against, or null for the default one alone. */
  readonly index: string | null;
}

export interface PlatformEntry {
  readonly interpreter: Archive;
  readonly locks: { readonly default: Lock; readonly cuda: Lock | null };
}

export interface Manifest {
  /** Names the folder an environment is built in; a change of it has every installation build anew. */
  readonly version: string;
  /** Whether the archives are in the bucket. Until they are, no environment can be built. */
  readonly published: boolean;
  /** By `<platform>-<arch>`, as Node names them. */
  readonly platforms: Readonly<Record<string, PlatformEntry>>;
}

const VERSION = /^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$/;
const FILE_NAME = /^[A-Za-z0-9][A-Za-z0-9._+-]{0,199}$/;
const SHA256 = /^[0-9a-f]{64}$/;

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
  const size = raw["size"];
  if (file === null || hash === null || typeof size !== "number" || !Number.isSafeInteger(size) || size <= 0 || size > ARCHIVE_SIZE_LIMIT) {
    return null;
  }
  return { file, size, sha256: hash };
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
