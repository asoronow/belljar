// What the tests of the environment build from: archives made here, a server of this machine
// that hands them out, and a script that stands in for an interpreter.
import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { join } from "node:path";
import { gzipSync } from "node:zlib";

import type { Manifest } from "../main/environment/manifest.mjs";

export interface TarEntry {
  readonly name: string;
  /** "0" a file, "5" a folder, "2" a link, "1" a hard link; any other letter is written as it is. */
  readonly type?: string;
  readonly data?: string | Buffer;
  readonly mode?: number;
  readonly link?: string;
  /** A size to declare in place of that of the data. */
  readonly size?: number;
  readonly prefix?: string;
  /** Written in place of the checksum. */
  readonly checksum?: string;
  /** Written in place of the size, as it is. */
  readonly sizeText?: string;
}

function header(entry: TarEntry, size: number): Buffer {
  const block = Buffer.alloc(512);
  block.write(entry.name, 0, 100, "utf8");
  block.write(`${(entry.mode ?? 0o644).toString(8).padStart(7, "0")}\0`, 100, 8, "ascii");
  block.write("0000000\0", 108, 8, "ascii");
  block.write("0000000\0", 116, 8, "ascii");
  block.write(entry.sizeText ?? `${size.toString(8).padStart(11, "0")}\0`, 124, 12, "ascii");
  block.write("00000000000\0", 136, 12, "ascii");
  block.write("        ", 148, 8, "ascii");
  block.write(entry.type ?? "0", 156, 1, "ascii");
  block.write(entry.link ?? "", 157, 100, "utf8");
  block.write("ustar\0", 257, 6, "ascii");
  block.write("00", 263, 2, "ascii");
  block.write(entry.prefix ?? "", 345, 155, "utf8");
  const sum = block.reduce((total, byte) => total + byte, 0);
  block.write(entry.checksum ?? `${sum.toString(8).padStart(6, "0")}\0 `, 148, 8, "ascii");
  return block;
}

/** The blocks of a tar archive, without the end of it. */
export function tarBlocks(entries: readonly TarEntry[]): Buffer {
  const blocks: Buffer[] = [];
  for (const entry of entries) {
    const data = Buffer.from(entry.data ?? "");
    blocks.push(header(entry, entry.size ?? data.length), data, Buffer.alloc((512 - (data.length % 512)) % 512));
  }
  return Buffer.concat(blocks);
}

export function tarGz(entries: readonly TarEntry[]): Buffer {
  return gzipSync(Buffer.concat([tarBlocks(entries), Buffer.alloc(1024)]));
}

/** An extended header that gives the entry after it a path. */
export function paxPath(path: string): TarEntry {
  const record = (length: number): string => `${String(length)} path=${path}\n`;
  let length = Buffer.byteLength(record(0));
  while (Buffer.byteLength(record(length)) !== length) {
    length = Buffer.byteLength(record(length));
  }
  return { name: "PaxHeader", type: "x", data: record(length) };
}

/**
 * A script in place of an interpreter. It writes the arguments of each call
 * to the file FAKE_PYTHON_LOG names, makes the folders `-m venv` would, and
 * runs the stand-in server for `-m belljar.server`. FAKE_WHEELS=complete has
 * a dry run of an installation succeed, FAKE_PIP=fails has an installation
 * fail, FAKE_PIP_WAIT has it take that many seconds to fetch its packages and
 * FAKE_PIP_WRITE_WAIT that many to write them, and FAKE_SERVER=broken
 * has the server end at once.
 */
export const FAKE_PYTHON = `#!/bin/sh
printf '%s\\n' "$*" >> "\${FAKE_PYTHON_LOG:-/dev/null}"
case " $* " in
  *" -m venv "*)
    for last; do :; done
    mkdir -p "$last/bin" && cp "$0" "$last/bin/python3"
    ;;
  *" -m pip "*)
    case " $* " in
      *" --dry-run "*) [ "$FAKE_WHEELS" = "complete" ] || exit 1; exit 0 ;;
    esac
    if [ "$FAKE_PIP" = "fails" ]; then echo "ERROR: No matching distribution found for torch==9" >&2; exit 1; fi
    echo "Collecting numpy==2.0.0"
    if [ -n "$FAKE_PIP_WAIT" ]; then sleep "$FAKE_PIP_WAIT"; fi
    echo "Installing collected packages: numpy"
    if [ -n "$FAKE_PIP_WRITE_WAIT" ]; then sleep "$FAKE_PIP_WRITE_WAIT"; fi
    ;;
  *" -m belljar.server "*)
    if [ "$FAKE_SERVER" = "broken" ]; then echo "ModuleNotFoundError" >&2; exit 3; fi
    exec "$FAKE_NODE" "$FAKE_SERVER_PATH"
    ;;
esac
`;

/** The archive of an interpreter, as the standalone builds lay one out. */
export function interpreterArchive(extra: readonly TarEntry[] = []): Buffer {
  return tarGz([
    { name: "python/", type: "5" },
    { name: "python/bin/", type: "5" },
    { name: "python/bin/python3.12", data: FAKE_PYTHON, mode: 0o755 },
    { name: "python/bin/python3", type: "2", link: "python3.12" },
    { name: "python/lib/python3.12/os.py", data: "# os\n" },
    ...extra,
  ]);
}

export function sha256(data: Buffer | string): string {
  return createHash("sha256").update(data).digest("hex");
}

export const LOCK_TEXT = "numpy==1.26.4 --hash=sha256:0000\n";

export function manifestOf(archive: Buffer, change: { version?: string; published?: boolean; sha256?: string; cuda?: boolean } = {}): Manifest {
  const lock = { file: "default.txt", sha256: sha256(LOCK_TEXT), index: null };
  return {
    version: change.version ?? "1",
    published: change.published ?? true,
    platforms: {
      "linux-x64": {
        interpreter: { file: "cpython-3.12+test-install_only.tar.gz", size: archive.length, sha256: change.sha256 ?? sha256(archive) },
        locks: { default: lock, cuda: change.cuda === true ? { ...lock, index: "https://wheels.example/cu" } : null },
      },
    },
  };
}

export interface FileServer {
  readonly url: string;
  /** The path and the Range header of each request, in order. */
  readonly requests: (readonly [path: string, range: string | null])[];
  /** Set to have the next answer end after that many bytes. */
  cutAfter: number | null;
  /** Set to false to answer every request with the whole file. */
  ranges: boolean;
  close(): Promise<void>;
}

export async function serveFiles(files: ReadonlyMap<string, Buffer>): Promise<FileServer> {
  const state: { cutAfter: number | null; ranges: boolean } = { cutAfter: null, ranges: true };
  const requests: (readonly [string, string | null])[] = [];
  const server: Server = createServer((request, response) => {
    const path = decodeURIComponent(request.url ?? "/");
    const range = request.headers.range ?? null;
    requests.push([path, range]);
    const file = files.get(path);
    if (file === undefined) {
      response.writeHead(404).end();
      return;
    }
    const from = state.ranges && range !== null ? Number(/^bytes=(\d+)-$/.exec(range)?.[1] ?? "0") : 0;
    if (from >= file.length && from > 0) {
      response.writeHead(416).end();
      return;
    }
    const body = file.subarray(from);
    response.writeHead(from > 0 ? 206 : 200, { "Content-Length": String(body.length) });
    if (state.cutAfter !== null) {
      const sent = body.subarray(0, state.cutAfter);
      state.cutAfter = null;
      response.write(sent, () => {
        // Ended, not reset: what was sent arrives before the connection closes.
        response.socket?.end();
      });
      return;
    }
    response.end(body);
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;
  return {
    url: `http://127.0.0.1:${String(port)}/environment`,
    requests,
    get cutAfter() {
      return state.cutAfter;
    },
    set cutAfter(value) {
      state.cutAfter = value;
    },
    get ranges() {
      return state.ranges;
    },
    set ranges(value) {
      state.ranges = value;
    },
    close: () =>
      new Promise<void>((resolve) => {
        server.closeAllConnections();
        server.close(() => resolve());
      }),
  };
}

export const FAKE_SERVER = join(import.meta.dirname, "fake-server.mjs");
