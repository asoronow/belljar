// The files an environment is built from: the manifest, the download of an archive, and its unpacking.
import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { lstat, mkdir, mkdtemp, readFile, readdir, readlink, realpath, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, afterEach, before, test } from "node:test";

import { BuildError, download } from "../main/environment/download.mjs";
import { ARCHIVE_SIZE_LIMIT, BUCKET_URL, ENVIRONMENT_URL, archiveUrl, parseManifest, planOf } from "../main/environment/manifest.mjs";
import { partsUnder, unpack, UNPACK_LIMITS } from "../main/environment/untar.mjs";
import { interpreterArchive, paxPath, serveFiles, sha256, tarGz, type FileServer, type TarEntry } from "./environment-fixtures.mjs";

const REPO = join(import.meta.dirname, "..", "..");
let scratch = "";
let count = 0;
const servers: FileServer[] = [];

before(async () => {
  scratch = await realpath(await mkdtemp(join(tmpdir(), "belljar-environment-files-")));
});

after(async () => {
  await rm(scratch, { recursive: true, force: true });
});

afterEach(async () => {
  for (const server of servers.splice(0)) {
    await server.close();
  }
});

async function place(): Promise<string> {
  const folder = join(scratch, String(++count));
  await mkdir(folder, { recursive: true });
  return folder;
}

async function readManifest(): Promise<unknown> {
  return JSON.parse(await readFile(join(REPO, "shell", "environment.json"), "utf8"));
}

test("the manifest of the app is read, and its locks are the files beside it", async () => {
  const manifest = parseManifest(await readManifest());
  assert.ok(manifest !== null);

  for (const [platform, entry] of Object.entries(manifest.platforms)) {
    assert.match(entry.interpreter.file, /^cpython-3\.12\.\d+\+\d+-[a-z0-9_-]+-install_only\.tar\.gz$/, platform);
    for (const lock of [entry.locks.default, entry.locks.cuda]) {
      if (lock !== null) {
        assert.equal(sha256(await readFile(join(REPO, "shell", "environment", lock.file))), lock.sha256, `${platform}: ${lock.file}`);
      }
    }
  }
  assert.equal(manifest.platforms["win32-x64"]?.locks.cuda?.index?.startsWith("https://download.pytorch.org/whl/cu"), true);
  assert.equal(manifest.platforms["darwin-arm64"]?.locks.cuda, null);
});

test("the locks pin every package to a version and its hashes", async () => {
  for (const file of ["default.txt", "cuda-windows.txt"]) {
    const text = await readFile(join(REPO, "shell", "environment", file), "utf8");
    const requirements = text.split(/\n(?=\S)/).filter((block) => block.trim() !== "" && !block.startsWith("#"));

    assert.ok(requirements.length > 50, file);
    for (const requirement of requirements) {
      assert.match(requirement, /^[A-Za-z0-9_.-]+==\S+( ;[^\\]+)? \\\n {4}--hash=sha256:[0-9a-f]{64}/, requirement.slice(0, 80));
    }
    assert.match(text, /^brainglobe-atlasapi==/m);
    assert.match(text, /^torch==/m);
    assert.doesNotMatch(text, /^(pytest|ruff|pyright|wandb|napari|pyqt6|pytorch-msssim)==/m, "only what the package needs to run");
  }
});

test("the archives are in the bucket the package fetches its files from", async () => {
  const files = await readFile(join(REPO, "python", "src", "belljar", "atlas", "files.py"), "utf8");

  assert.ok(files.includes(`"${BUCKET_URL}/atlas"`));
  assert.equal(ENVIRONMENT_URL, `${BUCKET_URL}/environment`);
  assert.equal(archiveUrl(`${ENVIRONMENT_URL}/`, "cpython-3.12.16+20261208-x.tar.gz"), `${ENVIRONMENT_URL}/cpython-3.12.16%2B20261208-x.tar.gz`);
});

test("nothing is planned until the archives are published, or for a machine the manifest has not", () => {
  const archive = { file: "a.tar.gz", size: 10, sha256: "a".repeat(64) };
  const plain = { file: "default.txt", sha256: "b".repeat(64), index: null };
  const cuda = { file: "cuda.txt", sha256: "c".repeat(64), index: "https://wheels.example/cu" };
  const platforms = { "linux-x64": { interpreter: archive, locks: { default: plain, cuda } }, "darwin-arm64": { interpreter: archive, locks: { default: plain, cuda: null } } };
  const published = { version: "7", published: true, platforms };

  assert.deepEqual(planOf({ ...published, published: false }, "linux", "x64", true), { kind: "unavailable", reason: "unpublished" });
  assert.deepEqual(planOf(published, "darwin", "x64", false), { kind: "unavailable", reason: "unsupported" });
  assert.deepEqual(planOf(published, "__proto__", "x", false), { kind: "unavailable", reason: "unsupported" });
  assert.deepEqual(planOf(published, "linux", "x64", true), { kind: "build", version: "7", interpreter: archive, lock: cuda });
  assert.deepEqual(planOf(published, "linux", "x64", false), { kind: "build", version: "7", interpreter: archive, lock: plain });
  assert.deepEqual(planOf(published, "darwin", "arm64", true), { kind: "build", version: "7", interpreter: archive, lock: plain });
});

test("a manifest with anything out of place is no manifest", async () => {
  const good = await readManifest();
  const changed = (change: (manifest: Record<string, Record<string, Record<string, Record<string, Record<string, unknown>>>>>) => void): unknown => {
    const copy = structuredClone(good);
    change(copy as Record<string, Record<string, Record<string, Record<string, Record<string, unknown>>>>>);
    return copy;
  };
  const interpreter = (value: Record<string, unknown>) => (manifest: Parameters<Parameters<typeof changed>[0]>[0]): void => {
    Object.assign(manifest["platforms"]?.["win32-x64"]?.["interpreter"] ?? {}, value);
  };
  const cuda = (value: Record<string, unknown>) => (manifest: Parameters<Parameters<typeof changed>[0]>[0]): void => {
    Object.assign(manifest["platforms"]?.["win32-x64"]?.["locks"]?.["cuda"] ?? {}, value);
  };

  assert.ok(parseManifest(good) !== null);
  for (const [what, bad] of [
    ["a version that is a path", { ...(good as object), version: "../1" }],
    ["a version of dots", { ...(good as object), version: ".." }],
    ["no word on publication", { ...(good as object), published: "yes" }],
    ["another schema", { ...(good as object), schema: 2 }],
    ["an archive in a folder", changed(interpreter({ file: "x/python.tar.gz" }))],
    ["an archive above", changed(interpreter({ file: "..%2Fpython.tar.gz" }))],
    ["a short hash", changed(interpreter({ sha256: "abc" }))],
    ["a hash in capitals", changed(interpreter({ sha256: "A".repeat(64) }))],
    ["no size", changed(interpreter({ size: 0 }))],
    ["a size beyond the limit", changed(interpreter({ size: ARCHIVE_SIZE_LIMIT + 1 }))],
    ["an index without https", changed(cuda({ index: "http://download.pytorch.org/whl/cu132" }))],
    ["an index with a password", changed(cuda({ index: "https://user:pass@wheels.example/" }))],
    ["a lock in another folder", changed(cuda({ file: "../default.txt" }))],
    ["nothing", null],
  ] as const) {
    assert.equal(parseManifest(bad), null, what);
  }
});

async function fetched(server: FileServer, dest: string, data: Buffer, change: { sha256?: string; size?: number; signal?: AbortSignal } = {}): Promise<number[]> {
  const told: number[] = [];
  await download({
    url: `${server.url}/python.tar.gz`,
    dest,
    size: change.size ?? data.length,
    sha256: change.sha256 ?? sha256(data),
    signal: change.signal ?? new AbortController().signal,
    onProgress: (received) => told.push(received),
  });
  return told;
}

async function served(data: Buffer): Promise<FileServer> {
  const server = await serveFiles(new Map([["/environment/python.tar.gz", data]]));
  servers.push(server);
  return server;
}

const DATA = Buffer.from(Array.from({ length: 200_000 }, (_byte, index) => (index * 31) % 251));

test("a file is downloaded, checked, and not asked for again once it is there", async () => {
  const server = await served(DATA);
  const dest = join(await place(), "python.tar.gz");

  const told = await fetched(server, dest, DATA);
  await fetched(server, dest, DATA);

  assert.deepEqual(await readFile(dest), DATA);
  assert.equal(told.at(-1), DATA.length);
  assert.deepEqual(server.requests, [["/environment/python.tar.gz", null]]);
  assert.equal(existsSync(`${dest}.part`), false);
});

test("a download that was cut is taken up where it stopped", async () => {
  const server = await served(DATA);
  const dest = join(await place(), "python.tar.gz");
  server.cutAfter = 70_000;

  await assert.rejects(fetched(server, dest, DATA), (error) => error instanceof BuildError && error.reason === "download");
  const kept = (await stat(`${dest}.part`)).size;
  await fetched(server, dest, DATA);

  assert.ok(kept > 0 && kept <= 70_000);
  assert.deepEqual(server.requests[1], ["/environment/python.tar.gz", `bytes=${String(kept)}-`]);
  assert.deepEqual(await readFile(dest), DATA);
});

test("a server that sends the whole file again has the part written over", async () => {
  const server = await served(DATA);
  const dest = join(await place(), "python.tar.gz");
  await writeFile(`${dest}.part`, DATA.subarray(0, 1000));
  server.ranges = false;

  await fetched(server, dest, DATA);

  assert.deepEqual(await readFile(dest), DATA);
});

test("a part that is no beginning of the file is thrown away, by its size or by the hash of the whole", async () => {
  const server = await served(DATA);
  const folder = await place();
  await writeFile(join(folder, "long.part"), Buffer.alloc(DATA.length + 5));
  await writeFile(join(folder, "wrong.part"), Buffer.alloc(1000, 7));

  await fetched(server, join(folder, "long"), DATA);
  await assert.rejects(fetched(server, join(folder, "wrong"), DATA), (error) => error instanceof BuildError && error.reason === "mismatch");
  await fetched(server, join(folder, "wrong"), DATA);

  assert.deepEqual(await readFile(join(folder, "long")), DATA);
  assert.deepEqual(await readFile(join(folder, "wrong")), DATA);
});

test("a file that is not the one expected is refused and nothing of it is kept", async () => {
  const server = await served(DATA);
  const folder = await place();

  await assert.rejects(fetched(server, join(folder, "other"), DATA, { sha256: "0".repeat(64) }), (error) => error instanceof BuildError && error.reason === "mismatch");
  await assert.rejects(fetched(server, join(folder, "longer"), DATA, { size: 1000 }), (error) => error instanceof BuildError && error.reason === "mismatch");
  await assert.rejects(fetched(server, join(folder, "shorter"), DATA, { size: DATA.length + 1 }), (error) => error instanceof BuildError && error.reason === "download");

  assert.deepEqual((await readdir(folder)).sort(), ["shorter.part"]);
});

test("a file the server has not, and an address that is not https, come to nothing", async () => {
  const server = await serveFiles(new Map());
  servers.push(server);
  const dest = join(await place(), "python.tar.gz");
  const options = { dest, size: 10, sha256: "0".repeat(64), signal: new AbortController().signal, onProgress: () => undefined };

  await assert.rejects(fetched(server, dest, DATA), (error) => error instanceof BuildError && error.reason === "download");
  await assert.rejects(download({ ...options, url: "http://example.com/python.tar.gz" }), /https only/);
  await assert.rejects(download({ ...options, url: "file:///etc/passwd" }), /https only/);
  assert.equal(existsSync(dest), false);
});

test("a download that is stopped ends as stopped", async () => {
  const server = await served(DATA);
  const dest = join(await place(), "python.tar.gz");
  const abort = new AbortController();
  abort.abort();

  await assert.rejects(fetched(server, dest, DATA, { signal: abort.signal }), (error) => !(error instanceof BuildError));
  assert.equal(existsSync(dest), false);
});

async function unpacked(entries: readonly TarEntry[] | Buffer, limits = UNPACK_LIMITS): Promise<string> {
  const folder = await place();
  const archive = join(folder, "archive.tar.gz");
  await writeFile(archive, Buffer.isBuffer(entries) ? entries : tarGz(entries));
  await unpack(archive, join(folder, "out"), limits);
  return join(folder, "out");
}

test("an archive is unpacked with its folders, its files, what may be run, and its links", async () => {
  const long = `python/lib/${"deep/".repeat(30)}module.py`;
  const out = await unpacked([
    { name: "./", type: "5" },
    { name: "python/", type: "5" },
    { name: "python/bin/python3.12", data: "#!/bin/sh\n", mode: 0o755 },
    { name: "python/bin/python3", type: "2", link: "python3.12" },
    { name: "python/lib/os.py", data: "x".repeat(1500) },
    { name: "os-again.py", prefix: "python/lib", type: "1", link: "python/lib/os.py" },
    { name: "python/include", type: "2", link: "../python/lib" },
    paxPath(long),
    { name: "shortened", data: "long" },
    { name: "././@LongLink", type: "L", data: `python/lib/${"gnu/".repeat(40)}module.py\0` },
    { name: "shortened", data: "gnu" },
    { name: "pax_global_header", type: "g", data: "52 comment=0123456789012345678901234567890123456789\n" },
    { name: "python/empty", data: "" },
  ]);

  assert.equal((await stat(join(out, "python/bin/python3.12"))).mode & 0o777, 0o755);
  assert.equal((await stat(join(out, "python/lib/os.py"))).mode & 0o777, 0o644);
  assert.equal(await readlink(join(out, "python/bin/python3")), "python3.12");
  assert.equal(await readFile(join(out, "python/bin/python3"), "utf8"), "#!/bin/sh\n");
  assert.equal((await readFile(join(out, "python/lib/os-again.py"), "utf8")).length, 1500);
  assert.equal(await readFile(join(out, long), "utf8"), "long");
  assert.equal(await readFile(join(out, `python/lib/${"gnu/".repeat(40)}module.py`), "utf8"), "gnu");
  assert.equal((await stat(join(out, "python/empty"))).size, 0);
  assert.equal(await realpath(join(out, "python/include")), join(out, "python/lib"));
});

test("an archive that would write or lead outside its folder is refused, and its folder removed", async () => {
  const file = { name: "python/ok.py", data: "ok" };
  const cases: readonly (readonly [string, readonly TarEntry[]])[] = [
    ["an absolute path", [file, { name: "/tmp/belljar-evil", data: "x" }]],
    ["a path above", [file, { name: "../evil", data: "x" }]],
    ["a path above from within", [file, { name: "python/../../evil", data: "x" }]],
    ["a path above by its prefix", [file, { name: "evil", prefix: "..", data: "x" }]],
    ["a path above in an extended header", [file, paxPath("../../evil"), { name: "fine", data: "x" }]],
    ["a path above in a long name", [file, { name: "L", type: "L", data: "../evil\0" }, { name: "fine", data: "x" }]],
    ["a path with a backslash", [file, { name: "python\\..\\..\\evil", data: "x" }]],
    ["a path on a drive", [file, { name: "C:evil", data: "x" }]],
    ["a link to an absolute path", [file, { name: "python/link", type: "2", link: "/etc/passwd" }]],
    ["a link above", [file, { name: "python/link", type: "2", link: "../../outside" }]],
    ["a link that leaves through another", [{ name: "d/", type: "5" }, { name: "d/up", type: "2", link: ".." }, { name: "out", type: "2", link: "d/up/.." }]],
    ["a link where a folder was written", [{ name: "a/x", data: "x" }, { name: "a", type: "2", link: "python" }, file]],
    ["a file under a link", [{ name: "a", type: "2", link: "python" }, { name: "a/x", data: "x" }, file]],
    ["a link under a link", [{ name: "python/", type: "5" }, { name: "a", type: "2", link: "python" }, { name: "a/b", type: "2", link: "ok.py" }, file]],
    ["a hard link to a file outside", [file, { name: "python/hard", type: "1", link: "../../etc/passwd" }]],
    ["a hard link to nothing", [file, { name: "python/hard", type: "1", link: "python/missing" }]],
    ["a device", [file, { name: "python/null", type: "3" }]],
    ["a pipe", [file, { name: "python/pipe", type: "6" }]],
    ["the same file twice", [file, file]],
    ["a damaged header", [file, { name: "python/b.py", data: "x", checksum: "0000001\0" }]],
    ["a size that is no number", [file, { name: "python/b.py", data: "x", sizeText: "zzzzzzzzzzz\0" }]],
  ];
  for (const [what, entries] of cases) {
    const folder = await place();
    await writeFile(join(folder, "archive.tar.gz"), tarGz(entries));

    await assert.rejects(unpack(join(folder, "archive.tar.gz"), join(folder, "out")), (error) => error instanceof BuildError && error.reason === "archive", what);

    assert.deepEqual(await readdir(folder), ["archive.tar.gz"], what);
    assert.equal(existsSync(join(scratch, "evil")), false, what);
    assert.equal(existsSync("/tmp/belljar-evil"), false, what);
  }
});

test("an archive that holds more than its bounds is refused", async () => {
  const many = Array.from({ length: 30 }, (_entry, index) => ({ name: `python/f${String(index)}.py`, data: "x" }));
  const cases: readonly (readonly [string, readonly TarEntry[], Partial<typeof UNPACK_LIMITS>])[] = [
    ["too many entries", many, { maxEntries: 20 }],
    ["a file too large", [{ name: "python/big", data: Buffer.alloc(5000) }], { maxFileBytes: 4000 }],
    ["too much in all", [{ name: "python/a", data: Buffer.alloc(40_000) }, { name: "python/b", data: Buffer.alloc(40_000) }], { maxBytes: 50_000 }],
    ["a file said to be larger than the archive", [{ name: "python/a", data: "x", size: 1_000_000 }], {}],
  ];
  for (const [what, entries, limits] of cases) {
    const folder = await place();
    await writeFile(join(folder, "archive.tar.gz"), tarGz(entries));

    await assert.rejects(
      unpack(join(folder, "archive.tar.gz"), join(folder, "out"), { ...UNPACK_LIMITS, ...limits }),
      (error) => error instanceof BuildError && error.reason === "archive",
      what,
    );
    assert.equal(existsSync(join(folder, "out")), false, what);
  }
});

test("what is no archive, or only the start of one, is refused", async () => {
  const whole = interpreterArchive();
  for (const [what, data] of [
    ["text", Buffer.from("not an archive")],
    ["half an archive", whole.subarray(0, Math.floor(whole.length / 2))],
    ["nothing", Buffer.alloc(0)],
  ] as const) {
    const folder = await place();
    await writeFile(join(folder, "archive.tar.gz"), data);

    await assert.rejects(unpack(join(folder, "archive.tar.gz"), join(folder, "out")), (error) => error instanceof BuildError && error.reason === "archive", what);
    assert.equal(existsSync(join(folder, "out")), false, what);
  }
});

test("nothing is unpacked over a folder that is there", async () => {
  const folder = await place();
  await writeFile(join(folder, "archive.tar.gz"), interpreterArchive());
  await mkdir(join(folder, "out"));
  await writeFile(join(folder, "out", "kept"), "kept");

  await assert.rejects(unpack(join(folder, "archive.tar.gz"), join(folder, "out")));

  assert.deepEqual(await readdir(join(folder, "out")), ["kept"]);
});

test("the archive of an interpreter unpacks to one that can be run", async () => {
  const out = await unpacked(interpreterArchive());

  assert.equal((await lstat(join(out, "python/bin/python3"))).isSymbolicLink(), true);
  assert.equal((await stat(join(out, "python/bin/python3"))).mode & 0o111, 0o111);
  assert.deepEqual(partsUnder("./python/bin/python3"), ["python", "bin", "python3"]);
});
