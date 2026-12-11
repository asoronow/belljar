// Fetches the `uv` the app builds its Python environment with, for one platform, into
// vendor/uv/<platform>-<arch>/, unless the pinned version is there already. A platform is
// pinned here when shell/environment.json has an environment for it. The release archive is
// checked against the hash pinned here and unpacked with the system's tar, which reads a zip
// on Windows too.
// Usage: node scripts/vendor-uv.mjs [platform] [arch]
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { chmod, copyFile, mkdir, mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const VERSION = "0.13.6";
const RELEASE = `https://github.com/astral-sh/uv/releases/download/${VERSION}`;
const ASSETS = {
  "darwin-arm64": { file: "uv-aarch64-apple-darwin.tar.gz", sha256: "60fbd5c8a1ed681845eea28d9d622fcde03c51e91a43465b64a1e17db1ed3472" },
  "win32-x64": { file: "uv-x86_64-pc-windows-msvc.zip", sha256: "a2a8820d5eea32f08ef467ef3b7f66883a9b076d5737a2fc2fbb5f458d1bb50f" },
  "linux-x64": { file: "uv-x86_64-unknown-linux-gnu.tar.gz", sha256: "f29c3e94ffabd7e6f3ba521dba169a9b7ec12100bf3257087f0f24f6123f3645" },
  "linux-arm64": { file: "uv-aarch64-unknown-linux-gnu.tar.gz", sha256: "229e194255c7958d86d56e8790d969a6f74736592133f0dfd0076f754c642c1d" },
};

const [platform = process.platform, arch = process.arch] = process.argv.slice(2);
const asset = ASSETS[`${platform}-${arch}`];
if (asset === undefined) {
  throw new Error(`No uv is pinned for ${platform}-${arch}`);
}
const binary = platform === "win32" ? "uv.exe" : "uv";
const target = join(import.meta.dirname, "..", "vendor", "uv", `${platform}-${arch}`);
const stamp = join(target, "VERSION");

const kept = await readFile(stamp, "utf8").catch(() => null);
if (kept !== VERSION) {
  const response = await fetch(`${RELEASE}/${asset.file}`);
  if (!response.ok) {
    throw new Error(`${asset.file} could not be fetched: ${response.status}`);
  }
  const archive = Buffer.from(await response.arrayBuffer());
  if (createHash("sha256").update(archive).digest("hex") !== asset.sha256) {
    throw new Error(`${asset.file} is not the file that is pinned`);
  }
  const work = await mkdtemp(join(tmpdir(), "belljar-uv-"));
  try {
    await writeFile(join(work, asset.file), archive);
    await mkdir(join(work, "out"));
    // Named in full on Windows, where a tar earlier on the path may be one that reads no zip.
    const tar = process.platform === "win32" ? join(process.env.SystemRoot ?? "C:\\Windows", "System32", "tar.exe") : "tar";
    execFileSync(tar, ["-xf", join(work, asset.file), "-C", join(work, "out")]);
    const found = (await readdir(join(work, "out"), { recursive: true })).find((entry) => entry === binary || entry.endsWith(`/${binary}`) || entry.endsWith(`\\${binary}`));
    if (found === undefined) {
      throw new Error(`${asset.file} holds no ${binary}`);
    }
    await rm(target, { recursive: true, force: true });
    await mkdir(target, { recursive: true });
    await copyFile(join(work, "out", found), join(target, binary));
    await chmod(join(target, binary), 0o755);
    await writeFile(stamp, VERSION);
  } finally {
    await rm(work, { recursive: true, force: true });
  }
}
console.log(`uv ${VERSION} for ${platform}-${arch} is in ${target}`);
