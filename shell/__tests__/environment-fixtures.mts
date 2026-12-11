// What the tests of the environment build from: scripts that stand in for `uv` and for the
// interpreter it sets up, and a manifest that names them.
import { createHash } from "node:crypto";

import type { Manifest } from "../main/environment/manifest.mjs";

/**
 * A script in place of `uv`. It writes the arguments of each call to the file
 * FAKE_UV_LOG names. For `venv` it puts the script FAKE_PYTHON names in the
 * environment as its interpreter, or fails with FAKE_UV_VENV=fails. For
 * `pip sync` it fails with FAKE_UV_SYNC=fails, and waits FAKE_UV_SYNC_WAIT
 * seconds when that is set.
 */
export const FAKE_UV = `#!/bin/sh
printf '%s\\n' "$*" >> "\${FAKE_UV_LOG:-/dev/null}"
case "$1" in
  venv)
    if [ "$FAKE_UV_VENV" = "fails" ]; then echo "error: Failed to download the interpreter" >&2; exit 2; fi
    mkdir -p "$2/bin" && cp "$FAKE_PYTHON" "$2/bin/python3"
    ;;
  pip)
    if [ "$FAKE_UV_SYNC" = "fails" ]; then echo "error: No matching distribution found for torch==9" >&2; exit 1; fi
    if [ -n "$FAKE_UV_SYNC_WAIT" ]; then sleep "$FAKE_UV_SYNC_WAIT"; fi
    ;;
esac
`;

/**
 * A script in place of the interpreter `uv` would install: it runs the
 * interpreter REAL_PYTHON names with its arguments, so the server it starts
 * is the real one, or with FAKE_PYTHON_BROKEN=1 ends at once as an
 * interpreter without the package does.
 */
export const FAKE_PYTHON = `#!/bin/sh
if [ "$FAKE_PYTHON_BROKEN" = "1" ]; then echo "ModuleNotFoundError" >&2; exit 3; fi
exec "$REAL_PYTHON" "$@"
`;

/** The SHA-256 of some data, in hex as a manifest writes it. */
export function sha256(data: Buffer | string): string {
  return createHash("sha256").update(data).digest("hex");
}

/** The text of the list of packages the manifest of {@link manifestOf} names. */
export const LOCK_TEXT = "numpy==1.26.4 --hash=sha256:0000\n";
/** The file name of the interpreter archive the manifest of {@link manifestOf} names. */
export const ARCHIVE_FILE = "cpython-3.12.16+20261208-x86_64-unknown-linux-gnu-install_only.tar.gz";

/** A manifest for linux-x64 alone, with a CUDA list of packages only when asked for. */
export function manifestOf(change: { version?: string; published?: boolean; cuda?: boolean } = {}): Manifest {
  const lock = { file: "default.txt", sha256: sha256(LOCK_TEXT), index: null };
  return {
    version: change.version ?? "1",
    published: change.published ?? true,
    platforms: {
      "linux-x64": {
        interpreter: { file: ARCHIVE_FILE, sha256: "a".repeat(64) },
        locks: { default: lock, cuda: change.cuda === true ? { ...lock, index: "https://wheels.example/cu" } : null },
      },
    },
  };
}
