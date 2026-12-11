/**
 * Write the command line reference the console of the window shows,
 * `shell/cli-reference.json`, from the argument parser of `belljar`:
 * `npm run reference:cli`. The page of the documentation site is written
 * from the same reading of the parser.
 *
 * The interpreter is the one `BELLJAR_PYTHON` names, or else a `python3` or
 * `python` on the path that can import the package.
 */
import { spawnSync } from "node:child_process";
import { writeFile } from "node:fs/promises";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

import { serverEnv } from "../main/server-command.mjs";
import { APP_ROOT, fixturePython } from "./fixture.mjs";

/** The reference as it is kept in the repository. */
export const CLI_REFERENCE = join(APP_ROOT, "shell", "cli-reference.json");

/**
 * The text of the reference as the parser of this checkout gives it.
 *
 * @throws When there is no interpreter, or the script fails.
 */
export function cliReferenceText(env: NodeJS.ProcessEnv = process.env): string {
  const python = fixturePython(env);
  const ran = spawnSync(python, [join(APP_ROOT, "python", "scripts", "cli_reference.py")], { env: serverEnv(env, APP_ROOT), encoding: "utf8" });
  if (ran.status !== 0) {
    throw new Error(`${python} could not write the command line reference: ${ran.error?.message ?? ran.stderr}`);
  }
  return ran.stdout;
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  await writeFile(CLI_REFERENCE, cliReferenceText());
}
