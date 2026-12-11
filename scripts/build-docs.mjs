// Builds the documentation site into site/: TypeDoc writes the TypeScript reference into the
// docs tree, then mkdocs builds everything and fails on any warning.
//
// The Python that has the `docs` extra of python/pyproject.toml is `python` on the PATH, or
// the one BELLJAR_DOCS_PYTHON names.

import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = dirname(dirname(fileURLToPath(import.meta.url)));
const typedocDir = join(root, "scripts", "typedoc");
const npm = process.platform === "win32" ? "npm.cmd" : "npm";

function run(command, args, options = {}) {
	const result = spawnSync(command, args, { cwd: root, stdio: "inherit", ...options });
	if (result.status !== 0) {
		process.exit(result.status ?? 1);
	}
}

// TypeDoc reads the app with a TypeScript of its own, since it has no release that runs on the
// compiler the app is built with; both are pinned by the lockfile beside them.
if (!existsSync(join(typedocDir, "node_modules", "typedoc"))) {
	run(npm, ["ci", "--ignore-scripts"], { cwd: typedocDir, shell: process.platform === "win32" });
}
run(process.execPath, [
	join(typedocDir, "node_modules", "typedoc", "bin", "typedoc"),
	"--options",
	join(root, "shell", "typedoc.json"),
]);
run(process.env.BELLJAR_DOCS_PYTHON ?? "python", ["-m", "mkdocs", "build", "--strict"]);
