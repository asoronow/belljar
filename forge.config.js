const { execFileSync, execSync } = require("child_process");
const { join } = require("path");

// The pinned uv of the platform the app is made on, which the app builds its Python environment with.
const TARGET = `${process.platform}-${process.arch}`;
const UV = join("vendor", "uv", TARGET, process.platform === "win32" ? "uv.exe" : "uv");
// The Python archive that uv builds the environment from, so that the first run fetches only packages.
const PYTHON = join("vendor", "python", TARGET, require("./shell/environment.json").platforms[TARGET].interpreter.file);

module.exports = {
	// A build can be sent elsewhere than out/, as when the repository is not to be written to.
	outDir: process.env.BELLJAR_OUT_DIR || "out",
	hooks: {
		// The compiled files of shell/ are not committed, so they are made before every
		// start and every package.
		generateAssets: async () => {
			execSync("npm run compile", { cwd: __dirname, stdio: "inherit" });
		},
		prePackage: async () => {
			for (const script of ["vendor-uv.mjs", "vendor-python.mjs"]) {
				execFileSync(process.execPath, [join(__dirname, "scripts", script)], { cwd: __dirname, stdio: "inherit" });
			}
		},
	},
	// node-pty is the one native module, and it is built against Node-API: the binary npm
	// installed loads in Electron as it is, so nothing is built again against Electron's headers.
	rebuildConfig: { onlyModules: [] },
	packagerConfig: {
		asar: false,
		icon: "assets/icons/icon",
		extraResource: [UV, PYTHON],
		// Each pattern is tried against the path from the app's root, which starts with a
		// slash. They are anchored there: a bare name would also drop every folder of that
		// name further down, python/src among them.
		ignore: [
			/^\/\.[^/]+($|\/)/,
			/^\/py($|\/)/,
			// Of python/ the app runs only the server's source.
			/^\/python\/(?!src($|\/))/,
			/^\/python\/src\/(?!belljar($|\/))/,
			/(^|\/)__pycache__($|\/)/,
			/^\/csv($|\/)/,
			/^\/legacy_atlas\.nrrd$/,
			/^\/scripts($|\/)/,
			/^\/vendor($|\/)/,
			/^\/docs($|\/)/,
			/^\/site($|\/)/,
			/^\/mkdocs\.yml$/,
			/^\/shell\/__tests__($|\/)/,
			/^\/shell\/renderer\/__tests__($|\/)/,
			/^\/shell\/tools($|\/)/,
			/^\/forge\.config\.js$/,
			/^\/package-lock\.json$/,
			/^\/README\.md$/,
			/^\/LICENSE$/,
		],
	},
	makers: [
		{
			name: "@electron-forge/maker-dmg",
			platforms: ["darwin"],
			config: {
				format: "ULFO",
			},
		},
		{
			name: "@electron-forge/maker-zip",
			platforms: ["darwin"],
		},
		{
			// The folder name Squirrel installs under and feeds its updates by; it stays as it is
			// from release to release.
			name: "@electron-forge/maker-squirrel",
			platforms: ["win32"],
			config: {
				name: "belljar",
				setupExe: "BelljarSetup.exe",
				setupIcon: "assets/icons/icon.ico",
				noMsi: true,
			},
		},
		{
			name: "@electron-forge/maker-deb",
			platforms: ["linux"],
		},
	],
};
