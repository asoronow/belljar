const { execFileSync, execSync } = require("child_process");
const { join } = require("path");

// The uv of the platform the app is made on, which the packaged app builds its Python environment with.
const UV = join("vendor", "uv", `${process.platform}-${process.arch}`, process.platform === "win32" ? "uv.exe" : "uv");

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
			execFileSync(process.execPath, [join(__dirname, "scripts", "vendor-uv.mjs")], { cwd: __dirname, stdio: "inherit" });
		},
	},
	packagerConfig: {
		asar: false,
		icon: "assets/icons/icon",
		extraResource: [UV],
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
			/^\/shell\/__tests__($|\/)/,
			/^\/shell\/tools($|\/)/,
			/^\/forge\.config\.js$/,
			/^\/package-lock\.json$/,
			/^\/yarn\.lock$/,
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
