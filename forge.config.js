const { execSync } = require("child_process");

module.exports = {
	hooks: {
		// The compiled files of shell/ are not committed, so they are made before every
		// start and every package.
		generateAssets: async () => {
			execSync("npm run compile:shell", { cwd: __dirname, stdio: "inherit" });
		},
	},
	packagerConfig: {
		osxSign: {},
		asar: false,
		icon: "assets/icons/icon",
		// Each pattern is tried against the path from the app's root, which starts with a
		// slash. They are anchored there: a bare name would also drop every folder of that
		// name further down, python/src among them.
		ignore: [
			/^\/src($|\/)/,
			/^\/\.[^/]+($|\/)/,
			/^\/py($|\/)/,
			// Of python/ the app runs only the server's source.
			/^\/python\/(?!src($|\/))/,
			/^\/python\/src\/(?!belljar($|\/))/,
			/(^|\/)__pycache__($|\/)/,
			/^\/csv($|\/)/,
			/^\/legacy_atlas\.nrrd$/,
			/^\/scripts($|\/)/,
			/^\/docs($|\/)/,
			/^\/shell\/__tests__($|\/)/,
			/^\/shell\/tools($|\/)/,
			/^\/tsconfig\.json$/,
			/^\/forge\.config\.js$/,
			/^\/package-lock\.json$/,
			/^\/yarn\.lock$/,
			/^\/README\.md$/,
			/^\/LICENSE$/,
		],
	},
	makers: [
		{
			name: "@electron-forge/maker-zip",
			platforms: ["win32"],
		},
		{
			name: "@electron-forge/maker-dmg",
			config: {
				format: "ULFO",
			},
		},
		{
			name: "@electron-forge/maker-deb",
		},
	],
};
