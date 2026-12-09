require("dotenv").config();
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
		ignore: [
			"src",
			"__tests__",
			"tsconfig.json",
			"yarn.lock",
			".env",
			"README.md",
			"LICENSE",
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
