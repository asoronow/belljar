import { usesShell } from "./launch";

const { app } = require("electron");

// A development run with BELLJAR_SHELL=1 gets the one-window shell; anything else runs
// the pages of main.js. The choice is made here, before either is loaded, because both
// set themselves up against the app as soon as they are.
if (usesShell(process.env, app.isPackaged)) {
  const shell: { startShell(): void } = require("./shell/main/index.mjs");
  shell.startShell();
} else {
  require("./main.js");
}
