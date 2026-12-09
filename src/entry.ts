// BELLJAR_SHELL=1 runs the one-window shell; anything else runs the pages of main.js.
// The choice is made here, before either is loaded, because both set themselves up
// against the app as soon as they are.
if (process.env.BELLJAR_SHELL === "1") {
  const shell: { startShell(): void } = require("./shell/main/index.mjs");
  shell.startShell();
} else {
  require("./main.js");
}
