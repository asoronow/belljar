"use strict";
Object.defineProperty(exports, "__esModule", { value: true });
const launch_1 = require("./launch");
const { app } = require("electron");
// A development run with BELLJAR_SHELL=1 gets the one-window shell; anything else runs
// the pages of main.js. The choice is made here, before either is loaded, because both
// set themselves up against the app as soon as they are.
if ((0, launch_1.usesShell)(process.env, app.isPackaged)) {
    const shell = require("./shell/main/index.mjs");
    shell.startShell();
}
else {
    require("./main.js");
}
