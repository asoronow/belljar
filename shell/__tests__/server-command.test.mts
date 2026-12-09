import assert from "node:assert/strict";
import { delimiter, join } from "node:path";
import { test } from "node:test";

import { environmentPython, serverCommand, type ServerCommandInput } from "../main/server-command.mjs";

const HOME = join("/", "home", "someone");
const APP = join("/", "opt", "belljar");

function input(env: NodeJS.ProcessEnv, changes: Partial<ServerCommandInput> = {}): ServerCommandInput {
  return { platform: "linux", homeDir: HOME, appRoot: APP, env, allowOverrides: true, ...changes };
}

test("the server is the belljar.server module run by the interpreter of the app's environment", () => {
  const command = serverCommand(input({}));

  assert.equal(command.command, join(HOME, ".belljar", "benv", "bin", "python3"));
  assert.deepEqual(command.args, ["-m", "belljar.server"]);
});

test("the interpreter of the environment is where each platform keeps it", () => {
  assert.equal(environmentPython("darwin", HOME), join(HOME, ".belljar", "benv", "bin", "python3"));
  assert.equal(environmentPython("win32", HOME), join(HOME, ".belljar", "benv", "Scripts", "python.exe"));
});

test("the package of the checkout goes first on the path of the interpreter", () => {
  const packageDir = join(APP, "python", "src");

  assert.equal(serverCommand(input({})).env["PYTHONPATH"], packageDir);
  assert.equal(serverCommand(input({ PYTHONPATH: "" })).env["PYTHONPATH"], packageDir);
  assert.equal(
    serverCommand(input({ PYTHONPATH: "/elsewhere" })).env["PYTHONPATH"],
    `${packageDir}${delimiter}/elsewhere`,
  );
});

test("the environment of the app is passed on, with the streams of python in utf-8 and unbuffered", () => {
  const env = serverCommand(input({ PATH: "/usr/bin", LANG: "C" })).env;

  assert.equal(env["PATH"], "/usr/bin");
  assert.equal(env["LANG"], "C");
  assert.equal(env["PYTHONUTF8"], "1");
  assert.equal(env["PYTHONUNBUFFERED"], "1");
});

test("BELLJAR_PYTHON names another interpreter", () => {
  const command = serverCommand(input({ BELLJAR_PYTHON: "/venv/bin/python" }));

  assert.equal(command.command, "/venv/bin/python");
  assert.deepEqual(command.args, ["-m", "belljar.server"]);
});

test("BELLJAR_SERVER_COMMAND replaces the whole command", () => {
  const command = serverCommand(
    input({ BELLJAR_SERVER_COMMAND: '["/usr/bin/node", "fake.mjs", "--flag"]', BELLJAR_PYTHON: "/venv/bin/python" }),
  );

  assert.equal(command.command, "/usr/bin/node");
  assert.deepEqual(command.args, ["fake.mjs", "--flag"]);
});

for (const value of ["", "node fake.mjs", "[]", '["node", 3]', '{"command": "node"}']) {
  test(`BELLJAR_SERVER_COMMAND ${JSON.stringify(value)} is not a command and is passed over`, () => {
    const command = serverCommand(input({ BELLJAR_SERVER_COMMAND: value }));

    assert.equal(command.command, environmentPython("linux", HOME));
  });
}

test("a packaged app takes neither override", () => {
  const command = serverCommand(
    input(
      { BELLJAR_SERVER_COMMAND: '["/usr/bin/node", "fake.mjs"]', BELLJAR_PYTHON: "/venv/bin/python" },
      { allowOverrides: false },
    ),
  );

  assert.equal(command.command, environmentPython("linux", HOME));
  assert.deepEqual(command.args, ["-m", "belljar.server"]);
});
