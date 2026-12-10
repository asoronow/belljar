import assert from "node:assert/strict";
import { test } from "node:test";

import { newerIn, RELEASES_URL } from "../main/updates.mjs";
import { feedFiles, uploadCommands } from "../tools/release.mjs";

test("a macOS release is its disk image under a versioned name and the latest.json the app follows to it", () => {
  const files = feedFiles("darwin", "arm64", "12.1.0", ["/out/make/Belljar.dmg", "/out/make/zip/darwin/arm64/Belljar-darwin-arm64-12.1.0.zip"]);

  assert.deepEqual(
    files.map((file) => [file.from, file.name, file.feed]),
    [
      ["/out/make/Belljar.dmg", "Belljar-12.1.0-arm64.dmg", false],
      [null, "latest.json", true],
    ],
  );
  const folder = `${RELEASES_URL}/darwin-arm64`;
  assert.deepEqual(newerIn(JSON.parse(files[1]?.content ?? ""), "12.0.0", folder), {
    version: "12.1.0",
    url: `${folder}/Belljar-12.1.0-arm64.dmg`,
  });
  assert.throws(() => feedFiles("darwin", "arm64", "12.1.0", []), /Expected one \.dmg/);
});

test("a Windows release is the feed Squirrel wrote, uploaded with RELEASES last and uncached", () => {
  const made = ["/o/squirrel.windows/x64/RELEASES", "/o/squirrel.windows/x64/belljar-12.1.0-full.nupkg", "/o/squirrel.windows/x64/BelljarSetup.exe"];
  const files = feedFiles("win32", "x64", "12.1.0", made);

  assert.deepEqual(
    files.map((file) => file.name),
    ["belljar-12.1.0-full.nupkg", "BelljarSetup.exe", "RELEASES"],
  );
  const commands = uploadCommands("win32-x64", "/o/release/win32-x64", files);
  assert.equal(commands.length, 3);
  assert.equal(
    commands.at(-1),
    'gcloud storage cp --cache-control=no-store "/o/release/win32-x64/RELEASES" gs://belljar_updates/releases/win32-x64/RELEASES',
  );
});
