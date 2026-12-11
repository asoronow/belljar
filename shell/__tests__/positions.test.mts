// The positions of the sections: what the screen makes of an edit, and the way of a save
// through the bridge to the stand-in server.
import assert from "node:assert/strict";
import { mkdtemp, readFile, realpath, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, afterEach, test } from "node:test";

import { isRecord } from "../api.mjs";
import { createBridge, type Bridge } from "../main/bridge.mjs";
import { RpcClient } from "../main/rpc-client.mjs";
import {
  acceptParams,
  acceptedText,
  allAccepted,
  hasEstimates,
  isDirty,
  keyMove,
  nextUnaccepted,
  parsePositions,
  positionMark,
  positionsFolderOfHash,
  positionsHash,
  regionTag,
  sliceParams,
  withAngle,
  withAp,
  withLinked,
  withRegion,
  type Positions,
} from "../renderer/positions-model.mjs";
import { parseStatus } from "../renderer/projects-model.mjs";
import { isSuperseded } from "../renderer/section-model.mjs";
import { invoke, targets } from "./bridge-targets.mjs";

const FAKE_SERVER = join(import.meta.dirname, "fake-server.mjs");
const FIXTURE = join(import.meta.dirname, "fixtures", "project-contract.json");

function row(section: string, ap: number, more: Record<string, unknown> = {}): Record<string, unknown> {
  return { section, ap, angle_x: 2, angle_y: -1.5, angles_linked: true, region: "A", hemisphere: "W", tilt_model: "rotation", source: "estimated", ...more };
}

function three(): Positions {
  const read = parsePositions({ sections: [row("s1", 400), row("s2", 450), row("s3", 500)], ap_range: [1, 1319], angle_range: [-30, 30] });
  assert.ok(read !== null);
  return read;
}

test("the answers of the real server are read as positions", async () => {
  const answers: unknown = JSON.parse(await readFile(FIXTURE, "utf8"));
  assert.ok(isRecord(answers));

  const got = parsePositions(answers["review.positions.get"]);
  const set = parsePositions(answers["review.positions.set"]);

  assert.deepEqual(got?.sections.map((position) => [position.section, position.ap, position.linked, position.edited]), [
    ["s1", 400, true, false],
    ["s2", 450, true, false],
    ["s3", 500, true, false],
  ]);
  assert.deepEqual([got?.apRange, got?.angleRange], [[1, 1319], [-30, 30]]);
  assert.deepEqual(set?.sections[1], { section: "s2", ap: 460, angleX: 2, angleY: -1.5, linked: false, region: "C", hemisphere: "W", tiltModel: "rotation", edited: true, accepted: true });
  const status = parseStatus(answers["project.status"]);
  assert.ok(status !== null);
  assert.equal(hasEstimates(status), false);
});

test("an answer with anything out of place is no positions", () => {
  const good = { sections: [row("s1", 400)], ap_range: [1, 1319], angle_range: [-30, 30] };

  assert.ok(parsePositions(good) !== null);
  for (const bad of [null, {}, { ...good, ap_range: [5, 5] }, { ...good, angle_range: null }, { ...good, sections: [row("s1", Number.NaN)] }, { ...good, sections: [row("", 400)] }, { ...good, sections: ["s1"] }]) {
    assert.equal(parsePositions(bad), null);
  }
});

test("a position moves one section and stays within the brain", () => {
  const moved = withAp(three(), 1, 470);

  assert.deepEqual(moved.sections.map((position) => position.ap), [400, 470, 500]);
  assert.equal(withAp(three(), 0, -50).sections[0]?.ap, 1);
  assert.equal(withAp(three(), 0, 5000).sections[0]?.ap, 1319);
});

test("an angle is that of every section that shares it, and of one section that keeps its own", () => {
  const shared = withAngle(three(), 0, "angleX", 4);
  assert.deepEqual(shared.sections.map((position) => position.angleX), [4, 4, 4]);
  assert.deepEqual(shared.sections.map((position) => position.angleY), [-1.5, -1.5, -1.5]);

  const own = withAngle(withLinked(three(), 1, false), 1, "angleY", 40);
  assert.deepEqual(own.sections.map((position) => [position.angleY, position.linked]), [
    [-1.5, true],
    [30, false],
    [-1.5, true],
  ]);
  const others = withAngle(own, 0, "angleY", 3);
  assert.deepEqual(others.sections.map((position) => position.angleY), [3, 30, 3]);
  const back = withLinked(others, 1, true);
  assert.deepEqual(back.sections[1], { ...others.sections[0], section: "s2", ap: 450 });
});

test("the region of a section is an edit to save, sent with its position and with the slice asked for", () => {
  const saved = three();
  const now = withRegion(saved, 1, "NC");

  assert.equal(isDirty(saved, now), true);
  assert.equal(positionMark(saved, now, 1).word, "UNSAVED");
  assert.deepEqual(acceptParams("/data/brain", saved, now, 0)["sections"], [
    { section: "s1", ap: 400, angle_x: 2, angle_y: -1.5, angles_linked: true, region: "A" },
    { section: "s2", ap: 450, angle_x: 2, angle_y: -1.5, angles_linked: true, region: "NC" },
  ]);
  const second = now.sections[1];
  assert.ok(second !== undefined);
  assert.equal(sliceParams(second)["region"], "NC");
  assert.deepEqual(["A", "C", "NC"].map(regionTag), [null, "CORTEX", "NO CORTEX"]);
});

test("a section that was changed is marked until it is saved, and an edited one after", () => {
  const saved = three();
  const now = withAp(saved, 1, 470);

  assert.equal(isDirty(saved, saved), false);
  assert.equal(isDirty(saved, now), true);
  assert.equal(isDirty(saved, withAp(now, 1, 450)), false);
  assert.deepEqual([0, 1].map((index) => positionMark(saved, now, index).word), ["ESTIMATED", "UNSAVED"]);
  const edited = parsePositions({ sections: [row("s1", 400, { source: "edited" })], ap_range: [1, 1319], angle_range: [-30, 30] });
  assert.ok(edited !== null);
  assert.deepEqual(positionMark(edited, edited, 0), { tone: "good", icon: "check", word: "EDITED" });
});

test("Space on a section that is not accepted accepts it as estimated and shows the next that is not", () => {
  const saved = three();
  const accepted = (stems: readonly string[]): Positions => {
    const read = parsePositions({
      sections: [400, 450, 500].map((ap, index) => row(`s${String(index + 1)}`, ap, { accepted: stems.includes(`s${String(index + 1)}`) })),
      ap_range: [1, 1319],
      angle_range: [-30, 30],
    });
    assert.ok(read !== null);
    return read;
  };

  assert.deepEqual(keyMove(" "), { accept: true });
  assert.deepEqual(acceptParams("/data/brain", saved, saved, 0)["sections"], [{ section: "s1", ap: 400, angle_x: 2, angle_y: -1.5, angles_linked: true, region: "A" }]);
  const after = accepted(["s1", "s2"]);
  assert.equal(nextUnaccepted(after, 0), 2);
  assert.equal(positionMark(after, after, 0).word, "ACCEPTED");
  assert.deepEqual([acceptedText(after), allAccepted(after)], ["2 / 3 accepted", false]);
  const all = accepted(["s1", "s2", "s3"]);
  assert.deepEqual([nextUnaccepted(all, 2), acceptedText(all), allAccepted(all)], [2, "3 / 3 accepted", true]);
});

test("the params of an accept and of a slice are those the server takes, and the bridge passes them on", async () => {
  const saved = three();
  const now = withLinked(withAp(saved, 0, 410.5), 2, false);
  const server = targets();
  const folder = "/data/brain";
  const save = acceptParams(folder, saved, now, null);
  const first = now.sections[0];
  assert.ok(first !== undefined);

  assert.deepEqual(save["sections"], [
    { section: "s1", ap: 410.5, angle_x: 2, angle_y: -1.5, angles_linked: true, region: "A" },
    { section: "s2", ap: 450, angle_x: 2, angle_y: -1.5, angles_linked: true, region: "A" },
    { section: "s3", ap: 500, angle_x: 2, angle_y: -1.5, angles_linked: false, region: "A" },
  ]);
  assert.deepEqual(acceptParams(folder, saved, now, 1)["sections"], save["sections"], "what was changed is saved with the section that is accepted");
  assert.deepEqual(sliceParams(first), { ap: 410.5, angle_x: 2, angle_y: -1.5, max_size: 512, region: "A", hemisphere: "W", tilt_model: "rotation" });
  assert.equal((await invoke(server, "view.atlas_slice", sliceParams(first))).ok, true);
  assert.deepEqual((await invoke(server, "review.positions.set", save)).ok, false, "a folder the window was not given");
  for (const bad of [
    { folder, sections: "all" },
    { folder, sections: [{ section: "../s1", ap: 1, angle_x: 0, angle_y: 0, angles_linked: true, region: "A" }] },
    { folder, sections: [{ section: "s1", ap: "1", angle_x: 0, angle_y: 0, angles_linked: true, region: "A" }] },
    { folder, sections: [{ section: "s1", ap: 1, angle_x: 0, angle_y: 0, angles_linked: true, region: "A", source: "edited" }] },
    { folder, sections: [{ section: "s1", ap: 1, angle_x: 0, angle_y: 0, angles_linked: true, region: "cortex" }] },
    { folder, sections: [{ section: "s1", ap: 1, angle_x: 0, angle_y: 0, region: "A" }] },
    { folder: "relative", sections: [] },
  ]) {
    const outcome = await invoke(server, "review.positions.set", bad);
    assert.equal(!outcome.ok && outcome.error.kind, "refused");
  }
  assert.deepEqual(server.calls.map(([method]) => method), ["view.atlas_slice"]);
});

test("a hash names the project whose positions are shown, and the arrow keys move", () => {
  assert.equal(positionsHash("/data/brain 6"), "#positions/%2Fdata%2Fbrain%206");
  assert.equal(positionsFolderOfHash(positionsHash("/data/brain 6")), "/data/brain 6");
  assert.equal(positionsFolderOfHash("#positions/"), null);
  assert.equal(positionsFolderOfHash("#project/%2Fdata"), null);
  assert.equal(positionsFolderOfHash("#positions/%E0%A4%A"), null);
  assert.deepEqual(["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "a"].map(keyMove), [{ section: -1 }, { section: 1 }, { ap: 1 }, { ap: -1 }, null]);
});

const started: RpcClient[] = [];
const scratch: string[] = [];

afterEach(async () => {
  for (const made of started.splice(0)) {
    made.killNow();
    await made.stop();
  }
});

after(async () => {
  for (const folder of scratch) {
    await rm(folder, { recursive: true, force: true });
  }
});

async function shell(env: Record<string, string>): Promise<{ bridge: Bridge; folder: string }> {
  const folder = await realpath(await mkdtemp(join(tmpdir(), "belljar-positions-")));
  scratch.push(folder);
  const client = new RpcClient({ command: process.execPath, args: [FAKE_SERVER], env: { ...process.env, FAKE_SERVER_PROJECT_DIR: folder, ...env } });
  started.push(client);
  const bridge = createBridge({
    request: (method, params, options) => client.request(method, params, options),
    cancel: (id) => client.call("cancel", { id }, { timeoutMs: 5_000 }),
    restartServer: () => undefined,
    chooseFolder: () => Promise.resolve(null),
    readTileMeta: () => Promise.resolve({ tiles: "none" }),
  });
  client.start();
  assert.equal((await bridge("projects.recent", undefined)).ok, true);
  return { bridge, folder };
}

test("positions are read, corrected and saved through the server, and a slice asked for twice is answered once", async () => {
  const { bridge, folder } = await shell({ FAKE_SERVER_ESTIMATED: "1", FAKE_SERVER_SLICE_MS: "150" });
  const status = await bridge("project.status", { folder });
  const parsed = status.ok ? parseStatus(status.result) : null;
  assert.equal(parsed !== null && hasEstimates(parsed), true);

  const got = await bridge("review.positions.get", { folder });
  const saved = got.ok ? parsePositions(got.result) : null;
  assert.ok(saved !== null);
  assert.equal(saved.sections.length, 6);
  const now = withAp(saved, 2, 512);
  const first = now.sections[2];
  assert.ok(first !== undefined);

  const [older, newer] = await Promise.all([bridge("view.atlas_slice", sliceParams(first)), bridge("view.atlas_slice", { ...sliceParams(first), ap: 513 })]);
  assert.equal(isSuperseded(older) || older.ok, true);
  assert.equal(newer.ok && isRecord(newer.result) && typeof newer.result["reference_png"], "string");

  const set = await bridge("review.positions.set", acceptParams(folder, saved, now, 2));
  const after = set.ok ? parsePositions(set.result) : null;
  assert.ok(after !== null);
  assert.deepEqual(after.sections.map((position) => position.edited), [false, false, true, false, false, false]);
  assert.deepEqual(after.sections.map((position) => position.accepted), [false, false, true, false, false, false]);
  assert.equal(after.sections[2]?.ap, 512);
  assert.equal(isDirty(after, now), false);
});

test("a project without estimates has no positions", async () => {
  const { bridge, folder } = await shell({});

  const got = await bridge("review.positions.get", { folder });

  assert.equal(!got.ok && got.error.code, -32602);
  assert.match(got.ok ? "" : got.error.message, /have not been estimated/);
});
