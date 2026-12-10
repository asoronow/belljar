import assert from "node:assert/strict";
import { test } from "node:test";

import { createBridge } from "../main/bridge.mjs";
import { RpcError, ServerGoneError } from "../main/rpc-client.mjs";
import { bridgeWithChosen, heldJob, invoke, invokeChosen, targets } from "./bridge-targets.mjs";

const CREATE = { folder: "/data/brain", images: "/data/raw" };

for (const method of ["projects.forget", "project.open", "project.status"]) {
  test(`${method} passes on an absolute folder`, async () => {
    const server = targets();

    assert.equal((await invokeChosen(server, method, { folder: "/data/brain 1" })).ok, true);

    assert.deepEqual(server.calls, [[method, { folder: "/data/brain 1" }]]);
  });

  for (const params of [undefined, {}, { folder: "brain" }, { folder: "./brain" }, { folder: 3 }, { folder: "/a", depth: 2 }]) {
    test(`${method} refuses ${JSON.stringify(params)}`, async () => {
      const server = targets();

      const outcome = await invokeChosen(server, method, params);

      assert.equal(outcome.ok ? null : outcome.error.code, -32602);
      assert.deepEqual(server.calls, []);
    });
  }
}

for (const method of ["project.status", "project.open"]) {
  test(`${method} passes on whether the sections are wanted, when that is said`, async () => {
    const server = targets();

    await invokeChosen(server, method, { folder: "/data/brain", sections: false });
    const refused = await invokeChosen(server, method, { folder: "/data/brain", sections: "yes" });

    assert.deepEqual(server.calls, [[method, { folder: "/data/brain", sections: false }]]);
    assert.equal(refused.ok, false);
  });
}

test("project.create passes on the folders, the name and the settings", async () => {
  const server = targets();
  const params = {
    ...CREATE,
    name: "Brain 6",
    settings: { pixel_size_um: 0.65, age: "p7_10", image_type: "fluorescence", hemispheres: "left" },
  };

  assert.equal((await invokeChosen(server, "project.create", params)).ok, true);

  assert.deepEqual(server.calls, [["project.create", params]]);
});

test("project.create takes a pixel size that is not set", async () => {
  const outcome = await invokeChosen(targets(), "project.create", { ...CREATE, settings: { pixel_size_um: null } });

  assert.equal(outcome.ok, true);
});

const REFUSED_CREATIONS: readonly (readonly [string, unknown])[] = [
  ["a folder that is not absolute", { ...CREATE, folder: "brain" }],
  ["images that are not absolute", { ...CREATE, images: "raw" }],
  ["images listed one by one", { ...CREATE, images: ["/data/raw/a.tif"] }],
  ["no images", { folder: "/data/brain" }],
  ["a name that is empty", { ...CREATE, name: " " }],
  ["a name that is no text", { ...CREATE, name: 6 }],
  ["settings that are no object", { ...CREATE, settings: [] }],
  ["a setting it does not know", { ...CREATE, settings: { atlas: "x" } }],
  ["a pixel size of 0", { ...CREATE, settings: { pixel_size_um: 0 } }],
  ["a pixel size below 0", { ...CREATE, settings: { pixel_size_um: -1 } }],
  ["a pixel size that is text", { ...CREATE, settings: { pixel_size_um: "0.65" } }],
  ["a pixel size without end", { ...CREATE, settings: { pixel_size_um: Infinity } }],
  ["an age it does not know", { ...CREATE, settings: { age: "p1" } }],
  ["an image type it does not know", { ...CREATE, settings: { image_type: "nissl" } }],
  ["hemispheres it does not know", { ...CREATE, settings: { hemispheres: "both" } }],
  ["a param it does not know", { ...CREATE, overwrite: true }],
];

for (const [why, params] of REFUSED_CREATIONS) {
  test(`project.create refuses ${why}`, async () => {
    const server = targets();

    const outcome = await invokeChosen(server, "project.create", params);

    assert.equal(outcome.ok ? null : outcome.error.code, -32602);
    assert.deepEqual(server.calls, []);
  });
}

const IMPORT = { folder: "/data/brain", sources: { images: "/data/raw", alignment: "/data/old/align" } };
const IMPORT_FOLDERS = ["/data/brain", "/data/raw", "/data/old/align"];

test("project.import_legacy passes on the folders chosen in this window, the name and the settings", async () => {
  const server = targets();
  const params = { ...IMPORT, name: "Brain 6", settings: { hemispheres: "right" } };

  const outcome = await (await bridgeWithChosen(server, IMPORT_FOLDERS))("project.import_legacy", params);

  assert.equal(outcome.ok, true);
  assert.deepEqual(server.calls, [["project.import_legacy", params]]);
});

const REFUSED_IMPORTS: readonly (readonly [string, unknown])[] = [
  ["no sources", { folder: "/data/brain" }],
  ["sources without images", { ...IMPORT, sources: { alignment: "/data/old/align" } }],
  ["a source that is not absolute", { ...IMPORT, sources: { images: "/data/raw", max: "max" } }],
  ["a source it does not know", { ...IMPORT, sources: { images: "/data/raw", masks: "/data/old/align" } }],
  ["a source that was not chosen in this window", { ...IMPORT, sources: { images: "/data/raw", counts: "/etc" } }],
  ["a setting it does not know", { ...IMPORT, settings: { atlas: "x" } }],
  ["a param it does not know", { ...IMPORT, overwrite: true }],
];

for (const [why, params] of REFUSED_IMPORTS) {
  test(`project.import_legacy refuses ${why}`, async () => {
    const server = targets();

    const outcome = await (await bridgeWithChosen(server, IMPORT_FOLDERS))("project.import_legacy", params);

    assert.equal(outcome.ok ? null : outcome.error.code, -32602);
    assert.deepEqual(server.calls, []);
  });
}

test("a refusal of the server is passed on in its own words", async () => {
  const server = targets(() => Promise.reject(new RpcError(-32602, "/data/brain already holds a project", undefined)));

  assert.deepEqual(await invokeChosen(server, "project.create", CREATE), {
    ok: false,
    error: { kind: "failed", code: -32602, message: "/data/brain already holds a project" },
  });
});

for (const purpose of ["images", "project", "legacy"]) {
  test(`choosing the ${purpose} folder opens a dialog here and answers with the folder chosen`, async () => {
    const server = targets();
    server.chosen = "/Volumes/Scope/brain6";

    assert.deepEqual(await invokeChosen(server, "shell.chooseFolder", { purpose }), {
      ok: true,
      result: "/Volumes/Scope/brain6",
    });
    assert.deepEqual(server.dialogs, [purpose]);
    assert.deepEqual(server.calls, []);
  });
}

test("a dialog that was dismissed answers with null", async () => {
  assert.deepEqual(await invokeChosen(targets(), "shell.chooseFolder", { purpose: "images" }), { ok: true, result: null });
});

test("a folder that is not absolute is not passed on as one", async () => {
  const server = targets();
  server.chosen = "relative/folder";

  assert.deepEqual(await invokeChosen(server, "shell.chooseFolder", { purpose: "images" }), { ok: true, result: null });
});

for (const params of [undefined, {}, { purpose: "file" }, { purpose: "images", defaultPath: "/etc" }, { title: "x" }]) {
  test(`choosing a folder refuses ${JSON.stringify(params)} and opens no dialog`, async () => {
    const server = targets();

    const outcome = await invokeChosen(server, "shell.chooseFolder", params);

    assert.equal(outcome.ok ? null : outcome.error.code, -32602);
    assert.deepEqual(server.dialogs, []);
  });
}

test("cancelling stops the job of that method the window started, by the id of its request", async () => {
  const job = heldJob();
  const server = targets((method) => (method === "project.create" ? job.result : Promise.resolve("answered")));
  const bridge = await bridgeWithChosen(server, [CREATE.folder, CREATE.images]);

  await bridge("ping", undefined);
  const creating = bridge("project.create", CREATE);
  const cancelled = await bridge("shell.cancel", { method: "project.create" });

  assert.deepEqual(cancelled, { ok: true, result: { cancelled: 1 } });
  assert.deepEqual(server.cancelled, [2]);

  job.fail(new RpcError(-32800, "Cancelled", undefined));
  assert.deepEqual(await creating, { ok: false, error: { kind: "failed", code: -32800, message: "Cancelled" } });
});

test("cancelling leaves the jobs of other methods running", async () => {
  const job = heldJob();
  const server = targets((method) => (method === "models.fetch" ? job.result : Promise.resolve("answered")));
  const bridge = await bridgeWithChosen(server, [CREATE.folder, CREATE.images]);

  const fetching = bridge("models.fetch", undefined);
  const cancelled = await bridge("shell.cancel", { method: "project.create" });

  assert.deepEqual(cancelled, { ok: true, result: { cancelled: 0 } });
  assert.deepEqual(server.cancelled, []);
  job.finish("fetched");
  assert.deepEqual(await fetching, { ok: true, result: "fetched" });
});

test("a job that was answered is not cancelled afterwards", async () => {
  const server = targets();
  const bridge = await bridgeWithChosen(server, [CREATE.folder, CREATE.images]);

  await bridge("project.create", CREATE);
  await bridge("shell.cancel", { method: "project.create" });

  assert.deepEqual(server.cancelled, []);
});

test("a cancel the server did not take is no failure of its own", async () => {
  const job = heldJob();
  const server = targets(() => job.result);
  server.cancel = () => Promise.reject(new ServerGoneError("The server ended"));
  const bridge = await bridgeWithChosen(server, [CREATE.folder, CREATE.images]);

  const creating = bridge("project.create", CREATE);

  assert.deepEqual(await bridge("shell.cancel", { method: "project.create" }), { ok: true, result: { cancelled: 1 } });
  job.fail(new ServerGoneError("The server ended"));
  assert.equal((await creating).ok, false);
});

for (const params of [
  undefined,
  {},
  { id: 1 },
  { method: "project.create", id: 1 },
  { method: "ping" },
  { method: "pipeline.validate" },
  { method: 3 },
]) {
  test(`cancelling refuses ${JSON.stringify(params)}: a job is named by its method, never by an id`, async () => {
    const server = targets();

    const outcome = await invokeChosen(server, "shell.cancel", params);

    assert.equal(outcome.ok ? null : outcome.error.code, -32602);
    assert.deepEqual(server.cancelled, []);
  });
}

test("a project is created only in and of folders that were chosen in a dialog", async () => {
  const server = targets();
  const bridge = await bridgeWithChosen(server, [CREATE.folder]);

  const images = await bridge("project.create", CREATE);
  const folder = await bridge("project.create", { folder: "/etc", images: CREATE.folder });
  const neither = await invoke(server, "project.create", CREATE);

  assert.deepEqual(images, {
    ok: false,
    error: { kind: "refused", code: -32602, message: "images is not a folder chosen in this window" },
  });
  assert.deepEqual(folder, {
    ok: false,
    error: { kind: "refused", code: -32602, message: "folder is not one chosen in this window" },
  });
  assert.equal(neither.ok, false);
  assert.deepEqual(server.calls, []);
});

for (const method of ["project.open", "project.status", "projects.forget"]) {
  test(`${method} is refused for a folder that was neither chosen nor listed`, async () => {
    const server = targets();

    const outcome = await invoke(server, method, { folder: "/Users/someone/.ssh" });

    assert.deepEqual(outcome, {
      ok: false,
      error: { kind: "unknown-folder", code: -32602, message: "folder is not one chosen in this window or listed to it" },
    });
    assert.deepEqual(server.calls, []);
  });

  test(`${method} reaches the server for a folder the recent projects listed`, async () => {
    const server = targets((asked) =>
      Promise.resolve(asked === "projects.recent" ? { projects: [{ folder: "/data/listed", name: "Listed" }, "noise"] } : "answered"),
    );
    const bridge = createBridge(server);

    await bridge("projects.recent", undefined);
    const outcome = await bridge(method, { folder: "/data/listed" });

    assert.deepEqual(outcome, { ok: true, result: "answered" });
  });
}

test("the folder a creation answers with can be opened, however the server spells it", async () => {
  const server = targets((asked) =>
    Promise.resolve(asked === "project.create" ? { folder: "/private/data/brain", name: "brain" } : "answered"),
  );
  const bridge = await bridgeWithChosen(server, [CREATE.folder, CREATE.images]);

  const before = await bridge("project.open", { folder: "/private/data/brain" });
  await bridge("project.create", CREATE);
  const after = await bridge("project.open", { folder: "/private/data/brain" });

  assert.equal(before.ok, false);
  assert.equal(after.ok, true);
});

test("a folder chosen in one window's bridge is not known to another", async () => {
  const server = targets();
  await bridgeWithChosen(server, [CREATE.folder, CREATE.images]);

  assert.equal((await invoke(server, "project.create", CREATE)).ok, false);
});

test("the name of a project is trimmed, and refused above 200 characters", async () => {
  const server = targets();

  await invokeChosen(server, "project.create", { ...CREATE, name: "  Brain 6 " });
  const long = await invokeChosen(server, "project.create", { ...CREATE, name: "x".repeat(201) });
  const longest = await invokeChosen(server, "project.create", { ...CREATE, name: ` ${"x".repeat(200)} ` });

  assert.deepEqual(server.calls[0], ["project.create", { ...CREATE, name: "Brain 6" }]);
  assert.equal(long.ok ? null : long.error.code, -32602);
  assert.equal(longest.ok, true);
});

test("detection images are passed on only from a folder that was chosen, with their pixel size among the settings", async () => {
  const server = targets();
  const params = { ...CREATE, detection_images: "/data/cells", settings: { detection_pixel_size_um: 0.325 } };
  const unchosen = await bridgeWithChosen(server, ["/data/brain", "/data/raw"]);

  assert.equal((await invokeChosen(server, "project.create", params)).ok, true);
  const refused = await unchosen("project.create", params);
  const legacy = { folder: "/data/brain", sources: { images: "/data/raw", detection_images: "/data/cells" } };
  assert.equal((await invokeChosen(server, "project.import_legacy", legacy)).ok, true);
  const wrong = await invokeChosen(server, "project.create", { ...CREATE, settings: { detection_pixel_size_um: 0 } });

  assert.deepEqual(server.calls, [
    ["project.create", params],
    ["project.import_legacy", legacy],
  ]);
  assert.equal(refused.ok ? null : refused.error.message, "detection_images is not a folder chosen in this window");
  assert.equal(wrong.ok ? null : wrong.error.message, "detection_pixel_size_um must be a number above 0, or null");
});
