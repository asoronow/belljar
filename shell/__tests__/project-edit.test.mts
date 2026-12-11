import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { test } from "node:test";

import { isRecord } from "../api.mjs";
import { alignAgain, reviewMark, withStale } from "../renderer/alignment-model.mjs";
import { editParams, formOfProject, redoOf, redoText } from "../renderer/new-project-model.mjs";
import { parseStatus } from "../renderer/projects-model.mjs";
import { largeText, parseSections, refusedText } from "../renderer/section-model.mjs";
import { bridgeWithChosen, targets } from "./bridge-targets.mjs";

const FIXTURE = join(import.meta.dirname, "..", "..", "shell", "__tests__", "fixtures", "project-contract.json");

async function answers(): Promise<Record<string, unknown>> {
  const read: unknown = JSON.parse(await readFile(FIXTURE, "utf8"));
  assert.ok(isRecord(read));
  return read;
}

test("the form of a project is read from the server, and an edit sends only what it changes", async () => {
  const read = await answers();
  const before = formOfProject(read["project.set_detection_images"]);
  assert.ok(before !== null);

  const settings = editParams(before, { ...before, hemispheres: "left", pixelSize: "0.5" });
  const removed = editParams(before, { ...before, detectionImages: null });

  assert.deepEqual([before.images, before.detectionImages, before.folder], ["/fixture/raw", "/fixture/cells", "/fixture/brain"]);
  assert.equal(settings !== null && "detection_images" in settings, false);
  assert.deepEqual(settings?.settings, { pixel_size_um: 0.5, detection_pixel_size_um: null, age: "adult", image_type: "auto", hemispheres: "left", detection_multichannel: false });
  assert.equal(removed?.detection_images, null);
  assert.equal(editParams(before, { ...before, pixelSize: "none" }), null);
});

test("the preview of an edit gives the pairing and the steps to run again, told in one line", async () => {
  const previewed = (await answers())["project.preview_edit"];

  assert.deepEqual(
    parseSections(previewed).map((section) => [section.stem, section.detection?.name, section.detection?.notes]),
    [
      ["s1", "c1.tif", "2 planes"],
      ["s2", "c2.tif", "2 planes"],
      ["s3", "c3.tif", "2 planes"],
    ],
  );
  assert.deepEqual(redoOf(previewed), []);
  assert.equal(redoText([]), "No step needs to run again");
  assert.equal(redoText(["estimate", "align"]), "Estimate, Align will need to run again · existing results are kept until then");
});

test("a section a step has to do again is not counted as done", async () => {
  const told = (await answers())["project.status"];
  assert.ok(isRecord(told) && isRecord(told["steps"]) && isRecord(told["steps"]["sharpen"]));

  const status = parseStatus(told);

  assert.equal(told["steps"]["sharpen"]["done"], 1);
  assert.deepEqual([...(status?.due.get("sharpen") ?? [])], ["s1"]);
  assert.equal(status?.steps.find((step) => step.step === "sharpen")?.done, 0);
});

test("an image the server calls large is told as a warning, and one it says nothing of is not", () => {
  const image = { source: "/raw/s1.tif", width: 8, height: 6 };
  const sections = parseSections({
    sections: [
      { stem: "s1", ...image, size: { level: "large", reason: "needs 40 GB" } },
      { stem: "s2", ...image, size: { level: "ok", reason: null } },
      { stem: "s3", ...image, format: { ok: false, reason: "Alignment images need one channel" } },
    ],
  });

  assert.deepEqual(sections.map((section) => section.alignment.large), ["needs 40 GB", null, null]);
  assert.equal(largeText(sections), "1 large image · this computer may not have the memory for it");
  assert.equal(largeText(sections.slice(1)), null);
  assert.deepEqual(sections.map((section) => section.alignment.refused), [null, null, "Alignment images need one channel"]);
  assert.equal(refusedText(sections), "1 image is not in a format that is read");
  assert.equal(refusedText(sections.slice(0, 2)), null);
});

test("aligning one section again sends that section with force and clears its review mark", () => {
  const asked = alignAgain("/data/brain", "s2");

  assert.deepEqual(asked.run, { project: "/data/brain", sections: ["s2"], force: true });
  assert.deepEqual(asked.clear, { s2: null });
});

test("a section whose alignment is to be made again is marked out of date in the review", () => {
  const sections = [
    { stem: "s1", aligned: true, review: "accepted" as const, region: "A" as const },
    { stem: "s2", aligned: true, review: "flagged" as const, region: "A" as const },
  ];

  const marked = withStale(sections, { due: { align: ["s2"] } });

  assert.deepEqual(marked.map((section) => reviewMark(section).word), ["ACCEPTED", "OUT OF DATE"]);
});

test("an edit reaches the server only for a known project, with detection images of a chosen folder", async () => {
  const server = targets();
  const bridge = await bridgeWithChosen(server, ["/data/brain", "/data/cells"]);
  const edit = { folder: "/data/brain", detection_images: "/data/cells" };
  const settings = { folder: "/data/brain", settings: { hemispheres: "left" } };

  assert.equal((await bridge("project.preview_edit", { ...edit, ...settings })).ok, true);
  assert.equal((await bridge("project.set_detection_images", edit)).ok, true);
  assert.equal((await bridge("project.set_detection_images", { folder: "/data/brain", detection_images: null })).ok, true);
  assert.equal((await bridge("project.set_settings", settings)).ok, true);
  const unchosen = await bridge("project.set_detection_images", { ...edit, detection_images: "/etc" });
  const unknown = await bridge("project.set_settings", { ...settings, folder: "/elsewhere" });
  const wrong = await bridge("project.set_settings", { folder: "/data/brain", settings: { hemispheres: "both" } });

  assert.equal(server.calls.length, 4);
  assert.equal(unchosen.ok ? null : unchosen.error.message, "detection_images is not a folder chosen in this window");
  assert.equal(unknown.ok ? null : unknown.error.kind, "unknown-folder");
  assert.equal(wrong.ok, false);
});
