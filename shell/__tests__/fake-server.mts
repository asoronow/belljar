// A stand-in for the Python server, speaking the same frames. What it does out of the
// ordinary is chosen through FAKE_SERVER_* variables, so one script serves every test.
import { closeSync, existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { createInterface } from "node:readline";

import { isRecord } from "../api.mjs";
import { REGION_ROWS, syntheticOutlines, syntheticReference, writeSyntheticTiles, type SyntheticSection } from "./synthetic-pyramid.mjs";

const env = process.env;
const ignoresShutdown = env["FAKE_SERVER_IGNORE_SHUTDOWN"] === "1";
const isSilent = env["FAKE_SERVER_SILENT"] === "1";
let inputClosed = false;
const startMarker = env["FAKE_SERVER_NEEDS_FILE"];
const missing = new Set((env["FAKE_SERVER_MISSING"] ?? "").split(",").filter((name) => name !== ""));
const hasGpu = env["FAKE_SERVER_GPU"] === "1";
const fetchFails = env["FAKE_SERVER_FETCH_FAILS"] === "1";
const fetchStepMs = Number(env["FAKE_SERVER_FETCH_STEP_MS"] ?? "0");

if (startMarker !== undefined && !existsSync(startMarker)) {
  process.exit(1);
}
if (ignoresShutdown) {
  process.on("SIGTERM", () => undefined);
}

function send(frame: Record<string, unknown>): void {
  process.stdout.write(`${JSON.stringify(frame)}\n`);
}

function progress(id: unknown, current: number, total: number, message: string): void {
  send({
    jsonrpc: "2.0",
    method: "progress",
    params: { id, current, total, message, section: null, eta_seconds: null },
  });
}

/** What the worker of the real server sends when it takes a job up, before anything else of the job. */
function started(id: unknown): void {
  send({
    jsonrpc: "2.0",
    method: "progress",
    params: { id, current: 0, total: 0, message: "Started", section: null, eta_seconds: null, started: true },
  });
}

// FAKE_SERVER_LARGE=1 has the previews tell the image of the second section as large; detection
// images of a folder named rgb are told as of a format that is not read, and those of a folder
// named channels as stacks of three channels, read only in a project of multichannel images.
const LARGE = { level: "large", reason: "Needs about 40 GB of memory, and this machine has 16 GB." };

/** The sections of a preview, each image with what the real server tells of its size. */
function sized(sections: unknown, multichannel: unknown): unknown {
  if (!Array.isArray(sections)) {
    return sections;
  }
  const ok = { level: "ok", reason: null };
  const format = (source: unknown): unknown =>
    typeof source === "string" && source.includes("/rgb/")
      ? { ok: false, reason: "A detection TIFF keeps each channel as a plane, not as RGB" }
      : typeof source === "string" && source.includes("/channels/") && multichannel !== true
        ? { ok: false, reason: "Tick Multichannel for images with several channels" }
        : { ok: true, reason: null };
  return sections.map((section: unknown, index) =>
    isRecord(section)
      ? {
          ...section,
          size: index === 1 && process.env["FAKE_SERVER_LARGE"] === "1" ? LARGE : ok,
          format: format(null),
          detection: isRecord(section["detection"]) ? { ...section["detection"], size: ok, format: format(section["detection"]["source"]) } : null,
        }
      : section,
  );
}

function file(name: string, size: number, extra: Record<string, unknown> = {}): Record<string, unknown> {
  const here = !missing.has(name);
  return { name, state: here ? "verified" : "missing", size, size_on_disk: here ? size : null, ...extra };
}

function modelsStatus(): Record<string, unknown> {
  return {
    files: [
      file("sam_vit_b", 375_042_383),
      file("dinov2_vit_s14", 88_240_510),
      file("predictor", 170_879_492),
      file("chaosdruid", 87_655_273),
      file("ankou", 136_759_145),
    ],
  };
}

// FAKE_SERVER_ATLASES lists the young age ranges whose atlas is on the machine, or is "all";
// FAKE_SERVER_ATLAS_FAILS lists those whose download fails. The download of a young atlas
// reports its start and no progress after it, as that of the real server does, unless
// FAKE_SERVER_ATLAS_PROGRESS is 1.
// The age ranges are those the real server told of, as the contract fixture keeps them.
const atlasContract: unknown = JSON.parse(readFileSync(join(import.meta.dirname, "fixtures", "atlas-contract.json"), "utf8"));
const AGE_RANGES: readonly (readonly [string, string, string])[] = (
  isRecord(atlasContract) && Array.isArray(atlasContract["age_ranges"]) ? atlasContract["age_ranges"] : []
).flatMap((told: unknown): [string, string, string][] =>
  isRecord(told) ? [[String(told["age_range"]), String(told["ages"]), String(told["atlas_name"])]] : [],
);
const namedAtlases = (env["FAKE_SERVER_ATLASES"] ?? "").split(",").filter((name) => name !== "");
const youngAtlases = new Set(namedAtlases.includes("all") ? AGE_RANGES.map(([range]) => range) : namedAtlases);
const atlasReports = env["FAKE_SERVER_ATLAS_PROGRESS"] === "1";
const failingAtlases = new Set((env["FAKE_SERVER_ATLAS_FAILS"] ?? "").split(",").filter((name) => name !== ""));

function atlasStatus(): Record<string, unknown> {
  const adultHere = !missing.has("annotation_10") && !missing.has("averaged_nissl_10");
  return {
    age_range: "adult",
    age_ranges: AGE_RANGES.map(([range, ages, atlas]) => ({
      age_range: range,
      ages,
      atlas_name: atlas,
      on_disk: range === "adult" ? adultHere : youngAtlases.has(range),
    })),
    files: [
      file("annotation_10", 69_514_309, { cache_built: !missing.has("annotation_10") }),
      file("averaged_nissl_10", 479_037_095, { cache_built: !missing.has("averaged_nissl_10") }),
    ],
  };
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function fetchFiles(id: unknown, names: readonly string[], status: () => Record<string, unknown>): Promise<void> {
  const wanted = names.filter((name) => missing.has(name));
  started(id);
  for (const name of wanted) {
    for (let step = 0; step <= 4; step++) {
      progress(id, step * 25, 100, `Downloading ${name}`);
      await delay(fetchStepMs);
    }
    if (!fetchFails) {
      missing.delete(name);
    }
  }
  const errors = fetchFails ? wanted.map((name) => `${name} could not be downloaded`) : [];
  send({ jsonrpc: "2.0", id, result: { success: errors.length === 0, errors, ...status() } });
}

// The settings of the server. Its defaults are those the real server answered with, as the
// contract fixture keeps them. FAKE_SERVER_SETTINGS=none makes the methods unknown, as on a
// server from before it kept any; FAKE_SERVER_SETTINGS_STATUS sets how the file was found;
// FAKE_SERVER_SETTINGS_REFUSE names a field every change of which is refused;
// FAKE_SERVER_SETTINGS_VALUES holds what the user set already, as {"section": {"field": value}}.
type SettingValue = number | boolean | string;
const settingsContract: unknown = JSON.parse(readFileSync(join(import.meta.dirname, "fixtures", "settings-contract.json"), "utf8"));
const settingsFresh = isRecord(settingsContract) && isRecord(settingsContract["fresh"]) ? settingsContract["fresh"]["result"] : null;
const SETTINGS_DEFAULTS: Readonly<Record<string, unknown>> = isRecord(settingsFresh) && isRecord(settingsFresh["defaults"]) ? settingsFresh["defaults"] : {};
const settingsKept = env["FAKE_SERVER_SETTINGS"] !== "none";
const settingsRefused = env["FAKE_SERVER_SETTINGS_REFUSE"];
const SETTINGS_PROBLEMS: Readonly<Record<string, string>> = {
  unreadable: "The settings file cannot be read ([Errno 13] Permission denied: '/home/user/.belljar/settings.json')",
  malformed: "The settings file is not JSON (Expecting property name enclosed in double quotes: line 1 column 2 (char 1))",
  newer_version: "The settings file was written by a newer version of Belljar (schema 2, and this version reads schema 1)",
  invalid: "The settings file holds settings this version does not take, which are left out: detection.tile: Extra inputs are not permitted",
};
let settingsStatus = env["FAKE_SERVER_SETTINGS_STATUS"] ?? "missing";
const settingsValues: Record<string, Record<string, SettingValue>> = {};

function defaultOf(section: string, field: string): unknown {
  const fields = SETTINGS_DEFAULTS[section];
  return isRecord(fields) ? fields[field] : undefined;
}

function keepSetting(section: string, field: string, value: SettingValue): void {
  settingsValues[section] = { ...settingsValues[section], [field]: value };
  settingsStatus = "ok";
}

const settingsMade: unknown = JSON.parse(env["FAKE_SERVER_SETTINGS_VALUES"] ?? "{}");
for (const [section, fields] of Object.entries(isRecord(settingsMade) ? settingsMade : {})) {
  for (const [field, value] of Object.entries(isRecord(fields) ? fields : {})) {
    if (typeof value === "number" || typeof value === "boolean" || typeof value === "string") {
      keepSetting(section, field, value);
    }
  }
}

function settingsAnswer(): Record<string, unknown> {
  const problem = SETTINGS_PROBLEMS[settingsStatus];
  return {
    values: settingsValues,
    defaults: SETTINGS_DEFAULTS,
    path: "/home/user/.belljar/settings.json",
    status: settingsStatus,
    problem: problem === undefined ? null : `${problem}. The defaults are used in their place.`,
  };
}

/** What is wrong with a value, as the server words it, or null. */
function settingProblem(key: string, value: unknown): string | null {
  const [section = "", field = ""] = key.split(".");
  const initial = defaultOf(section, field);
  if (initial === undefined) {
    return "Extra inputs are not permitted";
  }
  if (key === settingsRefused) {
    return "Value error, this machine cannot use that value";
  }
  if (typeof initial === "boolean") {
    return typeof value === "boolean" ? null : "Input should be a valid boolean";
  }
  if (typeof initial !== "number") {
    return typeof value === typeof initial ? null : "Input should be a valid string";
  }
  if (typeof value !== "number") {
    return "Input should be a valid number";
  }
  if (key === "detection.confidence_threshold") {
    return value < 0 ? "Input should be greater than or equal to 0" : value > 1 ? "Input should be less than or equal to 1" : null;
  }
  if (Number.isInteger(initial) && !Number.isInteger(value)) {
    return "Input should be a valid integer, got a number with a fractional part";
  }
  return key === "align.torch_threads" && value < 1 ? "Input should be greater than or equal to 1" : null;
}

function setSettings(id: unknown, params: Record<string, unknown>): void {
  const values = params["values"];
  const changes: [string, string, SettingValue][] = [];
  const problems: string[] = [];
  for (const [section, fields] of Object.entries(isRecord(values) ? values : {})) {
    for (const [field, value] of Object.entries(isRecord(fields) ? fields : {})) {
      const problem = settingProblem(`${section}.${field}`, value);
      if (problem !== null) {
        problems.push(`${section}.${field}: ${problem}`);
      } else if (typeof value === "number" || typeof value === "boolean" || typeof value === "string") {
        changes.push([section, field, value]);
      }
    }
  }
  // Nothing changes when anything is refused.
  if (problems.length > 0) {
    refuse(id, `Invalid params for settings.set: ${problems.join("; ")}`);
    return;
  }
  for (const [section, field, value] of changes) {
    keepSetting(section, field, value);
  }
  settingsStatus = "ok";
  send({ jsonrpc: "2.0", id, result: settingsAnswer() });
}

function resetSettings(id: unknown, params: Record<string, unknown>): void {
  const all = Object.entries(settingsValues).flatMap(([section, fields]) => Object.keys(fields).map((field) => `${section}.${field}`));
  const keys = Array.isArray(params["keys"]) ? params["keys"].map(String) : all;
  const unknown = keys.filter((key) => {
    const [section = "", field = ""] = key.split(".");
    return defaultOf(section, field) === undefined;
  });
  if (unknown.length > 0) {
    refuse(id, `Invalid params for settings.reset: ${unknown.map((key) => `${key}: no such setting`).join("; ")}`);
    return;
  }
  for (const key of keys) {
    const [section = "", field = ""] = key.split(".");
    const { [field]: _taken, ...left } = settingsValues[section] ?? {};
    if (Object.keys(left).length > 0) {
      settingsValues[section] = left;
    } else {
      // An object left empty goes with its last setting.
      Reflect.deleteProperty(settingsValues, section);
    }
  }
  settingsStatus = "ok";
  send({ jsonrpc: "2.0", id, result: settingsAnswer() });
}

const STEPS = ["max_projection", "sharpen", "estimate", "align", "detect", "count"];
const DEFAULT_SETTINGS = {
  pixel_size_um: null,
  detection_pixel_size_um: null,
  age: "adult",
  image_type: "auto",
  hemispheres: "whole",
  detection_multichannel: false,
};

interface FakeProject {
  name: string;
  sections: number;
  /** For each step in order, the sections it is done and failed for. */
  steps: readonly (readonly [number, number])[];
  settings: Record<string, unknown>;
  missing: boolean;
  unreadable: boolean;
  /** Whether its sections have a detection image beside the alignment image. */
  detection?: boolean;
  /** The folder of its detection images, once an edit gave it others. */
  detectionFolder?: string;
  /** The steps an edit left to be done again for the sections they are done for. */
  due?: readonly string[];
}

/** How many times wider the detection image of a section is than its alignment image. */
const DETECTION_SCALE = 2;

function fakeProject(name: string, sections: number, done: readonly number[], extra: Partial<FakeProject> = {}): FakeProject {
  return {
    name,
    sections,
    steps: STEPS.map((_step, index) => [done[index] ?? 0, 0]),
    settings: DEFAULT_SETTINGS,
    missing: false,
    unreadable: false,
    ...extra,
  };
}

/** The recent projects, newest first, by folder. FAKE_SERVER_PROJECTS=some starts with one of each state, all with detection images. */
const projects = new Map<string, FakeProject>(
  env["FAKE_SERVER_PROJECTS"] === "some"
    ? [
        ["/data/cohort-b/brain-6", fakeProject("Brain 6", 41, [41, 41, 41, 28], { detection: true })],
        ["/data/cohort-b/brain-5", fakeProject("Brain 5", 38, [38, 38, 38, 38, 38, 38], { detection: true })],
        [
          "/data/cohort-b/brain-4",
          fakeProject("Brain 4", 40, [], {
            steps: [
              [40, 0],
              [40, 0],
              [37, 3],
              [0, 0],
              [0, 0],
              [0, 0],
            ],
            settings: { ...DEFAULT_SETTINGS, pixel_size_um: 0.65, age: "p7_10", image_type: "fluorescence", hemispheres: "left" },
            detection: true,
          }),
        ],
        ["/data/cohort-a/pilot", fakeProject("Pilot", 12, [], { detection: true })],
        ["/Volumes/Scope/brain-2", fakeProject("Brain 2", 0, [], { missing: true })],
      ]
    : [],
);
// FAKE_SERVER_PROJECT_DIR names a folder that is really there, for a project whose tiles can
// be written; FAKE_SERVER_TILES=1 writes the tiles of its first section before the first answer.
// FAKE_SERVER_SECTIONS sets how many sections that project has, six when left out;
// FAKE_SERVER_ESTIMATED=1 has the positions of the six estimated, FAKE_SERVER_ALIGNED=1 has them aligned too.
// FAKE_SERVER_DETECTION=1 gives each of its sections a detection image.
// FAKE_SERVER_STACKS=0 has no image a stack: a max projection then applies to no section, and
// neither it nor the sharpening was run for the project of FAKE_SERVER_PROJECT_DIR.
const hasStacks = env["FAKE_SERVER_STACKS"] !== "0";
const projectDir = env["FAKE_SERVER_PROJECT_DIR"];
const SECTION_IMAGE: SyntheticSection = {
  width: Number(env["FAKE_SERVER_IMAGE_WIDTH"] ?? "3000"),
  height: Number(env["FAKE_SERVER_IMAGE_HEIGHT"] ?? "2200"),
  channels: Number(env["FAKE_SERVER_IMAGE_CHANNELS"] ?? "3"),
};
if (projectDir !== undefined) {
  const others = [...projects];
  projects.clear();
  const count = Number(env["FAKE_SERVER_SECTIONS"] ?? "6");
  const share = (part: number): number => Math.round(count * part);
  projects.set(
    projectDir,
    count === 6
      ? fakeProject("Brain 7", 6, [...(hasStacks ? [6, 6] : [0, 0]), ...(env["FAKE_SERVER_ALIGNED"] === "1" ? [6, 6] : env["FAKE_SERVER_ESTIMATED"] === "1" ? [6] : [])])
      : fakeProject("Brain 7", count, [], {
          steps: [
            [count, 0],
            [count, 0],
            [share(0.8), share(0.02)],
            [share(0.6), 0],
            [share(0.6), 0],
            [share(0.6), 0],
          ],
        }),
  );
  const made = projects.get(projectDir);
  if (made !== undefined && env["FAKE_SERVER_DETECTION"] === "1") {
    made.detection = true;
    made.settings = { ...made.settings, pixel_size_um: 0.65 };
  }
  for (const [folder, project] of others) {
    projects.set(folder, project);
  }
}
const DETECTION_IMAGE: SyntheticSection = {
  width: SECTION_IMAGE.width * DETECTION_SCALE,
  height: SECTION_IMAGE.height * DETECTION_SCALE,
  channels: 2,
};
const tilesReady =
  projectDir !== undefined && env["FAKE_SERVER_TILES"] === "1"
    ? Promise.all([
        writeSyntheticTiles(projectDir, "s1", SECTION_IMAGE),
        ...(env["FAKE_SERVER_DETECTION"] === "1" ? [writeSyntheticTiles(projectDir, "s1", DETECTION_IMAGE, "tiles_detection")] : []),
      ])
    : Promise.resolve();
const buildFails = env["FAKE_SERVER_BUILD_FAILS"] === "1";
const buildStepMs = Number(env["FAKE_SERVER_BUILD_STEP_MS"] ?? "0");
const sliceMs = Number(env["FAKE_SERVER_SLICE_MS"] ?? "0");
const recentFails = env["FAKE_SERVER_RECENT_FAILS"] === "1";
// FAKE_SERVER_BROKEN names the methods, with commas between, that end in an error inside the
// server, answered as the real one answers an exception it did not expect.
const brokenMethods = new Set((env["FAKE_SERVER_BROKEN"] ?? "").split(",").filter((name) => name !== ""));
const createStepMs = Number(env["FAKE_SERVER_CREATE_STEP_MS"] ?? "0");
const createImages = Number(env["FAKE_SERVER_CREATE_IMAGES"] ?? "3");
const cancelled = new Set<unknown>();
const runningJobs = new Set<unknown>();

function refuse(id: unknown, message: string): void {
  send({ jsonrpc: "2.0", id, error: { code: -32602, message } });
}

/** Make the atlas of a young age range ready: a download that can be stopped. */
async function fetchAtlas(id: unknown, range: string): Promise<void> {
  runningJobs.add(id);
  started(id);
  try {
    for (let step = 0; step <= 4 && !youngAtlases.has(range); step++) {
      if (cancelled.has(id)) {
        send({ jsonrpc: "2.0", id, error: { code: -32800, message: "Cancelled" } });
        return;
      }
      if (atlasReports) {
        progress(id, step * 25, 100, `Downloading ${range}`);
      }
      await delay(fetchStepMs);
    }
    const failed = failingAtlases.has(range);
    if (!failed) {
      youngAtlases.add(range);
    }
    send({
      jsonrpc: "2.0",
      id,
      result: { success: !failed, errors: failed ? [`The atlas of ${range} could not be downloaded`] : [], ...atlasStatus(), age_range: range },
    });
  } finally {
    runningJobs.delete(id);
  }
}

interface FakePosition {
  section: string;
  ap: number;
  angle_x: number;
  angle_y: number;
  angles_linked: boolean;
  region: string;
  hemisphere: string;
  tilt_model: string;
  source: string;
  accepted: boolean;
}

const positions = new Map<FakeProject, FakePosition[]>();
const reviewed = new Set<FakeProject>();
const AP_RANGE = [1, 1319];

/** The positions of the sections the estimate step is done for, spread front to back. */
function positionsOf(project: FakeProject): FakePosition[] {
  let held = positions.get(project);
  if (held === undefined) {
    const [estimated] = project.steps[STEPS.indexOf("estimate")] ?? [0, 0];
    held = Array.from({ length: estimated }, (_section, index) => ({
        section: `s${String(index + 1)}`,
        ap: 300 + Math.round((700 * index) / Math.max(estimated - 1, 1)),
        angle_x: 2,
        angle_y: -1.5,
        angles_linked: true,
        region: "A",
        hemisphere: "W",
        tilt_model: "rotation",
        source: "estimated",
        accepted: false,
      }));
    positions.set(project, held);
  }
  return held;
}

function positionsAnswer(project: FakeProject): Record<string, unknown> {
  return { sections: positionsOf(project), ap_range: AP_RANGE, angle_range: [-30, 30], reviewed: reviewed.has(project) };
}

/** The project of a folder, or null once the request was refused for there being none to read. */
function projectAt(id: unknown, params: Record<string, unknown>): [string, FakeProject] | null {
  const folder = params["folder"];
  if (typeof folder !== "string" || !folder.startsWith("/")) {
    refuse(id, "Invalid params: folder: an absolute path is required");
    return null;
  }
  const project = projects.get(folder);
  if (project === undefined || project.missing) {
    refuse(id, `${folder} holds no project: there is no project.json`);
    return null;
  }
  if (project.unreadable) {
    refuse(id, `${folder}/project.json cannot be read as a project`);
    return null;
  }
  return [folder, project];
}

function opened(folder: string, project: FakeProject, sections = true): Record<string, unknown> {
  const answer = { folder, schema_version: 1, name: project.name, created: "2026-01-01T00:00:00+00:00", settings: project.settings };
  return sections
    ? {
        ...answer,
        sections: Array.from({ length: project.sections }, (_section, index) => ({
          stem: `s${String(index + 1)}`,
          source: `/data/raw/s${String(index + 1)}.tif`,
          width: SECTION_IMAGE.width,
          height: SECTION_IMAGE.height,
          // The samples of a pixel; an image of several channels keeps each as a plane.
          channels: 1,
          bit_depth: 16,
          planes: hasStacks ? SECTION_IMAGE.channels : 1,
          size_bytes: SECTION_IMAGE.width * SECTION_IMAGE.height * SECTION_IMAGE.channels * 2,
          detection:
            project.detection === true
              ? {
                  source: `${project.detectionFolder ?? "/data/cells"}/c${String(index + 1)}.tif`,
                  width: SECTION_IMAGE.width * DETECTION_SCALE,
                  height: SECTION_IMAGE.height * DETECTION_SCALE,
                  channels: project.detectionFolder?.endsWith("/channels") === true ? 3 : 1,
                  bit_depth: 8,
                  planes: project.detectionFolder?.endsWith("/channels") === true ? 12 : 1,
                  size_bytes: SECTION_IMAGE.width * SECTION_IMAGE.height * DETECTION_SCALE * DETECTION_SCALE,
                }
              : null,
          // A step is done for the first sections of a project and failed for the ones after them.
          steps: Object.fromEntries(
            STEPS.flatMap((step, at) => {
              const [done, failed] = project.steps[at] ?? [0, 0];
              const status = index < done ? "done" : index < done + failed ? "failed" : null;
              return status === null ? [] : [[step, { status, summary: {} }]];
            }),
          ),
        })),
      }
    : answer;
}

function toHead(folder: string, project: FakeProject): void {
  const rest = [...projects].filter(([other]) => other !== folder);
  projects.clear();
  projects.set(folder, project);
  for (const [other, kept] of rest) {
    projects.set(other, kept);
  }
}

/**
 * The steps an edit has done again, as the real server tells them of the files: a half
 * changes the positions, the age and the image type the alignment, a pixel size the
 * counts, and other detection images what is made of them. Only a step that is done for
 * a section, and still applies, is one.
 */
function redoAfter(project: FakeProject, params: Record<string, unknown>): string[] {
  const settings = isRecord(params["settings"]) ? params["settings"] : {};
  const changed = (name: string): boolean => name in settings && settings[name] !== project.settings[name];
  const again = new Set<string>();
  const add = (...steps: string[]): void => steps.forEach((step) => again.add(step));
  if (changed("hemispheres")) {
    add("estimate", "align", "count");
  }
  if (changed("age") || changed("image_type")) {
    add("align", "count");
  }
  if (changed("pixel_size_um") || changed("detection_pixel_size_um")) {
    add("count");
  }
  if (changed("detection_multichannel")) {
    add("max_projection");
  }
  if (typeof params["detection_images"] === "string" && project.detection === true) {
    add("sharpen", "detect", "count");
  }
  const kept = params["detection_images"] !== null;
  return STEPS.filter((step, index) => again.has(step) && (project.steps[index]?.[0] ?? 0) > 0 && appliesTo(step, project) && (kept || appliesTo(step, { ...project, detection: false })));
}

/** Why no project is made of the folders named: one named `empty` holds no image, and one named `fewer` an image less. */
function imagesRefusal(images: unknown, paired: unknown): string | null {
  if (String(images).endsWith("/empty")) {
    return `${String(images)} holds no image that can be read`;
  }
  if (typeof paired === "string" && paired.endsWith("/fewer")) {
    return `There are ${String(createImages)} alignment images and ${String(createImages - 1)} detection images. Every section needs one of each.`;
  }
  return null;
}

/**
 * Make a project as `project.create` does or, given the folders of an older version, as
 * `project.import_legacy` does: a folder named `strays` has two files that are not brought in.
 */
async function createProject(
  id: unknown,
  params: Record<string, unknown>,
  sources: Record<string, unknown> | null = null,
): Promise<void> {
  const folder = String(params["folder"]);
  const images = String(sources === null ? params["images"] : sources["images"]);
  runningJobs.add(id);
  started(id);
  try {
    if (projects.has(folder) && projects.get(folder)?.missing !== true) {
      refuse(id, `${folder} already holds a project`);
      return;
    }
    const paired = sources === null ? params["detection_images"] : sources["detection_images"];
    const refusal = imagesRefusal(images, paired);
    if (refusal !== null) {
      refuse(id, refusal);
      return;
    }
    for (let index = 0; index < createImages; index++) {
      if (cancelled.has(id)) {
        send({ jsonrpc: "2.0", id, error: { code: -32800, message: "Cancelled" } });
        return;
      }
      send({
        jsonrpc: "2.0",
        method: "progress",
        params: {
          id,
          current: index,
          total: createImages,
          message: `Reading s${String(index + 1)}.tif`,
          section: `s${String(index + 1)}`,
          eta_seconds: index === 0 ? null : 0,
        },
      });
      await delay(createStepMs);
    }
    progress(id, createImages, createImages, "Project created");
    const settings = typeof params["settings"] === "object" && params["settings"] !== null ? params["settings"] : {};
    const project = fakeProject(typeof params["name"] === "string" ? params["name"] : (folder.split("/").pop() ?? folder), createImages, [], {
      settings: { ...DEFAULT_SETTINGS, ...settings },
      detection: typeof paired === "string",
    });
    toHead(folder, project);
    if (sources === null) {
      send({ jsonrpc: "2.0", id, result: opened(folder, project) });
      return;
    }
    const given = Object.entries(sources).filter(([source]) => source !== "images");
    const unmatched = given
      .filter(([, path]) => String(path).endsWith("/strays"))
      .flatMap(([source]) => [
        { source, file: "Annotation_other.pkl", section: null, reason: "No image of this name." },
        { source, file: null, section: "s2", reason: "No file for this section." },
      ]);
    const imported = Object.fromEntries(given.map(([source]) => [IMPORTED_STEPS[source] ?? source, createImages]));
    send({ jsonrpc: "2.0", id, result: { ...opened(folder, project), import: { imported, unmatched } } });
  } finally {
    runningJobs.delete(id);
  }
}

const IMPORTED_STEPS: Record<string, string> = {
  max: "max_projection",
  sharpened: "sharpen",
  alignment: "align",
  detections: "detect",
  counts: "count",
};

/** The sections each step was run for, by project: asked again, they are passed over. */
const stepsDone = new Set<string>();
// FAKE_SERVER_STEP_FAILS=s2,s5 names the sections whose image a step run in a project does not find.
const stepFails = new Set((env["FAKE_SERVER_STEP_FAILS"] ?? "").split(",").filter((stem) => stem !== ""));
const stepMs = Number(env["FAKE_SERVER_STEP_MS"] ?? "0");
const STEP_OUTPUTS: Record<string, string> = {
  max_projection: "max",
  sharpen: "sharpened_detection",
  estimate: "estimates/estimates.json",
  align: "annotations",
  detect: "detections",
  count: "counts/count_results.csv",
  collate: "counts/collated_results.csv",
};

/** Whether a step is for the sections of a project, as the real server tells: by their stacks, or by their detection images. */
function appliesTo(step: string, project: FakeProject): boolean {
  if (step === "max_projection") {
    return hasStacks;
  }
  return !["sharpen", "detect", "count", "collate"].includes(step) || project.detection === true;
}

/** Run a step in a project as the real server does: only the sections it has yet to be run for. */
async function runStep(id: unknown, step: string, params: Record<string, unknown>): Promise<void> {
  const found = projectAt(id, { folder: params["project"] });
  if (found === null) {
    return;
  }
  const [folder, project] = found;
  if (step !== "max_projection" && !appliesTo(step, project)) {
    refuse(id, "the project has no detection images, so this step does not apply");
    return;
  }
  const all = Array.from({ length: project.sections }, (_section, index) => `s${String(index + 1)}`);
  const wanted = Array.isArray(params["sections"]) ? params["sections"].map(String) : all;
  const unknown = wanted.find((stem) => !all.includes(stem));
  if (unknown !== undefined) {
    refuse(id, `the project has no section '${unknown}'`);
    return;
  }
  const key = (stem: string): string => `${folder}\n${step}\n${stem}`;
  const outcomes = new Map<string, Record<string, unknown>>();
  const told = (stem: string, outcome: string, reason: string | null = null, error: string | null = null): void => {
    outcomes.set(stem, { section: stem, outcome, reason, error });
  };
  const sections = (): unknown[] => wanted.map((stem) => outcomes.get(stem) ?? { section: stem, outcome: "cancelled", reason: null, error: null });
  for (const stem of wanted) {
    if (step === "max_projection" && !hasStacks) {
      told(stem, "skipped", "not_a_stack", "The section has no planes to project.");
    } else if (stepFails.has(stem)) {
      told(stem, "failed", "input_missing", "The image of the section is not there.");
    } else if (params["force"] !== true && stepsDone.has(key(stem)) && project.due?.includes(step) !== true) {
      told(stem, "skipped");
    }
  }
  const planned = wanted.filter((stem) => !outcomes.has(stem));
  const count = (outcome: string): number => [...outcomes.values()].filter((section) => section["outcome"] === outcome).length;
  const setStepCounts = (): void => {
    const index = STEPS.indexOf(step);
    // A run for some sections leaves the others as they stood.
    if (index >= 0 && !Array.isArray(params["sections"])) {
      const done = all.filter((stem) => stepsDone.has(key(stem))).length;
      const now: readonly [number, number] = [done, count("failed")];
      project.steps = project.steps.map((counts, at) => (at === index ? now : counts));
    }
  };
  runningJobs.add(id);
  started(id);
  try {
    for (const [index, stem] of planned.entries()) {
      if (cancelled.has(id)) {
        send({ jsonrpc: "2.0", id, error: { code: -32800, message: "Request cancelled", data: { sections: sections() } } });
        return;
      }
      send({
        jsonrpc: "2.0",
        method: "progress",
        params: { id, current: index, total: planned.length, message: `Processing ${stem}`, section: stem, eta_seconds: index === 0 ? null : 0 },
      });
      await delay(stepMs / 2);
      if (step === "align") {
        send({
          jsonrpc: "2.0",
          method: "progress",
          params: { id, current: index, total: planned.length, message: "Registering", section: stem, eta_seconds: null },
        });
      }
      await delay(stepMs / 2);
      stepsDone.add(key(stem));
      told(stem, "done");
      // The project tells of each section as it ends, as the real one marks each.
      setStepCounts();
    }
    if (planned.length > 0) {
      progress(id, planned.length, planned.length, "Done");
    }
    setStepCounts();
    project.due = (project.due ?? []).filter((left) => left !== step);
    send({
      jsonrpc: "2.0",
      id,
      result: {
        success: count("done") > 0 || count("failed") === 0,
        output_path: `${folder}/${STEP_OUTPUTS[step] ?? step}`,
        metrics: { sections_done: count("done"), sections_skipped: count("skipped"), sections_failed: count("failed") },
        errors: [],
        warnings: [],
        sections: sections(),
      },
    });
  } finally {
    runningJobs.delete(id);
  }
}

/** What the review of the alignment said of sections, by project and section. */
const verdicts = new Map<string, string>();
const LABEL_SIZE = { width: 300, height: 220 };
const REGIONS = [
  { id: 1089, acronym: "HPF", name: "Hippocampal formation" },
  { id: 315, acronym: "Isocortex", name: "Isocortex" },
  { id: 549, acronym: "TH", name: "Thalamus" },
];
/** The edits of the labels of each section that were set, by folder and stem. */
const labelEdits = new Map<string, Record<string, unknown>[]>();

/** The review of the alignment of a project: a section is aligned once the align step ran for it. */
function reviewedSections(
  folder: string,
  project: FakeProject,
): { section: string; aligned: boolean; review: string | null; region: string }[] {
  const placed = positions.get(project) ?? [];
  const sections = Array.from({ length: project.sections }, (_section, index) => `s${String(index + 1)}`);
  const alignedTo = project.steps[STEPS.indexOf("align")]?.[0] ?? 0;
  return sections.map((stem, index) => ({
    section: stem,
    aligned: index < alignedTo || stepsDone.has(`${folder}\nalign\n${stem}`),
    review: verdicts.get(keyOf(folder, stem)) ?? null,
    region: placed.find((position) => position.section === stem)?.region ?? "A",
  }));
}

function alignmentReview(folder: string, project: FakeProject): Record<string, unknown> {
  return { sections: reviewedSections(folder, project) };
}

function reviewSet(id: unknown, folder: string, project: FakeProject, params: Record<string, unknown>): void {
  const changes = isRecord(params["sections"]) ? params["sections"] : {};
  for (const [stem, verdict] of Object.entries(changes)) {
    const index = Number(stem.slice(1));
    if (!(stem.startsWith("s") && Number.isInteger(index) && index >= 1 && index <= project.sections)) {
      refuse(id, `the project has no section '${stem}'`);
      return;
    }
    if (typeof verdict === "string") {
      verdicts.set(keyOf(folder, stem), verdict);
    } else {
      verdicts.delete(keyOf(folder, stem));
    }
  }
  send({ jsonrpc: "2.0", id, result: alignmentReview(folder, project) });
}

/** The sections whose tiles this server built: asked again, they are current and not built anew. */
const builtSections = new Set<string>();
const keyOf = (folder: string, stem: string): string => `${folder}\n${stem}`;
if (projectDir !== undefined && env["FAKE_SERVER_TILES"] === "1") {
  builtSections.add(keyOf(projectDir, "s1"));
}

async function buildTiles(id: unknown, folder: string, project: FakeProject, params: Record<string, unknown>): Promise<void> {
  const all = Array.from({ length: project.sections }, (_section, index) => `s${String(index + 1)}`);
  const wanted = Array.isArray(params["sections"]) ? params["sections"].map(String) : all;
  const built: string[] = [];
  const current: string[] = [];
  const failed: { section: string; error: string }[] = [];
  const unknown = wanted.find((stem) => !all.includes(stem));
  if (unknown !== undefined) {
    refuse(id, `the project has no section '${unknown}'`);
    return;
  }
  runningJobs.add(id);
  started(id);
  try {
    for (const [index, stem] of wanted.entries()) {
      send({
        jsonrpc: "2.0",
        method: "progress",
        params: {
          id,
          current: index,
          total: wanted.length,
          message: `Building the tiles of ${stem}`,
          section: stem,
          eta_seconds: index === 0 ? null : 0,
        },
      });
      if (builtSections.has(keyOf(folder, stem))) {
        current.push(stem);
        continue;
      }
      for (let step = 0; step < 4; step++) {
        if (cancelled.has(id)) {
          send({ jsonrpc: "2.0", id, error: { code: -32800, message: "Cancelled" } });
          return;
        }
        await delay(buildStepMs);
      }
      if (buildFails) {
        failed.push({ section: stem, error: `${stem}.tif cannot be read as an image` });
        continue;
      }
      try {
        await writeSyntheticTiles(folder, stem, SECTION_IMAGE);
        if (project.detection === true) {
          await writeSyntheticTiles(folder, stem, DETECTION_IMAGE, "tiles_detection");
        }
        builtSections.add(keyOf(folder, stem));
        built.push(stem);
      } catch (error) {
        failed.push({ section: stem, error: error instanceof Error ? error.message : String(error) });
      }
    }
    progress(id, wanted.length, wanted.length, "Done");
    send({ jsonrpc: "2.0", id, result: { built, current, failed } });
  } finally {
    runningJobs.delete(id);
  }
}

// FAKE_SERVER_TILES_STATE names sections whose tiles are told of otherwise than by the files
// that are there, as "s2:stale,s3:unreadable".
const TILES_STATES: readonly string[] = ["none", "current", "stale", "unreadable"];
const tilesStated = new Map(
  (env["FAKE_SERVER_TILES_STATE"] ?? "")
    .split(",")
    .map((entry) => entry.split(":"))
    .flatMap(([stem, state]): [string, string][] => (stem !== undefined && state !== undefined && TILES_STATES.includes(state) ? [[stem, state]] : [])),
);

/** How the tiles of the sections stand, as `view.tiles_status` of the real server answers. */
function tilesStatus(id: unknown, folder: string, project: FakeProject, params: Record<string, unknown>): void {
  const all = Array.from({ length: project.sections }, (_section, index) => `s${String(index + 1)}`);
  const wanted = Array.isArray(params["sections"]) ? params["sections"].map(String) : all;
  const unknown = wanted.find((stem) => !all.includes(stem));
  if (unknown !== undefined) {
    refuse(id, `the project has no section '${unknown}'`);
    return;
  }
  const sections = wanted.map((stem) => ({
    section: stem,
    tiles: tilesStated.get(stem) ?? (existsSync(join(folder, "tiles", stem, "meta.json")) ? "current" : "none"),
    detection_tiles:
      project.detection === true ? (existsSync(join(folder, "tiles_detection", stem, "meta.json")) ? "current" : "none") : null,
  }));
  send({ jsonrpc: "2.0", id, result: { sections } });
}

const SLICE_SIZE = { width: 228, height: 160 };
/** The query of each method that waits to be run; a newer one takes its place. */
const waiting = new Map<string, { readonly id: unknown; readonly timer: NodeJS.Timeout }>();

/** Answer a query after a while, unless a newer one of the same method arrives first. */
function query(id: unknown, method: string, run: () => unknown): void {
  const older = waiting.get(method);
  if (older !== undefined) {
    clearTimeout(older.timer);
    send({ jsonrpc: "2.0", id: older.id, error: { code: -32800, message: "Superseded by a newer request" } });
  }
  const timer = setTimeout(() => {
    waiting.delete(method);
    send({ jsonrpc: "2.0", id, result: run() });
  }, sliceMs);
  waiting.set(method, { id, timer });
}

function answer(id: unknown, method: unknown, params: Record<string, unknown>): void {
  const result = (value: unknown): void => {
    send({ jsonrpc: "2.0", id, result: value });
  };
  if (typeof method === "string" && brokenMethods.has(method)) {
    send({
      jsonrpc: "2.0",
      id,
      error: {
        code: -32603,
        message: "No module named 'brainglobe_atlasapi'",
        data: { type: "ModuleNotFoundError", traceback: "Traceback (most recent call last):\n  ..." },
      },
    });
    return;
  }
  switch (method) {
    case "projects.recent":
      if (recentFails) {
        send({ jsonrpc: "2.0", id, error: { code: -32603, message: "The list of recent projects cannot be read" } });
        break;
      }
      result({
        projects: [...projects].map(([folder, project]) => ({
          folder,
          name: project.name,
          last_opened: "2026-12-01T10:00:00+00:00",
          missing: project.missing,
        })),
      });
      break;
    case "projects.forget":
      result({ forgotten: projects.delete(String(params["folder"])) });
      break;
    case "project.open": {
      const found = projectAt(id, params);
      if (found !== null) {
        toHead(...found);
        result(opened(...found, params["sections"] !== false));
      }
      break;
    }
    case "project.status": {
      const found = projectAt(id, params);
      if (found !== null) {
        const [folder, project] = found;
        result({
          folder,
          name: project.name,
          section_count: project.sections,
          due: Object.fromEntries(
            (project.due ?? []).flatMap((step) => {
              const done = appliesTo(step, project) ? (project.steps[STEPS.indexOf(step)]?.[0] ?? 0) : 0;
              return done > 0 ? [[step, Array.from({ length: done }, (_section, index) => `s${String(index + 1)}`)]] : [];
            }),
          ),
          steps: Object.fromEntries(
            STEPS.map((step, index) => {
              const [done, failed] = appliesTo(step, project) ? (project.steps[index] ?? [0, 0]) : [0, 0];
              return [step, { pending: appliesTo(step, project) ? project.sections - done - failed : 0, done, failed }];
            }),
          ),
          reviews: {
            positions: {
              accepted: positionsOf(project).filter((position) => position.accepted).map((position) => position.section),
              total: positionsOf(project).length,
              regions: Object.fromEntries(
                positionsOf(project).flatMap((position) => (position.region === "A" ? [] : [[position.section, position.region]])),
              ),
            },
            alignment: {
              sections: Object.fromEntries(
                reviewedSections(folder, project).flatMap((section) => (section.aligned && section.review !== null ? [[section.section, section.review]] : [])),
              ),
              total: reviewedSections(folder, project).filter((section) => section.aligned).length,
            },
          },
        });
      }
      break;
    }
    case "project.preview": {
      const refusal = imagesRefusal(params["images"], params["detection_images"]);
      if (refusal !== null) {
        refuse(id, refusal);
      } else {
        const cells = params["detection_images"];
        const paired = fakeProject("", createImages, [], { detection: typeof cells === "string", ...(typeof cells === "string" ? { detectionFolder: cells } : {}) });
        result({ sections: sized(opened("", paired)["sections"], params["detection_multichannel"]) });
      }
      break;
    }
    case "project.preview_edit":
    case "project.set_detection_images":
    case "project.set_settings": {
      const found = projectAt(id, params);
      if (found === null) {
        break;
      }
      const [folder, project] = found;
      const images = params["detection_images"];
      const refusal = imagesRefusal(null, images);
      if (refusal !== null) {
        refuse(id, refusal.replace(String(createImages), String(project.sections)).replace(String(createImages - 1), String(project.sections - 1)));
        break;
      }
      const redo = redoAfter(project, params);
      const edited: FakeProject = {
        ...project,
        settings: { ...project.settings, ...(isRecord(params["settings"]) ? params["settings"] : {}) },
        ...(images === undefined ? {} : { detection: typeof images === "string" }),
        ...(typeof images === "string" ? { detectionFolder: images } : {}),
      };
      if (method === "project.preview_edit") {
        result({ sections: sized(opened(folder, edited)["sections"], edited.settings["detection_multichannel"]), redo });
        break;
      }
      projects.set(folder, { ...edited, due: [...new Set([...(project.due ?? []), ...redo])] });
      result(method === "project.set_settings" ? edited.settings : opened(folder, edited));
      break;
    }
    case "project.create":
      void createProject(id, params);
      break;
    case "project.import_legacy":
      void createProject(id, params, isRecord(params["sources"]) ? params["sources"] : {});
      break;
    case "pipeline.max_projection":
    case "pipeline.sharpen":
    case "pipeline.estimate":
    case "pipeline.align":
    case "pipeline.detect":
    case "pipeline.count":
    case "pipeline.collate":
      if (typeof params["project"] === "string") {
        void runStep(id, method.slice("pipeline.".length), params);
      } else {
        refuse(id, "Invalid params: project: the stand-in runs a step in a project only");
      }
      break;
    case "view.build_tiles": {
      const found = projectAt(id, params);
      if (found !== null) {
        void buildTiles(id, ...found, params);
      }
      break;
    }
    case "review.positions.get": {
      const found = projectAt(id, params);
      if (found !== null) {
        if (positionsOf(found[1]).length === 0) {
          refuse(id, "The positions of this project have not been estimated");
        } else {
          result(positionsAnswer(found[1]));
        }
      }
      break;
    }
    case "review.positions.set": {
      const found = projectAt(id, params);
      if (found !== null) {
        const held = positionsOf(found[1]);
        const given = Array.isArray(params["sections"]) ? (params["sections"] as Record<string, unknown>[]) : [];
        const strange = given.find((position) => !held.some((row) => row.section === position["section"]));
        if (strange !== undefined) {
          refuse(id, `${String(strange["section"])} has no estimated position`);
          break;
        }
        for (const position of given) {
          const row = held.find((candidate) => candidate.section === position["section"]);
          if (row !== undefined) {
            const moved = row.ap !== position["ap"] || row.angle_x !== position["angle_x"] || row.angle_y !== position["angle_y"];
            Object.assign(row, position, moved ? { source: "edited" } : {}, { accepted: true });
          }
        }
        reviewed.add(found[1]);
        result(positionsAnswer(found[1]));
      }
      break;
    }
    case "view.tiles_status": {
      const found = projectAt(id, params);
      if (found !== null) {
        tilesStatus(id, ...found, params);
      }
      break;
    }
    case "review.alignment.get":
    case "review.alignment.set":
    case "view.label_outlines":
    case "review.labels.get":
    case "review.labels.set":
    case "view.regions":
    case "view.label_at": {
      const found = projectAt(id, { folder: params["project"] });
      if (found === null) {
        break;
      }
      if (method === "view.regions") {
        result({ regions: REGIONS });
        break;
      }
      if (method === "review.labels.get" || method === "review.labels.set") {
        const key = `${found[0]}\n${String(params["section"])}`;
        if (method === "review.labels.set") {
          const edits = Array.isArray(params["edits"]) ? (params["edits"] as Record<string, unknown>[]) : [];
          const strange = edits.find((edit) => edit["kind"] === "repaint" && !REGIONS.some((region) => region.id === edit["region"]));
          if (strange !== undefined) {
            refuse(id, `edit names the region ${String(strange["region"])}, which the atlas has not`);
            break;
          }
          labelEdits.set(key, edits);
        }
        result({
          section: params["section"],
          ...LABEL_SIZE,
          edits: labelEdits.get(key) ?? [],
          edits_limit: 200,
          vertices_limit: 500,
        });
        break;
      }
      if (method === "review.alignment.get") {
        send({ jsonrpc: "2.0", id, result: alignmentReview(...found) });
      } else if (method === "review.alignment.set") {
        reviewSet(id, ...found, params);
      } else if (method === "view.label_outlines") {
        const longest = Math.max(LABEL_SIZE.width, LABEL_SIZE.height);
        const scale = Math.min(1, Number(params["max_size"] ?? 1024) / longest);
        const width = Math.round(LABEL_SIZE.width * scale);
        const height = Math.round(LABEL_SIZE.height * scale);
        send({
          jsonrpc: "2.0",
          id,
          result: {
            label_width: LABEL_SIZE.width,
            label_height: LABEL_SIZE.height,
            width,
            height,
            outlines_png: syntheticOutlines(width, height).toString("base64"),
          },
        });
      } else {
        const inside = Number(params["x"]) >= LABEL_SIZE.width / 4 && Number(params["x"]) < (LABEL_SIZE.width * 3) / 4;
        send({
          jsonrpc: "2.0",
          id,
          result: inside ? { id: 315, acronym: "Isocortex", name: "Isocortex" } : { id: 0, acronym: null, name: null },
        });
      }
      break;
    }
    case "view.atlas_slice": {
      const kept = REGION_ROWS[String(params["region"] ?? "A")];
      query(id, "view.atlas_slice", () => ({
        ...SLICE_SIZE,
        reference_png: syntheticReference(SLICE_SIZE.width, SLICE_SIZE.height, kept).toString("base64"),
        outlines_png: syntheticOutlines(SLICE_SIZE.width, SLICE_SIZE.height, kept).toString("base64"),
        pixel_um: 50,
      }));
      break;
    }
    case "view.region_at": {
      const x = Number(params["x"]);
      const y = Number(params["y"]);
      const within = x >= 0 && y >= 0 && x < SLICE_SIZE.width && y < SLICE_SIZE.height;
      query(id, "view.region_at", () =>
        within ? { id: 315, acronym: "Isocortex", name: "Isocortex" } : { id: 0, acronym: null, name: null },
      );
      break;
    }
    case "cancel": {
      const running = runningJobs.has(params["id"]);
      if (running) {
        cancelled.add(params["id"]);
      }
      result({ cancelled: running });
      break;
    }
    case "ping":
      result("pong");
      break;
    case "models.status":
      result(modelsStatus());
      break;
    case "atlas.status":
      result(atlasStatus());
      break;
    case "system.status":
      result({
        gpu: { available: hasGpu, kind: hasGpu ? "cuda" : null, name: hasGpu ? "Test GPU" : null },
        disk: { path: "/data", free_bytes: 412e9 },
      });
      break;
    case "models.fetch":
      void fetchFiles(id, ["sam_vit_b", "dinov2_vit_s14", "predictor", "chaosdruid", "ankou"], modelsStatus);
      break;
    case "atlas.fetch":
      if (params["age_range"] === undefined || params["age_range"] === "adult") {
        void fetchFiles(id, ["annotation_10", "averaged_nissl_10"], atlasStatus);
      } else if (AGE_RANGES.some(([range]) => range === params["age_range"])) {
        void fetchAtlas(id, String(params["age_range"]));
      } else {
        refuse(id, "Invalid params for atlas.fetch: atlas.age_range: Input should be an age range");
      }
      break;
    case "settings.get":
    case "settings.set":
    case "settings.reset":
      if (!settingsKept) {
        send({ jsonrpc: "2.0", id, error: { code: -32601, message: `Method not found: ${method}` } });
      } else if (method === "settings.get") {
        result(settingsAnswer());
      } else if (method === "settings.set") {
        setSettings(id, params);
      } else {
        resetSettings(id, params);
      }
      break;
    case "test.echo":
      result(params);
      break;
    case "test.delayed":
      setTimeout(() => {
        result(params["value"]);
      }, Number(params["ms"]));
      break;
    case "test.fail":
      send({
        jsonrpc: "2.0",
        id,
        error: { code: -32602, message: "Invalid params for test.fail", data: "x: field required" },
      });
      break;
    case "test.progress":
      progress(id, 0, 2, "first");
      send({
        jsonrpc: "2.0",
        method: "progress",
        params: { id, current: 1, total: 2, message: "second", section: "s01", eta_seconds: 1.5 },
      });
      result("done");
      break;
    case "test.noise":
      process.stdout.write("this line is not JSON\n\n[1, 2]\n");
      process.stdout.write(`${JSON.stringify({ jsonrpc: "2.0", id: 999_999, result: "nobody asked" })}\n`);
      result("after the noise");
      break;
    case "test.split": {
      const line = `${JSON.stringify({ jsonrpc: "2.0", id, result: "é in two writes" })}\n`;
      const bytes = Buffer.from(line, "utf8");
      const cut = bytes.indexOf(0xc3) + 1;
      process.stdout.write(bytes.subarray(0, cut));
      setTimeout(() => process.stdout.write(bytes.subarray(cut)), 20);
      break;
    }
    case "test.close-input":
      inputClosed = true;
      setInterval(() => undefined, 1_000);
      lines.close();
      process.stdin.destroy();
      try {
        closeSync(0);
      } catch {
        // Destroying the stream had closed the descriptor already.
      }
      result("input closed");
      break;
    case "test.long":
      process.stdout.write("x".repeat(Number(params["length"])));
      setTimeout(() => {
        process.stdout.write("\n");
        result("after the long line");
      }, 50);
      break;
    case "test.crash":
      process.exit(3);
      break;
    case "test.hang":
      break;
    case "shutdown":
      process.stderr.write("shutdown received\n");
      if (!ignoresShutdown) {
        result(null);
        process.exit(0);
      }
      break;
    default:
      send({ jsonrpc: "2.0", id, error: { code: -32601, message: `Method not found: ${String(method)}` } });
  }
}

const lines = createInterface({ input: process.stdin });
lines.on("line", (line) => {
  const request: unknown = JSON.parse(line);
  if (isSilent || typeof request !== "object" || request === null) {
    return;
  }
  const { id, method, params } = Object.fromEntries(Object.entries(request));
  const named = typeof params === "object" && params !== null ? Object.fromEntries(Object.entries(params)) : {};
  void tilesReady.finally(() => {
    answer(id, method, named);
  });
});
lines.on("close", () => {
  if (!ignoresShutdown && !inputClosed) {
    process.exit(0);
  }
});
if (ignoresShutdown) {
  setInterval(() => undefined, 1_000);
}
