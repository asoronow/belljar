import { isAbsolute } from "node:path";

import {
  FOLDER_PURPOSES,
  JOB_METHODS,
  LEGACY_SOURCES,
  SERVER_METHODS,
  SHELL_METHODS,
  STEP_METHODS,
  isRecord,
  type Failure,
  type EnvironmentStatus,
  type FolderPurpose,
  type InvokeOutcome,
  type JobMethod,
  type Method,
  type Params,
  type RequestId,
  type ServerMethod,
  type ShellMethod,
  type UpdateStatus,
} from "../api.mjs";
import { AGE_RANGES } from "../renderer/ages.mjs";
import { DEFAULTS_FIELDS } from "../renderer/defaults-model.mjs";
import { RpcError, RpcTimeoutError, type CallOptions } from "./rpc-client.mjs";
import { isStem, type TileImage, type TileMeta } from "./tiles.mjs";

export interface BridgeRequest {
  readonly id: RequestId;
  readonly result: Promise<unknown>;
}

export interface BridgeTargets {
  request(method: ServerMethod, params: Params | undefined, options: CallOptions): BridgeRequest;
  /** Ask the server to stop the job of a request. */
  cancel(id: RequestId): Promise<unknown>;
  restartServer(): void;
  /** Let the user choose a folder; null when they chose none. */
  chooseFolder(purpose: FolderPurpose): Promise<string | null>;
  /** The meta of the tiles of a section of a project, or null while there is none to read. */
  readTileMeta(folder: string, stem: string, image: TileImage): Promise<TileMeta>;
  /**
   * The environment the app builds for its server. Left out when the server
   * is not run from it, where there is nothing to build.
   */
  readonly environment?: EnvironmentTarget;
  /** The updates of the app. Left out where it does not look for them. */
  readonly updates?: UpdatesTarget;
}

export interface UpdatesTarget {
  status(): UpdateStatus;
  check(): Promise<UpdateStatus>;
  apply(): void;
}

export interface EnvironmentTarget {
  status(): Promise<EnvironmentStatus>;
  /** Build it, and answer with how it stands once the build has ended. */
  build(): Promise<EnvironmentStatus>;
  stop(): void;
}

const NOTHING_TO_BUILD: EnvironmentStatus = { state: "ready", problem: null };
const NO_UPDATE: UpdateStatus = { state: "none" };

/**
 * How long each control method may take to be answered. The server answers
 * them at once unless a filesystem stalls it, and `system.status` once it has
 * imported torch. The jobs have no limit.
 */
export const TIME_LIMITS_MS: Readonly<Partial<Record<ServerMethod, number>>> = {
  ping: 30_000,
  "config.get": 30_000,
  "models.status": 30_000,
  "atlas.status": 30_000,
  "system.status": 120_000,
  "projects.recent": 30_000,
  "settings.get": 30_000,
  "settings.set": 30_000,
  "settings.reset": 30_000,
  "projects.forget": 30_000,
  "project.open": 30_000,
  "project.status": 30_000,
  "project.preview": 120_000,
  "project.preview_edit": 120_000,
  "project.set_settings": 30_000,
  "project.set_detection_images": 120_000,
  "view.tiles_status": 30_000,
  "view.atlas_slice": 120_000,
  "view.region_at": 120_000,
  "review.positions.get": 30_000,
  "review.positions.set": 30_000,
  "review.alignment.get": 30_000,
  "review.alignment.set": 30_000,
  "view.label_outlines": 120_000,
  "view.label_at": 120_000,
  "review.labels.get": 120_000,
  "review.labels.set": 120_000,
  "view.regions": 120_000,
};

/**
 * The params of a request as they are passed on, or what is wrong with them.
 * Only the fields a method is known to take are passed on.
 */
type Checked =
  | { readonly ok: true; readonly params: Params | undefined }
  | { readonly ok: false; readonly problem: string };

type ParamsCheck = (params: Params) => Checked;

const AGES: readonly string[] = AGE_RANGES;
const IMAGE_TYPES = ["auto", "fluorescence", "brightfield"];
const HEMISPHERES = ["whole", "left", "right"];
const NAME_LIMIT = 200;
const SLICE_HEMISPHERES = ["W", "L", "R"];
const TILT_MODELS = ["rotation", "linear"];
const REGIONS = ["A", "C", "NC"];
const SLICE_SIZES = [16, 8192] as const;
const SECTIONS_LIMIT = 10_000;

function refuse(problem: string): Checked {
  return { ok: false, problem };
}

function unknownField(params: Params, known: readonly string[]): string | null {
  return Object.keys(params).find((name) => !known.includes(name)) ?? null;
}

const noParams: ParamsCheck = (params) =>
  Object.keys(params).length === 0 ? { ok: true, params: undefined } : refuse("This method takes no params");

function isAbsolutePath(value: unknown): value is string {
  return typeof value === "string" && isAbsolute(value);
}

function fields(params: Params, known: readonly string[]): string | null {
  const extra = unknownField(params, known);
  if (extra !== null) {
    return `${extra} is not a param of this method`;
  }
  if (!isAbsolutePath(params["folder"])) {
    return "folder must be an absolute path";
  }
  return null;
}

const folderOnly: ParamsCheck = (params) => {
  const problem = fields(params, ["folder"]);
  return problem === null ? { ok: true, params: { folder: params["folder"] } } : refuse(problem);
};

const folderAndSections: ParamsCheck = (params) => {
  const problem = fields(params, ["folder", "sections"]);
  if (problem !== null) {
    return refuse(problem);
  }
  const sections = params["sections"];
  if (sections !== undefined && typeof sections !== "boolean") {
    return refuse("sections must be true or false");
  }
  return { ok: true, params: sections === undefined ? { folder: params["folder"] } : { folder: params["folder"], sections } };
};

function settingsProblem(settings: Record<string, unknown>): string | null {
  const extra = unknownField(settings, ["pixel_size_um", "detection_pixel_size_um", "age", "image_type", "hemispheres", "detection_multichannel"]);
  if (extra !== null) {
    return `${extra} is not a setting of a project`;
  }
  for (const name of ["pixel_size_um", "detection_pixel_size_um"]) {
    const pixel = settings[name];
    if (pixel !== undefined && pixel !== null && !(typeof pixel === "number" && Number.isFinite(pixel) && pixel > 0)) {
      return `${name} must be a number above 0, or null`;
    }
  }
  const several = settings["detection_multichannel"];
  if (several !== undefined && typeof several !== "boolean") {
    return "detection_multichannel must be true or false";
  }
  const choices: readonly [string, readonly string[]][] = [
    ["age", AGES],
    ["image_type", IMAGE_TYPES],
    ["hemispheres", HEMISPHERES],
  ];
  for (const [name, allowed] of choices) {
    const value = settings[name];
    if (value !== undefined && !(typeof value === "string" && allowed.includes(value))) {
      return `${name} must be one of ${allowed.join(", ")}`;
    }
  }
  return null;
}

/** Check the name and the settings a project is made with, and put them among the params passed on. */
function nameAndSettingsProblem(params: Params, passed: Record<string, unknown>): string | null {
  const name = params["name"];
  if (name !== undefined) {
    if (typeof name !== "string" || name.trim() === "") {
      return "name must be a word or more";
    }
    if (name.trim().length > NAME_LIMIT) {
      return `name must be ${String(NAME_LIMIT)} characters at most`;
    }
    passed["name"] = name.trim();
  }
  const settings = params["settings"];
  if (settings !== undefined) {
    if (!isRecord(settings)) {
      return "settings must be an object of named values";
    }
    const wrong = settingsProblem(settings);
    if (wrong !== null) {
      return wrong;
    }
    passed["settings"] = { ...settings };
  }
  return null;
}

const projectCreate: ParamsCheck = (params) => {
  const problem = fields(params, ["folder", "images", "detection_images", "name", "settings"]);
  if (problem !== null) {
    return refuse(problem);
  }
  if (!isAbsolutePath(params["images"])) {
    return refuse("images must be the absolute path of a folder");
  }
  const passed: Record<string, unknown> = { folder: params["folder"], images: params["images"] };
  const detection = params["detection_images"];
  if (detection !== undefined) {
    if (!isAbsolutePath(detection)) {
      return refuse("detection_images must be the absolute path of a folder");
    }
    passed["detection_images"] = detection;
  }
  const wrong = nameAndSettingsProblem(params, passed);
  return wrong === null ? { ok: true, params: passed } : refuse(wrong);
};

const projectPreview: ParamsCheck = (params) => {
  const { images, detection_images: detection, detection_multichannel: several } = params;
  if (
    unknownField(params, ["images", "detection_images", "detection_multichannel"]) !== null ||
    !isAbsolutePath(images) ||
    !(detection === undefined || isAbsolutePath(detection)) ||
    !(several === undefined || typeof several === "boolean")
  ) {
    return refuse("images and detection_images must each be the absolute path of a folder, and detection_multichannel true or false");
  }
  return {
    ok: true,
    params: {
      images,
      ...(detection === undefined ? {} : { detection_images: detection }),
      ...(several === undefined ? {} : { detection_multichannel: several }),
    },
  };
};

/**
 * An edit of a project: the folder of its detection images, null for none,
 * and some of its settings. `needs` names the params that may not be left out.
 */
function projectEdit(needs: readonly string[]): ParamsCheck {
  return (params) => {
    const problem = fields(params, ["folder", "detection_images", "settings"]);
    if (problem !== null) {
      return refuse(problem);
    }
    const missing = needs.find((name) => params[name] === undefined);
    if (missing !== undefined) {
      return refuse(`${missing} is needed`);
    }
    const passed: Record<string, unknown> = { folder: params["folder"] };
    const detection = params["detection_images"];
    if (detection !== undefined) {
      if (detection !== null && !isAbsolutePath(detection)) {
        return refuse("detection_images must be the absolute path of a folder, or null");
      }
      passed["detection_images"] = detection;
    }
    const wrong = nameAndSettingsProblem({ settings: params["settings"] }, passed);
    return wrong === null ? { ok: true, params: passed } : refuse(wrong);
  };
}

const projectImportLegacy: ParamsCheck = (params) => {
  const problem = fields(params, ["folder", "sources", "name", "settings"]);
  if (problem !== null) {
    return refuse(problem);
  }
  const sources = params["sources"];
  if (!isRecord(sources)) {
    return refuse("sources must be an object of folders");
  }
  const extra = unknownField(sources, ["images", "detection_images", ...LEGACY_SOURCES]);
  if (extra !== null) {
    return refuse(`${extra} is not a folder of an older version`);
  }
  if (!isAbsolutePath(sources["images"])) {
    return refuse("sources.images must be the absolute path of a folder");
  }
  const folders: Record<string, string> = { images: sources["images"] };
  for (const source of ["detection_images", ...LEGACY_SOURCES]) {
    const given = sources[source];
    if (given === undefined) {
      continue;
    }
    if (!isAbsolutePath(given)) {
      return refuse(`sources.${source} must be the absolute path of a folder`);
    }
    folders[source] = given;
  }
  const passed: Record<string, unknown> = { folder: params["folder"], sources: folders };
  const wrong = nameAndSettingsProblem(params, passed);
  return wrong === null ? { ok: true, params: passed } : refuse(wrong);
};

const buildTiles: ParamsCheck = (params) => {
  const problem = fields(params, ["folder", "sections"]);
  if (problem !== null) {
    return refuse(problem);
  }
  const sections = params["sections"];
  if (sections === undefined) {
    return { ok: true, params: { folder: params["folder"] } };
  }
  if (!Array.isArray(sections) || sections.length === 0 || sections.length > SECTIONS_LIMIT || !sections.every(isStem)) {
    return refuse("sections must be a list of the names of sections");
  }
  return { ok: true, params: { folder: params["folder"], sections: [...sections] } };
};

/**
 * A step run in a project: for all its sections, or for those named. The
 * options of a step are left to the server, which takes them from the project.
 */
const stepInProject: ParamsCheck = (params) => {
  const extra = unknownField(params, ["project", "sections", "force"]);
  if (extra !== null) {
    return refuse(`${extra} is not a param of this method`);
  }
  if (!isAbsolutePath(params["project"])) {
    return refuse("project must be an absolute path");
  }
  const passed: Record<string, unknown> = { project: params["project"] };
  const { sections, force } = params;
  if (sections !== undefined) {
    if (!Array.isArray(sections) || sections.length === 0 || sections.length > SECTIONS_LIMIT || !sections.every(isStem)) {
      return refuse("sections must be a list of the names of sections");
    }
    passed["sections"] = [...sections];
  }
  if (force !== undefined) {
    if (typeof force !== "boolean") {
      return refuse("force must be true or false");
    }
    passed["force"] = force;
  }
  return { ok: true, params: passed };
};

const VERDICTS = ["accepted", "flagged"];

/** The project a review names, as it is passed on, or what is wrong with the params. */
function inProject(params: Params, more: readonly string[]): string | null {
  const extra = unknownField(params, ["project", ...more]);
  if (extra !== null) {
    return `${extra} is not a param of this method`;
  }
  return isAbsolutePath(params["project"]) ? null : "project must be an absolute path";
}

const reviewGet: ParamsCheck = (params) => {
  const problem = inProject(params, []);
  return problem === null ? { ok: true, params: { project: params["project"] } } : refuse(problem);
};

const reviewSet: ParamsCheck = (params) => {
  const problem = inProject(params, ["sections"]);
  if (problem !== null) {
    return refuse(problem);
  }
  const sections = params["sections"];
  if (!isRecord(sections) || Object.keys(sections).length === 0 || Object.keys(sections).length > SECTIONS_LIMIT) {
    return refuse("sections must name the sections and what is said of each");
  }
  const passed: Record<string, unknown> = {};
  for (const [stem, verdict] of Object.entries(sections)) {
    if (!isStem(stem) || !(verdict === null || (typeof verdict === "string" && VERDICTS.includes(verdict)))) {
      return refuse(`a section is ${VERDICTS.join(" or ")}, or null`);
    }
    passed[stem] = verdict;
  }
  return { ok: true, params: { project: params["project"], sections: passed } };
};

/** The labels of one section of a project, with the numbers a query of them takes. */
function labelParams(params: Params, numbers: readonly string[]): Checked {
  const problem = inProject(params, ["section", ...numbers]);
  if (problem !== null) {
    return refuse(problem);
  }
  if (!isStem(params["section"])) {
    return refuse("section must be the name of a section");
  }
  const passed: Record<string, unknown> = { project: params["project"], section: params["section"] };
  for (const name of numbers) {
    const value = params[name];
    if (typeof value !== "number" || !Number.isInteger(value)) {
      return refuse(`${name} must be a whole number`);
    }
    passed[name] = value;
  }
  return { ok: true, params: passed };
}

const labelOutlines: ParamsCheck = (params) => {
  if (params["max_size"] === undefined) {
    const problem = inProject(params, ["section", "max_size"]);
    return problem === null ? labelParams(params, []) : refuse(problem);
  }
  const checked = labelParams(params, ["max_size"]);
  const size = params["max_size"];
  const [least, most] = SLICE_SIZES;
  if (checked.ok && typeof size === "number" && (size < least || size > most)) {
    return refuse(`max_size must be a whole number from ${String(least)} to ${String(most)}`);
  }
  return checked;
};
const labelAt: ParamsCheck = (params) => labelParams(params, ["x", "y"]);

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

const labelsGet: ParamsCheck = (params) => labelParams(params, []);

const EDITS_LIMIT = 200;
const VERTICES_LIMIT = 500;

/** One edit of the labels of a section as it is passed on, or null when it is not written as one. */
function labelEdit(edit: unknown): Record<string, unknown> | null {
  if (!isRecord(edit) || unknownField(edit, ["kind", "polygon", "region"]) !== null) {
    return null;
  }
  const { kind, polygon, region } = edit;
  if (!Array.isArray(polygon) || polygon.length < 3 || polygon.length > VERTICES_LIMIT) {
    return null;
  }
  const corners: [number, number][] = [];
  for (const corner of polygon) {
    const [x, y]: unknown[] = Array.isArray(corner) ? corner : [];
    if (!Array.isArray(corner) || corner.length !== 2 || !isFiniteNumber(x) || !isFiniteNumber(y)) {
      return null;
    }
    corners.push([x, y]);
  }
  if (kind === "erase" && region === undefined) {
    return { kind, polygon: corners };
  }
  return kind === "repaint" && typeof region === "number" && Number.isInteger(region) && region > 0
    ? { kind, polygon: corners, region }
    : null;
}

const labelsSet: ParamsCheck = (params) => {
  const { edits, ...rest } = params;
  const checked = labelParams(rest, []);
  if (!checked.ok) {
    return checked;
  }
  const passed = Array.isArray(edits) && edits.length <= EDITS_LIMIT ? edits.map(labelEdit) : null;
  if (passed === null || passed.includes(null)) {
    return refuse("edits must be a list of erased and repainted polygons");
  }
  return { ok: true, params: { ...checked.params, edits: passed } };
};

/** The cut of the atlas a query names, as it is passed on, or what is wrong with it. */
function sliceParams(params: Params, more: readonly string[]): Checked {
  const extra = unknownField(params, ["ap", "angle_x", "angle_y", "hemisphere", "region", "tilt_model", "max_size", ...more]);
  if (extra !== null) {
    return refuse(`${extra} is not a param of this method`);
  }
  const passed: Record<string, unknown> = {};
  for (const name of ["ap", "angle_x", "angle_y", ...more]) {
    if (!isFiniteNumber(params[name])) {
      return refuse(`${name} must be a number`);
    }
    passed[name] = params[name];
  }
  const choices: readonly [string, readonly string[]][] = [
    ["hemisphere", SLICE_HEMISPHERES],
    ["region", REGIONS],
    ["tilt_model", TILT_MODELS],
  ];
  for (const [name, allowed] of choices) {
    const value = params[name];
    if (value !== undefined) {
      if (typeof value !== "string" || !allowed.includes(value)) {
        return refuse(`${name} must be one of ${allowed.join(", ")}`);
      }
      passed[name] = value;
    }
  }
  const size = params["max_size"];
  if (size !== undefined) {
    const [least, most] = SLICE_SIZES;
    if (!isFiniteNumber(size) || !Number.isInteger(size) || size < least || size > most) {
      return refuse(`max_size must be a whole number from ${String(least)} to ${String(most)}`);
    }
    passed["max_size"] = size;
  }
  return { ok: true, params: passed };
}

const atlasSlice: ParamsCheck = (params) => sliceParams(params, []);
const regionAt: ParamsCheck = (params) => sliceParams(params, ["x", "y"]);

const POSITION_FIELDS = ["section", "ap", "angle_x", "angle_y", "angles_linked", "region"];

const positionsSet: ParamsCheck = (params) => {
  const problem = fields(params, ["folder", "sections"]);
  if (problem !== null) {
    return refuse(problem);
  }
  const sections = params["sections"];
  if (!Array.isArray(sections) || sections.length > SECTIONS_LIMIT) {
    return refuse("sections must be a list of positions");
  }
  const passed: Record<string, unknown>[] = [];
  for (const position of sections) {
    if (!isRecord(position) || unknownField(position, POSITION_FIELDS) !== null || !isStem(position["section"])) {
      return refuse("each position names a section, its ap, its two angles, whether they are linked and its region");
    }
    const { section, ap, angle_x, angle_y, angles_linked, region } = position;
    if (!isFiniteNumber(ap) || !isFiniteNumber(angle_x) || !isFiniteNumber(angle_y) || typeof angles_linked !== "boolean") {
      return refuse("ap and the angles must be numbers, and angles_linked true or false");
    }
    if (typeof region !== "string" || !REGIONS.includes(region)) {
      return refuse(`region must be one of ${REGIONS.join(", ")}`);
    }
    passed.push({ section, ap, angle_x, angle_y, angles_linked, region });
  }
  return { ok: true, params: { folder: params["folder"], sections: passed } };
};

const tileMeta: ParamsCheck = (params) => {
  const problem = fields(params, ["folder", "stem", "detection"]);
  if (problem !== null) {
    return refuse(problem);
  }
  const detection = params["detection"];
  if (detection !== undefined && typeof detection !== "boolean") {
    return refuse("detection must be true or false");
  }
  return isStem(params["stem"])
    ? { ok: true, params: { folder: params["folder"], stem: params["stem"], detection: detection === true } }
    : refuse("stem must be the name of a section");
};

/** With no param the atlas of the settings is made ready; `age_range` names another by the age it is for. */
const atlasFetch: ParamsCheck = (params) => {
  if (unknownField(params, ["age_range"]) !== null) {
    return refuse("age_range is the only param of this method");
  }
  const range = params["age_range"];
  if (range === undefined) {
    return { ok: true, params: undefined };
  }
  return typeof range === "string" && AGES.includes(range)
    ? { ok: true, params: { age_range: range } }
    : refuse(`age_range must be one of ${AGES.join(", ")}`);
};

/** The settings the window may change: those its Setup screen shows, each by its section and its field. */
const SETTINGS = new Map(DEFAULTS_FIELDS.map((field) => [field.key, field]));
const SETTING_KEYS = [...SETTINGS.keys()].join(", ");

function isValueOf(key: string, value: unknown): boolean {
  const field = SETTINGS.get(key);
  if (field === undefined) {
    return false;
  }
  if (field.kind === "toggle") {
    return typeof value === "boolean";
  }
  return isFiniteNumber(value) && (!field.whole || Number.isInteger(value));
}

const settingsSet: ParamsCheck = (params) => {
  const values = params["values"];
  if (unknownField(params, ["values"]) !== null || !isRecord(values)) {
    return refuse("values must be an object of sections, and the only param");
  }
  const passed: Record<string, Record<string, unknown>> = {};
  let count = 0;
  for (const [section, fields] of Object.entries(values)) {
    if (!isRecord(fields)) {
      return refuse(`${section} must be an object of named values`);
    }
    const kept: Record<string, unknown> = {};
    for (const [name, value] of Object.entries(fields)) {
      const key = `${section}.${name}`;
      if (!SETTINGS.has(key)) {
        return refuse(`${key} is not a setting of the window, which are ${SETTING_KEYS}`);
      }
      if (!isValueOf(key, value)) {
        return refuse(`${key} is of another type than the setting takes`);
      }
      kept[name] = value;
      count += 1;
    }
    passed[section] = kept;
  }
  return count === 0 ? refuse("values must hold a setting") : { ok: true, params: { values: passed } };
};

/** A reset names its settings: one of everything would take what the window does not show as well. */
const settingsReset: ParamsCheck = (params) => {
  const keys = params["keys"];
  if (unknownField(params, ["keys"]) !== null || !Array.isArray(keys) || keys.length === 0) {
    return refuse("keys must be a list of settings, and the only param");
  }
  const named = keys.filter((key): key is string => typeof key === "string" && SETTINGS.has(key));
  return named.length === keys.length && new Set(named).size === named.length
    ? { ok: true, params: { keys: named } }
    : refuse(`keys must each be one of ${SETTING_KEYS}, and none twice`);
};

const updateCheck: ParamsCheck = (params) => {
  const check = params["check"];
  if (unknownField(params, ["check"]) !== null || (check !== undefined && typeof check !== "boolean")) {
    return refuse("check must be true or false, and the only param");
  }
  return { ok: true, params: { check: check === true } };
};

const chooseFolder: ParamsCheck = (params) => {
  if (unknownField(params, ["purpose"]) !== null || !isFolderPurpose(params["purpose"])) {
    return refuse(`purpose must be one of ${FOLDER_PURPOSES.join(", ")}, and the only param`);
  }
  return { ok: true, params: { purpose: params["purpose"] } };
};

const cancelJob: ParamsCheck = (params) => {
  if (unknownField(params, ["method"]) !== null || !isJobMethod(params["method"])) {
    return refuse(`method must be one of ${JOB_METHODS.join(", ")}, and the only param`);
  }
  return { ok: true, params: { method: params["method"] } };
};

/**
 * What each method open to the window accepts. Every method has an entry, so
 * one cannot be opened without saying what it takes.
 */
const PARAMS_CHECKS: Readonly<Record<Method, ParamsCheck>> = {
  ping: noParams,
  "config.get": noParams,
  "models.status": noParams,
  "atlas.status": noParams,
  "system.status": noParams,
  "models.fetch": noParams,
  "atlas.fetch": atlasFetch,
  "projects.recent": noParams,
  "projects.forget": folderOnly,
  "project.open": folderAndSections,
  "project.status": folderAndSections,
  "project.preview": projectPreview,
  "project.preview_edit": projectEdit([]),
  "project.set_settings": projectEdit(["settings"]),
  "project.set_detection_images": projectEdit(["detection_images"]),
  "project.create": projectCreate,
  "project.import_legacy": projectImportLegacy,
  "view.build_tiles": buildTiles,
  "view.tiles_status": buildTiles,
  "view.atlas_slice": atlasSlice,
  "view.region_at": regionAt,
  "review.positions.get": folderOnly,
  "review.positions.set": positionsSet,
  "settings.get": noParams,
  "settings.set": settingsSet,
  "settings.reset": settingsReset,
  "pipeline.max_projection": stepInProject,
  "pipeline.sharpen": stepInProject,
  "pipeline.estimate": stepInProject,
  "pipeline.align": stepInProject,
  "pipeline.detect": stepInProject,
  "pipeline.count": stepInProject,
  "pipeline.collate": stepInProject,
  "review.alignment.get": reviewGet,
  "review.alignment.set": reviewSet,
  "view.label_outlines": labelOutlines,
  "view.label_at": labelAt,
  "review.labels.get": labelsGet,
  "review.labels.set": labelsSet,
  "view.regions": reviewGet,
  "shell.restartServer": noParams,
  "shell.chooseFolder": chooseFolder,
  "shell.cancel": cancelJob,
  "shell.tileMeta": tileMeta,
  "shell.environment": noParams,
  "shell.buildEnvironment": noParams,
  "shell.stopEnvironment": noParams,
  "shell.update": updateCheck,
  "shell.applyUpdate": noParams,
};

function isServerMethod(method: unknown): method is ServerMethod {
  return SERVER_METHODS.some((allowed) => allowed === method);
}

function isShellMethod(method: unknown): method is ShellMethod {
  return SHELL_METHODS.some((allowed) => allowed === method);
}

function isJobMethod(method: unknown): method is JobMethod {
  return JOB_METHODS.some((allowed) => allowed === method);
}

function isFolderPurpose(purpose: unknown): purpose is FolderPurpose {
  return FOLDER_PURPOSES.some((allowed) => allowed === purpose);
}

function failure(error: Failure): InvokeOutcome {
  return { ok: false, error };
}

export interface Bridge {
  (method: unknown, params: unknown): Promise<InvokeOutcome>;
  /** Whether a folder is one the user chose in this window, or one of a project it was shown. */
  knowsFolder(folder: string): boolean;
}

/** The methods that act on the project of a folder the window was shown or chose. */
const KNOWN_FOLDER_METHODS: readonly ServerMethod[] = [
  "project.open",
  "project.status",
  "project.preview_edit",
  "project.set_settings",
  "project.set_detection_images",
  "projects.forget",
  "view.build_tiles",
  "view.tiles_status",
  "review.positions.get",
  "review.positions.set",
];

/** The methods that name the project they act on as `project`. */
const IN_PROJECT_METHODS: readonly ServerMethod[] = [
  "review.alignment.get",
  "review.alignment.set",
  "view.label_outlines",
  "view.label_at",
  "review.labels.get",
  "review.labels.set",
  "view.regions",
];

const UNKNOWN_FOLDER = "folder is not one chosen in this window or listed to it";

function folderOf(value: unknown): string | null {
  return isRecord(value) && typeof value["folder"] === "string" ? value["folder"] : null;
}

/**
 * Make what carries out the requests of the window. Only the methods of the
 * allowlist reach the server, and what comes back of a failure is its code
 * and message: the traceback the server attaches stays on this side.
 *
 * The bridge keeps the ids of the jobs it started and that are not answered
 * yet. `shell.cancel` names a method and never an id, so the window can stop
 * those jobs and no other request of the server.
 *
 * It also keeps the folders the user chose in a dialog and the folders of the
 * projects the server listed or answered with. A project is created only of
 * and in chosen folders, and opened, counted or forgotten only where it was
 * chosen or listed: the window cannot point the server at a path of its own
 * making. The same folders are the ones whose tiles the window is served.
 */
export function createBridge(targets: BridgeTargets): Bridge {
  const running = new Map<JobMethod, Set<RequestId>>();
  const chosen = new Set<string>();
  const listed = new Set<string>();

  function learn(method: ServerMethod, result: unknown): void {
    if (method === "projects.recent" && isRecord(result) && Array.isArray(result["projects"])) {
      for (const folder of result["projects"].map(folderOf)) {
        if (folder !== null) {
          listed.add(folder);
        }
      }
    }
    // The server answers with the folder as it keeps it, which can be spelled otherwise
    // than the one that was chosen.
    const made = method === "project.create" || method === "project.import_legacy";
    const folder = made || method === "project.open" ? folderOf(result) : null;
    if (folder !== null) {
      listed.add(folder);
    }
  }

  function knowsFolder(folder: string): boolean {
    return chosen.has(folder) || listed.has(folder);
  }

  function foldersProblem(method: ServerMethod, params: Params | undefined): string | null {
    const folder = params?.["folder"];
    if (method === "project.create" || method === "project.preview") {
      if (method === "project.create" && (typeof folder !== "string" || !chosen.has(folder))) {
        return "folder is not one chosen in this window";
      }
      for (const name of ["images", "detection_images"]) {
        const images = params?.[name];
        if (!(name !== "images" && images === undefined) && !(typeof images === "string" && chosen.has(images))) {
          return `${name} is not a folder chosen in this window`;
        }
      }
      return null;
    }
    if (method === "project.import_legacy") {
      if (typeof folder !== "string" || !chosen.has(folder)) {
        return "folder is not one chosen in this window";
      }
      const sources = params?.["sources"];
      const given = isRecord(sources) ? Object.entries(sources) : [];
      const strange = given.find(([, source]) => typeof source !== "string" || !chosen.has(source));
      return strange === undefined ? null : `sources.${strange[0]} is not a folder chosen in this window`;
    }
    if (STEP_METHODS.some((step) => step === method) || IN_PROJECT_METHODS.includes(method)) {
      const project = params?.["project"];
      return typeof project === "string" && knowsFolder(project) ? null : UNKNOWN_FOLDER;
    }
    if (KNOWN_FOLDER_METHODS.includes(method)) {
      const images = params?.["detection_images"];
      if (typeof images === "string" && !chosen.has(images)) {
        return "detection_images is not a folder chosen in this window";
      }
      return typeof folder === "string" && knowsFolder(folder) ? null : UNKNOWN_FOLDER;
    }
    return null;
  }

  async function askServer(method: ServerMethod, params: Params | undefined): Promise<InvokeOutcome> {
    const timeoutMs = TIME_LIMITS_MS[method];
    const request = targets.request(method, params, timeoutMs === undefined ? {} : { timeoutMs });
    let ids: Set<RequestId> | null = null;
    if (isJobMethod(method)) {
      ids = running.get(method) ?? new Set<RequestId>();
      running.set(method, ids.add(request.id));
    }
    try {
      const result = await request.result;
      learn(method, result);
      return { ok: true, result };
    } catch (error) {
      if (error instanceof RpcError) {
        return failure({ kind: "failed", code: error.code, message: error.message });
      }
      if (error instanceof RpcTimeoutError) {
        return failure({ kind: "unavailable", code: null, message: "The server did not answer in time" });
      }
      return failure({ kind: "unavailable", code: null, message: "The server is not running" });
    } finally {
      ids?.delete(request.id);
    }
  }

  async function cancel(method: JobMethod): Promise<InvokeOutcome> {
    const ids = [...(running.get(method) ?? [])];
    // The job answers its own request once it stopped; whether the server took the
    // cancelling is told there, so a cancel that fails is no failure of its own.
    await Promise.allSettled(ids.map((id) => targets.cancel(id)));
    return { ok: true, result: { cancelled: ids.length } };
  }

  const carryOut = async (method: unknown, params: unknown): Promise<InvokeOutcome> => {
    if (params !== undefined && !isRecord(params)) {
      return failure({ kind: "refused", code: -32602, message: "params must be an object of named values" });
    }
    if (!isShellMethod(method) && !isServerMethod(method)) {
      return failure({ kind: "refused", code: -32601, message: "This method is not open to the window" });
    }
    const checked = PARAMS_CHECKS[method](params ?? {});
    if (!checked.ok) {
      return failure({ kind: "refused", code: -32602, message: checked.problem });
    }
    if (isServerMethod(method)) {
      const problem = foldersProblem(method, checked.params);
      if (problem !== null) {
        return failure({ kind: problem === UNKNOWN_FOLDER ? "unknown-folder" : "refused", code: -32602, message: problem });
      }
      return askServer(method, checked.params);
    }
    const named = checked.params ?? {};
    switch (method) {
      case "shell.restartServer":
        targets.restartServer();
        return { ok: true, result: null };
      case "shell.environment":
        return { ok: true, result: (await targets.environment?.status()) ?? NOTHING_TO_BUILD };
      case "shell.buildEnvironment":
        return { ok: true, result: (await targets.environment?.build()) ?? NOTHING_TO_BUILD };
      case "shell.stopEnvironment":
        targets.environment?.stop();
        return { ok: true, result: null };
      case "shell.update":
        return { ok: true, result: (named["check"] === true ? await targets.updates?.check() : targets.updates?.status()) ?? NO_UPDATE };
      case "shell.applyUpdate":
        if ([...running.values()].some((ids) => ids.size > 0)) {
          return failure({ kind: "refused", code: null, message: "A job is running" });
        }
        targets.updates?.apply();
        return { ok: true, result: null };
      case "shell.chooseFolder": {
        const purpose = named["purpose"];
        if (!isFolderPurpose(purpose)) {
          return failure({ kind: "refused", code: -32602, message: "purpose is not one the window may name" });
        }
        const answer = await targets.chooseFolder(purpose);
        // A dialog answers with absolute paths; anything else is not passed on as a folder.
        if (answer === null || !isAbsolute(answer)) {
          return { ok: true, result: null };
        }
        chosen.add(answer);
        return { ok: true, result: answer };
      }
      case "shell.cancel": {
        const job = named["method"];
        if (!isJobMethod(job)) {
          return failure({ kind: "refused", code: -32602, message: "method is not a job the window may stop" });
        }
        return cancel(job);
      }
      case "shell.tileMeta": {
        const { folder, stem } = named;
        if (typeof folder !== "string" || typeof stem !== "string") {
          return failure({ kind: "refused", code: -32602, message: "folder and stem name the section" });
        }
        if (!knowsFolder(folder)) {
          return failure({ kind: "unknown-folder", code: -32602, message: UNKNOWN_FOLDER });
        }
        return { ok: true, result: await targets.readTileMeta(folder, stem, named["detection"] === true ? "detection" : "alignment") };
      }
    }
  };
  return Object.assign(carryOut, { knowsFolder });
}
