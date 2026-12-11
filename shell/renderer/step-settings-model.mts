import { isRecord } from "../api.mjs";

/** The steps a project keeps settings of. */
export const SETTINGS_STEPS = ["sharpen", "detect", "count"] as const;
/** A step a project keeps settings of. */
export type SettingsStep = (typeof SETTINGS_STEPS)[number];

/** Whether a step, by its name, is one a project keeps settings of. */
export function isSettingsStep(step: string): step is SettingsStep {
  return SETTINGS_STEPS.some((known) => known === step);
}

/** What finds the cells: one of the two models of the app, or a file of the user's own. */
export type DetectModel = "cell_bodies" | "nuclei" | "custom";
/** The rule by which a cell of one channel and a cell of another are the same cell. */
export type CountRule = "centroid_distance" | "iou" | "centroid_in_box";

/** How detection images are sharpened; a number is held as it is typed. */
export interface SharpenForm {
  readonly equalize: boolean;
  readonly radius: string;
  readonly amount: string;
}

/** How cells are detected; a number is held as it is typed. */
export interface DetectForm {
  readonly model: DetectModel;
  /** The file of a custom model; null while none is chosen. */
  readonly modelPath: string | null;
  readonly tileSize: string;
  readonly confidence: string;
  readonly minArea: string;
  readonly maxEccentricity: string;
}

/** How cells are counted; the threshold is held as it is typed, and is empty for a rule that has none. */
export interface CountForm {
  readonly includeLayers: boolean;
  readonly rule: CountRule;
  readonly threshold: string;
}

/** The settings of the three steps, as a dialog shows and changes them. */
export interface StepForms {
  readonly sharpen: SharpenForm;
  readonly detect: DetectForm;
  readonly count: CountForm;
}

/** The threshold a rule has when none is stated: micrometres between the centres, or the share of the boxes that overlaps. */
export const RULE_THRESHOLDS: Readonly<Record<CountRule, string>> = { centroid_distance: "10", iou: "0.5", centroid_in_box: "" };

/** The settings a project starts with, while the application settings are as they came. */
export const STARTING_FORMS: StepForms = {
  sharpen: { equalize: true, radius: "3", amount: "2" },
  detect: { model: "cell_bodies", modelPath: null, tileSize: "640", confidence: "0.5", minArea: "200", maxEccentricity: "0.95" },
  count: { includeLayers: true, rule: "centroid_distance", threshold: RULE_THRESHOLDS.centroid_distance },
};

/** What the detection model is chosen among, in the order shown. */
export const MODEL_CHOICES = [
  { value: "cell_bodies", label: "Cell bodies" },
  { value: "nuclei", label: "Nuclei" },
  { value: "custom", label: "Custom" },
] as const satisfies readonly { readonly value: DetectModel; readonly label: string }[];

/** The rules the count is offered, in the order shown. */
export const RULE_CHOICES = [
  { value: "centroid_distance", label: "Centre distance" },
  { value: "iou", label: "Overlap" },
] as const satisfies readonly { readonly value: CountRule; readonly label: string }[];

/** The title of the dialog of each step. */
export const SETTINGS_TITLES: Readonly<Record<SettingsStep, string>> = {
  sharpen: "Sharpen settings",
  detect: "Detect settings",
  count: "Count settings",
};

function text(value: unknown): string | null {
  return typeof value === "number" && Number.isFinite(value) ? String(value) : null;
}

function isRule(value: unknown): value is CountRule {
  return value === "centroid_distance" || value === "iou" || value === "centroid_in_box";
}

/**
 * The settings the steps of a project run by, from the answer to opening it;
 * null when the answer tells none.
 */
export function parseStepSettings(opened: unknown): StepForms | null {
  const told = isRecord(opened) ? opened["step_settings"] : null;
  if (!isRecord(told)) {
    return null;
  }
  const { sharpen, detect, count } = told;
  if (!isRecord(sharpen) || !isRecord(detect) || !isRecord(count)) {
    return null;
  }
  const [radius, amount] = [text(sharpen["radius"]), text(sharpen["amount"])];
  const [tileSize, confidence, minArea, maxEccentricity] = ["tile_size", "confidence", "min_area", "max_eccentricity"].map((name) => text(detect[name]));
  const rule = count["colocalization_method"];
  if (typeof sharpen["equalize"] !== "boolean" || typeof count["include_layers"] !== "boolean" || !isRule(rule)) {
    return null;
  }
  if (radius == null || amount == null || tileSize == null || confidence == null || minArea == null || maxEccentricity == null) {
    return null;
  }
  const modelPath = typeof detect["model_path"] === "string" ? detect["model_path"] : null;
  return {
    sharpen: { equalize: sharpen["equalize"], radius, amount },
    detect: { model: modelPath !== null ? "custom" : detect["model"] === "nuclei" ? "nuclei" : "cell_bodies", modelPath, tileSize, confidence, minArea, maxEccentricity },
    count: { includeLayers: count["include_layers"], rule, threshold: text(count["colocalization_threshold"]) ?? "" },
  };
}

/**
 * The settings a project has when it states none of its own, from the answer
 * of the application settings: those of the detection follow what the user
 * set there.
 */
export function startingForms(settings: unknown): StepForms {
  const told = (part: string): Record<string, unknown> => {
    const nested = isRecord(settings) && isRecord(settings[part]) ? settings[part]["detection"] : null;
    return isRecord(nested) ? nested : {};
  };
  const detection = { ...told("defaults"), ...told("values") };
  const start = STARTING_FORMS.detect;
  return {
    ...STARTING_FORMS,
    detect: {
      ...start,
      tileSize: text(detection["tile_size"]) ?? start.tileSize,
      confidence: text(detection["confidence_threshold"]) ?? start.confidence,
      minArea: text(detection["area_threshold"]) ?? start.minArea,
      maxEccentricity: text(detection["eccentricity_threshold"]) ?? start.maxEccentricity,
    },
  };
}

/** One number of a dialog: where it is held, how it is named, and the values it takes. */
export interface NumberSpec<Key extends string = string> {
  readonly key: Key;
  readonly label: string;
  readonly unit?: string;
  /** The values it takes, in words that end the sentence "<label> is ...". */
  readonly takes: string;
  /** Whether the server takes a value for it. */
  fits(value: number): boolean;
}

const anyNumber = (): boolean => true;
const aboveZero = (value: number): boolean => value > 0;
const share = (value: number): boolean => value > 0 && value < 1;

/** The numbers of the Sharpen dialog, in the order they are shown. */
export const SHARPEN_NUMBERS: readonly NumberSpec<"radius" | "amount">[] = [
  { key: "radius", label: "Radius", unit: "px", takes: "a number", fits: anyNumber },
  { key: "amount", label: "Amount", takes: "a number", fits: anyNumber },
];

/** The numbers of the Detect dialog, in the order they are shown. */
export const DETECT_NUMBERS: readonly NumberSpec<"tileSize" | "confidence" | "minArea" | "maxEccentricity">[] = [
  { key: "tileSize", label: "Tile size", unit: "px", takes: "a whole number above 0", fits: (value) => Number.isInteger(value) && value > 0 },
  { key: "confidence", label: "Confidence", takes: "above 0 and below 1", fits: share },
  { key: "minArea", label: "Minimum area", unit: "px²", takes: "above 0", fits: aboveZero },
  { key: "maxEccentricity", label: "Maximum eccentricity", takes: "above 0 and below 1", fits: share },
];

/** The smallest share of overlap the server takes for the overlap rule. */
const OVERLAP_FLOOR = 0.05;

/** The threshold of a counting rule; null for a rule that has none. */
export function thresholdSpec(rule: CountRule): NumberSpec<"threshold"> | null {
  if (rule === "centroid_distance") {
    return { key: "threshold", label: "Distance", unit: "µm", takes: "above 0", fits: aboveZero };
  }
  if (rule === "iou") {
    return { key: "threshold", label: "Overlap", unit: "of the area", takes: `from ${String(OVERLAP_FLOOR)} to below 1`, fits: (value) => value >= OVERLAP_FLOOR && value < 1 };
  }
  return null;
}

/** The number typed into a field; NaN for what is no plain number. A comma is read as the decimal point. */
export function numberOf(typed: string): number {
  const trimmed = typed.trim().replace(",", ".");
  return /^[+-]?(?:\d+\.?\d*|\.\d+)$/.test(trimmed) ? Number(trimmed) : Number.NaN;
}

function numbersOf(step: SettingsStep, forms: StepForms): readonly { readonly spec: NumberSpec; readonly typed: string }[] {
  if (step === "sharpen") {
    return SHARPEN_NUMBERS.map((spec) => ({ spec, typed: forms.sharpen[spec.key] }));
  }
  if (step === "detect") {
    return DETECT_NUMBERS.map((spec) => ({ spec, typed: forms.detect[spec.key] }));
  }
  const spec = thresholdSpec(forms.count.rule);
  return spec === null ? [] : [{ spec, typed: forms.count.threshold }];
}

/** A value of a dialog the server would not take. */
export interface SettingsProblem {
  /** The field that holds it. */
  readonly key: string;
  /** What the field takes, in one sentence. */
  readonly text: string;
}

/** The first value of the settings of a step that the server would not take; null when it takes them all. */
export function settingsProblem(step: SettingsStep, forms: StepForms): SettingsProblem | null {
  if (step === "detect" && forms.detect.model === "custom" && forms.detect.modelPath === null) {
    return { key: "modelPath", text: "Choose the model file" };
  }
  for (const { spec, typed } of numbersOf(step, forms)) {
    const value = numberOf(typed);
    if (!Number.isFinite(value) || !spec.fits(value)) {
      return { key: spec.key, text: `${spec.label} is ${spec.takes}` };
    }
  }
  return null;
}

type Sent = Record<string, unknown>;

const differs = (before: string, after: string): boolean => numberOf(before) !== numberOf(after);

function sharpenChanges(before: SharpenForm, after: SharpenForm): Sent {
  return {
    ...(before.equalize === after.equalize ? {} : { equalize: after.equalize }),
    ...(differs(before.radius, after.radius) ? { radius: numberOf(after.radius) } : {}),
    ...(differs(before.amount, after.amount) ? { amount: numberOf(after.amount) } : {}),
  };
}

function modelChanges(before: DetectForm, after: DetectForm): Sent {
  if (after.model === "custom") {
    return before.modelPath === after.modelPath ? {} : { model_path: after.modelPath };
  }
  // The server uses a file of the user's in place of its own model for as long as one is stated.
  return { ...(before.model === "custom" ? { model_path: null } : {}), ...(before.model === after.model ? {} : { model: after.model }) };
}

function detectChanges(before: DetectForm, after: DetectForm): Sent {
  return {
    ...modelChanges(before, after),
    ...(differs(before.tileSize, after.tileSize) ? { tile_size: numberOf(after.tileSize) } : {}),
    ...(differs(before.confidence, after.confidence) ? { confidence: numberOf(after.confidence) } : {}),
    ...(differs(before.minArea, after.minArea) ? { min_area: numberOf(after.minArea) } : {}),
    ...(differs(before.maxEccentricity, after.maxEccentricity) ? { max_eccentricity: numberOf(after.maxEccentricity) } : {}),
  };
}

function countChanges(before: CountForm, after: CountForm): Sent {
  const sameRule = before.rule === after.rule && (thresholdSpec(after.rule) === null || !differs(before.threshold, after.threshold));
  return {
    ...(before.includeLayers === after.includeLayers ? {} : { include_layers: after.includeLayers }),
    // A threshold belongs to its rule: the two are stated together.
    ...(sameRule ? {} : { colocalization_method: after.rule, colocalization_threshold: thresholdSpec(after.rule) === null ? null : numberOf(after.threshold) }),
  };
}

/** What makes a project state nothing of its own for a step: null leaves an option to the application settings. */
const UNSTATED: Readonly<Record<SettingsStep, Sent>> = {
  sharpen: { equalize: true, radius: 3, amount: 2 },
  detect: { model: null, model_path: null, confidence: null, tile_size: null, min_area: null, max_eccentricity: null },
  count: { include_layers: true, colocalization_method: "centroid_distance", colocalization_threshold: null },
};

function changes(step: SettingsStep, before: StepForms, after: StepForms): Sent {
  if (step === "sharpen") {
    return sharpenChanges(before.sharpen, after.sharpen);
  }
  return step === "detect" ? detectChanges(before.detect, after.detect) : countChanges(before.count, after.count);
}

/** The values a dialog opens with or is reset to, which its changes are told against. */
export interface SettingsBase {
  /** The values the dialog shows at that moment. */
  readonly forms: StepForms;
  /** True once the step is put back to its defaults: saving then takes away what the project states of it. */
  readonly reset: boolean;
}

/**
 * The partial update of the settings of a project that saving a dialog
 * sends: only the changed settings, or after a reset every setting of the step.
 * Null when there is nothing to save, or a value the server would not take.
 */
export function settingsParams(step: SettingsStep, base: SettingsBase, forms: StepForms): Readonly<Record<string, unknown>> | null {
  if (settingsProblem(step, forms) !== null) {
    return null;
  }
  const changed = changes(step, base.forms, forms);
  if (!base.reset && Object.keys(changed).length === 0) {
    return null;
  }
  return { [step]: base.reset ? { ...UNSTATED[step], ...changed } : changed };
}

function named(label: string, value: string): string {
  return `${label} ${value}`;
}

const onOff = (on: boolean): string => (on ? "on" : "off");

/**
 * The settings of a step that are not what a project starts with, each as a
 * few words, for the step to tell beside its Settings control.
 */
export function changedSettings(step: SettingsStep, starting: StepForms, forms: StepForms): readonly string[] {
  const told: string[] = [];
  if (step === "sharpen") {
    if (forms.sharpen.equalize !== starting.sharpen.equalize) {
      told.push(named("Equalization", onOff(forms.sharpen.equalize)));
    }
  } else if (step === "detect") {
    if (forms.detect.model !== starting.detect.model) {
      told.push(MODEL_CHOICES.find((choice) => choice.value === forms.detect.model)?.label ?? "");
    }
  } else {
    if (forms.count.includeLayers !== starting.count.includeLayers) {
      told.push(named("Layers", onOff(forms.count.includeLayers)));
    }
    if (forms.count.rule !== starting.count.rule) {
      told.push(RULE_CHOICES.find((choice) => choice.value === forms.count.rule)?.label ?? "Centre in box");
    }
  }
  const before = new Map(numbersOf(step, starting).map(({ spec, typed }) => [spec.label, typed]));
  for (const { spec, typed } of numbersOf(step, forms)) {
    const was = before.get(spec.label);
    if (was === undefined || differs(was, typed)) {
      told.push(named(spec.label, spec.unit === undefined || spec.unit.includes(" ") ? typed : `${typed} ${spec.unit}`));
    }
  }
  return told;
}
