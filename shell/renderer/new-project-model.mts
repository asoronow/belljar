import { isRecord, type LegacySource } from "../api.mjs";
import type { AgeRange } from "../shared/ages.mjs";

/** One value a field is chosen among, with the words it is offered by. */
export interface Choice<Value extends string> {
  readonly value: Value;
  readonly label: string;
}

/** The ages a project is chosen among, youngest first. */
export const AGE_CHOICES = [
  { value: "p4_6", label: "P4-6" },
  { value: "p7_10", label: "P7-10" },
  { value: "p11_17", label: "P11-17" },
  { value: "p18_27", label: "P18-27" },
  { value: "p28_55", label: "P28-55" },
  { value: "adult", label: "ADULT" },
] as const satisfies readonly Choice<AgeRange>[];

/** What of the brain the sections of a project hold. */
export const HEMISPHERE_CHOICES = [
  { value: "whole", label: "Whole section" },
  { value: "left", label: "Left half" },
  { value: "right", label: "Right half" },
] as const satisfies readonly Choice<string>[];

/** The kinds of image a project is chosen among. */
export const IMAGE_TYPE_CHOICES = [
  { value: "auto", label: "Automatic" },
  { value: "fluorescence", label: "Fluorescence" },
  { value: "brightfield", label: "Brightfield" },
] as const satisfies readonly Choice<string>[];

/** The age of the brain of a project. */
export type Age = (typeof AGE_CHOICES)[number]["value"];
/** What of the brain the sections of a project hold. */
export type Hemispheres = (typeof HEMISPHERE_CHOICES)[number]["value"];
/** The kind of image the sections of a project are. */
export type ImageType = (typeof IMAGE_TYPE_CHOICES)[number]["value"];

/** The most characters the name of a project has, as the server takes it. */
export const NAME_LIMIT = 100;

/** What the form of a project holds, as the user chose and typed it. */
export interface NewProjectForm {
  /** The name as typed; null until the user types one, while the project is named after its folder. */
  readonly name: string | null;
  /** The folder of the images the sections are aligned by. */
  readonly images: string | null;
  /** The folder of the images the cells are detected in; null when they are the same images. */
  readonly detectionImages: string | null;
  /** Whether the detection images have several channels, each counted on its own. */
  readonly multichannel: boolean;
  readonly folder: string | null;
  readonly age: Age;
  /** The pixel size as typed. */
  readonly pixelSize: string;
  /** The pixel size of the detection images as typed; empty when it is worked out from the two sizes. */
  readonly detectionPixelSize: string;
  readonly hemispheres: Hemispheres;
  readonly imageType: ImageType;
}

/** The form before anything is chosen. */
export const EMPTY_FORM: NewProjectForm = {
  name: null,
  images: null,
  detectionImages: null,
  multichannel: false,
  folder: null,
  age: "adult",
  pixelSize: "",
  detectionPixelSize: "",
  hemispheres: "whole",
  imageType: "auto",
};

/** What a typed pixel size comes to: none, a number of micrometres, or nothing the server takes. */
export type PixelSize =
  | { readonly kind: "unset" }
  | { readonly kind: "value"; readonly micrometres: number }
  | { readonly kind: "invalid" };

/** Read a pixel size as typed: nothing leaves it unset, and only a number above 0 is one. */
export function pixelSizeOf(typed: string): PixelSize {
  const text = typed.trim().replace(",", ".");
  if (text === "") {
    return { kind: "unset" };
  }
  if (!/^(\d+\.?\d*|\.\d+)$/.test(text)) {
    return { kind: "invalid" };
  }
  const micrometres = Number(text);
  return Number.isFinite(micrometres) && micrometres > 0 ? { kind: "value", micrometres } : { kind: "invalid" };
}

/** The name the form shows: the one typed, or until then that of the folder the project is saved in. */
export function shownName(form: Pick<NewProjectForm, "name" | "folder">): string {
  return form.name ?? form.folder?.split(/[\\/]/).findLast((part) => part !== "") ?? "";
}

/** A field the form needs filled or corrected. */
export type Need = "name" | "images" | "folder" | "pixelSize" | "detectionPixelSize";

const NEED_TEXTS: Readonly<Record<Need, string>> = {
  name: "Give the project a name",
  images: "Choose the folder of alignment images",
  folder: "Choose where to save the project",
  pixelSize: "Pixel size must be a number above 0, or left empty",
  detectionPixelSize: "Detection pixel size must be a number above 0, or left empty",
};

/** The one thing the form still needs before a project can be created, in the order of the form. */
export function needOf(form: NewProjectForm): Need | null {
  if (form.name !== null && form.name.trim() === "") {
    return "name";
  }
  if (form.images === null) {
    return "images";
  }
  if (form.folder === null) {
    return "folder";
  }
  if (pixelSizeOf(form.pixelSize).kind === "invalid") {
    return "pixelSize";
  }
  return form.detectionImages !== null && pixelSizeOf(form.detectionPixelSize).kind === "invalid" ? "detectionPixelSize" : null;
}

/** The sentence that asks for what the form needs. */
export function needText(need: Need): string {
  return NEED_TEXTS[need];
}

/** The params of `project.create`. */
export interface CreateParams {
  readonly [name: string]: unknown;
  readonly folder: string;
  readonly images: string;
  readonly detection_images?: string;
  /** Left out for a project named after its folder. */
  readonly name?: string;
  readonly settings: {
    readonly pixel_size_um: number | null;
    readonly detection_pixel_size_um: number | null;
    readonly age: Age;
    readonly image_type: ImageType;
    readonly hemispheres: Hemispheres;
    readonly detection_multichannel: boolean;
  };
}

/** The params of `project.create` for a form that needs nothing more, or null. */
export function createParams(form: NewProjectForm): CreateParams | null {
  const pixel = pixelSizeOf(form.pixelSize);
  const detection = pixelSizeOf(form.detectionImages === null ? "" : form.detectionPixelSize);
  if (form.images === null || form.folder === null || pixel.kind === "invalid" || detection.kind === "invalid") {
    return null;
  }
  return {
    folder: form.folder,
    images: form.images,
    ...(form.detectionImages === null ? {} : { detection_images: form.detectionImages }),
    ...(form.name === null ? {} : { name: form.name.trim() }),
    settings: {
      pixel_size_um: pixel.kind === "value" ? pixel.micrometres : null,
      detection_pixel_size_um: detection.kind === "value" ? detection.micrometres : null,
      age: form.age,
      image_type: form.imageType,
      hemispheres: form.hemispheres,
      detection_multichannel: form.detectionImages !== null && form.multichannel,
    },
  };
}

/** The folders of a project of an older version that can be brought in, as the form names them. */
export const LEGACY_FOLDERS = [
  { source: "max", label: "Max projections" },
  { source: "sharpened", label: "Sharpened images" },
  { source: "alignment", label: "Alignment" },
  { source: "detections", label: "Detections" },
  { source: "counts", label: "Counts" },
] as const satisfies readonly { readonly source: LegacySource; readonly label: string }[];

/** The folders of an older version the user chose, by what they hold. */
export type LegacyFolders = Readonly<Partial<Record<LegacySource, string>>>;

/** The params of `project.import_legacy`. */
export interface ImportParams {
  readonly [name: string]: unknown;
  readonly folder: string;
  readonly sources: LegacyFolders & { readonly images: string; readonly detection_images?: string };
  readonly name?: string;
  readonly settings: CreateParams["settings"];
}

/** The params of `project.import_legacy` for a form that needs nothing more, or null. */
export function importParams(form: NewProjectForm, folders: LegacyFolders): ImportParams | null {
  const create = createParams(form);
  if (create === null) {
    return null;
  }
  const { folder, images, detection_images: detection, name, settings } = create;
  return { folder, sources: { ...folders, images, ...(detection === undefined ? {} : { detection_images: detection }) }, ...(name === undefined ? {} : { name }), settings };
}

/** What the form tells of an import under way. */
export function importingText(current: number, total: number, message: string): string {
  if (total <= 0) {
    return "Reading the images";
  }
  const verb = message.startsWith("Importing") ? "Importing section" : "Reading image";
  return `${verb} ${String(Math.min(current + 1, total))} of ${String(total)}`;
}

/** What an import left behind, as the form lists it. */
export interface NotImported {
  /** The first of the items not brought in, each as a line. */
  readonly lines: readonly string[];
  /** How many more there are than the lines say. */
  readonly more: number;
}

const NOT_IMPORTED_SHOWN = 5;

/** What an import says it did not bring in, from the answer of `project.import_legacy`. */
export function notImportedOf(result: unknown): NotImported {
  const report = isRecord(result) ? result["import"] : null;
  const unmatched = isRecord(report) && Array.isArray(report["unmatched"]) ? report["unmatched"] : [];
  const lines: string[] = [];
  for (const item of unmatched) {
    if (!isRecord(item) || typeof item["reason"] !== "string" || typeof item["source"] !== "string") {
      continue;
    }
    const { file, section, source, reason } = item;
    const label = LEGACY_FOLDERS.find((folder) => folder.source === source)?.label ?? source;
    const what = typeof file === "string" ? file : typeof section === "string" ? `${section}, ${label.toLowerCase()}` : label;
    lines.push(`${what}: ${reason}`);
  }
  return { lines: lines.slice(0, NOT_IMPORTED_SHOWN), more: Math.max(0, lines.length - NOT_IMPORTED_SHOWN) };
}

/** The banner of an import that left items behind. */
export function notImportedText(count: number): string {
  return count === 1 ? "Imported. 1 item was not brought in" : `Imported. ${String(count)} items were not brought in`;
}

/** What the form tells of a creation under way. */
export function creatingText(current: number, total: number): string {
  return total > 0 ? `Reading image ${String(Math.min(current + 1, total))} of ${String(total)}` : "Reading the images";
}

/** What each set of images is for and the kinds of file it is read from, shown under its folder. */
export const IMAGE_HINTS = {
  alignment: "DAPI or Nissl · TIFF, PNG, JPEG · one channel or RGB · 8 or 16-bit · one-channel stacks are max projected",
  detection: "The channel(s) cells are counted in · TIFF, PNG, JPEG · 8 or 16-bit · stacks are max projected",
} as const;

const EDIT_HASH = "#edit-project/";

/** The hash of the form that edits a project. */
export function editHash(folder: string): string {
  return `${EDIT_HASH}${encodeURIComponent(folder)}`;
}

/** The folder of the project a hash asks to edit, or null when it names none. */
export function folderOfEditHash(hash: string): string | null {
  if (!hash.startsWith(EDIT_HASH) || hash.length === EDIT_HASH.length) {
    return null;
  }
  try {
    return decodeURIComponent(hash.slice(EDIT_HASH.length));
  } catch {
    return null;
  }
}

function folderOf(image: unknown): string | null {
  const source = isRecord(image) && typeof image["source"] === "string" ? image["source"] : null;
  return source === null ? null : source.replace(/[\\/][^\\/]*$/, "");
}

function choiceOf<Value extends string>(choices: readonly Choice<Value>[], value: unknown): Value | null {
  return choices.find((choice) => choice.value === value)?.value ?? null;
}

/** The form of an existing project, from the answer to opening it; null when it is no such answer. */
export function formOfProject(opened: unknown): NewProjectForm | null {
  const settings = isRecord(opened) ? opened["settings"] : null;
  const sections: unknown = isRecord(opened) ? opened["sections"] : null;
  if (!isRecord(opened) || !isRecord(settings) || !Array.isArray(sections) || typeof opened["folder"] !== "string" || typeof opened["name"] !== "string") {
    return null;
  }
  const first: unknown = sections[0];
  const age = choiceOf(AGE_CHOICES, settings["age"]);
  const hemispheres = choiceOf(HEMISPHERE_CHOICES, settings["hemispheres"]);
  const imageType = choiceOf(IMAGE_TYPE_CHOICES, settings["image_type"]);
  if (age === null || hemispheres === null || imageType === null) {
    return null;
  }
  const typed = (size: unknown): string => (typeof size === "number" ? String(size) : "");
  return {
    name: opened["name"],
    images: folderOf(first),
    detectionImages: isRecord(first) ? folderOf(first["detection"]) : null,
    multichannel: settings["detection_multichannel"] === true,
    folder: opened["folder"],
    age,
    pixelSize: typed(settings["pixel_size_um"]),
    detectionPixelSize: typed(settings["detection_pixel_size_um"]),
    hemispheres,
    imageType,
  };
}

/** The params of an edit of a project. */
export interface EditParams {
  readonly [name: string]: unknown;
  readonly folder: string;
  readonly settings: CreateParams["settings"];
  /** The folder of the detection images, or null for none; left out when they stay as they are. */
  readonly detection_images?: string | null;
}

/** What an edit of a project asks of the server, for a form that needs nothing more; null otherwise. */
export function editParams(before: NewProjectForm, form: NewProjectForm): EditParams | null {
  const create = createParams(form);
  if (create === null) {
    return null;
  }
  return {
    folder: create.folder,
    settings: create.settings,
    ...(form.detectionImages === before.detectionImages ? {} : { detection_images: form.detectionImages }),
  };
}

/** The name an edit gives a project, or null when it keeps the one it has. */
export function renameOf(before: NewProjectForm, form: NewProjectForm): string | null {
  const name = form.name?.trim() ?? "";
  return name === "" || name === before.name ? null : name;
}

const REDO_LABELS: Readonly<Record<string, string>> = {
  max_projection: "Max projection",
  sharpen: "Sharpen",
  estimate: "Estimate",
  align: "Align",
  detect: "Detect",
  count: "Count",
};

/** The steps an edit has done again, from the answer to previewing it. */
export function redoOf(result: unknown): readonly string[] {
  const redo: unknown = isRecord(result) ? result["redo"] : null;
  return Array.isArray(redo) ? redo.filter((step) => typeof step === "string") : [];
}

/** What saving an edit leads to, in one line. */
export function redoText(redo: readonly string[]): string {
  if (redo.length === 0) {
    return "No step needs to run again";
  }
  const steps = redo.map((step) => REDO_LABELS[step] ?? step).join(", ");
  return `${steps} will need to run again · existing results are kept until then`;
}
