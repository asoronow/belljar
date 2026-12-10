import type { AgeRange } from "./ages.mjs";

export interface Choice<Value extends string> {
  readonly value: Value;
  readonly label: string;
}

export const AGE_CHOICES = [
  { value: "p4_6", label: "P4-6" },
  { value: "p7_10", label: "P7-10" },
  { value: "p11_17", label: "P11-17" },
  { value: "p18_27", label: "P18-27" },
  { value: "p28_55", label: "P28-55" },
  { value: "adult", label: "ADULT" },
] as const satisfies readonly Choice<AgeRange>[];

export const HEMISPHERE_CHOICES = [
  { value: "whole", label: "Whole section" },
  { value: "left", label: "Left half" },
  { value: "right", label: "Right half" },
] as const satisfies readonly Choice<string>[];

export const IMAGE_TYPE_CHOICES = [
  { value: "auto", label: "Automatic" },
  { value: "fluorescence", label: "Fluorescence" },
  { value: "brightfield", label: "Brightfield" },
] as const satisfies readonly Choice<string>[];

export type Age = (typeof AGE_CHOICES)[number]["value"];
export type Hemispheres = (typeof HEMISPHERE_CHOICES)[number]["value"];
export type ImageType = (typeof IMAGE_TYPE_CHOICES)[number]["value"];

export interface NewProjectForm {
  readonly images: string | null;
  readonly folder: string | null;
  readonly age: Age;
  /** The pixel size as it was typed. */
  readonly pixelSize: string;
  readonly hemispheres: Hemispheres;
  readonly imageType: ImageType;
}

export const EMPTY_FORM: NewProjectForm = {
  images: null,
  folder: null,
  age: "adult",
  pixelSize: "",
  hemispheres: "whole",
  imageType: "auto",
};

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

export type Need = "images" | "folder" | "pixelSize";

const NEED_TEXTS: Readonly<Record<Need, string>> = {
  images: "Choose the folder of images",
  folder: "Choose where to save the project",
  pixelSize: "Pixel size must be a number above 0, or left empty",
};

/** The one thing the form still needs before a project can be created, in the order of the form. */
export function needOf(form: NewProjectForm): Need | null {
  if (form.images === null) {
    return "images";
  }
  if (form.folder === null) {
    return "folder";
  }
  return pixelSizeOf(form.pixelSize).kind === "invalid" ? "pixelSize" : null;
}

export function needText(need: Need): string {
  return NEED_TEXTS[need];
}

export interface CreateParams {
  readonly [name: string]: unknown;
  readonly folder: string;
  readonly images: string;
  readonly settings: {
    readonly pixel_size_um: number | null;
    readonly age: Age;
    readonly image_type: ImageType;
    readonly hemispheres: Hemispheres;
  };
}

/** The params of `project.create` for a form that needs nothing more, or null. */
export function createParams(form: NewProjectForm): CreateParams | null {
  const pixel = pixelSizeOf(form.pixelSize);
  if (form.images === null || form.folder === null || pixel.kind === "invalid") {
    return null;
  }
  return {
    folder: form.folder,
    images: form.images,
    settings: {
      pixel_size_um: pixel.kind === "value" ? pixel.micrometres : null,
      age: form.age,
      image_type: form.imageType,
      hemispheres: form.hemispheres,
    },
  };
}

export function creatingText(current: number, total: number): string {
  return total > 0 ? `Reading image ${String(Math.min(current + 1, total))} of ${String(total)}` : "Reading the images";
}

export const CANCELLED_CODE = -32800;
