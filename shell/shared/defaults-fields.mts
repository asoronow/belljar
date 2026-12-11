/**
 * The few settings of the server a user changes from the Setup screen. Each
 * is named as the server names it, by its section and its field. The bounds
 * are those of the server, but for the least size of a tile: the server sets
 * none, and the window takes no tile under one pixel.
 */

interface FieldBase {
  /** The section and the field, joined by a dot, as the server names the setting. */
  readonly key: string;
  readonly label: string;
}

export interface NumberField extends FieldBase {
  readonly kind: "number";
  readonly least: number;
  /** Null where the server sets no upper bound. */
  readonly most: number | null;
  readonly whole: boolean;
  readonly unit: string | null;
}

export interface ToggleField extends FieldBase {
  readonly kind: "toggle";
}

export type DefaultsField = NumberField | ToggleField;
export type FieldValue = number | boolean;

export const DEFAULTS_FIELDS: readonly DefaultsField[] = [
  { key: "detection.confidence_threshold", label: "Detection confidence", kind: "number", least: 0, most: 1, whole: false, unit: null },
  { key: "detection.tile_size", label: "Detection tile", kind: "number", least: 1, most: null, whole: true, unit: "px" },
  { key: "align.torch_threads", label: "Alignment threads", kind: "number", least: 1, most: null, whole: true, unit: null },
  { key: "align.fetch_weights", label: "Download missing files when a run needs them", kind: "toggle" },
];
