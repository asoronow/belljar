import { isRecord } from "../api.mjs";
import type { Size } from "../shared/pyramid.mjs";
import type { Due } from "./projects-model.mjs";
import type { Mark } from "./setup-model.mjs";
import type { ChannelSetting } from "./viewer-model.mjs";

const DETECTIONS_HASH = "#detections/";

/** The hash of the review of the detections of a project. */
export function detectionsHash(folder: string): string {
  return `${DETECTIONS_HASH}${encodeURIComponent(folder)}`;
}

/** The folder a hash of the review of detections names, or null when it names none. */
export function folderOfDetectionsHash(hash: string): string | null {
  if (!hash.startsWith(DETECTIONS_HASH) || hash.length === DETECTIONS_HASH.length) {
    return null;
  }
  try {
    return decodeURIComponent(hash.slice(DETECTIONS_HASH.length));
  } catch {
    return null;
  }
}

/** One section as the review of detections shows it. */
export interface DetectedSection {
  readonly stem: string;
  /** Whether the detect step has run for it; a section without detections has nothing to show. */
  readonly detected: boolean;
  /** Whether the detect step has to run for it again: the detections shown are of before a change. */
  readonly stale: boolean;
}

/** How a section stands in the review of detections. */
export type DetectedState = "detected" | "waiting" | "stale";

const MARKS: Readonly<Record<DetectedState, Mark>> = {
  detected: { tone: "good", icon: "check", word: "DETECTED" },
  waiting: { tone: "plain", icon: "lock", word: "NOT DETECTED" },
  stale: { tone: "warn", icon: "alert", word: "OUT OF DATE" },
};

/** How a section stands: without detections, with ones of before a change, or with its own. */
export function detectedState(section: DetectedSection): DetectedState {
  if (!section.detected) {
    return "waiting";
  }
  return section.stale ? "stale" : "detected";
}

/** The status mark of a section in the row of the review. */
export function detectedMark(section: DetectedSection): Mark {
  return MARKS[detectedState(section)];
}

/**
 * The sections of a project that have a detection image, from the answer to
 * opening it, in its order, each with whether its cells were detected.
 *
 * @param due - The sections each step has to do again, as the status of the project tells them.
 */
export function parseDetectedSections(opened: unknown, due: Due): readonly DetectedSection[] {
  const sections: readonly unknown[] = isRecord(opened) && Array.isArray(opened["sections"]) ? opened["sections"] : [];
  const read: DetectedSection[] = [];
  for (const section of sections) {
    if (!isRecord(section) || typeof section["stem"] !== "string" || !isRecord(section["detection"])) {
      continue;
    }
    const detect = isRecord(section["steps"]) ? section["steps"]["detect"] : null;
    read.push({
      stem: section["stem"],
      detected: isRecord(detect) && detect["status"] === "done",
      stale: due.get("detect")?.has(section["stem"]) === true,
    });
  }
  return read;
}

/** The detected section a step before or after `from`, or `from` itself at either end. */
export function detectedNeighbour(sections: readonly DetectedSection[], from: string | null, by: -1 | 1): string | null {
  const detected = sections.filter((section) => section.detected);
  const at = detected.findIndex((section) => section.stem === from);
  return detected[at + by]?.stem ?? from;
}

/** A cell as the left, top, right and bottom edge of its box, in pixels of the image it was detected in. */
export type Box = readonly [left: number, top: number, right: number, bottom: number];

/** The cells detected in one channel of a section, in an image of the size given. */
export interface ChannelDetections extends Size {
  /** The channel of the detection image, counted from 0. */
  readonly channel: number;
  readonly count: number;
  readonly boxes: readonly Box[];
}

/** The cells detected in a section, channel by channel. */
export interface Detections {
  readonly count: number;
  readonly channels: readonly ChannelDetections[];
}

function isBox(value: unknown): value is Box {
  return Array.isArray(value) && value.length === 4 && value.every((edge) => typeof edge === "number");
}

function whole(value: unknown): number | null {
  return typeof value === "number" && Number.isInteger(value) && value >= 0 ? value : null;
}

/** The detections of a section from the answer of the server; null when it is no such answer. */
export function parseDetections(result: unknown): Detections | null {
  const count = isRecord(result) ? whole(result["count"]) : null;
  if (!isRecord(result) || count === null || !Array.isArray(result["channels"])) {
    return null;
  }
  const listed: readonly unknown[] = result["channels"];
  const channels: ChannelDetections[] = [];
  for (const told of listed) {
    if (!isRecord(told) || !Array.isArray(told["boxes"])) {
      return null;
    }
    const boxes: readonly unknown[] = told["boxes"];
    const [channel, width, height, cells] = ["channel", "width", "height", "count"].map((name) => whole(told[name]));
    if (!boxes.every(isBox) || channel == null || width == null || height == null || cells == null || width === 0 || height === 0) {
      return null;
    }
    channels.push({ channel, width, height, count: cells, boxes });
  }
  return { count, channels };
}

function cellsText(count: number): string {
  return `${count.toLocaleString("en-US")} ${count === 1 ? "cell" : "cells"}`;
}

/** The count of the channel shown, and beside it that of the section when it has several channels. */
export function countText(detections: Detections, shown: ChannelDetections | null): string {
  if (shown === null) {
    return cellsText(detections.count);
  }
  return detections.channels.length > 1 ? `${cellsText(shown.count)} · ${detections.count.toLocaleString("en-US")} in the section` : cellsText(shown.count);
}

/** How many of the sections that have a detection image have detections. */
export function detectedSummary(sections: readonly DetectedSection[]): string {
  return `${String(sections.filter((section) => section.detected).length)} / ${String(sections.length)} detected`;
}

/**
 * The channels of the detection image as the review shows them: the one
 * whose cells are drawn, in gray, and no other.
 */
export function channelsShowing(count: number, channel: number): ChannelSetting[] {
  return Array.from({ length: count }, (_setting, index) => ({ visible: count === 1 || index === channel, tint: [1, 1, 1] }));
}
