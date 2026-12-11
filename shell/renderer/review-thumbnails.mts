import type { InvokeOutcome, ShellApi } from "../api.mjs";
import { fitWithin, parseOutlines, thumbnailTiles } from "./alignment-model.mjs";
import { tilesAnswer } from "./section-model.mjs";
import { defaultChannels, isGray, tileUrl, tilesBase, tintCss } from "./viewer-model.mjs";

/** The size of a thumbnail on the screen; it is drawn at twice that for a dense screen. */
export const THUMBNAIL = { width: 120, height: 80 };
const DENSITY = 2;
/** The longer side the outlines of a thumbnail are asked for at. */
const OUTLINES_SIZE = 256;
/** How far outside the strip a section is drawn ahead of being scrolled to. */
const AHEAD = "160px";

/** The small pictures of the sections of one project, each drawn when it comes into view. */
export interface Thumbnails {
  /**
   * The picture of a section: the same element each time it is asked for,
   * empty until the section comes into view, ready, with its tiles.
   */
  of(stem: string, ready: boolean): HTMLCanvasElement;
  /** Show the sections of a project, or of none; what was drawn of another is let go. */
  open(folder: string | null): void;
  /** Draw a section again, whose tiles or outlines have changed. */
  refresh(stem: string): void;
}

interface Kept {
  readonly canvas: HTMLCanvasElement;
  ready: boolean;
  seen: boolean;
  /** Counts the drawings of the section, so that one begun before a refresh draws nothing. */
  drawing: number;
  drawn: boolean;
}

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.addEventListener("load", () => {
      resolve(image);
    });
    image.addEventListener("error", () => {
      reject(new Error("the tile did not load"));
    });
    image.src = url;
  });
}

/** The picture a PNG in base64 holds. */
export async function pictureOf(png: string): Promise<ImageBitmap> {
  const bytes = Uint8Array.from(atob(png), (character) => character.charCodeAt(0));
  return createImageBitmap(new Blob([bytes], { type: "image/png" }));
}

/**
 * The small pictures of the sections in the strip of a review: the smallest
 * level of the tiles of each, under the outlines of its labels where those
 * are asked for.
 *
 * @param askOutlines - Asks the server for the outlines of a section, one
 * request at a time, and answers null for a request that was given up; null
 * for pictures without outlines.
 * @param detection - Whether the pictures are of the detection images of the sections.
 */
export function createThumbnails(
  shell: Pick<ShellApi, "invoke">,
  root: HTMLElement,
  askOutlines: ((folder: string, stem: string, maxSize: number) => Promise<InvokeOutcome | null>) | null,
  detection = false,
): Thumbnails {
  let folder: string | null = null;
  let revision = 0;
  const kept = new Map<string, Kept>();
  const stems = new WeakMap<Element, string>();
  const scratch = document.createElement("canvas");

  const observer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        const stem = stems.get(entry.target);
        const section = stem === undefined ? undefined : kept.get(stem);
        if (stem !== undefined && section !== undefined && entry.isIntersecting) {
          section.seen = true;
          void draw(stem, section);
        }
      }
    },
    { root, rootMargin: AHEAD },
  );

  async function draw(stem: string, section: Kept): Promise<void> {
    if (folder === null || !section.ready || !section.seen || section.drawn) {
      return;
    }
    const at = folder;
    const mine = ++section.drawing;
    const stale = (): boolean => folder !== at || section.drawing !== mine;
    const meta = await shell.invoke("shell.tileMeta", { folder: at, stem, detection });
    const answer = meta.ok ? tilesAnswer(meta.result) : null;
    if (stale() || answer === null || answer.tiles !== "ready") {
      return;
    }
    const { pyramid } = answer;
    const level = pyramid.levels.at(-1);
    const base = tilesBase(at, stem, detection);
    const [tiles, told] = await Promise.all([
      Promise.all(thumbnailTiles(pyramid).map((key) => loadImage(tileUrl(base, key, revision)))).catch(() => null),
      askOutlines === null ? null : askOutlines(at, stem, OUTLINES_SIZE),
    ]);
    const outlines = told?.ok === true ? parseOutlines(told.result) : null;
    if (stale() || tiles === null || (askOutlines !== null && outlines === null) || level === undefined) {
      return;
    }
    const lines = outlines === null ? null : await pictureOf(outlines.png);
    const context = section.canvas.getContext("2d");
    const mixing = scratch.getContext("2d");
    if (stale() || context === null || mixing === null) {
      lines?.close();
      return;
    }
    const { width, height } = section.canvas;
    const place = fitWithin(level, { width, height });
    scratch.width = width;
    scratch.height = height;
    context.globalCompositeOperation = "source-over";
    context.clearRect(0, 0, width, height);
    context.fillStyle = "#000";
    context.fillRect(place.x, place.y, place.width, place.height);
    context.globalCompositeOperation = "lighter";
    for (const [index, setting] of defaultChannels(pyramid.channels).entries()) {
      const tile = tiles[index];
      if (tile === undefined) {
        continue;
      }
      mixing.globalCompositeOperation = "copy";
      mixing.drawImage(tile, place.x, place.y, place.width, place.height);
      if (!isGray(setting.tint)) {
        mixing.globalCompositeOperation = "multiply";
        mixing.fillStyle = tintCss(setting.tint);
        mixing.fillRect(place.x, place.y, place.width, place.height);
      }
      context.drawImage(scratch, 0, 0);
    }
    context.globalCompositeOperation = "source-over";
    if (lines !== null) {
      context.drawImage(lines, place.x, place.y, place.width, place.height);
      lines.close();
    }
    section.drawn = true;
    section.canvas.setAttribute("data-drawn", "");
  }

  return {
    of(stem, ready) {
      let section = kept.get(stem);
      if (section === undefined) {
        const canvas = document.createElement("canvas");
        canvas.className = "review-strip__thumb";
        canvas.width = THUMBNAIL.width * DENSITY;
        canvas.height = THUMBNAIL.height * DENSITY;
        canvas.setAttribute("aria-hidden", "true");
        section = { canvas, ready, seen: false, drawing: 0, drawn: false };
        kept.set(stem, section);
        stems.set(canvas, stem);
        observer.observe(canvas);
      }
      if (section.ready !== ready) {
        section.ready = ready;
        void draw(stem, section);
      }
      return section.canvas;
    },
    open(at) {
      if (at !== folder) {
        folder = at;
        revision += 1;
        observer.disconnect();
        kept.clear();
      }
    },
    refresh(stem) {
      const section = kept.get(stem);
      if (section !== undefined) {
        revision += 1;
        section.drawing += 1;
        section.drawn = false;
        void draw(stem, section);
      }
    },
  };
}
