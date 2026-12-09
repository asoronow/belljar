import { el } from "./dom.mjs";
import {
  actualSizeView,
  clampView,
  deviceAffine,
  deviceRect,
  fitView,
  levelFor,
  panned,
  pixelAt,
  tileKey,
  tileRect,
  tileUrl,
  tintCss,
  toSection,
  visibleTiles,
  zoomedAbout,
  type Affine,
  type ChannelSetting,
  type Point,
  type Pyramid,
  type Size,
  type TileAddress,
  type View,
} from "./viewer-model.mjs";
import { TileStore } from "./viewer-tiles.mjs";

/** The tiles of one section: their pyramid, where they are served, and which building of them this is. */
export interface ViewerSource {
  readonly pyramid: Pyramid;
  /** From `tilesBase`. */
  readonly base: string;
  /** Changed when the tiles are built again, so that none of the old ones is shown. */
  readonly revision: number;
}

/** An image laid over the section, such as the outlines of the atlas. */
export interface Overlay {
  readonly image: CanvasImageSource;
  /** From pixels of the image to pixels of the section. */
  readonly transform: Affine;
  /** From 0 to 1; 1 when left out. */
  readonly opacity?: number;
  /** Whether the image is smoothed when it is drawn larger than it is; true when left out. */
  readonly smooth?: boolean;
}

export interface PointerReport {
  readonly type: "move" | "down" | "up" | "leave";
  /** The place of the pointer in pixels of the section, which can be off it. */
  readonly x: number;
  readonly y: number;
  /** The pixel of the section under the pointer; null off the section and once the pointer left. */
  readonly pixel: Point | null;
}

export interface TilesReport {
  readonly loading: number;
  /** How many of the tiles in view could not be had. */
  readonly missing: number;
}

export type Unsubscribe = () => void;

export interface ViewerOptions {
  /** The accessible name of the image until a section gives it its own. */
  readonly label: string;
}

export interface Viewer {
  /** The viewer fills this element, which takes the size its container gives it. */
  readonly element: HTMLElement;
  /** Name the image, by the name of the section it shows. */
  setLabel(label: string): void;
  /** Show the tiles of a section, or nothing. The view is kept when the size of the section is the same. */
  setSource(source: ViewerSource | null): void;
  /** One setting for each channel of the section, in order. */
  setChannels(channels: readonly ChannelSetting[]): void;
  /** Lay an image over the section under a name of the caller's, replace the one of that name, or take it away with null. */
  setOverlay(name: string, overlay: Overlay | null): void;
  fit(): void;
  actualSize(): void;
  /** Zoom about the centre of the viewer. */
  zoomBy(factor: number): void;
  /** Move the section by a distance on the screen. */
  panBy(dx: number, dy: number): void;
  /** Null until a section is shown and the viewer has a size. */
  view(): View | null;
  setView(view: View): void;
  onView(listener: (view: View) => void): Unsubscribe;
  onPointer(listener: (report: PointerReport) => void): Unsubscribe;
  onTiles(listener: (report: TilesReport) => void): Unsubscribe;
  /** Stop loading and listening; the viewer is not used again. */
  destroy(): void;
}

let made = 0;

const KEY_PAN = 64;
const KEY_ZOOM = 1.25;
const WHEEL_ZOOM = 0.0015;
const PINCH_ZOOM = 0.01;
const LINE_HEIGHT = 16;
const MISSING_FILL = "rgba(240, 122, 98, 0.16)";
const MISSING_LINE = "rgba(240, 122, 98, 0.7)";

function listeners<Told>(): { add(listener: (told: Told) => void): Unsubscribe; tell(told: Told): void } {
  const all = new Set<(told: Told) => void>();
  return {
    add(listener) {
      all.add(listener);
      return () => {
        all.delete(listener);
      };
    },
    tell(told) {
      for (const listener of all) {
        listener(told);
      }
    },
  };
}

function loadImage(url: string): { done: Promise<HTMLImageElement>; cancel(): void } {
  const image = new Image();
  image.src = url;
  let giveUp: () => void = () => undefined;
  const done = new Promise<HTMLImageElement>((resolve, reject) => {
    giveUp = () => {
      reject(new Error("The tile is not wanted any more"));
    };
    // A tile counts as loaded once it is decoded, so that drawing it never waits on the decoder.
    image.decode().then(
      () => {
        resolve(image);
      },
      () => {
        reject(new Error("The tile did not load"));
      },
    );
  });
  return {
    done,
    cancel() {
      // Taking the address away stops the request.
      image.removeAttribute("src");
      giveUp();
    },
  };
}

/**
 * An image viewer for one section: a canvas that is panned and zoomed, drawn
 * from the tiles of the level that fits the scale, with the channels tinted
 * and added together and images of the caller laid over them.
 */
export function createViewer(options: ViewerOptions): Viewer {
  const hint = el("span", { class: "visually-hidden", id: `viewer-hint-${String(++made)}` }, "Arrow keys move the image; plus and minus zoom.");
  const canvas = el("canvas", {
    class: "viewer__canvas",
    tabindex: "0",
    role: "application",
    "aria-roledescription": "image viewer",
    "aria-label": options.label,
    "aria-describedby": hint.id,
  });
  const tool = (label: string, name: string, press: () => void): HTMLButtonElement => {
    const button = el("button", { type: "button", class: "viewer__tool", "aria-label": name }, label);
    button.addEventListener("click", press);
    return button;
  };
  const element = el("div", { class: "viewer" }, canvas, hint);
  const context = canvas.getContext("2d");
  const layer = document.createElement("canvas");
  const layerContext = layer.getContext("2d");

  let source: ViewerSource | null = null;
  let channels: readonly ChannelSetting[] = [];
  let view: View | null = null;
  /** Whether the view is the fitted one, which follows the size of the viewer. */
  let fitted = true;
  let viewport: Size = { width: 0, height: 0 };
  let frame: number | null = null;
  let destroyed = false;
  const overlays = new Map<string, Overlay>();
  const viewListeners = listeners<View>();
  const pointerListeners = listeners<PointerReport>();
  const tilesListeners = listeners<TilesReport>();
  let told: TilesReport = { loading: 0, missing: 0 };

  const store = new TileStore<HTMLImageElement>({
    load: (key, attempt) => loadImage(source === null ? "" : tileUrl(source.base, key, source.revision, attempt)),
    settled: schedule,
  });

  function schedule(): void {
    if (frame === null && !destroyed) {
      frame = requestAnimationFrame(() => {
        frame = null;
        draw();
      });
    }
  }

  function show(next: View, isFit: boolean): void {
    if (source === null) {
      return;
    }
    const clamped = clampView(next, source.pyramid, viewport);
    fitted = isFit;
    if (view === null || clamped.centerX !== view.centerX || clamped.centerY !== view.centerY || clamped.scale !== view.scale) {
      view = clamped;
      viewListeners.tell(clamped);
    }
    schedule();
  }

  function change(make: (view: View, pyramid: Pyramid) => View): void {
    if (source !== null && view !== null) {
      show(make(view, source.pyramid), false);
    }
  }

  function fit(): void {
    if (source !== null && viewport.width > 0 && viewport.height > 0) {
      show(fitView(source.pyramid, viewport), true);
    }
  }

  function centre(): Point {
    return { x: viewport.width / 2, y: viewport.height / 2 };
  }

  function drawTiles(
    target: CanvasRenderingContext2D,
    pyramid: Pyramid,
    shown: View,
    pixelRatio: number,
    channel: number,
    tiles: readonly (readonly TileAddress[])[],
  ): void {
    for (const level of tiles) {
      for (const tile of level) {
        const image = store.get(tileKey(channel, tile));
        if (image !== undefined) {
          const at = deviceRect(shown, viewport, pixelRatio, tileRect(pyramid, tile));
          target.drawImage(image, at.x, at.y, at.width, at.height);
        }
      }
    }
  }

  function draw(): void {
    if (context === null || layerContext === null || destroyed) {
      return;
    }
    const pixelRatio = window.devicePixelRatio > 0 ? window.devicePixelRatio : 1;
    const width = Math.round(viewport.width * pixelRatio);
    const height = Math.round(viewport.height * pixelRatio);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.globalAlpha = 1;
    context.globalCompositeOperation = "source-over";
    context.clearRect(0, 0, width, height);
    if (source === null || view === null || width === 0 || height === 0) {
      store.want([]);
      return;
    }
    const { pyramid } = source;
    const shown = view;
    const level = levelFor(pyramid, shown.scale, pixelRatio);
    const last = pyramid.levels.length - 1;
    // From the coarsest level to the one that fits the scale: a finer tile covers the coarser
    // ones under it once it has loaded.
    const tiles: TileAddress[][] = [];
    for (let drawn = last; drawn >= level; drawn--) {
      tiles.push(visibleTiles(pyramid, drawn, shown, viewport));
    }
    const coarsest = tiles[0] ?? [];
    const finest = tiles.at(-1) ?? [];
    const visible = channels.flatMap((setting, channel) => (setting.visible && channel < pyramid.channels ? [channel] : []));
    store.want([
      ...visible.flatMap((channel) => coarsest.map((tile) => tileKey(channel, tile))),
      ...finest.flatMap((tile) => visible.map((channel) => tileKey(channel, tile))),
    ]);

    const whole = deviceRect(shown, viewport, pixelRatio, { x: 0, y: 0, width: pyramid.width, height: pyramid.height });
    const magnified = level === 0 && shown.scale * pixelRatio >= 2;
    context.save();
    context.beginPath();
    context.rect(whole.x, whole.y, whole.width, whole.height);
    context.clip();
    context.fillStyle = "#000";
    context.fillRect(whole.x, whole.y, whole.width, whole.height);
    const [only] = visible;
    const onlySetting = only === undefined ? undefined : channels[only];
    if (visible.length === 1 && only !== undefined && onlySetting?.tint.every((share) => share === 1) === true) {
      context.imageSmoothingEnabled = !magnified;
      drawTiles(context, pyramid, shown, pixelRatio, only, tiles);
    } else {
      if (layer.width !== width || layer.height !== height) {
        layer.width = width;
        layer.height = height;
      }
      for (const channel of visible) {
        layerContext.globalCompositeOperation = "source-over";
        layerContext.fillStyle = "#000";
        layerContext.fillRect(0, 0, width, height);
        layerContext.imageSmoothingEnabled = !magnified;
        drawTiles(layerContext, pyramid, shown, pixelRatio, channel, tiles);
        layerContext.globalCompositeOperation = "multiply";
        layerContext.fillStyle = tintCss(channels[channel]?.tint ?? [1, 1, 1]);
        layerContext.fillRect(0, 0, width, height);
        context.globalCompositeOperation = "lighter";
        context.drawImage(layer, 0, 0);
      }
      context.globalCompositeOperation = "source-over";
    }

    let missing = 0;
    for (const tile of finest) {
      if (visible.some((channel) => store.state(tileKey(channel, tile)) === "missing")) {
        missing += 1;
        const at = deviceRect(shown, viewport, pixelRatio, tileRect(pyramid, tile));
        context.fillStyle = MISSING_FILL;
        context.fillRect(at.x, at.y, at.width, at.height);
        context.strokeStyle = MISSING_LINE;
        context.lineWidth = pixelRatio;
        context.beginPath();
        context.moveTo(at.x, at.y);
        context.lineTo(at.x + at.width, at.y + at.height);
        context.moveTo(at.x + at.width, at.y);
        context.lineTo(at.x, at.y + at.height);
        context.stroke();
      }
    }
    context.restore();

    for (const overlay of overlays.values()) {
      context.save();
      context.setTransform(...deviceAffine(shown, viewport, pixelRatio, overlay.transform));
      context.globalAlpha = Math.min(1, Math.max(0, overlay.opacity ?? 1));
      context.imageSmoothingEnabled = overlay.smooth ?? true;
      context.drawImage(overlay.image, 0, 0);
      context.restore();
    }

    const report = { loading: store.loading, missing };
    if (report.loading !== told.loading || report.missing !== told.missing) {
      told = report;
      tilesListeners.tell(report);
    }
  }

  function place(event: MouseEvent): Point {
    const box = canvas.getBoundingClientRect();
    return { x: event.clientX - box.left, y: event.clientY - box.top };
  }

  function report(type: PointerReport["type"], event: PointerEvent): void {
    if (source === null || view === null) {
      return;
    }
    const at = toSection(view, viewport, place(event));
    pointerListeners.tell({ type, x: at.x, y: at.y, pixel: type === "leave" ? null : pixelAt(source.pyramid, at) });
  }

  const held = new Map<number, Point>();

  function spread(): { readonly middle: Point; readonly distance: number } | null {
    const [first, second] = [...held.values()];
    if (first === undefined || second === undefined) {
      return null;
    }
    return {
      middle: { x: (first.x + second.x) / 2, y: (first.y + second.y) / 2 },
      distance: Math.hypot(first.x - second.x, first.y - second.y),
    };
  }

  canvas.addEventListener("pointerdown", (event) => {
    if (event.pointerType === "mouse" && event.button !== 0) {
      return;
    }
    canvas.setPointerCapture(event.pointerId);
    held.set(event.pointerId, place(event));
    canvas.dataset["dragging"] = "true";
    report("down", event);
  });
  canvas.addEventListener("pointermove", (event) => {
    const before = held.get(event.pointerId);
    const now = place(event);
    if (before === undefined) {
      report("move", event);
      return;
    }
    const pinchBefore = spread();
    held.set(event.pointerId, now);
    const pinchNow = spread();
    if (pinchBefore !== null && pinchNow !== null) {
      const factor = pinchBefore.distance > 0 ? pinchNow.distance / pinchBefore.distance : 1;
      change((current, pyramid) =>
        panned(
          zoomedAbout(current, pyramid, viewport, factor, pinchBefore.middle),
          pyramid,
          viewport,
          pinchNow.middle.x - pinchBefore.middle.x,
          pinchNow.middle.y - pinchBefore.middle.y,
        ),
      );
    } else {
      change((current, pyramid) => panned(current, pyramid, viewport, now.x - before.x, now.y - before.y));
    }
    report("move", event);
  });
  const release = (event: PointerEvent): void => {
    if (held.delete(event.pointerId)) {
      report("up", event);
    }
    if (held.size === 0) {
      delete canvas.dataset["dragging"];
    }
  };
  canvas.addEventListener("pointerup", release);
  canvas.addEventListener("pointercancel", release);
  canvas.addEventListener("pointerleave", (event) => {
    if (!held.has(event.pointerId)) {
      report("leave", event);
    }
  });
  canvas.addEventListener(
    "wheel",
    (event) => {
      event.preventDefault();
      const delta = event.deltaY * (event.deltaMode === WheelEvent.DOM_DELTA_LINE ? LINE_HEIGHT : 1);
      // A pinch on a trackpad arrives as a wheel with the control key held.
      const factor = Math.exp(-delta * (event.ctrlKey ? PINCH_ZOOM : WHEEL_ZOOM));
      const anchor = place(event);
      change((current, pyramid) => zoomedAbout(current, pyramid, viewport, factor, anchor));
    },
    { passive: false },
  );
  canvas.addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey) {
      return;
    }
    const step = event.shiftKey ? KEY_PAN * 4 : KEY_PAN;
    const moves: Readonly<Record<string, () => void>> = {
      ArrowLeft: () => {
        api.panBy(step, 0);
      },
      ArrowRight: () => {
        api.panBy(-step, 0);
      },
      ArrowUp: () => {
        api.panBy(0, step);
      },
      ArrowDown: () => {
        api.panBy(0, -step);
      },
      "+": () => {
        api.zoomBy(KEY_ZOOM);
      },
      "=": () => {
        api.zoomBy(KEY_ZOOM);
      },
      "-": () => {
        api.zoomBy(1 / KEY_ZOOM);
      },
      "0": fit,
      "1": () => {
        api.actualSize();
      },
    };
    if (Object.hasOwn(moves, event.key)) {
      event.preventDefault();
      moves[event.key]?.();
    }
  });

  let unwatchPixelRatio: () => void = () => undefined;

  /** A window moved to a screen of another density is drawn again, with the tiles that fit it. */
  function watchPixelRatio(): void {
    const query = window.matchMedia(`(resolution: ${String(window.devicePixelRatio)}dppx)`);
    const changed = (): void => {
      watchPixelRatio();
      schedule();
    };
    query.addEventListener("change", changed, { once: true });
    unwatchPixelRatio = () => {
      query.removeEventListener("change", changed);
    };
  }
  watchPixelRatio();

  const observer = new ResizeObserver(() => {
    const box = element.getBoundingClientRect();
    viewport = { width: box.width, height: box.height };
    if (source !== null && (view === null || fitted)) {
      fit();
    } else if (view !== null) {
      show(view, false);
    }
    schedule();
  });
  observer.observe(element);

  const api: Viewer = {
    element,
    setLabel(label) {
      canvas.setAttribute("aria-label", label);
    },
    setSource(next) {
      const before = source?.pyramid;
      const same = before !== undefined && next !== null && before.width === next.pyramid.width && before.height === next.pyramid.height;
      source = next;
      store.clear();
      told = { loading: 0, missing: 0 };
      if (next === null) {
        view = null;
        fitted = true;
      } else if (!same || view === null) {
        view = null;
        fit();
      }
      schedule();
    },
    setChannels(next) {
      channels = next.map((setting) => ({ ...setting }));
      schedule();
    },
    setOverlay(name, overlay) {
      if (overlay === null) {
        overlays.delete(name);
      } else {
        overlays.set(name, overlay);
      }
      schedule();
    },
    fit,
    actualSize() {
      change((current, pyramid) => actualSizeView(current, pyramid, viewport));
    },
    zoomBy(factor) {
      change((current, pyramid) => zoomedAbout(current, pyramid, viewport, factor, centre()));
    },
    panBy(dx, dy) {
      change((current, pyramid) => panned(current, pyramid, viewport, dx, dy));
    },
    view: () => view,
    setView(next) {
      show(next, false);
    },
    onView: (listener) => viewListeners.add(listener),
    onPointer: (listener) => pointerListeners.add(listener),
    onTiles: (listener) => tilesListeners.add(listener),
    destroy() {
      destroyed = true;
      unwatchPixelRatio();
      observer.disconnect();
      store.clear();
      if (frame !== null) {
        cancelAnimationFrame(frame);
      }
    },
  };

  element.append(
    el(
      "div",
      { class: "viewer__tools", role: "group", "aria-label": "Zoom" },
      tool("−", "Zoom out", () => {
        api.zoomBy(1 / KEY_ZOOM);
      }),
      tool("+", "Zoom in", () => {
        api.zoomBy(KEY_ZOOM);
      }),
      tool("FIT", "Fit to the window", fit),
      tool("1:1", "Actual size (1:1)", () => {
        api.actualSize();
      }),
    ),
  );
  return api;
}
