import { el } from "./dom.mjs";
import {
  MAX_SCALE,
  MIN_SHARE,
  cssMatrix,
  fitView,
  isGray,
  keptTiles,
  layersOf,
  libraryView,
  pictureKey,
  pixelAt,
  screenAffine,
  sourceShape,
  tileKey,
  tileOfLibrary,
  tileSizeOf,
  tileUrl,
  tintCss,
  toSection,
  viewOfLibrary,
  type Affine,
  type ChannelSetting,
  type Layer,
  type Point,
  type Pyramid,
  type Size,
  type View,
} from "./viewer-model.mjs";
import { createLayerLoads, loadTile, type LayerLoads, type Loading } from "./viewer-tiles.mjs";

type Library = typeof import("openseadragon");
type LibraryViewer = import("openseadragon").Viewer;
type TiledImage = import("openseadragon").TiledImage;
type TileSource = import("openseadragon").TileSource;
type ImageJob = import("openseadragon").ImageJob;

declare global {
  interface Window {
    /** OpenSeadragon, loaded by the page as a script of its own before the modules of the window. */
    OpenSeadragon?: Library;
  }
}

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
  /** How many tiles could not be had. */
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
  /** Told when a section was to be shown and the viewer cannot draw at all. */
  onUnavailable(listener: () => void): Unsubscribe;
  /** Stop loading and listening; the viewer is not used again. */
  destroy(): void;
}

let made = 0;

const KEY_PAN = 64;
const KEY_ZOOM = 1.25;
/** How long what was shown stays under a new choice of channels that has not finished loading. */
const SWAP_WAIT_MS = 8000;
const TILES_AT_ONCE = 4;
const LIBRARY_STYLE = "style[data-openseadragon-mobile-css]";
/**
 * The library reads a pixel of each picture before it hands it to the graphics card, and a
 * canvas kept in memory answers that without a round trip to the card.
 */
const PICTURE_CONTEXT: CanvasRenderingContext2DSettings = { willReadFrequently: true };

function listeners<Told>(): { add(listener: (told: Told) => void): Unsubscribe; tell(told: Told): void; clear(): void } {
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
    clear() {
      all.clear();
    },
  };
}

function loadImage(url: string): Loading<HTMLImageElement> {
  const image = new Image();
  image.src = url;
  let giveUp: () => void = () => undefined;
  const done = new Promise<HTMLImageElement>((resolve, reject) => {
    giveUp = () => {
      reject(new Error("The tile is not wanted any more"));
    };
    // An image counts as loaded once it is decoded, so that drawing it never waits on the decoder.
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

function sizeOf(image: CanvasImageSource): Size {
  if (image instanceof HTMLImageElement) {
    return { width: image.naturalWidth, height: image.naturalHeight };
  }
  if (image instanceof HTMLVideoElement) {
    return { width: image.videoWidth, height: image.videoHeight };
  }
  if (image instanceof SVGImageElement) {
    return { width: image.width.baseVal.value, height: image.height.baseVal.value };
  }
  if (image instanceof VideoFrame) {
    return { width: image.displayWidth, height: image.displayHeight };
  }
  return { width: image.width, height: image.height };
}

interface LaidOver {
  readonly canvas: HTMLCanvasElement;
  readonly transform: Affine;
}

/**
 * An image viewer for one section, drawn by OpenSeadragon: it loads the tiles
 * of the level that fits the scale, keeps and drops them, and draws them on
 * the graphics card. This module is all that knows of the library. It names
 * our pyramid to it, makes the picture of each tile out of the channels shown,
 * tinted and added together, once when the tile loads, and lays the images of
 * the caller over the section as elements of the page that follow the view.
 */
export function createViewer(options: ViewerOptions): Viewer {
  const hint = el("span", { class: "visually-hidden", id: `viewer-hint-${String(++made)}` }, "Arrow keys move the image; plus and minus zoom.");
  const stage = el("div", { class: "viewer__stage" });
  const overlayLayer = el("div", { class: "viewer__overlays", "aria-hidden": "true" });
  const tool = (label: string, name: string, press: () => void): HTMLButtonElement => {
    const button = el("button", { type: "button", class: "viewer__tool", "aria-label": name }, label);
    button.addEventListener("click", press);
    return button;
  };
  const element = el("div", { class: "viewer" }, stage, overlayLayer, hint);
  const scratch = document.createElement("canvas");
  const scratchContext = scratch.getContext("2d", PICTURE_CONTEXT);

  let label = options.label;
  let library: Library | null = null;
  let drawn: LibraryViewer | null = null;
  let source: ViewerSource | null = null;
  let channels: readonly ChannelSetting[] = [];
  /** The images of the section in the library; the last one is the newest, and the ones under it go once it has loaded. */
  let images: TiledImage[] = [];
  /** The loads of each image, which end with it. */
  const loadsOf = new Map<TiledImage, LayerLoads>();
  /** The loads of the showing asked for last, which are the ones told of. */
  let newest: LayerLoads | null = null;
  /** Counts the showings of a source, so that an image the library opens for an earlier one is dropped. */
  let showing = 0;
  /** Whether a showing waits for the end of the turn, and whether it keeps the view. */
  let wanted: { keepView: boolean } | null = null;
  /** Ends the wait of what is shown under a newer image. */
  let endSwap: (() => void) | null = null;
  let stopRatioWatch: (() => void) | null = null;
  let view: View | null = null;
  /** Whether the view is the fitted one, which follows the size of the viewer. */
  let fitted = true;
  let smooth = true;
  let destroyed = false;
  const overlays = new Map<string, LaidOver>();
  const viewListeners = listeners<View>();
  const pointerListeners = listeners<PointerReport>();
  const tilesListeners = listeners<TilesReport>();
  const unavailableListeners = listeners<undefined>();
  let told: TilesReport = { loading: 0, missing: 0 };
  let telling = false;

  function tellTiles(): void {
    if (telling) {
      return;
    }
    telling = true;
    queueMicrotask(() => {
      telling = false;
      const report = { loading: newest?.loading ?? 0, missing: newest?.missing ?? 0 };
      if (!destroyed && (report.loading !== told.loading || report.missing !== told.missing)) {
        told = report;
        tilesListeners.tell(report);
      }
    });
  }

  function viewerSize(): Size | null {
    if (drawn === null) {
      return null;
    }
    const size = drawn.viewport.getContainerSize();
    return size.x > 0 && size.y > 0 ? { width: size.x, height: size.y } : null;
  }

  /** The picture of a tile: black, with each channel shown added in its tint. */
  function picture(pictures: readonly HTMLImageElement[], layers: readonly Layer[], size: Size): CanvasRenderingContext2D | null {
    const canvas = document.createElement("canvas");
    canvas.width = size.width;
    canvas.height = size.height;
    const context = canvas.getContext("2d", PICTURE_CONTEXT);
    if (context === null || scratchContext === null) {
      return null;
    }
    context.fillStyle = "#000";
    context.fillRect(0, 0, size.width, size.height);
    context.globalCompositeOperation = "lighter";
    for (const [index, layer] of layers.entries()) {
      const image = pictures[index];
      if (image === undefined) {
        continue;
      }
      if (isGray(layer.tint)) {
        context.drawImage(image, 0, 0);
        continue;
      }
      if (scratch.width !== size.width || scratch.height !== size.height) {
        scratch.width = size.width;
        scratch.height = size.height;
      }
      scratchContext.globalCompositeOperation = "copy";
      scratchContext.drawImage(image, 0, 0);
      scratchContext.globalCompositeOperation = "multiply";
      scratchContext.fillStyle = tintCss(layer.tint);
      scratchContext.fillRect(0, 0, size.width, size.height);
      context.drawImage(scratch, 0, 0);
    }
    return context;
  }

  function tileSource(lib: Library, shown: ViewerSource, layers: readonly Layer[], loads: LayerLoads): TileSource {
    const { pyramid, base, revision } = shown;
    const made = new lib.TileSource(sourceShape(pyramid));
    // The address is the name the library keeps the picture by; the images it is made of are loaded below.
    made.getTileUrl = (level, x, y) => {
      const tile = tileOfLibrary(pyramid, level, x, y);
      return tile === null ? "" : pictureKey(base, revision, layers, tile);
    };
    made.hasTransparency = () => false;
    made.downloadTileStart = (job: ImageJob) => {
      const tile = tileOfLibrary(pyramid, job.tile.level, job.tile.x, job.tile.y);
      if (tile === null) {
        job.fail("The pyramid has no such tile", null);
        return;
      }
      if (loads.dropped) {
        job.fail("The tile is not wanted any more", null);
        return;
      }
      const key = job.src;
      let given = false;
      const loading = loadTile({
        urls: (attempt) => layers.map((layer) => tileUrl(base, tileKey(layer.channel, tile), revision, attempt)),
        load: loadImage,
      });
      const hold: { cancel?: () => void } = job.userData;
      hold.cancel = () => {
        given = true;
        loading.cancel();
      };
      // Giving the job up through the library stops the load above and frees its place among the loads at once.
      const end = loads.begin(() => {
        job.abort();
      });
      loading.done
        .then(
          (pictures) => {
            if (!end() || given) {
              return;
            }
            const [only] = pictures;
            const [layer] = layers;
            if (layers.length === 1 && only !== undefined && layer !== undefined && isGray(layer.tint)) {
              job.finish(only, null, "image");
              return;
            }
            const context = picture(pictures, layers, tileSizeOf(pyramid, tile));
            if (context === null) {
              job.fail("The tile could not be drawn", null);
            } else {
              job.finish(context, null, "context2d");
            }
          },
          () => {
            if (given) {
              end();
            } else if (end(key)) {
              job.fail("The tile did not load", null);
            }
          },
        )
        .finally(() => {
          // The library keeps the job with the tile; what was loaded for it is not kept with it.
          delete hold.cancel;
        });
    };
    made.downloadTileAbort = (job: ImageJob) => {
      const hold: { cancel?: () => void } = job.userData;
      hold.cancel?.();
    };
    return made;
  }

  function placeOverlays(): void {
    const size = viewerSize();
    for (const laid of overlays.values()) {
      laid.canvas.hidden = view === null || size === null;
      if (view !== null && size !== null) {
        laid.canvas.style.transform = cssMatrix(screenAffine(view, size, laid.transform));
      }
    }
  }

  /** Read the view the library is at, tell it where it changed, and move what follows it. */
  function follow(): void {
    const size = viewerSize();
    if (drawn === null || source === null || size === null || images.length === 0) {
      return;
    }
    const centre = drawn.viewport.getCenter(true);
    const next = viewOfLibrary({ x: centre.x, y: centre.y, zoom: drawn.viewport.getZoom(true) }, source.pyramid, size);
    if (view === null || next.centerX !== view.centerX || next.centerY !== view.centerY || next.scale !== view.scale) {
      view = next;
      sharpen();
      placeOverlays();
      viewListeners.tell(next);
    }
  }

  /** Past two device pixels for each pixel of the section, the pixels are shown as they are. */
  function sharpen(): void {
    if (drawn === null || view === null) {
      return;
    }
    const smoothed = view.scale * window.devicePixelRatio < 2;
    if (smoothed !== smooth) {
      smooth = smoothed;
      drawn.drawer.setImageSmoothingEnabled(smoothed);
      drawn.forceRedraw();
    }
  }

  /** A window moved to another screen changes how many device pixels a pixel is, with no change of its size. */
  function watchRatio(): void {
    const query = window.matchMedia(`(resolution: ${String(window.devicePixelRatio)}dppx)`);
    const changed = (): void => {
      stopRatioWatch?.();
      sharpen();
      drawn?.forceRedraw();
      watchRatio();
    };
    query.addEventListener("change", changed);
    stopRatioWatch = () => {
      query.removeEventListener("change", changed);
      stopRatioWatch = null;
    };
  }

  function go(next: View, immediately: boolean): void {
    const size = viewerSize();
    if (drawn === null || library === null || source === null || size === null) {
      return;
    }
    const held = libraryView(next, source.pyramid, size);
    drawn.viewport.zoomTo(held.zoom, undefined, immediately);
    drawn.viewport.panTo(new library.Point(held.x, held.y), immediately);
    drawn.viewport.applyConstraints(immediately);
    follow();
  }

  function fit(immediately = false): void {
    const size = viewerSize();
    if (source !== null && size !== null) {
      fitted = true;
      go(fitView(source.pyramid, size), immediately);
    }
  }

  function report(type: PointerReport["type"], event: PointerEvent): void {
    const size = viewerSize();
    if (source === null || view === null || size === null) {
      return;
    }
    const box = stage.getBoundingClientRect();
    const at = toSection(view, size, { x: event.clientX - box.left, y: event.clientY - box.top });
    pointerListeners.tell({ type, x: at.x, y: at.y, pixel: type === "leave" ? null : pixelAt(source.pyramid, at) });
  }

  const held = new Set<number>();
  stage.addEventListener(
    "pointerdown",
    (event) => {
      if (event.pointerType !== "mouse" || event.button === 0) {
        held.add(event.pointerId);
        report("down", event);
      }
    },
    true,
  );
  stage.addEventListener(
    "pointermove",
    (event) => {
      report("move", event);
    },
    true,
  );
  const release = (event: PointerEvent): void => {
    if (held.delete(event.pointerId)) {
      report("up", event);
    }
  };
  stage.addEventListener("pointerup", release, true);
  stage.addEventListener("pointercancel", release, true);
  stage.addEventListener("pointerleave", (event) => {
    if (!held.has(event.pointerId)) {
      report("leave", event);
    }
  });

  const keys: Readonly<Record<string, (step: number) => void>> = {
    ArrowLeft: (step) => {
      api.panBy(step, 0);
    },
    ArrowRight: (step) => {
      api.panBy(-step, 0);
    },
    ArrowUp: (step) => {
      api.panBy(0, step);
    },
    ArrowDown: (step) => {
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
    "0": () => {
      fit();
    },
    "1": () => {
      api.actualSize();
    },
  };

  function name(): void {
    if (drawn !== null) {
      drawn.canvas.setAttribute("role", "application");
      drawn.canvas.setAttribute("aria-roledescription", "image viewer");
      drawn.canvas.setAttribute("aria-label", label);
      drawn.canvas.setAttribute("aria-describedby", hint.id);
    }
  }

  /** Make the viewer of the library. It is made when the first section is shown, in the page and with a size. */
  function start(tileSize: number): LibraryViewer | null {
    if (drawn !== null || destroyed) {
      return drawn;
    }
    library = window.OpenSeadragon ?? null;
    if (library === null) {
      unavailableListeners.tell(undefined);
      return null;
    }
    // The library adds a style element of its own unless it finds one it marked, and the policy
    // of the window refuses a style written into the page. Its rule takes the focus outline away
    // on touch screens, which this window keeps. The marker is no HTML element, so it styles
    // nothing and the policy has nothing to refuse.
    if (document.querySelector(LIBRARY_STYLE) === null) {
      const marker = document.createElementNS("urn:belljar:marker", "style");
      marker.setAttribute("data-openseadragon-mobile-css", "true");
      document.head.append(marker);
    }
    const gestures = { clickToZoom: false, dblClickToZoom: false, flickEnabled: false };
    drawn = library({
      element: stage,
      drawer: ["webgl", "canvas"],
      showNavigationControl: false,
      showNavigator: false,
      // Each picture kept is one image whatever the count of channels. The count is set when the
      // library is made, from the tiles of the first section shown.
      maxImageCacheCount: keptTiles(tileSize),
      imageLoaderLimit: TILES_AT_ONCE,
      visibilityRatio: 0.5,
      minZoomImageRatio: MIN_SHARE,
      maxZoomPixelRatio: MAX_SCALE,
      animationTime: 0.25,
      springStiffness: 10,
      preserveImageSizeOnResize: true,
      gestureSettingsMouse: gestures,
      gestureSettingsTouch: gestures,
      gestureSettingsPen: gestures,
      gestureSettingsUnknown: gestures,
    });
    name();
    // The keys are ours: the library would also turn and mirror the image on some.
    drawn.addHandler("canvas-key", (event) => {
      event.preventDefaultAction = true;
      const pressed = event.originalEvent;
      if (!(pressed instanceof KeyboardEvent) || pressed.ctrlKey || pressed.metaKey || pressed.altKey) {
        return;
      }
      if (Object.hasOwn(keys, pressed.key)) {
        pressed.preventDefault();
        keys[pressed.key]?.(pressed.shiftKey ? KEY_PAN * 4 : KEY_PAN);
      }
    });
    const moved = (): void => {
      fitted = false;
    };
    drawn.addHandler("canvas-drag", moved);
    drawn.addHandler("canvas-scroll", moved);
    drawn.addHandler("canvas-pinch", moved);
    drawn.addHandler("update-viewport", follow);
    drawn.addHandler("resize", () => {
      if (fitted) {
        fit(true);
      } else {
        follow();
      }
      // The same view lies elsewhere on the screen in a viewer of another size.
      placeOverlays();
      // The view can be the same at another count of device pixels.
      sharpen();
    });
    watchRatio();
    return drawn;
  }

  /** Stop what a layer loads, and take the loads the library has not started for it out of its queue. */
  function stopLoads(loads: LayerLoads, of: TileSource): void {
    if (drawn !== null && library !== null) {
      const Job = library.ImageJob;
      const loader = drawn.imageLoader;
      const queued = loader.jobQueue.filter((job) => job instanceof Job && job.source === of);
      loader.jobQueue = loader.jobQueue.filter((job) => !queued.includes(job));
      for (const job of queued) {
        // Not started yet: this tells its tile that nothing loads it.
        job.abort();
      }
    }
    loads.drop();
    if (newest === loads) {
      newest = null;
    }
  }

  function drop(stale: readonly TiledImage[]): void {
    endSwap?.();
    for (const image of stale) {
      const loads = loadsOf.get(image);
      if (loads !== undefined) {
        stopLoads(loads, image.source);
        loadsOf.delete(image);
      }
      drawn?.world.removeItem(image);
    }
    images = images.filter((image) => !stale.includes(image));
    tellTiles();
  }

  /** Ask for a showing at the end of the turn, so that a source and its channels set together are shown once. */
  function ask(keepView: boolean): void {
    if (wanted !== null) {
      wanted.keepView &&= keepView;
      return;
    }
    const mine = { keepView };
    wanted = mine;
    queueMicrotask(() => {
      if (wanted === mine) {
        wanted = null;
        show(mine.keepView);
      }
    });
  }

  /** Show the source with the channels as they are set, over what is shown until it has loaded. */
  function show(keepView: boolean): void {
    const asked = ++showing;
    if (destroyed || source === null) {
      return;
    }
    const viewer = start(source.pyramid.tileSize);
    if (viewer === null || library === null) {
      return;
    }
    const lib = library;
    if (!keepView) {
      drop(images);
      view = null;
    }
    const loads = createLayerLoads(tellTiles);
    const tiles = tileSource(lib, source, layersOf(channels, source.pyramid), loads);
    newest = loads;
    tellTiles();
    viewer.addTiledImage({
      tileSource: tiles,
      success: (event) => {
        const image: unknown = "item" in event ? event.item : null;
        if (!(image instanceof lib.TiledImage)) {
          stopLoads(loads, tiles);
          return;
        }
        if (asked !== showing || destroyed) {
          stopLoads(loads, tiles);
          viewer.world.removeItem(image);
          return;
        }
        endSwap?.();
        const under = [...images];
        images = [...images, image];
        loadsOf.set(image, loads);
        if (under.length === 0 || view === null) {
          fit(true);
          return;
        }
        // What was shown goes once the new image has nothing left to load, a tile that could
        // not be had being done with too, or when it has taken too long.
        const settle = (): void => {
          if (image.getFullyLoaded()) {
            drop(under);
          }
        };
        const timer = setTimeout(() => {
          drop(under);
        }, SWAP_WAIT_MS);
        endSwap = () => {
          endSwap = null;
          clearTimeout(timer);
          image.removeHandler("fully-loaded-change", settle);
        };
        image.addHandler("fully-loaded-change", settle);
        settle();
      },
      error: () => {
        stopLoads(loads, tiles);
      },
    });
  }

  const api: Viewer = {
    element,
    setLabel(next) {
      label = next;
      name();
    },
    setSource(next) {
      const before = source?.pyramid;
      const same = before !== undefined && next !== null && before.width === next.pyramid.width && before.height === next.pyramid.height;
      source = next;
      if (next === null) {
        showing += 1;
        wanted = null;
        drop(images);
        view = null;
        fitted = true;
        placeOverlays();
        return;
      }
      ask(same && view !== null);
    },
    setChannels(next) {
      channels = next.map((setting) => ({ ...setting }));
      if (source !== null) {
        ask(view !== null);
      }
    },
    setOverlay(overlayName, overlay) {
      overlays.get(overlayName)?.canvas.remove();
      overlays.delete(overlayName);
      if (overlay !== null) {
        const size = sizeOf(overlay.image);
        const canvas = el("canvas", { class: "viewer__overlay", width: String(size.width), height: String(size.height) });
        canvas.getContext("2d")?.drawImage(overlay.image, 0, 0);
        canvas.style.opacity = String(Math.min(1, Math.max(0, overlay.opacity ?? 1)));
        canvas.style.imageRendering = overlay.smooth === false ? "pixelated" : "auto";
        overlays.set(overlayName, { canvas, transform: overlay.transform });
        overlayLayer.append(canvas);
        placeOverlays();
      }
    },
    fit() {
      fit();
    },
    actualSize() {
      if (view !== null) {
        fitted = false;
        go({ ...view, scale: 1 }, false);
      }
    },
    zoomBy(factor) {
      if (drawn !== null && view !== null) {
        fitted = false;
        drawn.viewport.zoomBy(factor);
        drawn.viewport.applyConstraints();
      }
    },
    panBy(dx, dy) {
      if (drawn !== null && library !== null && view !== null) {
        fitted = false;
        drawn.viewport.panBy(drawn.viewport.deltaPointsFromPixels(new library.Point(-dx, -dy)));
        drawn.viewport.applyConstraints();
      }
    },
    view: () => view,
    setView(next) {
      fitted = false;
      go(next, true);
    },
    onView: (listener) => viewListeners.add(listener),
    onPointer: (listener) => pointerListeners.add(listener),
    onTiles: (listener) => tilesListeners.add(listener),
    onUnavailable: (listener) => unavailableListeners.add(listener),
    destroy() {
      destroyed = true;
      showing += 1;
      wanted = null;
      // Stops the loads and their waits for another try, and the wait of a swap of images.
      drop(images);
      stopRatioWatch?.();
      drawn?.destroy();
      drawn = null;
      library = null;
      source = null;
      view = null;
      for (const laid of overlays.values()) {
        laid.canvas.width = 0;
        laid.canvas.remove();
      }
      overlays.clear();
      scratch.width = 0;
      scratch.height = 0;
      held.clear();
      viewListeners.clear();
      pointerListeners.clear();
      tilesListeners.clear();
      unavailableListeners.clear();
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
      tool("FIT", "Fit to the window", () => {
        fit();
      }),
      tool("1:1", "Actual size (1:1)", () => {
        api.actualSize();
      }),
    ),
  );
  return api;
}
