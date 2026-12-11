import { useEffect, useRef, useState, type ReactElement } from "react";

import type { ShellApi } from "../../api.mjs";
import { ViewerPane } from "../components/Viewer.js";
import { sectionHash, tilesAnswer } from "../section-model.mjs";
import type { AtlasSlice } from "../stores/positions-store.mjs";
import type { TileKeeper } from "../tile-keeper.mjs";
import { defaultChannels, tilesBase, type ChannelSetting } from "../viewer-model.mjs";
import type { ViewerSource } from "../viewer.mjs";

const OUTLINE = [240, 168, 58, 255];
const NOTHING = [0, 0, 0, 0];
const NO_CHANNELS: readonly ChannelSetting[] = [];

/** What the section pane needs of the keeper of the tiles, and of the shell through it. */
export type PaneKeeper = Pick<TileKeeper, "waiting" | "onSettled" | "onChange"> & { readonly shell: Pick<ShellApi, "invoke"> };

type SectionImage =
  | { readonly kind: "asking" }
  | { readonly kind: "none"; readonly preparing: boolean }
  | { readonly kind: "ready"; readonly source: ViewerSource; readonly channels: readonly ChannelSetting[] };

const ASKING: SectionImage = { kind: "asking" };

/** The tiles of a section, asked for again when the keeper has built them or tells of a change while there are none. */
function useSectionImage(keeper: PaneKeeper, folder: string, stem: string): SectionImage {
  const [image, setImage] = useState(ASKING);
  const [again, setAgain] = useState(0);
  const revision = useRef(0);
  const without = useRef(false);
  without.current = image.kind === "none";

  useEffect(() => {
    let current = true;
    setImage(ASKING);
    void keeper.shell.invoke("shell.tileMeta", { folder, stem }).then((outcome) => {
      if (!current) {
        return;
      }
      const answer = outcome.ok ? tilesAnswer(outcome.result) : null;
      if (answer === null || answer.tiles !== "ready") {
        setImage({ kind: "none", preparing: keeper.waiting(folder, stem) });
        return;
      }
      revision.current += 1;
      setImage({
        kind: "ready",
        source: { pyramid: answer.pyramid, base: tilesBase(folder, stem), revision: revision.current },
        channels: defaultChannels(answer.pyramid.channels),
      });
    });
    return () => {
      current = false;
    };
  }, [keeper, folder, stem, again]);

  useEffect(() => {
    const askAgain = (): void => {
      setAgain((count) => count + 1);
    };
    const stopSettled = keeper.onSettled((of, settled) => {
      if (of === folder && settled === stem) {
        askAgain();
      }
    });
    const stopChange = keeper.onChange((of) => {
      if (of === folder && without.current) {
        askAgain();
      }
    });
    return () => {
      stopSettled();
      stopChange();
    };
  }, [keeper, folder, stem]);

  return image;
}

/** The props of {@link SectionPane}. */
export interface SectionPaneProps {
  readonly keeper: PaneKeeper;
  readonly folder: string;
  /** The section to show. */
  readonly stem: string;
}

/** The image of the section under review, or a way to its own screen while it has no tiles. */
export function SectionPane({ keeper, folder, stem }: SectionPaneProps): ReactElement {
  const image = useSectionImage(keeper, folder, stem);
  return (
    <div className="position-pane">
      <div className="position-pane__label">SECTION</div>
      <div className="position-pane__viewer" hidden={image.kind === "none"}>
        <ViewerPane label={stem} source={image.kind === "ready" ? image.source : null} channels={image.kind === "ready" ? image.channels : NO_CHANNELS} />
      </div>
      {image.kind === "none" ? (
        <a className="position-pane__note" href={sectionHash(folder, stem)}>
          {image.preparing ? "Preparing image" : "No tiles yet"}
        </a>
      ) : null}
    </div>
  );
}

async function pictureOf(base64: string): Promise<ImageBitmap | null> {
  try {
    const bytes = Uint8Array.from(atob(base64), (character) => character.charCodeAt(0));
    return await createImageBitmap(new Blob([bytes], { type: "image/png" }));
  } catch {
    return null;
  }
}

function drawAtlas(canvas: HTMLCanvasElement, reference: ImageBitmap, outlines: ImageBitmap | null): void {
  canvas.width = reference.width;
  canvas.height = reference.height;
  const context = canvas.getContext("2d");
  if (context === null) {
    return;
  }
  context.drawImage(reference, 0, 0);
  if (outlines === null) {
    return;
  }
  // Only the pixels that are set are drawn, in one colour: the rest of the image is black or nothing.
  const layer = new OffscreenCanvas(outlines.width, outlines.height);
  const drawn = layer.getContext("2d");
  if (drawn === null) {
    return;
  }
  drawn.drawImage(outlines, 0, 0);
  const image = drawn.getImageData(0, 0, layer.width, layer.height);
  const pixels = image.data;
  for (let at = 0; at < pixels.length; at += 4) {
    const set = (pixels[at] ?? 0) > 127 && (pixels[at + 3] ?? 0) > 127;
    pixels.set(set ? OUTLINE : NOTHING, at);
  }
  drawn.putImageData(image, 0, 0);
  context.drawImage(layer, 0, 0);
}

/** The props of {@link AtlasPane}. */
export interface AtlasPaneProps {
  /** The plane to draw; null leaves what is drawn. */
  readonly slice: AtlasSlice | null;
}

/**
 * The plane of the atlas the section is thought to be cut at, with the
 * outlines of its regions.
 *
 * @remarks A plane given while an earlier one is still being read takes its
 * place: the earlier one is never drawn.
 */
export function AtlasPane({ slice }: AtlasPaneProps): ReactElement {
  const canvas = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    if (slice === null) {
      return undefined;
    }
    let current = true;
    void Promise.all([pictureOf(slice.referencePng), slice.outlinesPng === null ? null : pictureOf(slice.outlinesPng)]).then(([reference, outlines]) => {
      if (current && reference !== null && canvas.current !== null) {
        drawAtlas(canvas.current, reference, outlines);
      }
      reference?.close();
      outlines?.close();
    });
    return () => {
      current = false;
    };
  }, [slice]);

  return (
    <div className="position-pane">
      <div className="position-pane__label">ATLAS</div>
      <canvas className="position-pane__atlas" role="img" aria-label="Atlas" ref={canvas} />
    </div>
  );
}
