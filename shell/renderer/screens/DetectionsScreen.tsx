import { useCallback, useEffect, useId, useMemo, useRef, useState, type ReactElement } from "react";
import { useStore } from "zustand";

import type { ShellApi } from "../../api.mjs";
import { BackLink } from "../components/BackLink.js";
import { Banner, BannerNote, BannerSlot } from "../components/Banner.js";
import { Button } from "../components/Button.js";
import { KeyLegend, type KeyHint } from "../components/KeyLegend.js";
import { RowDivider } from "../components/RowDivider.js";
import { SegmentedChoice } from "../components/SegmentedChoice.js";
import { ViewerPane, useViewer } from "../components/Viewer.js";
import { drawBoxes } from "../detection-boxes-canvas.mjs";
import {
  channelsShowing,
  countText,
  detectedMark,
  detectedNeighbour,
  detectedState,
  detectedSummary,
  type ChannelDetections,
} from "../detections-model.mjs";
import { ScreenHeading, focusIfLost } from "../frame/Screen.js";
import { projectHash } from "../projects-model.mjs";
import { createThumbnails, type Thumbnails } from "../review-thumbnails.mjs";
import { createDetectionsStore, type DetectionsStore } from "../stores/detections-store.mjs";
import type { TileKeeper } from "../tile-keeper.mjs";
import { tilesBase } from "../viewer-model.mjs";
import { SectionStrip, type StripSection } from "./SectionStrip.js";
import "./Review.css";
import "./Stage.css";

const BOXES = "detections";
const KEYS: readonly KeyHint[] = [{ keys: ["←", "→"], label: "Section" }];

/** What the review of detections asks of the keeper of the tiles, and the shell it reads through. */
export type DetectionsKeeper = Pick<TileKeeper, "keep" | "waiting" | "onChange" | "onSettled"> & { readonly shell: Pick<ShellApi, "invoke" | "run"> };

interface DetectionBoxesProps {
  readonly detections: ChannelDetections;
  /** The size of the section in the viewer. */
  readonly width: number;
  readonly height: number;
}

/**
 * The boxes of the cells of one channel, drawn over the section in the
 * viewer this is a child of, and drawn again where the viewer looks each
 * time it has moved.
 */
function DetectionBoxes({ detections, width, height }: DetectionBoxesProps): null {
  const viewer = useViewer();
  const [canvas] = useState(() => document.createElement("canvas"));

  useEffect(() => {
    let frame = 0;
    const draw = (): void => {
      frame = 0;
      const view = viewer.view();
      const size = { width: viewer.element.clientWidth, height: viewer.element.clientHeight };
      if (view === null || size.width === 0 || size.height === 0) {
        viewer.setOverlay(BOXES, null);
        return;
      }
      viewer.setOverlay(BOXES, { image: canvas, transform: drawBoxes(canvas, detections, { width, height }, view, size, window.devicePixelRatio) });
    };
    const ask = (): void => {
      if (frame === 0) {
        frame = requestAnimationFrame(draw);
      }
    };
    ask();
    const stop = viewer.onView(ask);
    return () => {
      stop();
      cancelAnimationFrame(frame);
      viewer.setOverlay(BOXES, null);
    };
  }, [viewer, canvas, detections, width, height]);

  return null;
}

interface StoreProps {
  readonly store: DetectionsStore;
}

/** The one thing the review has to tell: a problem, or what the image of the section waits for. */
function DetectionsBanner({ store }: StoreProps): ReactElement | null {
  const problem = useStore(store, (state) => state.problem);
  const lacking = useStore(store, (state) => state.lacking);
  const selected = useStore(store, (state) => state.selected);
  const buildTiles = useStore(store, (state) => state.buildTiles);

  if (problem !== null) {
    return <Banner kind={problem.kind} text={problem.text} />;
  }
  if (lacking === "preparing") {
    return <BannerNote>Preparing the image</BannerNote>;
  }
  if (lacking === "missing" && selected !== null) {
    return (
      <Banner kind="warning" text={`${selected} · No tiles yet`}>
        <Button variant="primary" onPress={buildTiles}>
          Build tiles
        </Button>
      </Banner>
    );
  }
  return null;
}

interface StepButtonProps {
  readonly children: string;
  /** Whether there is no section further that way. */
  readonly end: boolean;
  readonly onPress: () => void;
}

/**
 * A button of the stage bar that moves to the section before or after.
 *
 * @remarks At either end it is told as disabled and not made so: a button
 * that leads to the last section keeps the focus when it gets there.
 */
function StepButton({ children, end, onPress }: StepButtonProps): ReactElement {
  return (
    <button type="button" className="button button--quiet" aria-disabled={end || undefined} onClick={end ? undefined : onPress}>
      <span>{children}</span>
    </button>
  );
}

/** The detection image of the chosen section in the viewer, under its boxes and the bar that moves between sections and channels. */
function DetectionsStage({ folder, store }: StoreProps & { readonly folder: string }): ReactElement {
  const shown = useStore(store, (state) => state.shown);
  const detections = useStore(store, (state) => state.detections);
  const channel = useStore(store, (state) => state.channel);
  const first = useStore(store, (state) => detectedNeighbour(state.sections, state.selected, -1) === state.selected);
  const last = useStore(store, (state) => detectedNeighbour(state.sections, state.selected, 1) === state.selected);
  const step = useStore(store, (state) => state.step);
  const showChannel = useStore(store, (state) => state.showChannel);
  const channelLabel = useId();

  const source = useMemo(() => (shown === null ? null : { pyramid: shown.pyramid, base: tilesBase(folder, shown.stem, true), revision: shown.revision }), [shown, folder]);
  const cells = detections?.channels[channel] ?? null;
  const count = shown?.pyramid.channels ?? 0;
  const channels = useMemo(() => channelsShowing(count, cells?.channel ?? 0), [count, cells?.channel]);
  const choices = useMemo(() => (detections?.channels ?? []).map((told, index) => ({ value: String(index), label: String(told.channel + 1) })), [detections]);

  return (
    <div className="stage" hidden={shown === null}>
      <div className="stage__bar review-bar">
        <StepButton
          end={first}
          onPress={() => {
            step(-1);
          }}
        >
          Previous
        </StepButton>
        <StepButton
          end={last}
          onPress={() => {
            step(1);
          }}
        >
          Next
        </StepButton>
        {choices.length > 1 ? (
          <>
            <span className="review-opacity__label" id={channelLabel}>
              Channel
            </span>
            <SegmentedChoice
              mono
              labelledBy={channelLabel}
              options={choices}
              value={String(channel)}
              onChange={(chosen) => {
                showChannel(Number(chosen));
              }}
            />
          </>
        ) : null}
      </div>
      <ViewerPane label={shown?.stem ?? "Section"} source={source} channels={channels}>
        {cells === null || shown === null || detections === null ? null : <DetectionBoxes detections={cells} width={shown.pyramid.width} height={shown.pyramid.height} />}
      </ViewerPane>
    </div>
  );
}

/** The props of {@link DetectionsReview}. */
export interface DetectionsReviewProps extends StoreProps {
  /** The folder of the project whose detections are looked at. */
  readonly folder: string;
  /** What the pictures of the row of sections are asked through. */
  readonly shell: Pick<ShellApi, "invoke">;
}

/**
 * The review of detections, drawn from its store: the detection image of the
 * chosen section in the viewer under the boxes of its cells, their count,
 * and under the viewer the sections in one row. Nothing here changes a box.
 */
export function DetectionsReview({ folder, store, shell }: DetectionsReviewProps): ReactElement {
  const at = useStore(store, (state) => state.folder);
  const sections = useStore(store, (state) => state.sections);
  const selected = useStore(store, (state) => state.selected);
  const detections = useStore(store, (state) => state.detections);
  const channel = useStore(store, (state) => state.channel);
  const viewing = useStore(store, (state) => state.selected !== null);
  const lacking = useStore(store, (state) => state.lacking);
  const step = useStore(store, (state) => state.step);
  const select = useStore(store, (state) => state.select);
  const heading = useRef<HTMLHeadingElement>(null);
  const row = useRef<HTMLOListElement>(null);

  useEffect(() => {
    if (!viewing) {
      return undefined;
    }
    function onKey(event: KeyboardEvent): void {
      const target = event.target instanceof Element ? event.target : null;
      const held = event.altKey || event.ctrlKey || event.metaKey;
      // The viewer moves its image with the arrow keys while it has the focus, and a group of choices its choice.
      if (held || (event.key !== "ArrowLeft" && event.key !== "ArrowRight") || target?.closest('.viewer, [role="group"]') != null) {
        return;
      }
      event.preventDefault();
      step(event.key === "ArrowLeft" ? -1 : 1);
    }
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
    };
  }, [viewing, step]);

  useEffect(() => {
    // The button that builds the tiles leaves with its banner, and the focus with it.
    focusIfLost(heading);
  }, [lacking]);

  const makeThumbnails = useCallback((strip: HTMLElement): Thumbnails => createThumbnails(shell, strip, null, true), [shell]);
  const strip = useMemo(
    () =>
      sections.map(
        (section): StripSection => ({ stem: section.stem, state: detectedState(section), mark: detectedMark(section), ready: section.detected, tag: null, redrawn: 0 }),
      ),
    [sections],
  );
  const counted = selected === null || detections === null ? [] : [selected, countText(detections, detections.channels[channel] ?? null)];

  return (
    <div className="screen screen--stage review">
      <div className="screen__top">
        <BackLink href={projectHash(folder)}>Project</BackLink>
        <div className="screen__title">
          <ScreenHeading headingRef={heading}>Review detections</ScreenHeading>
          <p className="screen__meta">{[detectedSummary(sections), ...counted].join(" · ")}</p>
        </div>
        <KeyLegend hints={KEYS} />
      </div>
      <BannerSlot>
        <DetectionsBanner store={store} />
      </BannerSlot>
      <DetectionsStage folder={folder} store={store} />
      <RowDivider name="detections" row={row} />
      <SectionStrip
        rowRef={row}
        folder={at}
        sections={strip}
        selected={selected}
        makeThumbnails={makeThumbnails}
        onSelect={(stem) => {
          void select(stem);
        }}
      />
    </div>
  );
}

/** The props of {@link DetectionsScreen}. */
export interface DetectionsScreenProps {
  /** The folder of the project whose detections are looked at. */
  readonly folder: string;
  readonly keeper: DetectionsKeeper;
}

/**
 * The Review detections screen of one project.
 *
 * @remarks The store of the review is made for the visit: what it holds of
 * the project is let go when the screen is left.
 */
export function DetectionsScreen({ folder, keeper }: DetectionsScreenProps): ReactElement {
  const [store] = useState(() => createDetectionsStore(keeper.shell, keeper));

  useEffect(() => {
    void store.getState().open(folder);
    return () => {
      store.getState().close();
    };
  }, [store, folder]);

  return <DetectionsReview folder={folder} store={store} shell={keeper.shell} />;
}
