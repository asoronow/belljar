import { useEffect, useMemo, useRef, useState, type ReactElement } from "react";

import type { ShellApi } from "../../api.mjs";
import { acceptAll, opacityOf, reviewDone, reviewSummary } from "../alignment-model.mjs";
import { BackLink } from "../components/BackLink.js";
import { Banner, BannerNote, BannerSlot } from "../components/Banner.js";
import { Button } from "../components/Button.js";
import { KeyLegend, type KeyHint } from "../components/KeyLegend.js";
import { RowDivider } from "../components/RowDivider.js";
import { Slider } from "../components/Slider.js";
import { ViewerOverlay, ViewerPane } from "../components/Viewer.js";
import { useNow } from "../frame/hooks.mjs";
import { ScreenHeading, focusIfLost } from "../frame/Screen.js";
import { activityOf } from "../jobs-model.mjs";
import { keepsSpace } from "../key-target.mjs";
import { createOutlineQueue } from "../outline-queue.mjs";
import { projectHash } from "../projects-model.mjs";
import { positionsHash, queued, runText } from "../run-model.mjs";
import { useJobs } from "../stores/context.js";
import { createLabelEditsStore, editsDirty } from "../stores/label-edits-store.mjs";
import { createReviewStore } from "../stores/review-store.mjs";
import type { TileKeeper } from "../tile-keeper.mjs";
import { affineOnto, defaultChannels, tilesBase } from "../viewer-model.mjs";
import { LabelEditBar } from "./LabelEditBar.js";
import { LabelEditsOverlay } from "./LabelEditsOverlay.js";
import { ReviewProvider, useLabelEdits, useReview, type ReviewStores } from "./review-context.js";
import { ReviewStrip } from "./ReviewStrip.js";
import { ToggleButton } from "./ToggleButton.js";
import "./Review.css";
import "./Stage.css";

const OUTLINES = "labels";
const KEYS: readonly KeyHint[] = [
  { keys: ["Space"], label: "Accept" },
  { keys: ["F"], label: "Flag" },
  { keys: ["←", "→"], label: "Section" },
];

/** What a review asks of the keeper of the tiles, and the shell its runs go through. */
export type ReviewKeeper = Pick<TileKeeper, "keep" | "waiting" | "onChange" | "onSettled"> & { readonly shell: Pick<ShellApi, "invoke" | "run"> };

/** Make the stores one visit of the review is drawn from. */
export function createReviewStores(keeper: ReviewKeeper): ReviewStores {
  const { shell } = keeper;
  const outlines = createOutlineQueue(shell);
  const edits = createLabelEditsStore(shell);
  return { shell, outlines, edits, review: createReviewStore(shell, keeper, edits, outlines) };
}

/** The one thing the review has to tell: the run under way, the edits, a problem, what the section lacks, or that it is done. */
function ReviewBanner({ folder }: { readonly folder: string }): ReactElement | null {
  const aligning = useReview((state) => state.aligning);
  const problem = useReview((state) => state.problem);
  const lacking = useReview((state) => state.lacking);
  const selected = useReview((state) => state.selected);
  const done = useReview((state) => reviewDone(state.sections));
  const buildTiles = useReview((state) => state.buildTiles);
  const failure = useLabelEdits((state) => state.failure);
  const warning = useLabelEdits((state) => state.warning);
  const dirty = useLabelEdits(editsDirty);
  const job = useJobs((state) => (aligning === null ? undefined : state.jobs.find((candidate) => candidate.id === aligning.id)));
  const cancel = useJobs((state) => state.cancel);
  const now = useNow(aligning !== null);

  if (aligning !== null) {
    return (
      <Banner kind="running" progress={job === undefined ? { text: runText(queued("align", now)), fraction: null } : activityOf(job, now)}>
        <Button
          variant="quiet"
          disabled={job?.cancelling === true}
          onPress={() => {
            cancel(aligning.id);
          }}
        >
          Cancel
        </Button>
      </Banner>
    );
  }
  if (failure !== null) {
    return <Banner kind="error" text={failure} />;
  }
  if (dirty) {
    return <Banner kind="warning" text="Unsaved changes" />;
  }
  if (warning !== null) {
    return <Banner kind="warning" text={warning} />;
  }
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
  if (done) {
    return (
      <Banner kind="good" text="All sections reviewed">
        <Button variant="primary" href={projectHash(folder)}>
          Back to project
        </Button>
      </Banner>
    );
  }
  return null;
}

/** The chosen section in the viewer, under the bar that says something of it and the tools that edit its labels. */
function ReviewStage({ folder }: { readonly folder: string }): ReactElement {
  const shown = useReview((state) => state.shown);
  const outlines = useReview((state) => state.outlines);
  const region = useReview((state) => state.region);
  const aligning = useReview((state) => state.aligning !== null);
  const verdict = useReview((state) => state.sections.find((section) => section.stem === state.selected)?.review ?? null);
  const nothingToAccept = useReview((state) => Object.keys(acceptAll(state.sections)).length === 0);
  const say = useReview((state) => state.say);
  const acceptEvery = useReview((state) => state.acceptAll);
  const alignAgain = useReview((state) => state.alignAgain);
  const pointAt = useReview((state) => state.pointAt);
  const [opacity, setOpacity] = useState(70);

  const source = useMemo(() => (shown === null ? null : { pyramid: shown.pyramid, base: tilesBase(folder, shown.stem), revision: shown.revision }), [shown, folder]);
  const count = shown?.pyramid.channels ?? 0;
  const channels = useMemo(() => defaultChannels(count), [count]);
  const width = shown?.pyramid.width ?? 0;
  const height = shown?.pyramid.height ?? 0;
  const transform = useMemo(() => (outlines === null ? null : affineOnto(outlines.told, { x: 0, y: 0, width, height })), [outlines, width, height]);

  return (
    <div className="stage" hidden={shown === null}>
      <div className="stage__bar review-bar">
        <ToggleButton
          variant="primary"
          pressed={verdict === "accepted"}
          onPress={() => {
            void say("accepted");
          }}
        >
          Accept
        </ToggleButton>
        <ToggleButton
          variant="quiet"
          pressed={verdict === "flagged"}
          onPress={() => {
            void say("flagged");
          }}
        >
          Flag
        </ToggleButton>
        <Button
          variant="quiet"
          disabled={aligning}
          onPress={() => {
            void alignAgain();
          }}
        >
          Align again
        </Button>
        {verdict === "flagged" ? (
          <Button variant="quiet" href={positionsHash(folder)}>
            Review positions
          </Button>
        ) : null}
        <span className="review-opacity__label">Outlines</span>
        <div className="review-opacity">
          <Slider label="Outlines" value={opacity} min={0} max={100} onChange={setOpacity} />
        </div>
        <span className="review-region" title={region}>
          {region}
        </span>
        <Button
          variant="quiet"
          disabled={nothingToAccept}
          onPress={() => {
            void acceptEvery();
          }}
        >
          Accept all
        </Button>
      </div>
      <LabelEditBar />
      <ViewerPane label={shown?.stem ?? "Section"} source={source} channels={channels} onPointer={pointAt}>
        {outlines === null || transform === null || shown === null ? null : (
          <ViewerOverlay name={OUTLINES} image={outlines.image} transform={transform} opacity={opacityOf(String(opacity))} smooth={false} />
        )}
        <LabelEditsOverlay />
      </ViewerPane>
    </div>
  );
}

/** The props of {@link AlignmentReview}. */
export interface AlignmentReviewProps {
  /** The folder of the project under review. */
  readonly folder: string;
}

/**
 * The review of an alignment, drawn from the stores of a
 * {@link ReviewProvider}: the chosen section in the viewer under the outlines
 * of its regions, and under the viewer the sections in one row, each with
 * the verdict it has.
 */
export function AlignmentReview({ folder }: AlignmentReviewProps): ReactElement {
  const summary = useReview((state) => reviewSummary(state.sections));
  const viewing = useReview((state) => state.selected !== null && state.shown !== null);
  const aligning = useReview((state) => state.aligning?.id ?? null);
  const say = useReview((state) => state.say);
  const step = useReview((state) => state.step);
  const saveEdits = useReview((state) => state.saveEdits);
  const dirty = useLabelEdits(editsDirty);
  const saving = useLabelEdits((state) => state.saving);
  const editing = useLabelEdits((state) => state.kept !== null);
  const heading = useRef<HTMLHeadingElement>(null);
  const row = useRef<HTMLOListElement>(null);

  useEffect(() => {
    if (!viewing) {
      return undefined;
    }
    function onKey(event: KeyboardEvent): void {
      const target = event.target instanceof Element ? event.target : null;
      const typing = target instanceof HTMLInputElement || target instanceof HTMLSelectElement || target instanceof HTMLTextAreaElement;
      if (typing || event.altKey || event.ctrlKey || event.metaKey) {
        return;
      }
      if (event.key !== " " && target?.closest('[role="slider"]') != null) {
        return;
      }
      if (event.key === " ") {
        // A control reached with the keyboard is pressed by Space itself.
        if (keepsSpace(target)) {
          return;
        }
        event.preventDefault();
        void say("accepted");
      } else if (event.key === "f" || event.key === "F") {
        event.preventDefault();
        void say("flagged");
      } else if ((event.key === "ArrowLeft" || event.key === "ArrowRight") && target?.closest(".viewer") == null) {
        // The viewer moves its image with the arrow keys while it has the focus.
        event.preventDefault();
        step(event.key === "ArrowLeft" ? -1 : 1);
      }
    }
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
    };
  }, [viewing, say, step]);

  useEffect(() => {
    // The button that starts or stops the run leaves with its banner, and the focus with it.
    focusIfLost(heading);
  }, [aligning]);

  return (
    <div className="screen screen--stage review">
      <div className="screen__top">
        <BackLink href={projectHash(folder)} {...(dirty ? { onHeld: () => undefined } : {})}>
          Project
        </BackLink>
        <div className="screen__title">
          <ScreenHeading headingRef={heading}>Review alignment</ScreenHeading>
          <p className="screen__meta">{summary}</p>
        </div>
        <KeyLegend hints={KEYS} />
        {editing ? (
          <Button
            variant="primary"
            disabled={saving || !dirty}
            onPress={() => {
              void saveEdits();
            }}
          >
            Save
          </Button>
        ) : null}
      </div>
      <BannerSlot>
        <ReviewBanner folder={folder} />
      </BannerSlot>
      <ReviewStage folder={folder} />
      <RowDivider name="alignment" row={row} />
      <ReviewStrip rowRef={row} />
    </div>
  );
}

/** The props of {@link AlignmentScreen}. */
export interface AlignmentScreenProps {
  /** The folder of the project whose alignment is reviewed. */
  readonly folder: string;
  readonly keeper: ReviewKeeper;
}

/**
 * The Review alignment screen of one project.
 *
 * @remarks The stores of the review are made for the visit: what they hold of
 * the project is let go when the screen is left.
 */
export function AlignmentScreen({ folder, keeper }: AlignmentScreenProps): ReactElement {
  const [stores] = useState(() => createReviewStores(keeper));

  useEffect(() => {
    void stores.review.getState().open(folder);
    return () => {
      stores.review.getState().close();
    };
  }, [stores, folder]);

  return (
    <ReviewProvider stores={stores}>
      <AlignmentReview folder={folder} />
    </ReviewProvider>
  );
}
