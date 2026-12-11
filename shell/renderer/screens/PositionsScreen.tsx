import { motion } from "motion/react";
import { useEffect, useState, type ReactElement } from "react";

import { BackLink } from "../components/BackLink.js";
import { Banner, BannerSlot } from "../components/Banner.js";
import { Button } from "../components/Button.js";
import { Checkbox } from "../components/Checkbox.js";
import { KeyLegend, type KeyHint } from "../components/KeyLegend.js";
import { SegmentedChoice } from "../components/SegmentedChoice.js";
import { ScreenHeading } from "../frame/Screen.js";
import { keepsSpace } from "../key-target.mjs";
import {
  acceptedText,
  allAccepted,
  angleText,
  isUnaccepted,
  keyMove,
  movedText,
  REGION_CHOICES,
  withAngle,
  withAp,
  withLinked,
  withRegion,
  type Axis,
} from "../positions-model.mjs";
import { projectHash } from "../projects-model.mjs";
import { useMask, usePositions } from "../stores/context.js";
import { unsavedMasks } from "../stores/mask-store.mjs";
import { isUnsaved } from "../stores/positions-store.mjs";
import type { TileKeeper } from "../tile-keeper.mjs";
import { PositionDial } from "./PositionDial.js";
import { PositionList } from "./PositionList.js";
import { AtlasPane, SectionPane, type PaneKeeper } from "./PositionPanes.js";
import { PredictionDialog } from "./PredictionDialog.js";
import "./PositionsScreen.css";

const KEYS: readonly KeyHint[] = [
  { keys: ["Space"], label: "Accept" },
  { keys: ["←", "→"], label: "Section" },
  { keys: ["↑", "↓"], label: "Position" },
];

/** The controls that answer the keys of the screen themselves while they have the focus, the arrows among them. */
const OWN_KEYS = 'input, select, [role="slider"], [role="checkbox"], [role="dialog"], .viewer';
const TYPING = 'input, select, textarea, [role="dialog"]';

const FADE = { duration: 0.12 } as const;

const planeText = (value: number): string => String(Math.round(value));

/** The props of {@link PositionsScreen}. */
export interface PositionsScreenProps {
  /** The folder of the project whose positions are reviewed. */
  readonly folder: string;
  /** What sees that the sections have images to show. */
  readonly keeper: PaneKeeper & Pick<TileKeeper, "keep">;
}

/**
 * The sections of a project beside the plane of the atlas each is thought to
 * be cut at, where the position along the brain, the two angles of the cut
 * and the part of the brain shown are corrected, and each section accepted.
 * The sections not yet accepted are predicted from the accepted ones in a
 * dialog, and a mask is painted on the plane of a section. While the mask
 * is painted the plane has the room of the dials and of the image of the
 * section; the keys of the screen stay.
 */
export function PositionsScreen({ folder, keeper }: PositionsScreenProps): ReactElement {
  const held = usePositions((state) => state.folder);
  const saved = usePositions((state) => state.saved);
  const now = usePositions((state) => state.now);
  const selected = usePositions((state) => state.selected);
  const saving = usePositions((state) => state.saving);
  const failure = usePositions((state) => state.failure);
  const leaving = usePositions((state) => state.leaving);
  const slice = usePositions((state) => state.slice);
  const open = usePositions((state) => state.open);
  const close = usePositions((state) => state.close);
  const select = usePositions((state) => state.select);
  const edit = usePositions((state) => state.edit);
  const accept = usePositions((state) => state.accept);
  const move = usePositions((state) => state.move);
  const holdLeave = usePositions((state) => state.holdLeave);
  const moved = usePositions((state) => state.moved);
  const masks = useMask((state) => state.saved);
  const masksUnsaved = useMask((state) => unsavedMasks(state).length > 0);
  const maskFailure = useMask((state) => state.failure);
  const masking = useMask((state) => state.tool);
  const maskSaving = useMask((state) => state.saving);
  const saveMasks = useMask((state) => state.save);
  const [predicting, setPredicting] = useState(false);

  const loaded = held === folder && saved !== null && now !== null;
  const position = loaded ? now.sections[selected] : undefined;
  const dirty = loaded && (isUnsaved({ saved, now }) || masksUnsaved);
  const told = failure ?? maskFailure;
  // A stroke begun under the pointer must not move the slice: while the mask is painted its own Save tells of it.
  const unsavedTold = loaded && (isUnsaved({ saved, now }) || (masksUnsaved && (!masking || leaving)));

  useEffect(() => {
    void open(folder);
    void keeper.keep(folder);
    return close;
  }, [folder, keeper, open, close]);

  useEffect(() => {
    if (!loaded) {
      return undefined;
    }
    const onKey = (event: KeyboardEvent): void => {
      const { target } = event;
      const focused = target instanceof Element ? target : null;
      if (event.altKey || event.ctrlKey || event.metaKey) {
        return;
      }
      // Space accepts from anywhere but a field being typed in, a dialog, or a control
      // reached with the keyboard, which Space presses. The other keys stay with a slider,
      // a field or the viewer while it has the focus.
      if (event.key === " " ? focused?.closest(TYPING) != null || keepsSpace(target) : focused?.closest(OWN_KEYS) != null) {
        return;
      }
      const asked = keyMove(event.key);
      if (asked !== null) {
        event.preventDefault();
        event.stopPropagation();
        move(asked);
      }
    };
    // Taken before the controls see it: the choice of a region would also move its focus with the arrows.
    window.addEventListener("keydown", onKey, true);
    return () => {
      window.removeEventListener("keydown", onKey, true);
    };
  }, [loaded, move]);

  const angle = (label: string, axis: Axis): ReactElement | null =>
    !loaded || position === undefined ? null : (
      <PositionDial
        label={label}
        value={position[axis]}
        range={now.angleRange}
        step={0.1}
        show={angleText}
        onChange={(value) => {
          edit((positions, at) => withAngle(positions, at, axis, Math.round(value * 10) / 10));
        }}
      />
    );

  return (
    <div className="screen screen--stage">
      <div className="screen__top">
        <BackLink href={projectHash(folder)} {...(dirty ? { onHeld: holdLeave } : {})}>
          Project
        </BackLink>
        <div className="screen__title">
          <ScreenHeading>Positions</ScreenHeading>
          <p className="screen__meta">
            {!loaded || position === undefined ? "" : `${position.section} · ${String(selected + 1)}/${String(now.sections.length)} · ${acceptedText(saved)}`}
          </p>
        </div>
        <Button
          variant="quiet"
          disabled={!loaded}
          onPress={() => {
            setPredicting(true);
          }}
        >
          Prediction
        </Button>
        <Button
          variant="quiet"
          disabled={!loaded || selected === 0}
          onPress={() => {
            select(selected - 1);
          }}
        >
          Previous
        </Button>
        <Button
          variant="quiet"
          disabled={!loaded || selected === now.sections.length - 1}
          onPress={() => {
            select(selected + 1);
          }}
        >
          Next
        </Button>
        <Button
          variant="quiet"
          disabled={!loaded || saving || !now.sections.some((_row, index) => isUnaccepted(saved, now, index))}
          onPress={() => void accept(null, false)}
        >
          Accept all
        </Button>
        <Button variant="primary" disabled={!loaded || saving || !isUnaccepted(saved, now, selected)} onPress={() => void accept(selected, true)}>
          Accept
        </Button>
      </div>
      <BannerSlot>
        {told !== null ? (
          <Banner key="failure" kind="error" text={told} />
        ) : unsavedTold ? (
          <Banner key="unsaved" kind="warning" text="Unsaved changes">
            {masksUnsaved && !masking ? (
              <Button variant="quiet" disabled={maskSaving} onPress={() => void saveMasks()}>
                Save mask
              </Button>
            ) : null}
            {leaving ? (
              <Button variant="quiet" href={projectHash(folder)}>
                Leave without saving
              </Button>
            ) : null}
          </Banner>
        ) : moved !== null ? (
          <Banner key="moved" kind="good" text={movedText(moved)} />
        ) : loaded && allAccepted(now) ? (
          <Banner key="done" kind="good" text="All positions accepted">
            <Button variant="primary" href={projectHash(folder)}>
              Back to project
            </Button>
          </Banner>
        ) : null}
      </BannerSlot>
      {!loaded || position === undefined ? null : (
        <div className="positions">
          <div className="positions__main">
            {masking ? null : (
              <motion.div className="positions__controls" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={FADE}>
                <PositionDial
                  label="Front to back"
                  value={position.ap}
                  range={now.apRange}
                  step={1}
                  show={planeText}
                  onChange={(value) => {
                    edit((positions, at) => withAp(positions, at, value));
                  }}
                />
                {angle("Tilt left to right", "angleY")}
                {angle("Tilt top to bottom", "angleX")}
                <div className="dial dial--check">
                  <Checkbox
                    label="Same angles for all sections"
                    checked={position.linked}
                    onChange={(linked) => {
                      edit((positions, at) => withLinked(positions, at, linked));
                    }}
                  />
                  <span id="positions-region" className="visually-hidden">
                    Part of the brain in the section
                  </span>
                  <SegmentedChoice
                    labelledBy="positions-region"
                    options={REGION_CHOICES}
                    value={position.region}
                    onChange={(region) => {
                      edit((positions, at) => withRegion(positions, at, region));
                    }}
                  />
                  <KeyLegend hints={KEYS} />
                </div>
              </motion.div>
            )}
            <div className="positions__panes" data-masking={masking ? "" : undefined}>
              <SectionPane keeper={keeper} folder={folder} stem={position.section} />
              <AtlasPane slice={slice} section={position.section}>
                <KeyLegend hints={KEYS} />
              </AtlasPane>
            </div>
          </div>
          <PositionList saved={saved} now={now} masks={masks} selected={selected} onSelect={select} />
        </div>
      )}
      <PredictionDialog
        open={predicting}
        onClose={() => {
          setPredicting(false);
        }}
      />
    </div>
  );
}
