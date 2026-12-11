import { useEffect, useRef, useState, type ReactElement } from "react";
import { useStore } from "zustand";

import type { ShellApi } from "../../api.mjs";
import { BackLink } from "../components/BackLink.js";
import { Banner, BannerNote, BannerSlot } from "../components/Banner.js";
import { Button } from "../components/Button.js";
import { SegmentedChoice } from "../components/SegmentedChoice.js";
import { ViewerPane } from "../components/Viewer.js";
import { ScreenHeading, focusIfLost } from "../frame/Screen.js";
import { projectHash } from "../projects-model.mjs";
import { IMAGE_CHOICES, buildFraction, positionText } from "../section-model.mjs";
import { useJobs, useStores } from "../stores/context.js";
import { createSectionViewStore, type SectionNotice, type SectionViewStore } from "../stores/section-view-store.mjs";
import type { TileKeeper } from "../tile-keeper.mjs";
import { TINTS, tintCss, tintName, zoomText, type ChannelSetting, type Point } from "../viewer-model.mjs";
import "./Stage.css";

/** What a section asks of the keeper of the tiles, and the shell its builds go through. */
export type SectionKeeper = Pick<TileKeeper, "keep" | "waiting" | "onSettled"> & { readonly shell: Pick<ShellApi, "invoke" | "run"> };

interface NoticeProps {
  readonly notice: SectionNotice;
  onBuild(): void;
  onCancel(): void;
}

/** The one thing that stands in the way of the image, with the one action that answers it. */
function SectionBanner({ notice, onBuild, onCancel }: NoticeProps): ReactElement | null {
  const job = useJobs((state) => (notice.kind === "building" ? state.jobs.find((candidate) => candidate.id === notice.id) : undefined));
  switch (notice.kind) {
    case "none":
      return null;
    case "note":
      return <BannerNote>{notice.text}</BannerNote>;
    case "error":
      return <Banner kind="error" text={notice.text} />;
    case "missing":
      return (
        <Banner kind="warning" text={notice.text}>
          <Button variant="primary" onPress={onBuild}>
            Build tiles
          </Button>
        </Banner>
      );
    case "failed":
      return (
        <Banner kind="error" text={notice.text}>
          <Button variant="primary" onPress={onBuild}>
            {notice.action}
          </Button>
        </Banner>
      );
    case "building":
      return (
        <Banner kind="running" progress={{ text: "Building tiles", fraction: job === undefined ? null : buildFraction(job.current, job.total) }}>
          <Button variant="quiet" disabled={job?.cancelling === true} onPress={onCancel}>
            Cancel
          </Button>
        </Banner>
      );
  }
}

interface ChannelsProps {
  readonly channels: readonly ChannelSetting[];
  onChange(index: number, changed: Partial<ChannelSetting>): void;
}

/** Each channel of the image, shown or not and in a tint. One channel has nothing to choose: it is shown, in gray. */
function Channels({ channels, onChange }: ChannelsProps): ReactElement {
  return (
    <div className="channels" role="group" aria-label="Channels">
      {channels.length === 1
        ? null
        : channels.map((setting, index) => (
            <div className="channel" key={index}>
              <button
                type="button"
                className="choice channel__toggle"
                aria-label={`Channel ${String(index + 1)}`}
                aria-pressed={setting.visible}
                onClick={() => {
                  onChange(index, { visible: !setting.visible });
                }}
              >
                <span className="channel__swatch" aria-hidden="true" style={{ backgroundColor: tintCss(setting.tint) }} />
                <span>{String(index + 1)}</span>
              </button>
              <select
                className="channel__tint"
                aria-label={`Tint of channel ${String(index + 1)}`}
                value={tintName(setting.tint)}
                onChange={(event) => {
                  const chosen = TINTS.find((named) => named.name === event.target.value);
                  if (chosen !== undefined) {
                    onChange(index, { tint: chosen.tint });
                  }
                }}
              >
                {TINTS.map((named) => (
                  <option key={named.name} value={named.name}>
                    {named.name}
                  </option>
                ))}
              </select>
            </div>
          ))}
    </div>
  );
}

/** The props of {@link SectionView}. */
export interface SectionViewProps {
  readonly folder: string;
  readonly stem: string;
  readonly store: SectionViewStore;
}

/**
 * One section drawn from its store: its image in the viewer, with its
 * channels, or the one thing that stands in the way of it.
 */
export function SectionView({ folder, stem, store }: SectionViewProps): ReactElement {
  const image = useStore(store, (state) => state.image);
  const hasDetection = useStore(store, (state) => state.hasDetection);
  const channels = useStore(store, (state) => state.channels);
  const meta = useStore(store, (state) => state.meta);
  const source = useStore(store, (state) => state.source);
  const notice = useStore(store, (state) => state.notice);
  const { showImage, changeChannel, build, cancelBuild, tilesReported } = store.getState();
  const [zoom, setZoom] = useState("");
  const [pixel, setPixel] = useState<Point | null>(null);
  const heading = useRef<HTMLHeadingElement>(null);

  useEffect(() => {
    // A pressed button leaves with its banner, and the focus with it.
    focusIfLost(heading);
  }, [notice]);

  return (
    <div className="screen screen--stage">
      <div className="screen__top">
        <BackLink href={projectHash(folder)}>Project</BackLink>
        <div className="screen__title">
          <ScreenHeading headingRef={heading}>{stem}</ScreenHeading>
          <p className="screen__meta">{meta}</p>
        </div>
        <span className="visually-hidden" id="section-image">
          Image
        </span>
        {hasDetection ? <SegmentedChoice labelledBy="section-image" options={IMAGE_CHOICES} value={image} onChange={showImage} /> : null}
      </div>
      <BannerSlot>
        <SectionBanner notice={notice} onBuild={build} onCancel={cancelBuild} />
      </BannerSlot>
      <div className="stage" hidden={source === null}>
        <div className="stage__bar">
          <Channels channels={channels} onChange={changeChannel} />
          <div className="viewer-status">
            <span className="viewer-status__item">{zoom}</span>
            <span className="viewer-status__item">{positionText(pixel)}</span>
          </div>
        </div>
        <ViewerPane
          label={stem}
          source={source}
          channels={channels}
          onView={(view) => {
            setZoom(`ZOOM ${zoomText(view.scale)}`);
          }}
          onPointer={(report) => {
            setPixel(report.pixel);
          }}
          onTiles={tilesReported}
        />
      </div>
    </div>
  );
}

/** The props of {@link SectionScreen}. */
export interface SectionScreenProps {
  /** The folder of the project the section is of. */
  readonly folder: string;
  /** The name of the section. */
  readonly stem: string;
  readonly keeper: SectionKeeper;
}

/**
 * The Section screen: one section of a project in the viewer.
 *
 * @remarks The store of the section is made for the visit. A build of its
 * tiles goes on when the screen is left, and is followed again on return.
 */
export function SectionScreen({ folder, stem, keeper }: SectionScreenProps): ReactElement {
  const { jobs } = useStores();
  const [store] = useState(() => createSectionViewStore(keeper.shell, keeper, jobs));

  useEffect(() => {
    void store.getState().open(folder, stem);
    return () => {
      store.getState().close();
    };
  }, [store, folder, stem]);

  return <SectionView folder={folder} stem={stem} store={store} />;
}
