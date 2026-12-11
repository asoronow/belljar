import { Fragment, useEffect, useMemo, useRef, type ReactElement } from "react";

import { Banner, BannerSlot } from "../components/Banner.js";
import { Button } from "../components/Button.js";
import { Panel } from "../components/Panel.js";
import { StatusMark } from "../components/StatusMark.js";
import { ScreenHeading, focusIfLost } from "../frame/Screen.js";
import { formatBytes, viewOf, type Banner as SetupBanner, type FileRow, type Mark, type Tile } from "../setup-model.mjs";
import { useJobs, useSetup } from "../stores/context.js";
import { atlasRowsOf } from "../stores/setup-store.mjs";
import { AtlasesPanel } from "./AtlasesPanel.js";
import { DefaultsPanel } from "./DefaultsPanel.js";
import "../components/Field.css";
import "../components/FolderField.css";
import "./SetupScreen.css";

const WAITING: Mark = { tone: "plain", icon: "half", word: "WAITING" };
const READY: Mark = { tone: "good", icon: "check", word: "READY" };
const MISSING: Mark = { tone: "fail", icon: "cross", word: "MISSING" };

function Tiles({ tiles }: { readonly tiles: readonly Tile[] }): ReactElement {
  return (
    <dl className="tiles">
      {tiles.map((tile) => (
        <div key={tile.label} className="tile" data-tone={tile.tone}>
          <dt className="tile__label">{tile.label}</dt>
          <dd className="tile__body">
            <span className="tile__value">{tile.value}</span>
            <span className="tile__note">{tile.note}</span>
          </dd>
        </div>
      ))}
    </dl>
  );
}

function Files({ files }: { readonly files: readonly FileRow[] }): ReactElement {
  return (
    <ul className="file-list">
      {files.map((row) => (
        <li key={row.key} className="file-row">
          <StatusMark mark={row.ready ? READY : MISSING} />
          <span className="file-row__name">{row.label}</span>
          <span className="file-row__size">{row.sizeBytes === null ? "" : formatBytes(row.sizeBytes)}</span>
        </li>
      ))}
    </ul>
  );
}

/** What tells one banner from another: the same key is the same banner, which goes on telling. */
function bannerKey(banner: SetupBanner | null): string {
  if (banner === null) {
    return "none";
  }
  switch (banner.kind) {
    case "progress":
      return `progress:${String(banner.cancel)}`;
    case "action":
      return `${banner.action}:${banner.label}:${banner.text}:${String(banner.waiting)}`;
    case "stalled":
    case "note":
      return `${banner.kind}:${banner.text}`;
  }
}

/**
 * The Setup screen: what the app needs to run and whether it has it, with
 * the one action that gets what is missing, the atlases of the younger ages
 * and the settings every run starts from.
 */
export function SetupScreen(): ReactElement {
  const setup = useSetup((state) => state.setup);
  const atlases = useSetup((state) => state.atlases);
  const setUp = useSetup((state) => state.setUp);
  const retry = useSetup((state) => state.retry);
  const stop = useSetup((state) => state.stop);
  const restartServer = useSetup((state) => state.restartServer);
  const atlasAction = useSetup((state) => state.atlasAction);
  const runId = useSetup((state) => state.runId);
  // A run can be stopped from any screen that shows it: the banner tells of it wherever the press is.
  const cancelling = useJobs((state) => runId !== null && state.jobs.some((job) => job.id === runId && job.cancelling));
  const heading = useRef<HTMLHeadingElement>(null);

  const view = useMemo(() => viewOf(setup), [setup]);
  const rows = useMemo(() => atlasRowsOf({ setup, atlases }), [setup, atlases]);
  const banner: SetupBanner | null = view.banner?.kind === "progress" && cancelling ? { ...view.banner, cancel: "stopping" } : view.banner;
  const key = bannerKey(banner);
  const offered = rows.map((row) => (row.action === null ? "" : row.range)).join();

  const mounted = useRef(false);
  useEffect(() => {
    // A pressed button leaves with its banner or row; the focus goes to the top of the screen, not nowhere.
    if (mounted.current) {
      focusIfLost(heading);
    }
    mounted.current = true;
  }, [key, offered]);

  const cancel = (
    <Button variant="quiet" onPress={stop}>
      Cancel
    </Button>
  );

  return (
    <div className="screen screen--setup">
      <ScreenHeading headingRef={heading}>Setup</ScreenHeading>
      <BannerSlot>
        <Fragment key={key}>
          {banner === null ? null : banner.kind === "progress" ? (
            banner.cancel === "stopping" ? (
              <Banner kind="running" progress={{ text: "Cancelling", fraction: null }} />
            ) : (
              <Banner kind="running" progress={{ text: banner.text, detail: banner.detail, fraction: banner.fraction }}>
                {banner.cancel === "offered" ? cancel : null}
              </Banner>
            )
          ) : banner.kind === "stalled" ? (
            <Banner kind="warning" text={banner.text}>
              <Button variant="primary" onPress={retry}>
                Retry
              </Button>
              {cancel}
            </Banner>
          ) : banner.kind === "note" ? (
            <Banner kind="warning" text={banner.text} />
          ) : (
            <Banner kind={banner.label === "Set up" ? "warning" : "error"} text={banner.text} {...(banner.waiting ? { waiting: WAITING } : {})}>
              <Button variant="primary" disabled={banner.waiting} onPress={banner.action === "setup" ? setUp : restartServer}>
                {banner.label}
              </Button>
            </Banner>
          )}
        </Fragment>
      </BannerSlot>
      <Tiles tiles={view.tiles} />
      <div className="setup-columns">
        <div className="setup-columns__main">
          <Panel heading="MODELS AND ADULT ATLAS">
            <Files files={view.files} />
          </Panel>
          <AtlasesPanel rows={rows} onAction={atlasAction} />
        </div>
        <DefaultsPanel />
      </div>
    </div>
  );
}
