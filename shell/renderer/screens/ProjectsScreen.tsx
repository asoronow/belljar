import { useEffect, useRef, type ReactElement } from "react";

import { Banner, BannerSlot } from "../components/Banner.js";
import { Button } from "../components/Button.js";
import { Panel } from "../components/Panel.js";
import { StatusMark } from "../components/StatusMark.js";
import { ScreenHeading, focusIfLost } from "../frame/Screen.js";
import { projectHash, rowOf, type ProjectRow } from "../projects-model.mjs";
import { useApp, useProjects } from "../stores/context.js";
import { KeptFolders, ProjectMenu } from "./ProjectMenu.js";
import "./ProjectsScreen.css";

function Track({ row }: { readonly row: ProjectRow }): ReactElement {
  if (row.track.length === 0) {
    return <span />;
  }
  return (
    <span className="track" role="img" aria-label={row.trackLabel}>
      {row.track.map((cell, index) => (
        <span key={index} className="track__cell" data-state={cell} />
      ))}
    </span>
  );
}

interface RowProps {
  readonly row: ProjectRow;
  onRemove(): void;
  /** Called once the project of the row is off the list. */
  onGone(): void;
}

function Row({ row, onRemove, onGone }: RowProps): ReactElement {
  return (
    <li className="project-row" data-tone={row.mark.tone}>
      <StatusMark mark={row.mark} />
      <div className="project-row__text">
        <span className="project-row__name">{row.name}</span>
        <span className="project-row__meta">{row.meta}</span>
        <span className="project-row__folder" title={row.folder}>
          <bdi>{row.folder}</bdi>
        </span>
      </div>
      <Track row={row} />
      {row.action === "open" ? (
        <div className="project-row__actions">
          <Button variant="quiet" href={projectHash(row.folder)} label={`Open ${row.name}`}>
            Open
          </Button>
          <ProjectMenu name={row.name} folder={row.folder} onGone={onGone} />
        </div>
      ) : row.action === "remove" ? (
        <Button variant="quiet" onPress={onRemove} label={`Remove ${row.name} from the list`}>
          Remove
        </Button>
      ) : (
        <span />
      )}
    </li>
  );
}

/**
 * The Projects screen: the projects the app opened or made, newest first,
 * each with how far it is. The list is asked for again each time the screen
 * is shown and each time the server becomes ready.
 */
export function ProjectsScreen(): ReactElement {
  const server = useApp((state) => state.server);
  const recent = useProjects((state) => state.recent);
  const standings = useProjects((state) => state.standings);
  const failure = useProjects((state) => state.failure);
  const created = useProjects((state) => state.created);
  const load = useProjects((state) => state.load);
  const forget = useProjects((state) => state.forget);
  const setCreated = useProjects((state) => state.setCreated);
  const heading = useRef<HTMLHeadingElement>(null);
  const removal = useProjects((state) => state.removal);
  const clearRemoval = useProjects((state) => state.clearRemoval);
  // The pressed button leaves with its row, and the focus with it.
  const toHeading = (): void => {
    focusIfLost(heading);
  };

  useEffect(() => {
    // While the server starts there is nothing to ask.
    if (server !== "starting" && server !== "restarting") {
      void load();
    }
  }, [server, load]);

  useEffect(
    () => () => {
      // The note of a created project, and what a deletion left to tell, are shown once.
      setCreated(null);
      clearRemoval();
    },
    [setCreated, clearRemoval],
  );

  return (
    <div className="screen">
      <div className="screen__top">
        <ScreenHeading headingRef={heading}>Projects</ScreenHeading>
        <Button variant="primary" href="#new-project">
          New project
        </Button>
      </div>
      <BannerSlot>
        {failure !== null ? (
          <Banner kind="error" text={failure}>
            <Button variant="primary" onPress={() => void load()}>
              Retry
            </Button>
          </Banner>
        ) : removal !== null ? (
          <Banner kind={removal.deleted ? "warning" : "error"} text={removal.text} details={removal.kept.length === 0 ? undefined : <KeptFolders kept={removal.kept} />}>
            <Button
              variant="quiet"
              onPress={() => {
                clearRemoval();
                // The pressed button leaves with its banner, and the focus with it.
                heading.current?.focus();
              }}
            >
              Dismiss
            </Button>
          </Banner>
        ) : created !== null ? (
          <Banner kind="good" text="Project created">
            <Button variant="quiet" href={projectHash(created)}>
              Open
            </Button>
          </Banner>
        ) : null}
      </BannerSlot>
      {recent === null ? null : recent.length === 0 ? (
        <p className="empty">No projects yet</p>
      ) : (
        <Panel heading="RECENT PROJECTS">
          <ul className="project-list">
            {recent.map((project) => (
              <Row
                key={project.folder}
                row={rowOf(project, standings[project.folder]?.standing ?? null)}
                onRemove={() => {
                  void forget(project.folder).then(toHeading);
                }}
                onGone={toHeading}
              />
            ))}
          </ul>
        </Panel>
      )}
    </div>
  );
}
