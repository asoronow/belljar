import { useEffect, useRef, type ReactElement } from "react";

import { Banner, BannerSlot } from "../components/Banner.js";
import { Button } from "../components/Button.js";
import { Panel } from "../components/Panel.js";
import { StatusMark } from "../components/StatusMark.js";
import { ScreenHeading, focusIfLost } from "../frame/Screen.js";
import { projectHash, rowOf, type ProjectRow } from "../projects-model.mjs";
import { useApp, useProjects } from "../stores/context.js";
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

function Row({ row, onRemove }: { readonly row: ProjectRow; onRemove(): void }): ReactElement {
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
        <Button variant="quiet" href={projectHash(row.folder)} label={`Open ${row.name}`}>
          Open
        </Button>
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

  useEffect(() => {
    // While the server starts there is nothing to ask.
    if (server !== "starting" && server !== "restarting") {
      void load();
    }
  }, [server, load]);

  useEffect(
    () => () => {
      // The note of a created project is shown once.
      setCreated(null);
    },
    [setCreated],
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
                  // The pressed button leaves with its row, and the focus with it.
                  void forget(project.folder).then(() => {
                    focusIfLost(heading);
                  });
                }}
              />
            ))}
          </ul>
        </Panel>
      )}
    </div>
  );
}
