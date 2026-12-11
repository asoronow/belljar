import { useEffect, useMemo, useRef, useSyncExternalStore, type ReactElement } from "react";

import { Banner, BannerSlot } from "../components/Banner.js";
import { Button } from "../components/Button.js";
import { Panel } from "../components/Panel.js";
import { useNow } from "../frame/hooks.mjs";
import { ScreenHeading, focusIfLost } from "../frame/Screen.js";
import { outcomeTitle, projectRuns, stepOf, type ProjectRuns } from "../jobs-model.mjs";
import { editHash } from "../new-project-model.mjs";
import { parseSettings, projectMeta } from "../projects-model.mjs";
import { nextRow, rowsOf, runDetail, runFraction, runText, stepMethod, type RunStep, type StepRow } from "../run-model.mjs";
import { parseSections, stackedImages } from "../section-model.mjs";
import { STARTING_FORMS, changedSettings, parseStepSettings, type SettingsStep } from "../step-settings-model.mjs";
import { useApp, useJobs, useProjects, useStepSettings } from "../stores/context.js";
import { isActive } from "../stores/jobs-store.mjs";
import type { OpenProject } from "../stores/projects-store.mjs";
import { preparingText, type TileKeeper } from "../tile-keeper.mjs";
import { ImageList } from "./ImageList.js";
import { KeptFolders, ProjectMenu } from "./ProjectMenu.js";
import { SectionMap } from "./SectionMap.js";
import { StepSettingsDialog } from "./StepSettingsDialog.js";
import { FailedSections, StepList } from "./StepList.js";
import "./ProjectScreen.css";

/** How often at most the project is read again while a step goes from section to section. */
const RELOAD_EVERY_MS = 2_000;

/** The props of {@link ProjectScreen}. */
export interface ProjectScreenProps {
  /** The folder of the project to show. */
  readonly folder: string;
  /** What sees that the sections have images to show, and tells how far that is. */
  readonly keeper: Pick<TileKeeper, "keep" | "standing" | "onChange"> & { readonly shell: Pick<TileKeeper["shell"], "run"> };
}

function SetupNeeded(): ReactElement {
  return (
    <Banner kind="warning" text="Setup is needed">
      <Button variant="primary" href="#setup">
        Open Setup
      </Button>
    </Banner>
  );
}

interface StepBannerProps {
  readonly rows: readonly StepRow[];
  readonly runs: ProjectRuns;
  readonly lacking: boolean;
  /** The sections each step has to do again, by step. */
  readonly due: ReadonlyMap<string, ReadonlySet<string>>;
  onRun(step: RunStep): void;
  onCancel(id: string): void;
}

/** The one thing to do next in a project: follow the run, set the app up, run a step again, or take the next one. */
function StepBanner({ rows, runs, lacking, due, onRun, onCancel }: StepBannerProps): ReactElement | null {
  const { running, outcome } = runs;
  const now = useNow(running !== null);
  if (running !== null) {
    return (
      <Banner kind="running" progress={{ text: runText(running, running.cancelling), detail: runDetail(running, now), fraction: runFraction(running) }}>
        <Button
          variant="quiet"
          disabled={running.cancelling}
          onPress={() => {
            onCancel(running.id);
          }}
        >
          Cancel
        </Button>
      </Banner>
    );
  }
  if (lacking) {
    return <SetupNeeded />;
  }
  if (outcome !== null && outcome.error !== null) {
    return <Banner kind="error" text={outcome.error} />;
  }
  if (outcome !== null && (outcome.cancelled || outcome.failed.length > 0)) {
    return (
      <Banner kind={outcome.cancelled ? "warning" : "error"} text={outcomeTitle(outcome)} details={outcome.failed.length === 0 ? null : <FailedSections failed={outcome.failed} />}>
        <Button
          variant="primary"
          onPress={() => {
            onRun(outcome.step);
          }}
        >
          Run again
        </Button>
      </Banner>
    );
  }
  // A step that ran to its end counts as settled only while it has no sections to do again.
  const next = nextRow(rows, new Set([...runs.settled].filter((step) => (due.get(step)?.size ?? 0) === 0)));
  if (next === null || next.action === null) {
    return null;
  }
  const { action } = next;
  if (action.kind === "link") {
    return (
      <Banner kind="warning" text={next.label}>
        <Button variant="primary" href={action.href}>
          Open
        </Button>
      </Banner>
    );
  }
  return (
    <Banner kind="good" text={next.label}>
      <Button
        variant="primary"
        onPress={() => {
          onRun(action.step);
        }}
      >
        Run next step
      </Button>
    </Banner>
  );
}

/** Read the project again as a step moves on to another section, and once it has ended. */
function useReloadWithRun(runs: ProjectRuns, folder: string, openProject: (folder: string, again: boolean) => Promise<void>): void {
  const section = runs.running?.section ?? null;
  const running = runs.running?.id ?? null;
  const before = useRef({ section, running, reloaded: 0 });
  useEffect(() => {
    const was = before.current;
    const now = Date.now();
    // The section before this one has ended, and the project says how.
    const moved = section !== null && was.section !== null && section !== was.section && now - was.reloaded >= RELOAD_EVERY_MS;
    const ended = was.running !== null && running === null;
    if (moved || ended) {
      void openProject(folder, true);
    }
    before.current = { section, running, reloaded: moved || ended ? now : was.reloaded };
  }, [section, running, folder, openProject]);
}

function usePreparing(keeper: ProjectScreenProps["keeper"], folder: string): string {
  const told = (): string => {
    const standing = keeper.standing(folder);
    return standing === null ? "" : preparingText(standing);
  };
  return useSyncExternalStore((listener) => keeper.onChange(listener), told, told);
}

/**
 * One project: its name, what its images are, how far each step is
 * with the one thing to do next, and its sections.
 */
export function ProjectScreen({ folder, keeper }: ProjectScreenProps): ReactElement {
  const ready = useApp((state) => state.server === "ready");
  const lacking = useApp((state) => state.setupNeeded === true);
  const held = useProjects((state) => state.open);
  const openProject = useProjects((state) => state.openProject);
  const closeProject = useProjects((state) => state.closeProject);
  const jobs = useJobs((state) => state.jobs);
  const cancel = useJobs((state) => state.cancel);
  const openSettings = useStepSettings((state) => state.open);
  const closeSettings = useStepSettings((state) => state.close);
  const preparing = usePreparing(keeper, folder);
  const heading = useRef<HTMLHeadingElement>(null);
  const removal = useProjects((state) => state.removal);
  const clearRemoval = useProjects((state) => state.clearRemoval);
  /** A deletion of this project that did not go through, until it is dismissed or a step is run. */
  const notDeleted = removal !== null && removal.folder === folder && !removal.deleted ? removal : null;

  const project: OpenProject | null = held?.folder === folder ? held : null;
  const status = project?.status ?? null;
  const opened: unknown = project?.opened ?? null;
  const runs = useMemo(() => projectRuns(jobs, folder), [jobs, folder]);
  /** One step runs at a time, whichever project it is of. */
  const busy = jobs.some((job) => isActive(job) && stepOf(job.method) !== null);

  useEffect(() => {
    // Asked again when the server comes back: what is on screen stays until it answers.
    void openProject(folder, true);
  }, [folder, ready, openProject]);
  useEffect(() => closeProject, [folder, closeProject]);
  useEffect(() => closeSettings, [folder, closeSettings]);
  useEffect(() => {
    if (status !== null) {
      document.title = `${status.name} · Belljar`;
      void keeper.keep(folder);
    }
  }, [status?.name, folder, keeper]);
  useReloadWithRun(runs, folder, openProject);
  useEffect(() => {
    if (notDeleted !== null) {
      // A deletion that stopped midway has changed what the project holds.
      void openProject(folder, true);
    }
  }, [notDeleted, folder, openProject]);
  useEffect(() => {
    // A run that starts has its own banner to show.
    if (runs.running !== null) {
      clearRemoval();
    }
  }, [runs.running?.id, clearRemoval]);
  useEffect(() => {
    // The button that starts or stops a run leaves with its banner, and the focus with it.
    focusIfLost(heading);
  }, [runs.running?.id]);

  const rows = useMemo(() => {
    if (status === null) {
      return [];
    }
    const told = rowsOf(folder, status, runs.running, runs.last, stackedImages(opened));
    return busy && runs.running === null ? told.map((row) => ({ ...row, action: null })) : told;
  }, [folder, status, runs.running, runs.last, opened, busy]);
  const changed = useMemo(() => {
    const forms = parseStepSettings(opened);
    const of = (step: SettingsStep): readonly string[] => (forms === null ? [] : changedSettings(step, STARTING_FORMS, forms));
    return { sharpen: of("sharpen"), detect: of("detect"), count: of("count") };
  }, [opened]);
  const sections = useMemo(
    () => (status === null ? [] : parseSections(opened, status.marks, runs.running?.section ?? null, status.due)),
    [opened, status, runs.running?.section],
  );

  function run(step: RunStep): void {
    if (!busy && !lacking) {
      // Through the keeper, which holds its builds back while a step runs.
      keeper.shell.run(stepMethod(step), { project: folder });
    }
  }

  return (
    <div className="screen screen--project">
      <div className="screen__top">
        <div className="screen__title">
          <ScreenHeading headingRef={heading}>{status?.name ?? "Project"}</ScreenHeading>
          <p className="screen__meta">{status === null ? "" : projectMeta(status, parseSettings(opened))}</p>
        </div>
        {status === null ? null : (
          <>
            <Button variant="quiet" href={editHash(folder)}>
              Edit project
            </Button>
            <ProjectMenu
              name={status.name}
              folder={folder}
              onGone={() => {
                window.location.hash = "#projects";
              }}
            />
          </>
        )}
        <Button variant="quiet" href="#projects">
          Back
        </Button>
      </div>
      <BannerSlot>
        {notDeleted !== null ? (
          <Banner kind="error" text={notDeleted.text} details={notDeleted.kept.length === 0 ? undefined : <KeptFolders kept={notDeleted.kept} />}>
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
        ) : status !== null ? (
          <StepBanner rows={rows} runs={runs} lacking={lacking} due={status.due} onRun={run} onCancel={cancel} />
        ) : project?.failure != null ? (
          lacking ? (
            <SetupNeeded />
          ) : (
            <Banner kind="error" text={project.failure} />
          )
        ) : null}
      </BannerSlot>
      <StepList
        rows={rows}
        onRun={run}
        changed={changed}
        onSettings={(step) => {
          void openSettings(folder, step);
        }}
      />
      <StepSettingsDialog
        onSaved={(saved) => {
          void openProject(saved, true);
        }}
      />
      {sections.length === 0 ? null : (
        <Panel heading="SECTIONS">
          <p className="panel__note">{preparing}</p>
          <SectionMap folder={folder} sections={sections} />
          <ImageList folder={folder} sections={sections} />
        </Panel>
      )}
    </div>
  );
}
