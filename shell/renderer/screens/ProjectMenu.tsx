import { useState, type ReactElement } from "react";

import { Banner, BannerSlot } from "../components/Banner.js";
import { Button } from "../components/Button.js";
import { Dialog } from "../components/Dialog.js";
import { Icon } from "../components/Icon.js";
import { Menu } from "../components/Menu.js";
import { runsIn } from "../jobs-model.mjs";
import { DELETE_KEEPS, DELETE_REMOVES, PROJECT_RUNNING } from "../projects-model.mjs";
import { useJobs, useProjects } from "../stores/context.js";
import "./ProjectMenu.css";

/** The props of {@link DeleteProjectFacts}. */
export interface DeleteProjectFactsProps {
  readonly name: string;
  readonly folder: string;
  /** True while a run of the project is under way, and it cannot be deleted. */
  readonly running: boolean;
}

/** What the question before a deletion tells: which project, what goes to the trash and what stays. */
export function DeleteProjectFacts({ name, folder, running }: DeleteProjectFactsProps): ReactElement {
  return (
    <>
      <BannerSlot>{running ? <Banner kind="warning" text={PROJECT_RUNNING} /> : null}</BannerSlot>
      <p className="delete-project__name">{name}</p>
      <p className="delete-project__folder">{folder}</p>
      <ul className="delete-project__fate">
        <li data-tone="fail">
          <Icon name="cross" />
          <span>{DELETE_REMOVES}</span>
        </li>
        <li data-tone="good">
          <Icon name="check" />
          <span>{DELETE_KEEPS}</span>
        </li>
      </ul>
    </>
  );
}

/** The props of {@link DeleteProjectDialog}. */
export interface DeleteProjectDialogProps extends DeleteProjectFactsProps {
  readonly open: boolean;
  /** True while the deletion asked for is carried out. */
  readonly busy: boolean;
  onClose(): void;
  onConfirm(): void;
}

/**
 * The question asked before a project is deleted.
 *
 * @remarks Cancel comes first and takes the focus, so that Enter deletes nothing.
 */
export function DeleteProjectDialog({ open, name, folder, running, busy, onClose, onConfirm }: DeleteProjectDialogProps): ReactElement {
  return (
    <Dialog
      open={open}
      onClose={onClose}
      title="Delete project"
      actions={
        <>
          <Button variant="quiet" disabled={busy} onPress={onClose}>
            Cancel
          </Button>
          <Button variant="danger" disabled={busy || running} onPress={onConfirm}>
            Delete project
          </Button>
        </>
      }
    >
      <DeleteProjectFacts name={name} folder={folder} running={running} />
    </Dialog>
  );
}

/** The props of {@link ProjectMenu}. */
export interface ProjectMenuProps {
  readonly name: string;
  readonly folder: string;
  /** Called once the project is off the list: deleted, or only taken off it. */
  onGone(): void;
  /** Called with why a deletion did not go through, and with null when one is started. */
  onProblem(problem: string | null): void;
}

/**
 * The lesser actions of a project, behind one quiet button: take it off the
 * list, which deletes nothing, or delete it once the user has confirmed.
 */
export function ProjectMenu({ name, folder, onGone, onProblem }: ProjectMenuProps): ReactElement {
  const forget = useProjects((state) => state.forget);
  const remove = useProjects((state) => state.remove);
  const running = useJobs((state) => runsIn(state.jobs, folder));
  const [asking, setAsking] = useState(false);
  const [busy, setBusy] = useState(false);

  async function confirm(): Promise<void> {
    setBusy(true);
    onProblem(null);
    const problem = await remove(folder);
    setBusy(false);
    setAsking(false);
    if (problem === null) {
      onGone();
    } else {
      onProblem(problem);
    }
  }

  return (
    <>
      <Menu
        label={`More for ${name}`}
        items={[
          {
            label: "Remove from list",
            onSelect: () => {
              void forget(folder).then(onGone);
            },
          },
          {
            label: "Delete project",
            danger: true,
            onSelect: () => {
              setAsking(true);
            },
          },
        ]}
      />
      <DeleteProjectDialog
        open={asking}
        name={name}
        folder={folder}
        running={running}
        busy={busy}
        onClose={() => {
          if (!busy) {
            setAsking(false);
          }
        }}
        onConfirm={() => void confirm()}
      />
    </>
  );
}
