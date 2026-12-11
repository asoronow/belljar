import { useEffect, useState, type ReactElement } from "react";

import { Banner, BannerSlot } from "../components/Banner.js";
import { Button } from "../components/Button.js";
import { Dialog } from "../components/Dialog.js";
import { Icon } from "../components/Icon.js";
import { Menu } from "../components/Menu.js";
import { runsIn } from "../jobs-model.mjs";
import { DELETE_KEEPS, DELETE_REMOVES, KEPT_HEADING, NOT_LISTED, PROJECT_RUNNING, type OwnEntries } from "../projects-model.mjs";
import { useJobs, useProjects } from "../stores/context.js";
import "./ProjectMenu.css";

/** The props of {@link KeptFolders}. */
export interface KeptFoldersProps {
  /** The names of the folders. */
  readonly kept: readonly string[];
}

/** The folders a deletion leaves in place because they hold files that are not the project's. */
export function KeptFolders({ kept }: KeptFoldersProps): ReactElement {
  return (
    <>
      <p className="entry-list__heading">{KEPT_HEADING}</p>
      <ul className="entry-list">
        {kept.map((name) => (
          <li key={name}>{name}</li>
        ))}
      </ul>
    </>
  );
}

/** The props of {@link DeleteProjectFacts}. */
export interface DeleteProjectFactsProps {
  readonly name: string;
  readonly folder: string;
  /** True while a run of the project is under way, and it cannot be deleted. */
  readonly running: boolean;
  /** What of the folder would go and what would stay; null until it is read, "failed" when it could not be. */
  readonly listing: OwnEntries | "failed" | null;
}

/**
 * What the question before a deletion tells: which project, what goes to the
 * trash and what stays, with every entry that would go behind Details.
 */
export function DeleteProjectFacts({ name, folder, running, listing }: DeleteProjectFactsProps): ReactElement {
  return (
    <>
      <BannerSlot>
        {running ? <Banner kind="warning" text={PROJECT_RUNNING} /> : listing === "failed" ? <Banner kind="error" text={NOT_LISTED} /> : null}
      </BannerSlot>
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
      {listing === null || listing === "failed" ? null : (
        <details className="delete-project__details">
          <summary>Details</summary>
          <p className="entry-list__heading">{listing.whole ? "To the trash, the whole folder" : "To the trash"}</p>
          <ul className="entry-list">
            {listing.entries.map((entry) => (
              <li key={entry}>{entry}</li>
            ))}
          </ul>
          {listing.kept.length === 0 ? null : <KeptFolders kept={listing.kept} />}
        </details>
      )}
    </>
  );
}

/** The props of {@link DeleteProjectDialog}. */
export interface DeleteProjectDialogProps extends DeleteProjectFactsProps {
  readonly open: boolean;
  /** True while the deletion asked for is carried out. */
  readonly busy: boolean;
  /** Called when the question is put away without deleting. */
  onClose(): void;
  /** Called when the deletion is confirmed. */
  onConfirm(): void;
}

/**
 * The question asked before a project is deleted.
 *
 * @remarks Cancel comes first and takes the focus, so that Enter deletes
 * nothing. The project can be deleted only once what would go is listed.
 */
export function DeleteProjectDialog({ open, name, folder, running, listing, busy, onClose, onConfirm }: DeleteProjectDialogProps): ReactElement {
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
          <Button variant="danger" disabled={busy || running || listing === null || listing === "failed"} onPress={onConfirm}>
            Delete project
          </Button>
        </>
      }
    >
      <DeleteProjectFacts name={name} folder={folder} running={running} listing={listing} />
    </Dialog>
  );
}

/** The props of {@link ProjectMenu}. */
export interface ProjectMenuProps {
  readonly name: string;
  readonly folder: string;
  /** Called once the project is off the list: deleted, or only taken off it. */
  onGone(): void;
}

/**
 * The lesser actions of a project, behind one quiet button: take it off the
 * list, which deletes nothing, or delete it once the user has confirmed.
 */
export function ProjectMenu({ name, folder, onGone }: ProjectMenuProps): ReactElement {
  const forget = useProjects((state) => state.forget);
  const remove = useProjects((state) => state.remove);
  const ownEntries = useProjects((state) => state.ownEntries);
  const running = useJobs((state) => runsIn(state.jobs, folder));
  const [asking, setAsking] = useState(false);
  const [busy, setBusy] = useState(false);
  const [listing, setListing] = useState<OwnEntries | "failed" | null>(null);

  useEffect(() => {
    if (!asking) {
      return undefined;
    }
    let current = true;
    setListing(null);
    void ownEntries(folder).then((listed) => {
      if (current) {
        setListing(listed ?? "failed");
      }
    });
    return () => {
      current = false;
    };
  }, [asking, folder, ownEntries]);

  async function confirm(): Promise<void> {
    setBusy(true);
    const gone = await remove(folder);
    setBusy(false);
    setAsking(false);
    if (gone) {
      onGone();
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
        listing={listing}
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
