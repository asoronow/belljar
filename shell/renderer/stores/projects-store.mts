import { createStore, type StoreApi } from "zustand/vanilla";

import type { ShellApi } from "../../api.mjs";
import { failureSentence } from "../failure.mjs";
import {
  STATUS_CALLS_AT_ONCE,
  eachLimited,
  freshStanding,
  parseOwnEntries,
  parseRecent,
  parseStatus,
  removalOf,
  standingAfter,
  type OwnEntries,
  type ProjectStatus,
  type RecentProject,
  type Removal,
  type Remembered,
} from "../projects-model.mjs";

const NOT_LISTED = "The projects could not be listed";
const NOT_REMOVED = "The project could not be removed";
const NOT_READ = "The project could not be read";

/** The project on screen, as the server last told it. */
export interface OpenProject {
  readonly folder: string;
  /** What `project.open` answered: the settings and the sections. Null until it did. */
  readonly opened: unknown;
  /** Null until the project was read. */
  readonly status: ProjectStatus | null;
  /** Why the project could not be read, in a sentence; null when it was, or is being. */
  readonly failure: string | null;
}

/** The projects the app knows of, and the one that is open. */
export interface ProjectsState {
  /** The projects the app opened or made, newest first; null until the server listed them. */
  readonly recent: readonly RecentProject[] | null;
  /** What is known of each listed project, by folder. */
  readonly standings: Readonly<Record<string, Remembered>>;
  /** Why the list could not be had or changed; null when it could. */
  readonly failure: string | null;
  /** The folder of a project created while another view was shown, until the user was told. */
  readonly created: string | null;
  readonly open: OpenProject | null;
  /** Ask the server for the list again; a list that cannot be had leaves the one held. */
  load(): Promise<void>;
  /** Take a project off the list. */
  forget(folder: string): Promise<void>;
  /** What the last deletion left to tell: why it did not go through, or what it left in place. Null when nothing. */
  readonly removal: Removal | null;
  /** What deleting a project would move to the trash and what it would leave; null when it cannot be told. */
  ownEntries(folder: string): Promise<OwnEntries | null>;
  /**
   * Delete a project: its own files are moved to the trash, its images stay.
   * What there is to tell of it afterwards is held as `removal`.
   *
   * @returns Whether the project is gone.
   */
  remove(folder: string): Promise<boolean>;
  /** Let go of what the last deletion left to tell. */
  clearRemoval(): void;
  /** Hold the folder of a project created out of sight, or let go of it with null. */
  setCreated(folder: string | null): void;
  /** Read the project of a folder and hold it as the open one; `again` keeps what is held until the answer is there. */
  openProject(folder: string, again?: boolean): Promise<void>;
  /** Let go of the open project: an answer still on its way is not taken. */
  closeProject(): void;
}

/** The store of the recent projects and of the project that is open. */
export type ProjectsStore = StoreApi<ProjectsState>;

/**
 * Make the store of the projects.
 *
 * @param now - The time in milliseconds; that of the system when left out.
 */
export function createProjectsStore(shell: Pick<ShellApi, "invoke">, now: () => number = Date.now): ProjectsStore {
  // An answer asked for earlier can arrive after a newer one; only the newest is kept.
  let listAsked = 0;
  let openAsked = 0;

  return createStore<ProjectsState>()((set, get) => ({
    recent: null,
    standings: {},
    failure: null,
    created: null,
    removal: null,
    open: null,
    async load() {
      const asking = ++listAsked;
      const outcome = await shell.invoke("projects.recent");
      if (asking !== listAsked) {
        return;
      }
      const listed = outcome.ok ? parseRecent(outcome.result) : null;
      if (listed === null) {
        set({ failure: outcome.ok ? NOT_LISTED : failureSentence(outcome.error, NOT_LISTED) });
        return;
      }
      set({ recent: listed, failure: null });
      const at = now();
      const unasked = listed.filter((project) => !project.missing && freshStanding(get().standings[project.folder], at) === null);
      await eachLimited(unasked, STATUS_CALLS_AT_ONCE, async (project) => {
        if (asking !== listAsked) {
          return;
        }
        const standing = standingAfter(await shell.invoke("project.status", { folder: project.folder }));
        set({ standings: { ...get().standings, [project.folder]: { standing, at: now() } } });
      });
    },
    async forget(folder) {
      const outcome = await shell.invoke("projects.forget", { folder });
      if (!outcome.ok) {
        set({ failure: failureSentence(outcome.error, NOT_REMOVED) });
        return;
      }
      const { [folder]: _forgotten, ...standings } = get().standings;
      set({ standings });
      await get().load();
    },
    async ownEntries(folder) {
      const outcome = await shell.invoke("project.own_entries", { folder });
      return outcome.ok ? parseOwnEntries(outcome.result) : null;
    },
    async remove(folder) {
      set({ removal: null });
      const removal = removalOf(folder, await shell.invoke("shell.deleteProject", { folder }));
      // Listed again either way: a deletion that stopped midway has changed what the project holds.
      const { [folder]: _removed, ...standings } = get().standings;
      set({ standings, removal });
      await get().load();
      return removal === null || removal.deleted;
    },
    clearRemoval() {
      set({ removal: null });
    },
    setCreated(folder) {
      set({ created: folder });
    },
    async openProject(folder, again = false) {
      const asking = ++openAsked;
      if (!again || get().open?.folder !== folder) {
        set({ open: { folder, opened: null, status: null, failure: null } });
      }
      // Opening comes first: it is what puts the project at the head of the recent ones.
      const opened = await shell.invoke("project.open", { folder });
      const counted = opened.ok ? await shell.invoke("project.status", { folder }) : opened;
      if (asking !== openAsked) {
        return;
      }
      const status = counted.ok ? parseStatus(counted.result) : null;
      if (status === null) {
        set({ open: { folder, opened: null, status: null, failure: counted.ok ? NOT_READ : failureSentence(counted.error, NOT_READ) } });
        return;
      }
      set({
        open: { folder, opened: opened.ok ? opened.result : null, status, failure: null },
        standings: { ...get().standings, [folder]: { standing: status, at: now() } },
      });
    },
    closeProject() {
      openAsked += 1;
      set({ open: null });
    },
  }));
}
