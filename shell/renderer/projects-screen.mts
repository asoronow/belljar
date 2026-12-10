import type { ServerStatus, ShellApi } from "../api.mjs";
import { actionBanner, button, panel, statusMark } from "./components.mjs";
import { el } from "./dom.mjs";
import { failureSentence } from "./failure.mjs";
import {
  STATUS_CALLS_AT_ONCE,
  eachLimited,
  freshStanding,
  parseRecent,
  projectHash,
  rowOf,
  standingAfter,
  type ProjectRow,
  type RecentProject,
  type Remembered,
  type Standing,
} from "./projects-model.mjs";
import type { Screen } from "./setup-screen.mjs";

const NEW_PROJECT_HASH = "#new-project";
const NOT_LISTED = "The projects could not be listed";

export interface ProjectsScreen extends Screen {
  /**
   * Tell of a project that was created while another screen was shown.
   * `inWindow` says whether this screen is the one in the window now.
   */
  created(folder: string, inWindow: boolean): void;
}

function track(row: ProjectRow): HTMLElement {
  if (row.track.length === 0) {
    return el("span", {});
  }
  return el(
    "span",
    { class: "track", role: "img", "aria-label": row.trackLabel },
    ...row.track.map((cell) => el("span", { class: "track__cell", "data-state": cell })),
  );
}

/**
 * The Projects screen: the projects the app opened or made, newest first.
 * Each call of `shown` asks the server for the list again; a list that cannot
 * be had leaves the one on screen where it is.
 */
export function createProjectsScreen(shell: ShellApi): ProjectsScreen {
  let server: ServerStatus = "starting";
  let recent: readonly RecentProject[] | null = null;
  let failure: string | null = null;
  /** The folder of a project created while the user was elsewhere, until they have been told. */
  let createdFolder: string | null = null;
  let createdSeen = false;
  let told: string | null = null;
  const standings = new Map<string, Remembered>();
  const rows = new Map<string, HTMLElement>();
  // A list asked for earlier can be answered after a newer one; only the newest is shown.
  let asked = 0;

  const heading = el("h1", { class: "screen__heading", tabindex: "-1" }, "Projects");
  // The slot stays in the page and only what is in it changes: a live region is read out
  // when its content changes, not when it is itself put in.
  const bannerSlot = el("div", { class: "banner-slot", role: "status", "aria-live": "polite" });
  const body = el("div", {});
  const element = el(
    "div",
    { class: "screen" },
    el(
      "div",
      { class: "screen__top" },
      heading,
      el("a", { class: "button button--primary", href: NEW_PROJECT_HASH }, "New project"),
    ),
    bannerSlot,
    body,
  );

  function action(row: ProjectRow): HTMLElement {
    if (row.action === "open") {
      const link = el("a", { class: "button button--quiet", href: projectHash(row.folder) }, "Open");
      link.setAttribute("aria-label", `Open ${row.name}`);
      return link;
    }
    if (row.action === "remove") {
      const remove = button({
        label: "Remove",
        variant: "quiet",
        onPress: () => {
          void forget(row.folder);
        },
      });
      remove.setAttribute("aria-label", `Remove ${row.name} from the list`);
      return remove;
    }
    return el("span", {});
  }

  function rowElement(project: RecentProject): HTMLElement {
    const standing: Standing = standings.get(project.folder)?.standing ?? null;
    const row = rowOf(project, standing);
    return el(
      "li",
      { class: "project-row", "data-tone": row.mark.tone },
      statusMark(row.mark),
      el(
        "div",
        { class: "project-row__text" },
        el("span", { class: "project-row__name" }, row.name),
        el("span", { class: "project-row__meta" }, row.meta),
      ),
      track(row),
      action(row),
    );
  }

  function renderBanner(): void {
    const hadFocus = bannerSlot.contains(document.activeElement);
    // Built again only when it says something else, so that the button keeps the focus and
    // the same words are not read out twice.
    const telling = failure !== null ? `failure:${failure}` : createdFolder !== null ? `created:${createdFolder}` : "";
    if (telling !== told) {
      told = telling;
      if (failure !== null) {
        bannerSlot.replaceChildren(
          actionBanner({
            tone: "fail",
            text: failure,
            action: {
              label: "Retry",
              variant: "primary",
              onPress: () => {
                void load();
              },
            },
          }),
        );
      } else if (createdFolder !== null) {
        const folder = createdFolder;
        bannerSlot.replaceChildren(
          actionBanner({
            tone: "good",
            text: "Project created",
            action: {
              label: "Open",
              variant: "quiet",
              onPress: () => {
                window.location.hash = projectHash(folder);
              },
            },
          }),
        );
      } else {
        bannerSlot.replaceChildren();
      }
    }
    if (hadFocus && !bannerSlot.contains(document.activeElement)) {
      heading.focus();
    }
  }

  function renderList(): void {
    rows.clear();
    if (recent === null) {
      body.replaceChildren();
      return;
    }
    if (recent.length === 0) {
      body.replaceChildren(el("p", { class: "empty" }, "No projects yet"));
      return;
    }
    for (const project of recent) {
      rows.set(project.folder, rowElement(project));
    }
    body.replaceChildren(
      panel({ heading: "RECENT PROJECTS", headingId: "projects-recent" }, el("ul", { class: "project-list" }, ...rows.values())),
    );
  }

  function renderRow(project: RecentProject): void {
    const before = rows.get(project.folder);
    if (before !== undefined) {
      const hadFocus = before.contains(document.activeElement);
      const after = rowElement(project);
      rows.set(project.folder, after);
      before.replaceWith(after);
      if (hadFocus) {
        after.querySelector<HTMLElement>("a, button")?.focus();
      }
    }
  }

  async function load(): Promise<void> {
    const asking = ++asked;
    const outcome = await shell.invoke("projects.recent");
    if (asking !== asked) {
      return;
    }
    const listed = outcome.ok ? parseRecent(outcome.result) : null;
    if (listed === null) {
      failure = outcome.ok ? NOT_LISTED : failureSentence(outcome.error, NOT_LISTED);
      renderBanner();
      return;
    }
    failure = null;
    recent = listed;
    const now = Date.now();
    const unasked = listed.filter((project) => {
      if (project.missing) {
        return false;
      }
      // What was known of a project stays on its row until the new answer is in.
      return freshStanding(standings.get(project.folder), now) === null;
    });
    renderBanner();
    renderList();
    await eachLimited(unasked, STATUS_CALLS_AT_ONCE, async (project) => {
      if (asking !== asked) {
        return;
      }
      const standing = standingAfter(await shell.invoke("project.status", { folder: project.folder }));
      standings.set(project.folder, { standing, at: Date.now() });
      if (asking === asked) {
        renderRow(project);
      }
    });
  }

  async function forget(folder: string): Promise<void> {
    const outcome = await shell.invoke("projects.forget", { folder });
    if (!outcome.ok) {
      failure = failureSentence(outcome.error, "The project could not be removed");
      renderBanner();
      return;
    }
    const hadFocus = body.contains(document.activeElement);
    standings.delete(folder);
    await load();
    // The button that was pressed went with its row.
    if (hadFocus && !element.contains(document.activeElement)) {
      heading.focus();
    }
  }

  function refresh(): void {
    // While the server starts there is nothing to ask; the list is asked for once it is ready.
    if (server !== "starting" && server !== "restarting") {
      void load();
    }
  }

  shell.onServerState((status) => {
    server = status;
    if (status === "ready") {
      void load();
    }
  });
  renderBanner();
  renderList();

  return {
    element,
    heading,
    shown: () => {
      createdSeen = createdFolder !== null;
      renderBanner();
      refresh();
    },
    hidden: () => {
      // The note of a created project is shown once.
      if (createdSeen) {
        createdFolder = null;
        createdSeen = false;
      }
    },
    created: (folder, inWindow) => {
      createdFolder = folder;
      createdSeen = inWindow;
      if (inWindow) {
        renderBanner();
        refresh();
      }
    },
  };
}
