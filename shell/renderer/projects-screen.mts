import type { ShellApi } from "../api.mjs";
import { button, noteBanner, panel, statusMark } from "./components.mjs";
import { el } from "./dom.mjs";
import {
  parseRecent,
  parseStatus,
  projectHash,
  rowOf,
  type ProjectRow,
  type RecentProject,
  type Standing,
} from "./projects-model.mjs";
import type { Screen } from "./setup-screen.mjs";

const NEW_PROJECT_HASH = "#new-project";

function newProjectLink(): HTMLAnchorElement {
  return el("a", { class: "button button--primary", href: NEW_PROJECT_HASH }, "New project");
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
 * Each call of `shown` asks the server for the list again.
 */
export function createProjectsScreen(shell: ShellApi): Screen {
  let recent: readonly RecentProject[] | null = null;
  let standings = new Map<string, Standing>();
  let failure: string | null = null;
  // A list asked for earlier can be answered after a newer one; only the newest is shown.
  let asked = 0;

  const heading = el("h1", { class: "screen__heading", tabindex: "-1" }, "Projects");
  const topAction = el("div", {});
  const bannerSlot = el("div", { class: "banner-slot", role: "status", "aria-live": "polite" });
  const body = el("div", {});
  const element = el("div", { class: "screen" }, el("div", { class: "screen__top" }, heading, topAction), bannerSlot, body);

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

  function rowElement(row: ProjectRow): HTMLElement {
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

  function render(): void {
    bannerSlot.replaceChildren(...(failure === null ? [] : [noteBanner("fail", failure)]));
    if (recent === null) {
      topAction.replaceChildren();
      body.replaceChildren();
      return;
    }
    if (recent.length === 0) {
      topAction.replaceChildren();
      body.replaceChildren(el("div", { class: "empty" }, el("p", { class: "empty__text" }, "No projects yet"), newProjectLink()));
      return;
    }
    topAction.replaceChildren(newProjectLink());
    const rows = recent.map((project) => rowOf(project, standings.get(project.folder) ?? null));
    body.replaceChildren(
      panel(
        { heading: "RECENT PROJECTS", headingId: "projects-recent" },
        el("ul", { class: "project-list" }, ...rows.map(rowElement)),
      ),
    );
  }

  async function standingOf(project: RecentProject): Promise<Standing> {
    if (project.missing) {
      return "missing";
    }
    const outcome = await shell.invoke("project.status", { folder: project.folder });
    if (!outcome.ok) {
      return outcome.error.kind === "failed" ? "unreadable" : null;
    }
    return parseStatus(outcome.result) ?? "unreadable";
  }

  async function load(): Promise<void> {
    const asking = ++asked;
    const outcome = await shell.invoke("projects.recent");
    if (asking !== asked) {
      return;
    }
    const listed = outcome.ok ? parseRecent(outcome.result) : null;
    if (listed === null) {
      // While the server starts there is nothing to tell yet; the list is asked for again once it is ready.
      failure = outcome.ok || outcome.error.kind === "failed" ? "The projects could not be listed" : null;
      render();
      return;
    }
    failure = null;
    recent = listed;
    render();
    const found = await Promise.all(listed.map(async (project) => [project.folder, await standingOf(project)] as const));
    if (asking === asked) {
      standings = new Map(found);
      render();
    }
  }

  async function forget(folder: string): Promise<void> {
    const outcome = await shell.invoke("projects.forget", { folder });
    if (!outcome.ok) {
      failure = outcome.error.message;
      render();
      return;
    }
    const hadFocus = body.contains(document.activeElement);
    await load();
    // The button that was pressed went with its row.
    if (hadFocus && !element.contains(document.activeElement)) {
      heading.focus();
    }
  }

  shell.onServerState((server) => {
    if (server === "ready") {
      void load();
    }
  });
  render();

  return {
    element,
    heading,
    shown: () => {
      void load();
    },
  };
}
