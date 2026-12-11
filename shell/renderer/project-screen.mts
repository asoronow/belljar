import type { ShellApi } from "../api.mjs";
import { actionBanner, noteBanner, panel, setupNeededBanner } from "./components.mjs";
import { el } from "./dom.mjs";
import { failureSentence } from "./failure.mjs";
import { editHash } from "./new-project-model.mjs";
import { NO_MARKS, NOTHING_DUE, parseSettings, parseStatus, projectMeta, type Due, type ReviewMarks } from "./projects-model.mjs";
import { createRunControls } from "./run-controls.mjs";
import { createSectionMap } from "./section-map.mjs";
import { createImageList } from "./image-list.mjs";
import { parseSections, sectionHash, stackedImages } from "./section-model.mjs";
import type { Screen } from "./setup-screen.mjs";
import { preparingText, type TileKeeper } from "./tile-keeper.mjs";

const NOT_READ = "The project could not be read";

export interface ProjectScreen extends Screen {
  /** Show the project of a folder, asking the server for it. */
  open(folder: string): void;
  /** Tell whether the app lacks something it needs to run: no step is run until it has it. */
  setupNeeded(needed: boolean): void;
}

/** One project: its name, what was said of its images, how far each step is, and its sections. */
export function createProjectScreen(shell: ShellApi, keeper: TileKeeper): ProjectScreen {
  // A project asked for earlier can be answered after a newer one, or after the screen was
  // left; only the newest is shown, and nothing once the screen is out of the window.
  let asked = 0;
  /** The folder on screen, while the screen is in the window. */
  let current: string | null = null;
  let loaded = false;
  let lacking = false;
  /** The section a running step is at. */
  let runningStem: string | null = null;
  let read: { readonly folder: string; readonly opened: unknown; readonly marks: ReviewMarks; readonly due: Due } | null = null;

  const heading = el("h1", { class: "screen__heading", tabindex: "-1" }, "Project");
  const meta = el("p", { class: "screen__meta" });
  const edit = el("a", { class: "button button--quiet", hidden: "" }, "Edit project");
  const bannerSlot = el("div", { class: "banner-slot", role: "status", "aria-live": "polite" });
  const sectionMap = createSectionMap();
  const controls = createRunControls(shell, {
    bannerSlot,
    onSection: (stem) => {
      runningStem = stem;
      list();
    },
    reload: (folder) => {
      if (current === folder) {
        void load(folder, true);
      }
    },
  });
  const preparing = el("p", { class: "panel__note", hidden: "" });
  const images = createImageList();
  const sections = panel({ heading: "SECTIONS", headingId: "project-sections" }, preparing, sectionMap.element, images.element);
  sections.hidden = true;
  const element = el(
    "div",
    { class: "screen" },
    el(
      "div",
      { class: "screen__top" },
      el("div", { class: "screen__title" }, heading, meta),
      edit,
      el("a", { class: "button button--quiet", href: "#projects" }, "Back"),
    ),
    bannerSlot,
    controls.steps,
    controls.failures,
    sections,
  );

  function showPreparing(): void {
    const standing = current === null ? null : keeper.standing(current);
    preparing.hidden = standing === null;
    preparing.textContent = standing === null ? "" : preparingText(standing);
  }

  keeper.onChange((folder) => {
    if (folder === current) {
      showPreparing();
    }
  });

  /** Read the project and show it; `again` keeps what is on screen until the answer is there. */
  /** Show the sections as they were last read, with the one a step is at now. */
  function list(): void {
    if (read === null) {
      return;
    }
    const listed = parseSections(read.opened, read.marks, runningStem, read.due);
    const { folder } = read;
    sectionMap.setSections(folder, listed);
    images.show(listed, { detection: true, href: (stem) => sectionHash(folder, stem) });
    sections.hidden = listed.length === 0;
  }

  async function load(folder: string, again = false): Promise<void> {
    const asking = ++asked;
    current = folder;
    if (!again) {
      loaded = false;
      heading.textContent = "Project";
      meta.textContent = "";
      controls.clear();
      edit.hidden = true;
      read = { folder, opened: null, marks: NO_MARKS, due: NOTHING_DUE };
      list();
      bannerSlot.replaceChildren();
      showPreparing();
    }
    // Opening comes first: it is what puts the project at the head of the recent ones.
    const opened = await shell.invoke("project.open", { folder });
    const counted = opened.ok ? await shell.invoke("project.status", { folder }) : opened;
    if (asking !== asked) {
      return;
    }
    if (!counted.ok) {
      controls.clear();
      bannerSlot.replaceChildren(
        counted.error.kind === "unknown-folder"
          ? actionBanner({
              tone: "warn",
              text: "Open this project from Projects",
              action: {
                label: "Projects",
                variant: "primary",
                onPress: () => {
                  window.location.hash = "#projects";
                },
              },
            })
          : lacking
            ? setupNeededBanner()
            : noteBanner("fail", failureSentence(counted.error, NOT_READ)),
      );
      // Asking again would be refused again: the folder becomes known on the Projects screen.
      loaded = counted.error.kind === "unknown-folder";
      return;
    }
    const status = parseStatus(counted.result);
    if (status === null) {
      controls.clear();
      bannerSlot.replaceChildren(noteBanner("fail", NOT_READ));
      return;
    }
    loaded = true;
    heading.textContent = status.name;
    document.title = `${status.name} · Belljar`;
    meta.textContent = projectMeta(status, opened.ok ? parseSettings(opened.result) : null);
    controls.show(folder, status, stackedImages(opened.ok ? opened.result : null));
    edit.href = editHash(folder);
    edit.hidden = false;
    read = { folder, opened: opened.ok ? opened.result : null, marks: status.marks, due: status.due };
    list();
    void keeper.keep(folder);
  }

  shell.onServerState((server) => {
    if (server === "ready" && current !== null && !loaded) {
      void load(current);
    }
  });

  return {
    element,
    heading,
    open: (folder) => {
      void load(folder);
    },
    setupNeeded: (needed) => {
      lacking = needed;
      controls.setupNeeded(needed);
    },
    hidden: () => {
      asked += 1;
      current = null;
      controls.clear();
    },
  };
}
