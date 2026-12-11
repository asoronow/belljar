import type { ShellApi } from "../api.mjs";
import { folderOfAlignmentHash } from "./alignment-model.mjs";
import { createAlignmentScreen } from "./alignment-screen.mjs";
import { statusMark } from "./components.mjs";
import { createCreditsScreen } from "./credits-screen.mjs";
import { el } from "./dom.mjs";
import { isGuideHash } from "./guide-model.mjs";
import { createGuideScreen } from "./guide-screen.mjs";
import { folderOfEditHash } from "./new-project-model.mjs";
import { createNewProjectScreen } from "./new-project-screen.mjs";
import { positionsFolderOfHash } from "./positions-model.mjs";
import { createPositionsScreen } from "./positions-screen.mjs";
import { createProjectScreen } from "./project-screen.mjs";
import { folderOfHash, projectHash } from "./projects-model.mjs";
import { createProjectsScreen } from "./projects-screen.mjs";
import { sectionOfHash } from "./section-model.mjs";
import { createSectionScreen } from "./section-screen.mjs";
import { createSetupScreen, type Screen } from "./setup-screen.mjs";
import { createTileKeeper } from "./tile-keeper.mjs";
import { createUpdateNotice } from "./update-notice.mjs";

declare global {
  interface Window {
    readonly belljar: ShellApi;
  }
}

const SECTIONS = ["projects", "setup", "guide", "credits"] as const;
type Section = (typeof SECTIONS)[number];

const ROUTES = ["projects", "new-project", "edit-project", "project", "section", "positions", "alignment", "setup", "guide", "credits"] as const;
type Route = (typeof ROUTES)[number];

const TITLES: Readonly<Record<Route, string>> = {
  projects: "Projects",
  "new-project": "New project",
  "edit-project": "Edit project",
  project: "Project",
  section: "Section",
  positions: "Positions",
  alignment: "Review alignment",
  setup: "Setup",
  guide: "Guide",
  credits: "Credits",
};

/** The entry of the navigation each screen belongs to. */
const SECTION_OF: Readonly<Record<Route, Section>> = {
  projects: "projects",
  "new-project": "projects",
  "edit-project": "projects",
  project: "projects",
  section: "projects",
  positions: "projects",
  alignment: "projects",
  setup: "setup",
  guide: "guide",
  credits: "credits",
};

function routeOf(hash: string): Route {
  if (folderOfHash(hash) !== null) {
    return "project";
  }
  if (sectionOfHash(hash) !== null) {
    return "section";
  }
  if (positionsFolderOfHash(hash) !== null) {
    return "positions";
  }
  if (folderOfAlignmentHash(hash) !== null) {
    return "alignment";
  }
  if (isGuideHash(hash)) {
    return "guide";
  }
  if (folderOfEditHash(hash) !== null) {
    return "edit-project";
  }
  const named = ROUTES.find((route) => `#${route}` === hash);
  return named === undefined || named === "edit-project" || named === "project" || named === "section" || named === "positions" || named === "alignment" ? "projects" : named;
}

function start(root: HTMLElement, given: ShellApi): void {
  const keeper = createTileKeeper(given);
  const { shell } = keeper;
  const summary = el("div", { class: "nav__summary", role: "status" });
  const links: Readonly<Record<Section, HTMLAnchorElement>> = {
    projects: el("a", { class: "nav__link", href: "#projects" }, TITLES.projects),
    setup: el("a", { class: "nav__link", href: "#setup" }, TITLES.setup),
    guide: el("a", { class: "nav__link", href: "#guide" }, TITLES.guide),
    credits: el("a", { class: "nav__link nav__link--last", href: "#credits" }, TITLES.credits),
  };
  const main = el("main", { class: "main" });
  const project = createProjectScreen(shell, keeper);
  const projects = createProjectsScreen(shell);
  const section = createSectionScreen(shell, keeper);
  const positions = createPositionsScreen(shell, keeper);
  const alignment = createAlignmentScreen(shell, keeper);
  let shownRoute: Route | null = null;
  /** Whether the app has been found to have what it needs, or to lack some of it. */
  let setupKnown = false;
  const newProject = createNewProjectScreen(shell, (folder) => {
    void keeper.keep(folder);
    // A creation the user walked away from does not pull them back: the Projects screen
    // tells of it instead.
    if (shownRoute === "new-project") {
      window.location.hash = projectHash(folder);
    } else {
      projects.created(folder, shownRoute === "projects");
    }
  });
  const editProject = createNewProjectScreen(
    shell,
    (folder) => {
      window.location.hash = projectHash(folder);
    },
    true,
  );
  const screens: Readonly<Record<Route, Screen>> = {
    projects,
    "new-project": newProject,
    "edit-project": editProject,
    project,
    section,
    positions,
    alignment,
    setup: createSetupScreen(shell, (mark, needed) => {
      if (summary.textContent !== mark.word) {
        summary.replaceChildren(statusMark(mark, "bare"));
      }
      newProject.setupNeeded(needed === true);
      editProject.setupNeeded(needed === true);
      project.setupNeeded(needed === true);
      // Only the screen the app opened on gives way to Setup, and only once: the user is not
      // taken from where they went since.
      if (!setupKnown && needed !== null) {
        setupKnown = true;
        if (needed && shownRoute === "projects" && window.location.hash === "") {
          window.location.hash = "#setup";
        }
      }
    }),
    guide: createGuideScreen(),
    credits: createCreditsScreen(),
  };

  function show(route: Route, moveFocus: boolean): void {
    for (const candidate of SECTIONS) {
      if (candidate === SECTION_OF[route]) {
        links[candidate].setAttribute("aria-current", "page");
      } else {
        links[candidate].removeAttribute("aria-current");
      }
    }
    if (shownRoute !== null) {
      screens[shownRoute].hidden?.();
    }
    shownRoute = route;
    main.replaceChildren(screens[route].element);
    document.title = `${TITLES[route]} · Belljar`;
    const folder = folderOfHash(window.location.hash);
    if (route === "project" && folder !== null) {
      project.open(folder);
    }
    const edited = folderOfEditHash(window.location.hash);
    if (route === "edit-project" && edited !== null) {
      editProject.open(edited);
    }
    const named = sectionOfHash(window.location.hash);
    if (route === "section" && named !== null) {
      section.open(named.folder, named.stem);
    }
    const placed = positionsFolderOfHash(window.location.hash);
    if (route === "positions" && placed !== null) {
      positions.open(placed);
    }
    const reviewed = folderOfAlignmentHash(window.location.hash);
    if (route === "alignment" && reviewed !== null) {
      alignment.open(reviewed);
    }
    screens[route].shown?.();
    if (moveFocus) {
      screens[route].heading.focus();
    }
  }

  root.replaceChildren(
    el(
      "nav",
      { class: "nav", "aria-label": "Main" },
      el("div", { class: "nav__brand" }, "BELLJAR"),
      links.projects,
      links.setup,
      links.guide,
      links.credits,
      createUpdateNotice(shell),
      summary,
    ),
    main,
  );
  window.addEventListener("hashchange", () => {
    show(routeOf(window.location.hash), true);
  });
  show(routeOf(window.location.hash), false);
}

const root = document.getElementById("app");
if (root !== null) {
  start(root, window.belljar);
}
