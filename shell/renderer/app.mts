import type { ShellApi } from "../api.mjs";
import { statusMark } from "./components.mjs";
import { el } from "./dom.mjs";
import { createProjectsScreen } from "./projects-screen.mjs";
import { createSetupScreen, type Screen } from "./setup-screen.mjs";

declare global {
  interface Window {
    readonly belljar: ShellApi;
  }
}

const ROUTES = ["projects", "setup"] as const;
type Route = (typeof ROUTES)[number];

const TITLES: Readonly<Record<Route, string>> = { projects: "Projects", setup: "Setup" };

function routeOf(hash: string): Route {
  return ROUTES.find((route) => `#${route}` === hash) ?? "projects";
}

function start(root: HTMLElement, shell: ShellApi): void {
  const summary = el("div", { class: "nav__summary", role: "status" });
  const links: Readonly<Record<Route, HTMLAnchorElement>> = {
    projects: el("a", { class: "nav__link", href: "#projects" }, TITLES.projects),
    setup: el("a", { class: "nav__link", href: "#setup" }, TITLES.setup),
  };
  const main = el("main", { class: "main" });
  const screens: Readonly<Record<Route, Screen>> = {
    projects: createProjectsScreen(),
    setup: createSetupScreen(shell, (mark) => {
      if (summary.textContent !== mark.word) {
        summary.replaceChildren(statusMark(mark, "bare"));
      }
    }),
  };

  function show(route: Route, moveFocus: boolean): void {
    for (const candidate of ROUTES) {
      if (candidate === route) {
        links[candidate].setAttribute("aria-current", "page");
      } else {
        links[candidate].removeAttribute("aria-current");
      }
    }
    main.replaceChildren(screens[route].element);
    document.title = `${TITLES[route]} · Belljar`;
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
