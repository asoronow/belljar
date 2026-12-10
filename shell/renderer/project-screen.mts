import type { ShellApi } from "../api.mjs";
import { actionBanner, noteBanner, panel, statusMark } from "./components.mjs";
import { el } from "./dom.mjs";
import { failureSentence } from "./failure.mjs";
import { hasEstimates, positionsHash } from "./positions-model.mjs";
import { parseSettings, parseStatus, projectMeta, stripOf, type StripStep } from "./projects-model.mjs";
import { createSectionMap } from "./section-map.mjs";
import { parseSections } from "./section-model.mjs";
import type { Screen } from "./setup-screen.mjs";

const NOT_READ = "The project could not be read";

export interface ProjectScreen extends Screen {
  /** Show the project of a folder, asking the server for it. */
  open(folder: string): void;
}

function stripStep(step: StripStep): HTMLElement {
  return el(
    "li",
    { class: "step", "data-tone": step.mark.tone, "data-state": step.state },
    statusMark(step.mark, "bare"),
    el("span", { class: "step__name" }, step.label),
    el("span", { class: "step__count" }, step.count),
  );
}

/** One project: its name, what was said of its images, how far each step is, and its sections. */
export function createProjectScreen(shell: ShellApi): ProjectScreen {
  // A project asked for earlier can be answered after a newer one, or after the screen was
  // left; only the newest is shown, and nothing once the screen is out of the window.
  let asked = 0;
  /** The folder on screen, while the screen is in the window. */
  let current: string | null = null;
  let loaded = false;

  const heading = el("h1", { class: "screen__heading", tabindex: "-1" }, "Project");
  const meta = el("p", { class: "screen__meta" });
  const bannerSlot = el("div", { class: "banner-slot", role: "status", "aria-live": "polite" });
  const strip = el("ol", { class: "steps", "aria-label": "Steps" });
  // A link with no address is not one: it is told as unavailable and cannot be followed.
  const positions = el("a", { class: "button button--quiet", role: "link", "aria-disabled": "true" }, "Positions");
  const sectionMap = createSectionMap();
  const sections = panel({ heading: "SECTIONS", headingId: "project-sections" }, sectionMap.element);
  sections.hidden = true;
  const element = el(
    "div",
    { class: "screen" },
    el(
      "div",
      { class: "screen__top" },
      el("div", { class: "screen__title" }, heading, meta),
      positions,
      el("a", { class: "button button--quiet", href: "#projects" }, "Back"),
    ),
    bannerSlot,
    strip,
    sections,
  );

  async function load(folder: string): Promise<void> {
    const asking = ++asked;
    current = folder;
    loaded = false;
    heading.textContent = "Project";
    meta.textContent = "";
    strip.replaceChildren();
    positions.removeAttribute("href");
    positions.setAttribute("aria-disabled", "true");
    sectionMap.setSections(folder, []);
    sections.hidden = true;
    bannerSlot.replaceChildren();
    // Opening comes first: it is what puts the project at the head of the recent ones.
    const opened = await shell.invoke("project.open", { folder });
    const counted = opened.ok ? await shell.invoke("project.status", { folder }) : opened;
    if (asking !== asked) {
      return;
    }
    if (!counted.ok) {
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
          : noteBanner("fail", failureSentence(counted.error, NOT_READ)),
      );
      // Asking again would be refused again: the folder becomes known on the Projects screen.
      loaded = counted.error.kind === "unknown-folder";
      return;
    }
    const status = parseStatus(counted.result);
    if (status === null) {
      bannerSlot.replaceChildren(noteBanner("fail", NOT_READ));
      return;
    }
    loaded = true;
    heading.textContent = status.name;
    document.title = `${status.name} · Belljar`;
    meta.textContent = projectMeta(status, opened.ok ? parseSettings(opened.result) : null);
    strip.replaceChildren(...stripOf(status).map(stripStep));
    if (hasEstimates(status)) {
      positions.setAttribute("href", positionsHash(folder));
      positions.removeAttribute("aria-disabled");
    }
    const listed = opened.ok ? parseSections(opened.result, status.steps.length) : [];
    sectionMap.setSections(folder, listed);
    sections.hidden = listed.length === 0;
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
    hidden: () => {
      asked += 1;
      current = null;
    },
  };
}
