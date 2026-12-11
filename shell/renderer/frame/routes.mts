import { folderOfAlignmentHash } from "../alignment-model.mjs";
import { CONSOLE_HASH } from "../console-model.mjs";
import { folderOfDetectionsHash } from "../detections-model.mjs";
import { isGuideHash } from "../guide-model.mjs";
import { LOG_HASH } from "../log-model.mjs";
import { folderOfEditHash } from "../new-project-model.mjs";
import { positionsFolderOfHash } from "../positions-model.mjs";
import { folderOfHash } from "../projects-model.mjs";
import { sectionOfHash } from "../section-model.mjs";

/** The entries of the side rail. */
export const RAIL_ENTRIES = ["projects", "setup", "guide", "console", "credits"] as const;
/** An entry of the side rail. */
export type RailEntry = (typeof RAIL_ENTRIES)[number];
/** Where on the rail the view on screen is marked: at an entry, or at the status line the log is opened from. */
export type RailPlace = RailEntry | "log";

/** The view a hash of the window names, with what it is a view of. */
export type View =
  | { readonly route: "projects" | "new-project" | "setup" | "guide" | "console" | "credits" | "log" }
  | { readonly route: "project" | "edit-project" | "positions" | "alignment" | "detections"; readonly folder: string }
  | { readonly route: "section"; readonly folder: string; readonly stem: string };

/** The name of a view, without what it shows. */
export type Route = View["route"];

/** The title of each view, as the window is named while it shows. */
export const TITLES: Readonly<Record<Route, string>> = {
  projects: "Projects",
  "new-project": "New project",
  "edit-project": "Edit project",
  project: "Project",
  section: "Section",
  positions: "Positions",
  alignment: "Review alignment",
  detections: "Review detections",
  setup: "Setup",
  guide: "Guide",
  console: "Console",
  credits: "Credits",
  log: "Log",
};

/** The place on the rail a view belongs to. */
export function railEntryOf(route: Route): RailPlace {
  return route === "setup" || route === "guide" || route === "console" || route === "credits" || route === "log" ? route : "projects";
}

/** The view a hash names; a hash that names none is the list of projects. */
export function viewOf(hash: string): View {
  const project = folderOfHash(hash);
  if (project !== null) {
    return { route: "project", folder: project };
  }
  const section = sectionOfHash(hash);
  if (section !== null) {
    return { route: "section", ...section };
  }
  const positions = positionsFolderOfHash(hash);
  if (positions !== null) {
    return { route: "positions", folder: positions };
  }
  const alignment = folderOfAlignmentHash(hash);
  if (alignment !== null) {
    return { route: "alignment", folder: alignment };
  }
  const detections = folderOfDetectionsHash(hash);
  if (detections !== null) {
    return { route: "detections", folder: detections };
  }
  const edited = folderOfEditHash(hash);
  if (edited !== null) {
    return { route: "edit-project", folder: edited };
  }
  if (isGuideHash(hash)) {
    return { route: "guide" };
  }
  if (hash === LOG_HASH) {
    return { route: "log" };
  }
  if (hash === CONSOLE_HASH) {
    return { route: "console" };
  }
  if (hash === "#new-project" || hash === "#setup" || hash === "#credits") {
    return { route: hash === "#new-project" ? "new-project" : hash === "#setup" ? "setup" : "credits" };
  }
  return { route: "projects" };
}

/** What tells one view from another: the same key is the same view, shown on. */
export function viewKey(view: View): string {
  return "folder" in view ? `${view.route}:${view.folder}${"stem" in view ? `:${view.stem}` : ""}` : view.route;
}
