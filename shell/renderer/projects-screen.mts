import { lockedButton } from "./components.mjs";
import { el } from "./dom.mjs";
import type { Screen } from "./setup-screen.mjs";

export function createProjectsScreen(): Screen {
  const heading = el("h1", { class: "screen__heading", tabindex: "-1" }, "Projects");
  const element = el(
    "div",
    { class: "screen" },
    el("div", { class: "screen__top" }, heading, lockedButton("New project")),
  );
  return { element, heading };
}
