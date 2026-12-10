import type { ShellApi } from "../api.mjs";
import { button } from "./components.mjs";
import { el } from "./dom.mjs";
import { AFTER_THE_JOB, updateNotice } from "./update-model.mjs";

const ASK_EVERY_MS = 60_000;

/**
 * The quiet line of the navigation that tells of a newer version of the app,
 * with the one action it has. It is empty, and out of sight, until there is
 * one.
 */
export function createUpdateNotice(shell: ShellApi): HTMLElement {
  const element = el("div", { class: "nav__update", role: "status", hidden: "" });
  let shown: string | null = null;

  function show(text: string, action: string): void {
    const press = button({
      label: action,
      variant: "quiet",
      onPress: () => {
        void shell.invoke("shell.applyUpdate").then((outcome) => {
          if (!outcome.ok && outcome.error.kind === "refused") {
            show(AFTER_THE_JOB, action);
          }
        });
      },
    });
    element.replaceChildren(el("span", { class: "nav__update-text" }, text), press);
    element.hidden = false;
  }

  async function ask(): Promise<void> {
    const outcome = await shell.invoke("shell.update");
    const notice = outcome.ok ? updateNotice(outcome.result) : null;
    const key = notice === null ? null : notice.text;
    if (key === shown) {
      return;
    }
    shown = key;
    if (notice === null) {
      element.replaceChildren();
      element.hidden = true;
    } else {
      show(notice.text, notice.action);
    }
  }

  void ask();
  setInterval(() => void ask(), ASK_EVERY_MS);
  return element;
}
