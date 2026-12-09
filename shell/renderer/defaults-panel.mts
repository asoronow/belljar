import type { ShellApi } from "../api.mjs";
import { statusMark } from "./components.mjs";
import {
  changeOf,
  entryText,
  isChanged,
  parseDefaults,
  readEntry,
  refusalFor,
  resetParams,
  shownFields,
  type Defaults,
  type DefaultsField,
  type FieldValue,
} from "./defaults-model.mjs";
import { el, icon } from "./dom.mjs";

export interface DefaultsPanel {
  readonly element: HTMLElement;
  /** Ask the server for the settings and show them. */
  load(): Promise<void>;
}

interface Control {
  readonly field: DefaultsField;
  readonly element: HTMLElement;
  readonly input: HTMLInputElement;
  readonly note: HTMLElement;
  readonly reset: HTMLButtonElement;
}

const SAVED = { tone: "good", icon: "check", word: "SAVED" } as const;

/**
 * The settings a user changes from the Setup screen. A change is saved when
 * it is made; what the server refuses is told beside the field it refused.
 */
export function createDefaultsPanel(shell: ShellApi): DefaultsPanel {
  let defaults: Defaults | null = null;
  let controls: Control[] = [];
  /** The changes are sent one after the other, so that each is answered before the next is made. */
  let last: Promise<void> = Promise.resolve();

  const body = el("div", { class: "defaults__body" });
  const problemText = el("span", {});
  const problem = el("p", { class: "defaults__problem", hidden: "" }, icon("alert", 16), problemText);
  const element = el(
    "section",
    { class: "field-panel defaults", "aria-labelledby": "setup-defaults", hidden: "" },
    el("h2", { class: "defaults__heading", id: "setup-defaults" }, "DEFAULTS"),
    problem,
    body,
  );

  function tell(control: Control, problem: string | null): void {
    if (problem === null) {
      control.input.removeAttribute("aria-invalid");
      control.note.replaceChildren();
    } else {
      control.input.setAttribute("aria-invalid", "true");
      control.note.replaceChildren(el("span", { class: "setting__problem" }, problem));
    }
  }

  function show(control: Control, value: FieldValue, changed: boolean): void {
    if (typeof value === "boolean") {
      control.input.checked = value;
    } else {
      control.input.value = entryText(value);
    }
    if (control.reset === document.activeElement && !changed) {
      control.input.focus();
    }
    control.reset.hidden = !changed;
  }

  /** Put the values of the server in the fields. An entry that was turned down stays as it was typed, but for the one just saved. */
  function sync(saved: Control | null): void {
    if (defaults === null) {
      return;
    }
    // The problem is of the file that was read: the first change writes a new one and ends it.
    problem.hidden = defaults.problem === null;
    problemText.textContent = defaults.problem ?? "";
    for (const control of controls) {
      const value = defaults.values[control.field.key];
      const turnedDown = control !== saved && control.input.getAttribute("aria-invalid") === "true";
      if (value !== undefined && !turnedDown) {
        show(control, value, isChanged(defaults, control.field.key));
      }
    }
  }

  async function read(): Promise<boolean> {
    const outcome = await shell.invoke("settings.get");
    const read = outcome.ok ? parseDefaults(outcome.result) : null;
    if (read === null) {
      return false;
    }
    defaults = read;
    return true;
  }

  function send(control: Control, method: "settings.set" | "settings.reset", params: Readonly<Record<string, unknown>>): void {
    last = last.then(async () => {
      const outcome = await shell.invoke(method, params);
      if (!outcome.ok) {
        tell(control, outcome.error.kind === "unavailable" ? "Not saved" : refusalFor(outcome.error.message, control.field.key));
        return;
      }
      // A change is answered with the settings as they then are.
      const answered = parseDefaults(outcome.result);
      if (answered === null) {
        await read();
      } else {
        defaults = answered;
      }
      sync(control);
      tell(control, null);
      control.note.replaceChildren(statusMark(SAVED, "bare"));
    });
  }

  function changed(control: Control): void {
    const { field, input } = control;
    if (defaults === null) {
      return;
    }
    for (const other of controls) {
      // The saved state is of the last change only.
      if (other.note.querySelector(".mark") !== null) {
        other.note.replaceChildren();
      }
    }
    let value: FieldValue = input.checked;
    if (field.kind === "number") {
      const entry = readEntry(field, input.value);
      if (!entry.ok) {
        tell(control, entry.problem);
        return;
      }
      value = entry.value;
      input.value = entryText(value);
    }
    tell(control, null);
    const change = changeOf(defaults, field.key, value);
    if (change !== null) {
      send(control, change.method, change.params);
    }
  }

  function controlOf(field: DefaultsField): Control {
    const id = `setting-${field.key.replace(".", "-")}`;
    const note = el("span", { class: "setting__note", id: `${id}-note`, role: "status" });
    const reset = el(
      "button",
      { type: "button", class: "setting__reset", hidden: "", "aria-label": `Reset ${field.label}` },
      icon("ring", 12),
      el("span", {}, "reset"),
    );
    const input =
      field.kind === "toggle"
        ? el("input", { type: "checkbox", class: "setting__check", id, "aria-describedby": note.id })
        : el("input", {
            type: "text",
            class: "input input--number",
            id,
            inputmode: field.whole ? "numeric" : "decimal",
            autocomplete: "off",
            spellcheck: "false",
            "aria-describedby": note.id,
          });
    const label = el("label", { class: "setting__label", for: id }, field.label);
    const unit = field.kind === "number" && field.unit !== null ? el("span", { class: "field__unit" }, field.unit) : null;
    const element =
      field.kind === "toggle"
        ? el("div", { class: "setting setting--toggle" }, el("span", { class: "setting__main" }, input, label), el("span", { class: "setting__side" }, note, reset))
        : el("div", { class: "setting" }, label, el("span", { class: "field__inline" }, input, unit), el("span", { class: "setting__side" }, note, reset));
    const control: Control = { field, element, input, note, reset };
    input.addEventListener("change", () => {
      changed(control);
    });
    reset.addEventListener("click", () => {
      send(control, "settings.reset", resetParams(field.key));
    });
    return control;
  }

  return {
    element,
    async load() {
      if (!(await read()) || defaults === null) {
        // A server that keeps no settings of its own has nothing to show here.
        element.hidden = true;
        return;
      }
      element.hidden = false;
      const fields = shownFields(defaults);
      if (controls.length !== fields.length || controls.some((control, index) => control.field !== fields[index])) {
        controls = fields.map(controlOf);
        body.replaceChildren(...controls.map((control) => control.element));
      }
      sync(null);
    },
  };
}
