import type { ShellApi } from "../api.mjs";
import { statusMark } from "./components.mjs";
import type { DefaultsField, FieldValue } from "../shared/defaults-fields.mjs";
import { entryText, isChanged, readEntry, shownFields } from "./defaults-model.mjs";
import { createDefaultsStore } from "./defaults-store.mjs";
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
  const store = createDefaultsStore(shell);
  let controls: Control[] = [];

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
    const defaults = store.defaults();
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

  function hold(control: Control, value: FieldValue | "default"): void {
    void store.hold(control.field.key, value).then((settled) => {
      if (settled.kind === "failed") {
        tell(control, settled.problem);
        return;
      }
      tell(control, null);
      sync(control);
      if (settled.kind === "saved") {
        control.note.replaceChildren(statusMark(SAVED, "bare"));
      }
    });
  }

  function changed(control: Control): void {
    const { field, input } = control;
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
    hold(control, value);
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
      hold(control, "default");
    });
    return control;
  }

  return {
    element,
    async load() {
      const defaults = (await store.load()) ? store.defaults() : null;
      if (defaults === null) {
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
