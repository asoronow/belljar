import { createStore, type StoreApi } from "zustand/vanilla";

import type { ShellApi } from "../../api.mjs";
import { failureSentence } from "../failure.mjs";
import { redoOf } from "../new-project-model.mjs";
import {
  RULE_THRESHOLDS,
  parseStepSettings,
  settingsParams,
  startingForms,
  type SettingsBase,
  type SettingsStep,
  type StepForms,
} from "../step-settings-model.mjs";

const NOT_READ = "The settings could not be read";
const NOT_SAVED = "The settings could not be saved";

/** The settings of one step of a project, open in a dialog. */
export interface StepSettingsState {
  /** The step whose settings are open, and the project it is of; null while the dialog is closed. */
  readonly target: { readonly folder: string; readonly step: SettingsStep } | null;
  /** The values on screen; null until the project told its settings. */
  readonly forms: StepForms | null;
  /** What the values on screen are changes of. */
  readonly base: SettingsBase | null;
  /** The steps saving would have run again, for the values they were asked of; null while that is not known. */
  readonly redo: { readonly of: StepForms; readonly steps: readonly string[] } | null;
  /** Why the settings could not be read, previewed or saved, in a sentence. */
  readonly failure: string | null;
  readonly saving: boolean;
  /** Open the settings of a step, with the values the project runs it by. */
  open(folder: string, step: SettingsStep): Promise<void>;
  /** Close the dialog and let go of what was typed. */
  close(): void;
  /** Change values of one step. A counting rule that is changed takes the threshold it has when none is stated. */
  change<Step extends SettingsStep>(step: Step, changed: Partial<StepForms[Step]>): void;
  /** Put the step back to what a project starts with; nothing is written until it is saved. */
  reset(): Promise<void>;
  /** Let the user choose the file of a custom model in a dialog of the system. */
  chooseModel(): Promise<void>;
  /** Write the changes into the project; whether they were written. */
  save(): Promise<boolean>;
}

/** The store of the step settings dialog. */
export type StepSettingsStore = StoreApi<StepSettingsState>;

/** Make the store of the settings of the steps of a project. */
export function createStepSettingsStore(shell: Pick<ShellApi, "invoke">): StepSettingsStore {
  // An answer for a dialog opened earlier, or for values typed over since, is not taken.
  let opened = 0;
  let previews = 0;

  return createStore<StepSettingsState>()((set, get) => {
    /** Ask which steps the values on screen would have run again. */
    async function preview(): Promise<void> {
      const asking = ++previews;
      const { target, forms, base } = get();
      const params = target === null || forms === null || base === null ? null : settingsParams(target.step, base, forms);
      if (target === null || forms === null || params === null) {
        return;
      }
      const outcome = await shell.invoke("project.preview_edit", { folder: target.folder, settings: params });
      if (asking !== previews) {
        return;
      }
      set(outcome.ok ? { redo: { of: forms, steps: redoOf(outcome.result) }, failure: null } : { failure: failureSentence(outcome.error, NOT_READ) });
    }

    return {
      target: null,
      forms: null,
      base: null,
      redo: null,
      failure: null,
      saving: false,
      async open(folder, step) {
        const asking = ++opened;
        previews += 1;
        set({ target: { folder, step }, forms: null, base: null, redo: null, failure: null, saving: false });
        const outcome = await shell.invoke("project.open", { folder, sections: false });
        if (asking !== opened) {
          return;
        }
        const forms = outcome.ok ? parseStepSettings(outcome.result) : null;
        if (forms === null) {
          set({ failure: outcome.ok ? NOT_READ : failureSentence(outcome.error, NOT_READ) });
          return;
        }
        set({ forms, base: { forms, reset: false } });
      },
      close() {
        opened += 1;
        previews += 1;
        set({ target: null, forms: null, base: null, redo: null, failure: null, saving: false });
      },
      change(step, changed) {
        const { forms } = get();
        if (forms === null) {
          return;
        }
        const next: StepForms = { ...forms, [step]: { ...forms[step], ...changed } };
        const ruleChanged = next.count.rule !== forms.count.rule;
        set({ forms: ruleChanged ? { ...next, count: { ...next.count, threshold: RULE_THRESHOLDS[next.count.rule] } } : next, failure: null });
        void preview();
      },
      async reset() {
        const asking = opened;
        const outcome = await shell.invoke("settings.get");
        const { target, forms } = get();
        if (asking !== opened || target === null || forms === null) {
          return;
        }
        const starting = startingForms(outcome.ok ? outcome.result : null);
        const next: StepForms = { ...forms, [target.step]: starting[target.step] };
        set({ forms: next, base: { forms: next, reset: true }, failure: null });
        await preview();
      },
      async chooseModel() {
        const asking = opened;
        const outcome = await shell.invoke("shell.chooseFolder", { purpose: "model" });
        if (asking === opened && outcome.ok && typeof outcome.result === "string") {
          get().change("detect", { model: "custom", modelPath: outcome.result });
        }
      },
      async save() {
        const { target, forms, base, saving } = get();
        const params = target === null || forms === null || base === null ? null : settingsParams(target.step, base, forms);
        if (target === null || params === null || saving) {
          return false;
        }
        const asking = opened;
        set({ saving: true });
        const outcome = await shell.invoke("project.set_settings", { folder: target.folder, settings: params });
        if (asking !== opened) {
          return false;
        }
        set(outcome.ok ? { saving: false } : { saving: false, failure: failureSentence(outcome.error, NOT_SAVED) });
        return outcome.ok;
      },
    };
  });
}
