import { createStore, type StoreApi } from "zustand/vanilla";

import { REQUEST_CANCELLED, isRecord, type FolderPurpose, type LegacySource, type ShellApi } from "../../api.mjs";
import { failureSentence } from "../failure.mjs";
import {
  EMPTY_FORM,
  createParams,
  creatingText,
  editParams,
  formOfProject,
  importParams,
  importingText,
  notImportedOf,
  redoOf,
  renameOf,
  type LegacyFolders,
  type NewProjectForm,
  type NotImported,
} from "../new-project-model.mjs";
import { parseSections, type SectionEntry } from "../section-model.mjs";
import { fractionOf } from "../setup-model.mjs";

const NOT_READ = "The project could not be read";
const IMAGES_NOT_READ = "The images could not be read";

/** A folder of the form that is chosen in a dialog of the system. */
export type FormFolder = "images" | "detectionImages" | "folder";

/** The sections the server would make of the folders named, as it would pair their images. */
export interface Pairing {
  readonly images: string;
  readonly detectionImages: string | null;
  readonly multichannel: boolean;
  readonly sections: readonly SectionEntry[];
}

/** The run that makes or imports the project, as it last reported. */
export interface Creating {
  /** The id of the run, by which it is stopped. */
  readonly id: string;
  readonly text: string;
  /** The share of the images read, from 0 to 1; null while it cannot be told. */
  readonly fraction: number | null;
}

/** The form a project is made, imported or edited with, and what the server said of it. */
export interface ProjectFormState {
  readonly form: NewProjectForm;
  /** The project being edited as it was read; null in a form that makes one, and until it was read. */
  readonly original: NewProjectForm | null;
  /** The steps the edit has done again, and the form they were asked for. */
  readonly redo: { readonly of: NewProjectForm; readonly steps: readonly string[] } | null;
  /** True while the changes of an edit are being saved. */
  readonly saving: boolean;
  /** The folders of an older version chosen so far; null while a new project is made. */
  readonly legacy: LegacyFolders | null;
  /** The project an import made, with what it did not bring in, until the user has seen it. */
  readonly imported: { readonly folder: string; readonly left: NotImported } | null;
  readonly creating: Creating | null;
  /** Why the project was not made, read or saved; null when it was, or nothing was asked. */
  readonly failure: string | null;
  readonly pairing: Pairing | null;
  /** Why the folders chosen make no project; null while they do or are being read. */
  readonly refusal: string | null;
  /** Change fields of the form; the pairing is asked for again when its folders changed. */
  change(change: Partial<NewProjectForm>): void;
  /** Let the user choose a folder of the form in a dialog of the system. */
  chooseFolder(purpose: FolderPurpose, key: FormFolder): Promise<void>;
  /** Let the user choose a folder of an older version. */
  chooseLegacyFolder(source: LegacySource): Promise<void>;
  /** Go between making a new project and importing one of an older version. */
  toggleImport(): void;
  /** Read the project of a folder into the form, to be edited. */
  load(folder: string): Promise<void>;
  /** Make or import the project of the form, or save the changes of an edit. */
  submit(): Promise<void>;
  /** Leave the note of an import for the project it made. */
  openImported(): void;
}

/** The store of a project form. */
export type ProjectFormStore = StoreApi<ProjectFormState>;

/** Whether the form is taken up by something it waits for, and takes no change. */
export function isBusy(state: Pick<ProjectFormState, "creating" | "imported" | "saving">): boolean {
  return state.creating !== null || state.imported !== null || state.saving;
}

/**
 * Make the store of a project form.
 *
 * @param onDone - Told the folder of a project once it was made, or once its changes were saved.
 * @param editing - Whether the form changes a project that is there: its settings and its detection images.
 */
export function createProjectFormStore(shell: Pick<ShellApi, "invoke" | "run">, onDone: (folder: string) => void, editing = false): ProjectFormStore {
  // An answer asked for earlier can arrive after a newer one; only the newest is kept.
  let previews = 0;

  return createStore<ProjectFormState>()((set, get) => {
    function done(folder: string): void {
      set({ form: EMPTY_FORM, legacy: null, imported: null, pairing: null });
      onDone(folder);
    }

    /** Ask how the images of the folders chosen would be paired; the project is made only of a pairing that is shown. */
    async function preview(): Promise<void> {
      const asking = ++previews;
      const { images, detectionImages, multichannel } = get().form;
      set({ pairing: null, refusal: null });
      if (images === null) {
        return;
      }
      const outcome = await shell.invoke("project.preview", {
        images,
        ...(detectionImages === null ? {} : { detection_images: detectionImages, detection_multichannel: multichannel }),
      });
      if (asking !== previews) {
        return;
      }
      if (outcome.ok) {
        set({ pairing: { images, detectionImages, multichannel, sections: parseSections(outcome.result) } });
      } else {
        set({ refusal: failureSentence(outcome.error, IMAGES_NOT_READ) });
      }
    }

    /**
     * Ask what the edit in the form would make of the project: how its images would be
     * paired, and which steps would have to run again. `repaired` says the detection
     * images are other ones, so that the pairing shown does not hold.
     */
    async function previewEdit(repaired: boolean): Promise<void> {
      const asking = ++previews;
      const { form: of, original } = get();
      const params = original === null ? null : editParams(original, of);
      if (repaired) {
        set({ pairing: null, refusal: null });
      }
      if (params === null) {
        return;
      }
      const outcome = await shell.invoke("project.preview_edit", params);
      if (asking !== previews) {
        return;
      }
      if (outcome.ok) {
        set({
          refusal: null,
          pairing: { images: of.images ?? "", detectionImages: of.detectionImages, multichannel: of.multichannel, sections: parseSections(outcome.result) },
          redo: { of, steps: redoOf(outcome.result) },
        });
      } else {
        set({ refusal: failureSentence(outcome.error, IMAGES_NOT_READ) });
      }
    }

    async function save(): Promise<void> {
      const { original, form, saving } = get();
      const params = original === null ? null : editParams(original, form);
      if (params === null || saving) {
        return;
      }
      const { folder, settings, detection_images: detection } = params;
      const name = original === null ? null : renameOf(original, form);
      set({ saving: true, failure: null });
      const named = name === null ? null : await shell.invoke("project.rename", { folder, name });
      // The settings go before the images: the detection images are judged by the multichannel setting.
      const settled = named !== null && !named.ok ? named : await shell.invoke("project.set_settings", { folder, settings });
      const outcome = settled.ok && detection !== undefined ? await shell.invoke("project.set_detection_images", { folder, detection_images: detection }) : settled;
      set({ saving: false });
      if (outcome.ok) {
        onDone(folder);
        return;
      }
      set({ failure: failureSentence(outcome.error, "The changes could not be saved") });
    }

    async function create(): Promise<void> {
      const { form, legacy, creating, imported } = get();
      const method = legacy === null ? "project.create" : "project.import_legacy";
      const params = legacy === null ? createParams(form) : importParams(form, legacy);
      if (params === null || creating !== null || imported !== null) {
        return;
      }
      const job = shell.run(method, params);
      set({ failure: null, creating: { id: job.id, text: creatingText(0, 0), fraction: null } });
      job.onProgress((progress) => {
        if (get().creating?.id === job.id) {
          const text = method === "project.create" ? creatingText(progress.current, progress.total) : importingText(progress.current, progress.total, progress.message);
          set({ creating: { id: job.id, text, fraction: fractionOf(progress.current, progress.total) } });
        }
      });
      const outcome = await job.done;
      set({ creating: null });
      if (outcome.ok) {
        const made = isRecord(outcome.result) ? outcome.result["folder"] : null;
        const folder = typeof made === "string" ? made : params.folder;
        const left = notImportedOf(outcome.result);
        if (left.lines.length === 0) {
          done(folder);
        } else {
          set({ imported: { folder, left } });
        }
        return;
      }
      if (outcome.error.code !== REQUEST_CANCELLED) {
        set({ failure: failureSentence(outcome.error, `The project could not be ${method === "project.create" ? "created" : "imported"}`) });
      }
    }

    function change(changed: Partial<NewProjectForm>): void {
      if (isBusy(get())) {
        return;
      }
      const before = get().form;
      const form = { ...before, ...changed };
      set({ form, failure: null });
      const repaired = form.detectionImages !== before.detectionImages || form.multichannel !== before.multichannel;
      if (editing) {
        void previewEdit(repaired);
      } else if (repaired || form.images !== before.images) {
        void preview();
      }
    }

    return {
      form: EMPTY_FORM,
      original: null,
      redo: null,
      saving: false,
      legacy: null,
      imported: null,
      creating: null,
      failure: null,
      pairing: null,
      refusal: null,
      change,
      async chooseFolder(purpose, key) {
        const outcome = await shell.invoke("shell.chooseFolder", { purpose });
        if (outcome.ok && typeof outcome.result === "string") {
          change({ [key]: outcome.result });
        }
      },
      async chooseLegacyFolder(source) {
        const outcome = await shell.invoke("shell.chooseFolder", { purpose: "legacy" });
        const { legacy, creating, imported } = get();
        if (outcome.ok && typeof outcome.result === "string" && legacy !== null && creating === null && imported === null) {
          set({ legacy: { ...legacy, [source]: outcome.result }, failure: null });
        }
      },
      toggleImport() {
        const { legacy, creating, imported } = get();
        if (creating === null && imported === null) {
          set({ legacy: legacy === null ? {} : null, failure: null });
        }
      },
      async load(folder) {
        const asking = ++previews;
        set({ form: EMPTY_FORM, original: null, pairing: null, redo: null, refusal: null, failure: null, saving: false });
        const outcome = await shell.invoke("project.open", { folder });
        if (asking !== previews) {
          return;
        }
        const read = outcome.ok ? formOfProject(outcome.result) : null;
        if (!outcome.ok || read === null) {
          set({ failure: outcome.ok ? NOT_READ : failureSentence(outcome.error, NOT_READ) });
          return;
        }
        set({
          form: read,
          original: read,
          pairing: { images: read.images ?? "", detectionImages: read.detectionImages, multichannel: read.multichannel, sections: parseSections(outcome.result) },
        });
      },
      submit: () => (editing ? save() : create()),
      openImported() {
        const { imported } = get();
        if (imported !== null) {
          done(imported.folder);
        }
      },
    };
  });
}
