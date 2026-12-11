import type { FolderPurpose, LegacySource, ShellApi } from "../api.mjs";
import { actionBanner, button, choiceGroup, noteBanner, progressBanner, setupNeededBanner, wayBack, type ProgressBanner } from "./components.mjs";
import { el, icon } from "./dom.mjs";
import { failureSentence } from "./failure.mjs";
import {
  AGE_CHOICES,
  CANCELLED_CODE,
  EMPTY_FORM,
  HEMISPHERE_CHOICES,
  IMAGE_HINTS,
  IMAGE_TYPE_CHOICES,
  LEGACY_FOLDERS,
  createParams,
  creatingText,
  editParams,
  formOfProject,
  importParams,
  importingText,
  needOf,
  needText,
  notImportedOf,
  notImportedText,
  redoOf,
  redoText,
  type LegacyFolders,
  type NewProjectForm,
  type NotImported,
} from "./new-project-model.mjs";
import { createImageList } from "./image-list.mjs";
import { isRecord } from "./json.mjs";
import { projectHash, sectionsText } from "./projects-model.mjs";
import { IMAGE_SIZE_HINT, largeText, parseSections, refusedText, type SectionEntry } from "./section-model.mjs";
import { fractionOf } from "./setup-model.mjs";
import type { Screen } from "./setup-screen.mjs";

type FolderKey = "images" | "detectionImages" | "folder";

interface FolderField {
  readonly fieldset: HTMLFieldSetElement;
  readonly choose: HTMLButtonElement;
  show(path: string | null, needed: boolean): void;
}

/**
 * The New project screen. `onCreated` is told the folder of a project once the
 * server has made it. The same form imports the folders of an older version:
 * it then takes those folders too, and shows what was not brought in before
 * the project is opened.
 *
 * With `editing` the same form changes a project that is there: its settings
 * and its detection images. `onCreated` is then told the folder once the
 * changes are saved.
 */
export interface NewProjectScreen extends Screen {
  /** Tell whether the app lacks something it needs to run: a project cannot be made until it has it. */
  setupNeeded(needed: boolean): void;
  /** Show the project of a folder to be edited. */
  open(folder: string): void;
}

export function createNewProjectScreen(shell: ShellApi, onCreated: (folder: string) => void, editing = false): NewProjectScreen {
  const id = editing ? "edit-project" : "new-project";
  let form: NewProjectForm = EMPTY_FORM;
  /** The project being edited as it was read. */
  let original: NewProjectForm | null = null;
  /** The steps the edit shown has done again, and the form they were asked for. */
  let redo: { readonly of: NewProjectForm; readonly steps: readonly string[] } | null = null;
  let saving = false;
  let lacking = false;
  /** The folders of an older version chosen so far; null while a new project is made. */
  let legacy: LegacyFolders | null = null;
  let imported: { readonly folder: string; readonly left: NotImported } | null = null;
  let creating: ProgressBanner | null = null;
  let running: "project.create" | "project.import_legacy" = "project.create";
  let stopping = false;
  let failure: string | null = null;
  let told: string | null = null;
  /** The sections the server would make of the folders named, as it would pair their images. */
  let pairing: {
    readonly images: string;
    readonly detectionImages: string | null;
    readonly multichannel: boolean;
    readonly sections: readonly SectionEntry[];
  } | null = null;
  /** Why the folders chosen make no project; null while they do or are being read. */
  let refusal: string | null = null;
  let previews = 0;

  const heading = el("h1", { class: "screen__heading", tabindex: "-1" }, editing ? "Edit project" : "New project");
  const back = editing ? wayBack() : el("a", { class: "button button--quiet", href: "#projects" }, "Back");
  const create = el("button", { type: "button", class: "button", "aria-describedby": `${id}-banner` });
  // The slot stays in the page and only what is in it changes: a live region is read out
  // when its content changes, not when it is itself put in.
  const bannerSlot = el("div", {
    class: "banner-slot",
    id: `${id}-banner`,
    role: "status",
    "aria-live": "polite",
  });

  function folderField(
    legend: string,
    label: string,
    purpose: FolderPurpose,
    key: FolderKey,
    options: { readonly optional?: boolean; readonly fixed?: boolean; readonly hint?: string; readonly extra?: HTMLElement } = {},
  ): FolderField {
    const { optional = false, fixed = false, hint, extra = null } = options;
    const path = el("span", { class: "path", role: "group", "aria-label": label });
    const remove = button({
      label: "Remove",
      variant: "quiet",
      onPress: () => {
        set({ [key]: null });
      },
    });
    remove.setAttribute("aria-label", `Remove the ${label.toLowerCase()}`);
    const choose = button({
      label: "Choose",
      variant: "quiet",
      onPress: () => {
        void chooseFolder(purpose, key);
      },
    });
    choose.setAttribute("aria-label", `Choose the ${label.toLowerCase()}`);
    const fieldset = el(
      "fieldset",
      { class: "field-panel" },
      el("legend", { class: "field-panel__legend" }, legend),
      el("div", { class: "field-panel__row" }, path, optional ? remove : null, fixed ? null : choose),
      extra,
      hint === undefined ? null : el("p", { class: "field-panel__hint" }, hint),
      hint === undefined || IMAGE_SIZE_HINT === null ? null : el("p", { class: "field-panel__hint" }, IMAGE_SIZE_HINT),
    );
    return {
      fieldset,
      choose,
      show(chosen, needed) {
        remove.hidden = chosen === null;
        path.textContent = chosen ?? (optional ? "Not used" : "No folder chosen");
        path.toggleAttribute("data-empty", chosen === null);
        fieldset.toggleAttribute("data-needed", needed);
        choose.className = `button button--${needed ? "primary" : "quiet"}`;
      },
    };
  }

  const images = folderField("01 ALIGNMENT IMAGES", "Alignment images folder", "images", "images", {
    fixed: editing,
    hint: IMAGE_HINTS.alignment,
  });
  const multichannel = el("input", { type: "checkbox", class: "setting__check", id: `${id}-multichannel` });
  multichannel.addEventListener("change", () => {
    set({ multichannel: multichannel.checked });
  });
  const multichannelField = el(
    "div",
    { class: "field__inline" },
    multichannel,
    el("label", { class: "field__label", for: `${id}-multichannel` }, "Multichannel"),
  );
  const detectionImages = folderField("02 DETECTION IMAGES", "Detection images folder", "images", "detectionImages", {
    optional: true,
    hint: IMAGE_HINTS.detection,
    extra: multichannelField,
  });
  const saveTo = folderField(editing ? "05 SAVED IN" : "05 SAVE TO", "Project folder", "project", "folder", { fixed: editing });
  const pairs = createImageList();
  const pairsCount = el("p", { class: "panel__note" });
  const pairsPanel = el(
    "fieldset",
    { class: "field-panel", hidden: "" },
    el("legend", { class: "field-panel__legend" }, "03 SECTIONS"),
    pairsCount,
    pairs.element,
  );

  const ages = choiceGroup(`${id}-age`, AGE_CHOICES, (age) => {
    set({ age });
  });
  ages.element.classList.add("choices--mono");
  const hemispheres = choiceGroup(`${id}-hemispheres`, HEMISPHERE_CHOICES, (chosen) => {
    set({ hemispheres: chosen });
  });
  const imageTypes = choiceGroup(`${id}-image-type`, IMAGE_TYPE_CHOICES, (imageType) => {
    set({ imageType });
  });
  const pixelSize = el("input", {
    class: "input input--number",
    id: `${id}-pixel-size`,
    type: "text",
    inputmode: "decimal",
    autocomplete: "off",
    placeholder: "not set",
    "aria-describedby": `${id}-pixel-size-hint`,
  });
  pixelSize.addEventListener("input", () => {
    set({ pixelSize: pixelSize.value });
  });
  const detectionPixelSize = el("input", {
    class: "input input--number",
    id: `${id}-detection-pixel-size`,
    type: "text",
    inputmode: "decimal",
    autocomplete: "off",
    placeholder: "derived",
    "aria-describedby": `${id}-detection-pixel-size-hint`,
  });
  detectionPixelSize.addEventListener("input", () => {
    set({ detectionPixelSize: detectionPixelSize.value });
  });
  const detectionPixelField = el(
    "div",
    { class: "field" },
    el("label", { class: "field__label", for: `${id}-detection-pixel-size` }, "Detection pixel size"),
    el(
      "div",
      { class: "field__inline" },
      detectionPixelSize,
      el(
        "span",
        { class: "field__unit", id: `${id}-detection-pixel-size-hint` },
        "µm / px",
        el("span", { class: "visually-hidden" }, ", a number above 0, or empty to work it out from the sizes of the two images"),
      ),
    ),
  );

  const settings = el(
    "fieldset",
    { class: "field-panel" },
    el("legend", { class: "field-panel__legend" }, "04 ANIMAL AND IMAGING"),
    el("div", { class: "field" }, el("span", { class: "field__label", id: `${id}-age` }, "Age"), ages.element),
    el(
      "div",
      { class: "field-pair" },
      el(
        "div",
        { class: "field" },
        el("label", { class: "field__label", for: `${id}-pixel-size` }, "Pixel size"),
        el("div", { class: "field__inline" }, pixelSize, el(
          "span",
          { class: "field__unit", id: `${id}-pixel-size-hint` },
          "µm / px",
          el("span", { class: "visually-hidden" }, ", a number above 0, or empty when it is not known"),
        )),
      ),
      detectionPixelField,
    ),
    el(
      "div",
      { class: "field" },
      el("span", { class: "field__label", id: `${id}-hemispheres` }, "Each image shows"),
      hemispheres.element,
    ),
    el(
      "div",
      { class: "field" },
      el("span", { class: "field__label", id: `${id}-image-type` }, "Image type"),
      imageTypes.element,
    ),
  );
  const legacyPaths = LEGACY_FOLDERS.map(({ source, label }) => {
    const path = el("span", { class: "path", role: "group", "aria-label": `${label} folder` });
    const choose = button({
      label: "Choose",
      variant: "quiet",
      onPress: () => {
        void chooseLegacyFolder(source);
      },
    });
    choose.setAttribute("aria-label", `Choose the ${label.toLowerCase()} folder`);
    const row = el(
      "div",
      { class: "field" },
      el("span", { class: "field__label" }, label),
      el("div", { class: "field-panel__row" }, path, choose),
    );
    return { source, path, row };
  });
  const legacyFolders = el(
    "fieldset",
    { class: "field-panel" },
    el("legend", { class: "field-panel__legend" }, "06 OLDER VERSION FOLDERS"),
    ...legacyPaths.map((made) => made.row),
  );
  const mode = el("button", { type: "button", class: "button button--quiet" });
  mode.hidden = editing;
  mode.addEventListener("click", () => {
    if (creating === null && imported === null) {
      legacy = legacy === null ? {} : null;
      failure = null;
      render();
    }
  });
  const fields = el("form", { class: "form" }, images.fieldset, detectionImages.fieldset, pairsPanel, settings, saveTo.fieldset, legacyFolders, el("div", {}, mode));
  fields.addEventListener("submit", (event) => {
    event.preventDefault();
  });

  const element = el(
    "div",
    { class: editing ? "screen screen--form" : "screen" },
    el(
      "div",
      { class: "screen__top" },
      ...(editing ? [back, heading] : [heading, back]),
      create,
    ),
    bannerSlot,
    fields,
  );

  function tell(key: string, banner: () => HTMLElement | null): void {
    // Built again only when it says something else, so that the same words are not read out twice.
    if (told !== key) {
      told = key;
      const made = banner();
      bannerSlot.replaceChildren(...(made === null ? [] : [made]));
    }
  }

  function render(): void {
    const need = needOf(form);
    const busy = creating !== null || imported !== null || saving;
    const shown =
      pairing !== null && pairing.images === form.images && pairing.detectionImages === form.detectionImages && pairing.multichannel === form.multichannel
        ? pairing
        : null;
    const changed = original !== null && JSON.stringify(editParams(original, form)) !== JSON.stringify(editParams(original, original));
    // An edit is saved only once what it leads to is shown.
    const led = redo !== null && redo.of === form ? redo.steps : null;
    const unread = shown === null ? null : refusedText(shown.sections);
    const locked = need !== null || shown === null || unread !== null || busy || lacking || (editing && (!changed || led === null));
    pairsPanel.hidden = shown === null;
    if (shown !== null) {
      pairsCount.textContent = sectionsText(shown.sections.length);
      pairs.show(shown.sections, { detection: shown.detectionImages !== null });
    }
    const large = shown === null ? null : largeText(shown.sections);
    const hadFocus = bannerSlot.contains(document.activeElement);
    const importing = legacy !== null;

    heading.textContent = editing ? "Edit project" : importing ? "Import project" : "New project";
    mode.textContent = importing ? "New project instead" : "Import from an older version";
    legacyFolders.hidden = !importing;
    for (const { source, path } of legacyPaths) {
      const chosen = legacy?.[source] ?? null;
      path.textContent = chosen ?? "Not used";
      path.toggleAttribute("data-empty", chosen === null);
    }

    create.className = `button button--${locked ? "locked" : "primary"}`;
    create.setAttribute("aria-disabled", locked ? "true" : "false");
    create.replaceChildren(
      ...(locked ? [icon("lock")] : []),
      el("span", {}, editing ? "Save changes" : importing ? "Import project" : "Create project"),
      ...(locked ? [el("span", { class: "visually-hidden" }, " (locked)")] : []),
    );

    if (creating !== null) {
      const running = creating;
      tell("creating", () => running.element);
    } else if (imported !== null) {
      const { folder, left } = imported;
      tell(`imported:${folder}`, () =>
        el(
          "div",
          {},
          actionBanner({
            tone: "warn",
            text: notImportedText(left.lines.length + left.more),
            action: {
              label: "Open project",
              variant: "primary",
              onPress: () => {
                opened(folder);
              },
            },
          }),
          el(
            "ul",
            { class: "note-list" },
            ...left.lines.map((line) => el("li", {}, line)),
            left.more > 0 ? el("li", {}, `and ${String(left.more)} more, in logs/import-report.json`) : null,
          ),
        ),
      );
    } else if (lacking) {
      tell("setup", setupNeededBanner);
    } else if (failure !== null) {
      const message = failure;
      tell(`failure:${message}`, () => noteBanner("fail", message));
    } else if (refusal !== null) {
      const message = refusal;
      tell(`refusal:${message}`, () => noteBanner("fail", message));
    } else if (unread !== null) {
      tell(`unread:${unread}`, () => noteBanner("fail", unread));
    } else if (need !== null) {
      tell(`need:${need}`, () => noteBanner("warn", needText(need)));
    } else if (changed && led !== null) {
      const text = [redoText(led), ...(large === null ? [] : [large])].join(" · ");
      tell(`redo:${text}`, () => (led.length === 0 && large === null ? el("p", { class: "banner-slot__note" }, text) : noteBanner("warn", text)));
    } else if (large !== null) {
      tell(`large:${large}`, () => noteBanner("warn", large));
    } else {
      tell("none", () => null);
    }
    if (hadFocus && !bannerSlot.contains(document.activeElement)) {
      heading.focus();
    }

    images.show(form.images, !busy && need === "images");
    detectionImages.show(form.detectionImages, false);
    detectionPixelField.hidden = form.detectionImages === null;
    multichannelField.hidden = form.detectionImages === null;
    multichannel.checked = form.multichannel;
    if (detectionPixelSize.value !== form.detectionPixelSize) {
      detectionPixelSize.value = form.detectionPixelSize;
    }
    detectionPixelSize.setAttribute("aria-invalid", need === "detectionPixelSize" ? "true" : "false");
    saveTo.show(form.folder, !busy && need === "folder");
    ages.select(form.age);
    hemispheres.select(form.hemispheres);
    imageTypes.select(form.imageType);
    if (pixelSize.value !== form.pixelSize) {
      pixelSize.value = form.pixelSize;
    }
    pixelSize.setAttribute("aria-invalid", need === "pixelSize" ? "true" : "false");
    fields.inert = busy;
  }

  function opened(folder: string): void {
    form = EMPTY_FORM;
    legacy = null;
    imported = null;
    pairing = null;
    render();
    onCreated(folder);
  }

  async function chooseLegacyFolder(source: LegacySource): Promise<void> {
    const outcome = await shell.invoke("shell.chooseFolder", { purpose: "legacy" });
    if (outcome.ok && typeof outcome.result === "string" && legacy !== null && creating === null && imported === null) {
      legacy = { ...legacy, [source]: outcome.result };
      failure = null;
      render();
    }
  }

  function set(change: Partial<NewProjectForm>): void {
    if (creating !== null || imported !== null || saving) {
      return;
    }
    const before = form;
    form = { ...form, ...change };
    failure = null;
    if (editing) {
      void previewEdit(form.detectionImages !== before.detectionImages || form.multichannel !== before.multichannel);
    } else if (form.images !== before.images || form.detectionImages !== before.detectionImages || form.multichannel !== before.multichannel) {
      void preview();
    }
    render();
  }

  /**
   * Ask what the edit in the form would make of the project: how its images would be
   * paired, and which steps would have to run again. `repaired` says the detection
   * images are other ones, so that the pairing shown no longer holds.
   */
  async function previewEdit(repaired: boolean): Promise<void> {
    const asking = ++previews;
    const of = form;
    const params = original === null ? null : editParams(original, of);
    if (repaired) {
      pairing = null;
      refusal = null;
    }
    if (params === null) {
      return;
    }
    const outcome = await shell.invoke("project.preview_edit", params);
    if (asking !== previews) {
      return;
    }
    if (outcome.ok) {
      refusal = null;
      pairing = { images: of.images ?? "", detectionImages: of.detectionImages, multichannel: of.multichannel, sections: parseSections(outcome.result) };
      redo = { of, steps: redoOf(outcome.result) };
    } else {
      refusal = failureSentence(outcome.error, "The images could not be read");
    }
    render();
  }

  async function load(folder: string): Promise<void> {
    const asking = ++previews;
    form = EMPTY_FORM;
    original = null;
    pairing = null;
    redo = null;
    refusal = null;
    failure = null;
    saving = false;
    back.setAttribute("href", projectHash(folder));
    render();
    const outcome = await shell.invoke("project.open", { folder });
    if (asking !== previews) {
      return;
    }
    const read = outcome.ok ? formOfProject(outcome.result) : null;
    if (!outcome.ok || read === null) {
      failure = outcome.ok ? "The project could not be read" : failureSentence(outcome.error, "The project could not be read");
      render();
      return;
    }
    form = read;
    original = read;
    pairing = { images: read.images ?? "", detectionImages: read.detectionImages, multichannel: read.multichannel, sections: parseSections(outcome.result) };
    render();
  }

  async function save(): Promise<void> {
    const params = original === null ? null : editParams(original, form);
    if (params === null || saving || lacking) {
      return;
    }
    const { folder, settings, detection_images: detection } = params;
    saving = true;
    failure = null;
    render();
    // The settings go first: the detection images are judged by the multichannel setting.
    const set = await shell.invoke("project.set_settings", { folder, settings });
    const outcome = set.ok && detection !== undefined ? await shell.invoke("project.set_detection_images", { folder, detection_images: detection }) : set;
    saving = false;
    if (outcome.ok) {
      onCreated(folder);
      return;
    }
    failure = failureSentence(outcome.error, "The changes could not be saved");
    render();
  }

  /** Ask how the images of the folders chosen would be paired; the project is made only of a pairing that is shown. */
  async function preview(): Promise<void> {
    const asking = ++previews;
    const { images: of, detectionImages: cells, multichannel: several } = form;
    pairing = null;
    refusal = null;
    if (of === null) {
      return;
    }
    const outcome = await shell.invoke("project.preview", {
      images: of,
      ...(cells === null ? {} : { detection_images: cells, detection_multichannel: several }),
    });
    if (asking !== previews) {
      return;
    }
    if (outcome.ok) {
      pairing = { images: of, detectionImages: cells, multichannel: several, sections: parseSections(outcome.result) };
    } else {
      refusal = failureSentence(outcome.error, "The images could not be read");
    }
    render();
  }

  async function chooseFolder(purpose: FolderPurpose, key: FolderKey): Promise<void> {
    const outcome = await shell.invoke("shell.chooseFolder", { purpose });
    if (outcome.ok && typeof outcome.result === "string") {
      set({ [key]: outcome.result });
    }
  }

  async function createProject(): Promise<void> {
    const method = legacy === null ? "project.create" : "project.import_legacy";
    const params = legacy === null ? createParams(form) : importParams(form, legacy);
    if (params === null || creating !== null || imported !== null || lacking) {
      return;
    }
    running = method;
    stopping = false;
    failure = null;
    creating = progressBanner({
      label: "Cancel",
      variant: "quiet",
      onPress: () => {
        if (!stopping) {
          stopping = true;
          creating?.update("Cancelling", null);
          void shell.invoke("shell.cancel", { method });
        }
      },
    });
    creating.update(creatingText(0, 0), null);
    render();
    const outcome = await shell.invoke(method, params);
    creating = null;
    if (outcome.ok) {
      const made = isRecord(outcome.result) ? outcome.result["folder"] : null;
      const folder = typeof made === "string" ? made : params.folder;
      const left = notImportedOf(outcome.result);
      if (left.lines.length === 0) {
        opened(folder);
        return;
      }
      imported = { folder, left };
      render();
      return;
    }
    failure = outcome.error.code === CANCELLED_CODE ? null : failureSentence(outcome.error, `The project could not be ${method === "project.create" ? "created" : "imported"}`);
    render();
  }

  create.addEventListener("click", () => {
    void (editing ? save() : createProject());
  });
  shell.onProgress((progress) => {
    if (creating !== null && !stopping && progress.method === running) {
      const text =
        running === "project.create"
          ? creatingText(progress.current, progress.total)
          : importingText(progress.current, progress.total, progress.message);
      creating.update(text, fractionOf(progress.current, progress.total));
    }
  });
  render();

  return {
    element,
    heading,
    setupNeeded(needed) {
      if (lacking !== needed) {
        lacking = needed;
        render();
      }
    },
    open(folder) {
      void load(folder);
    },
  };
}
