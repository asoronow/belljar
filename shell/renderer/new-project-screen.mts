import type { FolderPurpose, LegacySource, ShellApi } from "../api.mjs";
import { actionBanner, button, choiceGroup, noteBanner, progressBanner, setupNeededBanner, type ProgressBanner } from "./components.mjs";
import { el, icon } from "./dom.mjs";
import { failureSentence } from "./failure.mjs";
import {
  AGE_CHOICES,
  CANCELLED_CODE,
  EMPTY_FORM,
  HEMISPHERE_CHOICES,
  IMAGE_TYPE_CHOICES,
  LEGACY_FOLDERS,
  createParams,
  creatingText,
  importParams,
  importingText,
  needOf,
  needText,
  notImportedOf,
  notImportedText,
  type LegacyFolders,
  type NewProjectForm,
  type NotImported,
} from "./new-project-model.mjs";
import { isRecord } from "./json.mjs";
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
 */
export interface NewProjectScreen extends Screen {
  /** Tell whether the app lacks something it needs to run: a project cannot be made until it has it. */
  setupNeeded(needed: boolean): void;
}

export function createNewProjectScreen(shell: ShellApi, onCreated: (folder: string) => void): NewProjectScreen {
  let form: NewProjectForm = EMPTY_FORM;
  let lacking = false;
  /** The folders of an older version chosen so far; null while a new project is made. */
  let legacy: LegacyFolders | null = null;
  let imported: { readonly folder: string; readonly left: NotImported } | null = null;
  let creating: ProgressBanner | null = null;
  let running: "project.create" | "project.import_legacy" = "project.create";
  let stopping = false;
  let failure: string | null = null;
  let told: string | null = null;

  const heading = el("h1", { class: "screen__heading", tabindex: "-1" }, "New project");
  const create = el("button", { type: "button", class: "button", "aria-describedby": "new-project-banner" });
  // The slot stays in the page and only what is in it changes: a live region is read out
  // when its content changes, not when it is itself put in.
  const bannerSlot = el("div", {
    class: "banner-slot",
    id: "new-project-banner",
    role: "status",
    "aria-live": "polite",
  });

  function folderField(legend: string, label: string, purpose: FolderPurpose, key: FolderKey, optional = false): FolderField {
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
      el("div", { class: "field-panel__row" }, path, optional ? remove : null, choose),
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

  const images = folderField("01 ALIGNMENT IMAGES", "Alignment images folder", "images", "images");
  const detectionImages = folderField("02 DETECTION IMAGES", "Detection images folder", "images", "detectionImages", true);
  const saveTo = folderField("04 SAVE TO", "Project folder", "project", "folder");

  const ages = choiceGroup("new-project-age", AGE_CHOICES, (age) => {
    set({ age });
  });
  ages.element.classList.add("choices--mono");
  const hemispheres = choiceGroup("new-project-hemispheres", HEMISPHERE_CHOICES, (chosen) => {
    set({ hemispheres: chosen });
  });
  const imageTypes = choiceGroup("new-project-image-type", IMAGE_TYPE_CHOICES, (imageType) => {
    set({ imageType });
  });
  const pixelSize = el("input", {
    class: "input input--number",
    id: "new-project-pixel-size",
    type: "text",
    inputmode: "decimal",
    autocomplete: "off",
    placeholder: "not set",
    "aria-describedby": "new-project-pixel-size-hint",
  });
  pixelSize.addEventListener("input", () => {
    set({ pixelSize: pixelSize.value });
  });
  const detectionPixelSize = el("input", {
    class: "input input--number",
    id: "new-project-detection-pixel-size",
    type: "text",
    inputmode: "decimal",
    autocomplete: "off",
    placeholder: "derived",
    "aria-describedby": "new-project-detection-pixel-size-hint",
  });
  detectionPixelSize.addEventListener("input", () => {
    set({ detectionPixelSize: detectionPixelSize.value });
  });
  const detectionPixelField = el(
    "div",
    { class: "field" },
    el("label", { class: "field__label", for: "new-project-detection-pixel-size" }, "Detection pixel size"),
    el(
      "div",
      { class: "field__inline" },
      detectionPixelSize,
      el(
        "span",
        { class: "field__unit", id: "new-project-detection-pixel-size-hint" },
        "µm / px",
        el("span", { class: "visually-hidden" }, ", a number above 0, or empty to work it out from the sizes of the two images"),
      ),
    ),
  );

  const settings = el(
    "fieldset",
    { class: "field-panel" },
    el("legend", { class: "field-panel__legend" }, "03 ANIMAL AND IMAGING"),
    el("div", { class: "field" }, el("span", { class: "field__label", id: "new-project-age" }, "Age"), ages.element),
    el(
      "div",
      { class: "field-pair" },
      el(
        "div",
        { class: "field" },
        el("label", { class: "field__label", for: "new-project-pixel-size" }, "Pixel size"),
        el("div", { class: "field__inline" }, pixelSize, el(
          "span",
          { class: "field__unit", id: "new-project-pixel-size-hint" },
          "µm / px",
          el("span", { class: "visually-hidden" }, ", a number above 0, or empty when it is not known"),
        )),
      ),
      detectionPixelField,
    ),
    el(
      "div",
      { class: "field" },
      el("span", { class: "field__label", id: "new-project-hemispheres" }, "Each image shows"),
      hemispheres.element,
    ),
    el(
      "div",
      { class: "field" },
      el("span", { class: "field__label", id: "new-project-image-type" }, "Image type"),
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
    el("legend", { class: "field-panel__legend" }, "05 OLDER VERSION FOLDERS"),
    ...legacyPaths.map((made) => made.row),
  );
  const mode = el("button", { type: "button", class: "button button--quiet" });
  mode.addEventListener("click", () => {
    if (creating === null && imported === null) {
      legacy = legacy === null ? {} : null;
      failure = null;
      render();
    }
  });
  const fields = el("form", { class: "form" }, images.fieldset, detectionImages.fieldset, settings, saveTo.fieldset, legacyFolders, el("div", {}, mode));
  fields.addEventListener("submit", (event) => {
    event.preventDefault();
  });

  const element = el(
    "div",
    { class: "screen" },
    el(
      "div",
      { class: "screen__top" },
      heading,
      el("a", { class: "button button--quiet", href: "#projects" }, "Back"),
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
    const busy = creating !== null || imported !== null;
    const locked = need !== null || busy || lacking;
    const hadFocus = bannerSlot.contains(document.activeElement);
    const importing = legacy !== null;

    heading.textContent = importing ? "Import project" : "New project";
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
      el("span", {}, importing ? "Import project" : "Create project"),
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
    } else if (need !== null) {
      tell(`need:${need}`, () => noteBanner("warn", needText(need)));
    } else {
      tell("none", () => null);
    }
    if (hadFocus && !bannerSlot.contains(document.activeElement)) {
      heading.focus();
    }

    images.show(form.images, !busy && need === "images");
    detectionImages.show(form.detectionImages, false);
    detectionPixelField.hidden = form.detectionImages === null;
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
    if (creating !== null || imported !== null) {
      return;
    }
    form = { ...form, ...change };
    failure = null;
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
    void createProject();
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
  };
}
