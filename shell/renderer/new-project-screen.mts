import type { FolderPurpose, ShellApi } from "../api.mjs";
import { button, choiceGroup, noteBanner, progressBanner, type ProgressBanner } from "./components.mjs";
import { el, icon } from "./dom.mjs";
import { failureSentence } from "./failure.mjs";
import {
  AGE_CHOICES,
  CANCELLED_CODE,
  EMPTY_FORM,
  HEMISPHERE_CHOICES,
  IMAGE_TYPE_CHOICES,
  createParams,
  creatingText,
  needOf,
  needText,
  type NewProjectForm,
} from "./new-project-model.mjs";
import { isRecord } from "./json.mjs";
import { fractionOf } from "./setup-model.mjs";
import type { Screen } from "./setup-screen.mjs";

interface FolderField {
  readonly fieldset: HTMLFieldSetElement;
  readonly choose: HTMLButtonElement;
  show(path: string | null, needed: boolean): void;
}

/**
 * The New project screen. `onCreated` is told the folder of a project once the
 * server has made it.
 */
export function createNewProjectScreen(shell: ShellApi, onCreated: (folder: string) => void): Screen {
  let form: NewProjectForm = EMPTY_FORM;
  let creating: ProgressBanner | null = null;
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

  function folderField(legend: string, label: string, purpose: FolderPurpose, key: "images" | "folder"): FolderField {
    const path = el("span", { class: "path", role: "group", "aria-label": label });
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
      el("div", { class: "field-panel__row" }, path, choose),
    );
    return {
      fieldset,
      choose,
      show(chosen, needed) {
        path.textContent = chosen ?? "No folder chosen";
        path.toggleAttribute("data-empty", chosen === null);
        fieldset.toggleAttribute("data-needed", needed);
        choose.className = `button button--${needed ? "primary" : "quiet"}`;
      },
    };
  }

  const images = folderField("01 IMAGES", "Images folder", "images", "images");
  const saveTo = folderField("03 SAVE TO", "Project folder", "project", "folder");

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

  const settings = el(
    "fieldset",
    { class: "field-panel" },
    el("legend", { class: "field-panel__legend" }, "02 ANIMAL AND IMAGING"),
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
      el(
        "div",
        { class: "field" },
        el("span", { class: "field__label", id: "new-project-hemispheres" }, "Each image shows"),
        hemispheres.element,
      ),
    ),
    el(
      "div",
      { class: "field" },
      el("span", { class: "field__label", id: "new-project-image-type" }, "Image type"),
      imageTypes.element,
    ),
  );
  const fields = el("form", { class: "form" }, images.fieldset, settings, saveTo.fieldset);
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
    const busy = creating !== null;
    const locked = need !== null || busy;
    const hadFocus = bannerSlot.contains(document.activeElement);

    create.className = `button button--${locked ? "locked" : "primary"}`;
    create.setAttribute("aria-disabled", locked ? "true" : "false");
    create.replaceChildren(
      ...(locked ? [icon("lock")] : []),
      el("span", {}, "Create project"),
      ...(locked ? [el("span", { class: "visually-hidden" }, " (locked)")] : []),
    );

    if (creating !== null) {
      const running = creating;
      tell("creating", () => running.element);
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

  function set(change: Partial<NewProjectForm>): void {
    if (creating !== null) {
      return;
    }
    form = { ...form, ...change };
    failure = null;
    render();
  }

  async function chooseFolder(purpose: FolderPurpose, key: "images" | "folder"): Promise<void> {
    const outcome = await shell.invoke("shell.chooseFolder", { purpose });
    if (outcome.ok && typeof outcome.result === "string") {
      set(key === "images" ? { images: outcome.result } : { folder: outcome.result });
    }
  }

  async function createProject(): Promise<void> {
    const params = createParams(form);
    if (params === null || creating !== null) {
      return;
    }
    stopping = false;
    failure = null;
    creating = progressBanner({
      label: "Cancel",
      variant: "quiet",
      onPress: () => {
        if (!stopping) {
          stopping = true;
          creating?.update("Cancelling", null);
          void shell.invoke("shell.cancel", { method: "project.create" });
        }
      },
    });
    creating.update(creatingText(0, 0), null);
    render();
    const outcome = await shell.invoke("project.create", params);
    creating = null;
    if (outcome.ok) {
      const folder = isRecord(outcome.result) ? outcome.result["folder"] : null;
      form = EMPTY_FORM;
      render();
      onCreated(typeof folder === "string" ? folder : params.folder);
      return;
    }
    failure = outcome.error.code === CANCELLED_CODE ? null : failureSentence(outcome.error, "The project could not be created");
    render();
  }

  create.addEventListener("click", () => {
    void createProject();
  });
  shell.onProgress((progress) => {
    if (creating !== null && !stopping && progress.method === "project.create") {
      creating.update(creatingText(progress.current, progress.total), fractionOf(progress.current, progress.total));
    }
  });
  render();

  return { element, heading };
}
