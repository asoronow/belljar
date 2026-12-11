import { el, icon, type Child } from "./dom.mjs";
import { regionTag } from "./positions-model.mjs";
import type { IconName, Mark, Tile, Tone } from "./setup-model.mjs";

/** A fixed status: an icon and one word, coloured by its tone. */
export function statusMark(mark: Mark, variant: "chip" | "bare" = "chip"): HTMLElement {
  return el(
    "span",
    { class: `mark mark--${variant}`, "data-tone": mark.tone },
    icon(mark.icon),
    el("span", {}, mark.word),
  );
}

export function tile(content: Tile): HTMLElement {
  return el(
    "div",
    { class: "tile", "data-tone": content.tone },
    el("dt", { class: "tile__label" }, content.label),
    el(
      "dd",
      { class: "tile__body" },
      el("span", { class: "tile__value" }, content.value),
      el("span", { class: "tile__note" }, content.note),
    ),
  );
}

export interface PanelOptions {
  readonly heading: string;
  readonly headingId: string;
}

/** A raised panel under a header band. */
export function panel(options: PanelOptions, ...children: Child[]): HTMLElement {
  return el(
    "section",
    { class: "panel", "aria-labelledby": options.headingId },
    el("h2", { class: "panel__heading", id: options.headingId }, options.heading),
    ...children,
  );
}

export interface ButtonOptions {
  readonly label: string;
  readonly variant: "primary" | "quiet";
  readonly icon?: IconName;
  readonly onPress: () => void;
}

export function button(options: ButtonOptions): HTMLButtonElement {
  const made = el(
    "button",
    { type: "button", class: `button button--${options.variant}` },
    options.icon === undefined ? null : icon(options.icon),
    el("span", {}, options.label),
  );
  made.addEventListener("click", options.onPress);
  return made;
}

/**
 * An action that cannot be taken: dashed, with a lock. It stays in the tab
 * order, so that a keyboard finds it and hears that it is locked, and a press
 * does nothing.
 */
export function lockedButton(label: string): HTMLButtonElement {
  return el(
    "button",
    { type: "button", class: "button button--locked", "aria-disabled": "true" },
    icon("lock"),
    el("span", {}, label),
    el("span", { class: "visually-hidden" }, " (locked)"),
  );
}

const BANNER_ICONS = { fail: "cross", warn: "alert", good: "check" } as const satisfies Partial<Record<Tone, IconName>>;

export interface ActionBannerOptions {
  readonly tone: keyof typeof BANNER_ICONS;
  readonly text: string;
  readonly action: ButtonOptions;
  /** A way out beside the action, shown after it and never as the primary one. */
  readonly secondary?: ButtonOptions;
  /** Set when the action was taken and waits its turn: the mark is shown and the button cannot be pressed. */
  readonly waiting?: Mark;
}

/** The one thing the screen needs of the user, with the one action that answers it. */
export function actionBanner(options: ActionBannerOptions): HTMLElement {
  const action = button(options.action);
  action.disabled = options.waiting !== undefined;
  return el(
    "div",
    { class: "banner", "data-tone": options.tone },
    icon(BANNER_ICONS[options.tone], 18),
    el("span", { class: "banner__text" }, options.text),
    options.waiting === undefined ? null : statusMark(options.waiting, "bare"),
    action,
    options.secondary === undefined ? null : button(options.secondary),
  );
}

/** What a screen shows in place of its own action while the app lacks something it needs to run. */
export function setupNeededBanner(): HTMLElement {
  return actionBanner({
    tone: "warn",
    text: "Setup is needed",
    action: {
      label: "Open Setup",
      variant: "primary",
      onPress: () => {
        window.location.hash = "#setup";
      },
    },
  });
}

/** A banner that tells one thing and offers nothing: what it asks for is done elsewhere on the screen. */
export function noteBanner(tone: Extract<Tone, "fail" | "warn">, text: string): HTMLElement {
  return el(
    "div",
    { class: "banner", "data-tone": tone },
    icon(tone === "fail" ? "cross" : "alert", 18),
    el("span", { class: "banner__text" }, text),
  );
}

/** The fixed tag of a section that shows only part of its atlas slice; nothing for one that shows all of it. */
export function regionTagOf(region: unknown): HTMLElement | null {
  const word = regionTag(region);
  return word === null ? null : el("span", { class: "region-tag" }, word);
}

export interface ChoiceOption<Value extends string> {
  readonly value: Value;
  readonly label: string;
}

export interface ChoiceGroup<Value extends string> {
  readonly element: HTMLElement;
  select(value: Value): void;
}

/** A row of buttons of which one is pressed; the pressed one is told by `aria-pressed`. */
export function choiceGroup<Value extends string>(
  labelledBy: string,
  options: readonly ChoiceOption<Value>[],
  onChoose: (value: Value) => void,
): ChoiceGroup<Value> {
  const buttons = options.map((option) => {
    const made = el("button", { type: "button", class: "choice", "aria-pressed": "false" }, option.label);
    made.addEventListener("click", () => {
      onChoose(option.value);
    });
    return { value: option.value, button: made };
  });
  const element = el(
    "div",
    { class: "choices", role: "group", "aria-labelledby": labelledBy },
    ...buttons.map((entry) => entry.button),
  );
  return {
    element,
    select(value) {
      for (const entry of buttons) {
        entry.button.setAttribute("aria-pressed", entry.value === value ? "true" : "false");
      }
    },
  };
}

export interface KeyHint {
  /** The keys as their caps read. */
  readonly keys: readonly string[];
  /** What they do, in one word. */
  readonly label: string;
}

/**
 * The way back from a screen of a project to the project. It names where it
 * leads and stands before the title, apart from the actions of the screen.
 * While `held` answers true it leads nowhere, and `onHeld` is told of the try.
 */
export function wayBack(held: () => boolean = () => false, onHeld: () => void = () => undefined): HTMLAnchorElement {
  const link = el("a", { class: "way-back", href: "#projects" }, el("span", { "aria-hidden": "true" }, "←"), "Project");
  link.addEventListener("click", (event) => {
    if (held()) {
      event.preventDefault();
      onHeld();
    }
  });
  return link;
}

/** The keys a screen answers to, as a row of key caps each with one word. */
export function keyLegend(hints: readonly KeyHint[]): HTMLElement {
  return el(
    "ul",
    { class: "key-legend", "aria-label": "Keys" },
    ...hints.map((hint) => el("li", {}, ...hint.keys.map((key) => el("kbd", {}, key)), hint.label)),
  );
}

export interface ProgressBanner {
  readonly element: HTMLElement;
  /** Show a share of the work from 0 to 1, or null for work whose share cannot be told. */
  update(text: string, fraction: number | null, detail?: string): void;
  /** Tell that the action was taken: it cannot be pressed again. */
  taken(): void;
}

export function progressBanner(action?: ButtonOptions): ProgressBanner {
  // The figure is left to the bar, so that a reader is not told each percent.
  const text = el("span", { class: "banner__text" });
  const detail = el("span", { class: "banner__detail" });
  const percent = el("span", { class: "banner__percent", "aria-hidden": "true" });
  const bar = el("progress", { class: "banner__bar", max: "1", "aria-label": "Progress" });
  const pressed = action === undefined ? null : button(action);
  const element = el(
    "div",
    { class: "banner", "data-tone": "run" },
    icon("busy", 18),
    text,
    detail,
    percent,
    pressed,
    bar,
  );
  return {
    element,
    taken() {
      if (pressed !== null) {
        pressed.disabled = true;
      }
    },
    update(label, fraction, said = "") {
      if (text.textContent !== label) {
        text.textContent = label;
      }
      if (detail.textContent !== said) {
        detail.textContent = said;
      }
      if (fraction === null) {
        bar.removeAttribute("value");
        percent.textContent = "";
      } else {
        bar.value = fraction;
        percent.textContent = `${String(Math.floor(fraction * 100))}%`;
      }
    },
  };
}
