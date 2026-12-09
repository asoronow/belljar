import { noteBanner, panel } from "./components.mjs";
import {
  kindLabel,
  licenceText,
  parseCredits,
  sourceText,
  type Credits,
  type DataCredit,
  type FontCredit,
  type LibraryCredit,
  type PackageCredit,
  type Person,
} from "./credits-model.mjs";
import { el } from "./dom.mjs";
import { isRecord } from "./json.mjs";
import type { Screen } from "./setup-screen.mjs";

const CREDITS_MODULE = "./generated/credits.mjs";

function person(credit: Person): HTMLElement {
  return el(
    "li",
    { class: "credit" },
    el("span", { class: "credit__name" }, credit.name),
    el("span", { class: "credit__note" }, credit.role),
  );
}

function stated(label: string, value: string, recorded: boolean): HTMLElement {
  return el(
    "div",
    { class: "credit__fact" },
    el("dt", { class: "credit__label" }, label),
    el("dd", { class: recorded ? "credit__value" : "credit__value credit__value--none" }, value),
  );
}

function data(credit: DataCredit): HTMLElement {
  return el(
    "li",
    { class: "credit" },
    el("span", { class: "credit__kind" }, kindLabel(credit.kind)),
    el("span", { class: "credit__name" }, credit.title),
    el(
      "dl",
      { class: "credit__facts" },
      stated("SOURCE", sourceText(credit.source), credit.source !== null),
      stated("LICENCE", licenceText(credit.licence), credit.licence !== null),
      credit.credit === null ? null : stated("CITE AS", credit.credit, true),
    ),
  );
}

function font(credit: FontCredit): HTMLElement {
  return el(
    "li",
    { class: "credit" },
    el("span", { class: "credit__kind" }, "FONT"),
    el("span", { class: "credit__name" }, credit.name),
    el("dl", { class: "credit__facts" }, stated("COPYRIGHT", credit.copyright, true), stated("LICENCE", credit.licence, true)),
  );
}

function library(credit: LibraryCredit): HTMLElement {
  return el(
    "li",
    { class: "credit" },
    el("span", { class: "credit__kind" }, "LIBRARY"),
    el("span", { class: "credit__name" }, `${credit.name} ${credit.version}`),
    el("dl", { class: "credit__facts" }, stated("COPYRIGHT", credit.copyright, true), stated("LICENCE", credit.licence, true)),
  );
}

function packageRow(credit: PackageCredit): HTMLElement {
  return el(
    "tr",
    {},
    el("th", { scope: "row", class: "packages__name" }, credit.name),
    el("td", { class: "packages__version" }, credit.version),
    el("td", { class: credit.licence === null ? "credit__value--none" : "" }, licenceText(credit.licence)),
  );
}

function sections(credits: Credits): HTMLElement[] {
  return [
    panel({ heading: "PEOPLE", headingId: "credits-people" }, el("ul", { class: "credits" }, ...credits.people.map(person))),
    panel(
      { heading: "DATA AND MODELS", headingId: "credits-data" },
      el("ul", { class: "credits" }, ...credits.data.map(data)),
    ),
    panel(
      { heading: "SOFTWARE", headingId: "credits-software" },
      el("ul", { class: "credits" }, ...credits.fonts.map(font), ...credits.libraries.map(library)),
      el(
        "table",
        { class: "packages" },
        el("caption", { class: "packages__caption" }, "PACKAGES IN THE APP"),
        el(
          "thead",
          {},
          el("tr", {}, el("th", { scope: "col" }, "Package"), el("th", { scope: "col" }, "Version"), el("th", { scope: "col" }, "Licence")),
        ),
        el("tbody", {}, ...credits.packages.map(packageRow)),
      ),
    ),
  ];
}

/** The credits: the people, the data and models, and the software the app is made with. */
export function createCreditsScreen(): Screen {
  let loaded = false;

  const heading = el("h1", { class: "screen__heading", tabindex: "-1" }, "Credits");
  const body = el("div", { class: "credits-body" });
  const element = el("div", { class: "screen" }, heading, body);

  async function load(): Promise<void> {
    let credits: Credits | null;
    try {
      const module: unknown = await import(CREDITS_MODULE);
      credits = parseCredits(isRecord(module) ? module["credits"] : null);
    } catch {
      credits = null;
    }
    if (credits === null) {
      body.replaceChildren(noteBanner("fail", "The credits could not be loaded"));
      return;
    }
    loaded = true;
    body.replaceChildren(...sections(credits));
  }

  return {
    element,
    heading,
    shown: () => {
      if (!loaded) {
        void load();
      }
    },
  };
}
