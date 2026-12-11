import { useEffect, useState, type ReactElement } from "react";

import { isRecord } from "../../api.mjs";
import { Banner, BannerSlot } from "../components/Banner.js";
import { Panel } from "../components/Panel.js";
import { kindLabel, licenceText, parseCredits, sourceText, type Credits } from "../credits-model.mjs";
import { ScreenHeading } from "../frame/Screen.js";
import "./CreditsScreen.css";

/** Named by a variable so that the module stays beside the script of the window and is not bundled into it. */
const CREDITS_MODULE = "./generated/credits.mjs";

async function loadCredits(): Promise<Credits | null> {
  try {
    const module: unknown = await import(CREDITS_MODULE);
    return parseCredits(isRecord(module) ? module["credits"] : null);
  } catch {
    return null;
  }
}

function Fact({ label, value, recorded = true }: { readonly label: string; readonly value: string; readonly recorded?: boolean }): ReactElement {
  return (
    <div className="credit__fact">
      <dt className="credit__label">{label}</dt>
      <dd className={recorded ? "credit__value" : "credit__value credit__value--none"}>{value}</dd>
    </div>
  );
}

/** The props of {@link CreditsList}. */
export interface CreditsListProps {
  readonly credits: Credits;
}

/** The credits in their panels: the people, the data and models, and the software the app is made with. */
export function CreditsList({ credits }: CreditsListProps): ReactElement {
  return (
    <>
      <Panel heading="PEOPLE">
        <ul className="credits">
          {credits.people.map((person) => (
            <li key={person.name} className="credit">
              <span className="credit__name">{person.name}</span>
              <span className="credit__note">{person.role}</span>
            </li>
          ))}
        </ul>
      </Panel>
      <Panel heading="DATA AND MODELS">
        <ul className="credits">
          {credits.data.map((item) => (
            <li key={item.id} className="credit">
              <span className="credit__kind">{kindLabel(item.kind)}</span>
              <span className="credit__name">{item.title}</span>
              <dl className="credit__facts">
                <Fact label="SOURCE" value={sourceText(item.source)} recorded={item.source !== null} />
                <Fact label="LICENCE" value={licenceText(item.licence)} recorded={item.licence !== null} />
                {item.credit === null ? null : <Fact label="CITE AS" value={item.credit} />}
              </dl>
            </li>
          ))}
        </ul>
      </Panel>
      <Panel heading="SOFTWARE">
        <ul className="credits">
          {credits.fonts.map((font) => (
            <li key={font.name} className="credit">
              <span className="credit__kind">FONT</span>
              <span className="credit__name">{font.name}</span>
              <dl className="credit__facts">
                <Fact label="COPYRIGHT" value={font.copyright} />
                <Fact label="LICENCE" value={font.licence} />
              </dl>
            </li>
          ))}
          {credits.libraries.map((library) => (
            <li key={library.name} className="credit">
              <span className="credit__kind">LIBRARY</span>
              <span className="credit__name">{`${library.name} ${library.version}`}</span>
              <dl className="credit__facts">
                <Fact label="COPYRIGHT" value={library.copyright} />
                <Fact label="LICENCE" value={library.licence} />
              </dl>
            </li>
          ))}
        </ul>
        <table className="packages">
          <caption className="packages__caption">PACKAGES IN THE APP</caption>
          <thead>
            <tr>
              <th scope="col">Package</th>
              <th scope="col">Version</th>
              <th scope="col">Licence</th>
            </tr>
          </thead>
          <tbody>
            {credits.packages.map((listed) => (
              <tr key={`${listed.name}@${listed.version}`}>
                <th scope="row" className="packages__name">
                  {listed.name}
                </th>
                <td className="packages__version">{listed.version}</td>
                <td className={listed.licence === null ? "credit__value--none" : undefined}>{licenceText(listed.licence)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Panel>
    </>
  );
}

/** The Credits screen: the credits the app is built with, read when the screen is shown. */
export function CreditsScreen(): ReactElement {
  const [credits, setCredits] = useState<Credits | "failed" | null>(null);

  useEffect(() => {
    let shown = true;
    void loadCredits().then((read) => {
      if (shown) {
        setCredits(read ?? "failed");
      }
    });
    return () => {
      shown = false;
    };
  }, []);

  return (
    <div className="screen screen--credits">
      <ScreenHeading>Credits</ScreenHeading>
      <div className="credits-body">
        <BannerSlot collapses>{credits === "failed" ? <Banner kind="error" text="The credits could not be loaded" /> : null}</BannerSlot>
        {credits === null || credits === "failed" ? null : <CreditsList credits={credits} />}
      </div>
    </div>
  );
}
