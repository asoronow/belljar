import { useEffect, type ReactElement } from "react";

import { Button } from "../components/Button.js";
import { StatusMark } from "../components/StatusMark.js";
import { LOG_HASH } from "../log-model.mjs";
import type { Mark } from "../setup-model.mjs";
import { useApp } from "../stores/context.js";
import { AFTER_THE_JOB } from "../update-model.mjs";
import { Activity } from "./Activity.js";
import { RAIL_ENTRIES, TITLES, type RailPlace } from "./routes.mjs";
import "./Rail.css";

const ASK_EVERY_MS = 60_000;
const CHECKING: Mark = { tone: "plain", icon: "busy", word: "CHECKING" };

/**
 * The quiet line of the rail that tells of a newer version of the app, with
 * the one action it has. Nothing is drawn until there is one.
 */
function UpdateNotice(): ReactElement | null {
  const notice = useApp((state) => state.update);
  const waits = useApp((state) => state.updateWaits);
  const ask = useApp((state) => state.askUpdate);
  const apply = useApp((state) => state.applyUpdate);
  useEffect(() => {
    void ask();
    const timer = setInterval(() => void ask(), ASK_EVERY_MS);
    return () => {
      clearInterval(timer);
    };
  }, [ask]);
  if (notice === null) {
    return null;
  }
  return (
    <div className="nav__update" role="status">
      <span className="nav__update-text">{waits ? AFTER_THE_JOB : notice.text}</span>
      <Button variant="quiet" onPress={() => void apply()}>
        {notice.action}
      </Button>
    </div>
  );
}

/** The props of {@link Rail}. */
export interface RailProps {
  /** The place on the rail the view on screen belongs to. */
  readonly current: RailPlace;
}

/**
 * The side rail: the ways into the app, what it is doing, and the one-word
 * state of the system, which is never blank and leads to the log.
 */
export function Rail({ current }: RailProps): ReactElement {
  const summary = useApp((state) => state.summary);
  return (
    <nav className="nav" aria-label="Main">
      <div className="nav__brand">BELLJAR</div>
      {RAIL_ENTRIES.filter((entry) => entry !== "credits").map((entry) => (
        <a key={entry} className="nav__link" href={`#${entry}`} aria-current={entry === current ? "page" : undefined}>
          {TITLES[entry]}
        </a>
      ))}
      <div className="nav__foot">
        <UpdateNotice />
        <Activity />
        <a className="nav__link" href="#credits" aria-current={current === "credits" ? "page" : undefined}>
          {TITLES.credits}
        </a>
        <a className="nav__summary" href={LOG_HASH} aria-current={current === "log" ? "page" : undefined}>
          <span role="status">
            <StatusMark mark={summary ?? CHECKING} variant="bare" />
          </span>
          <span className="nav__summary-way">OPEN LOG</span>
        </a>
      </div>
    </nav>
  );
}
