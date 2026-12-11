import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactElement } from "react";
import { useStore } from "zustand";

import type { ShellApi } from "../../api.mjs";
import { copyText } from "../clipboard.mjs";
import { BackLink } from "../components/BackLink.js";
import { Banner, BannerNote, BannerSlot } from "../components/Banner.js";
import { Button } from "../components/Button.js";
import { SegmentedChoice } from "../components/SegmentedChoice.js";
import { StatusMark } from "../components/StatusMark.js";
import { ScreenHeading } from "../frame/Screen.js";
import { LOG_FILTERS, clockOf, levelMark, linesShown, linesText } from "../log-model.mjs";
import { createLogStore, type LogState, type LogStore } from "../stores/log-store.mjs";
import "./LogScreen.css";

/** How near its end, in pixels, the log is still taken to be read at its end. */
const END_SLACK = 8;

/** The one thing the log has to tell: that it could not be read, or what a copy came to. */
function LogBanner({ unread, copied }: Pick<LogState, "unread" | "copied">): ReactElement | null {
  if (unread) {
    return <Banner kind="error" text="The log could not be read" />;
  }
  if (copied === "refused") {
    return <Banner kind="error" text="The log could not be copied" />;
  }
  return copied === null ? null : <BannerNote>{`Copied ${linesText(copied)}`}</BannerNote>;
}

/** The props of {@link LogView}. */
export interface LogViewProps {
  readonly store: LogStore;
  /** The hash of the view that leads to the log, where Back returns. */
  readonly back: string;
}

/**
 * The log of the server for the session, drawn from its store: each line
 * with the mark of its level, its time and its message, the newest last.
 *
 * @remarks The lines scroll in an area of their own, which stays at its end
 * as lines come in until the user scrolls away from it.
 */
export function LogView({ store, back }: LogViewProps): ReactElement {
  const lines = useStore(store, (state) => state.lines);
  const filter = useStore(store, (state) => state.filter);
  const unread = useStore(store, (state) => state.unread);
  const copied = useStore(store, (state) => state.copied);
  const show = useStore(store, (state) => state.show);
  const copy = useStore(store, (state) => state.copy);
  const shown = useMemo(() => linesShown(lines, filter), [lines, filter]);
  const area = useRef<HTMLDivElement>(null);
  const atEnd = useRef(true);

  // The banner takes its height from the area when it comes, which would leave the end out of sight.
  useLayoutEffect(() => {
    if (atEnd.current && area.current !== null) {
      area.current.scrollTop = area.current.scrollHeight;
    }
  }, [shown, unread, copied]);

  return (
    <div className="screen screen--stage">
      <div className="screen__top">
        <BackLink href={back}>Back</BackLink>
        <div className="screen__title">
          <ScreenHeading>Log</ScreenHeading>
          <p className="screen__meta">{shown.length === lines.length ? linesText(lines.length) : `${String(shown.length)} of ${linesText(lines.length)}`}</p>
        </div>
        <span className="visually-hidden" id="log-level">
          Level
        </span>
        <div className="log-filter">
          <SegmentedChoice labelledBy="log-level" options={LOG_FILTERS} value={filter} onChange={show} />
        </div>
        <Button variant="primary" disabled={lines.length === 0} onPress={copy}>
          Copy
        </Button>
      </div>
      <BannerSlot>
        <LogBanner unread={unread} copied={copied} />
      </BannerSlot>
      <div
        className="log"
        role="log"
        aria-label="Log"
        tabIndex={0}
        ref={area}
        onScroll={(event) => {
          const { scrollHeight, scrollTop, clientHeight } = event.currentTarget;
          atEnd.current = scrollHeight - scrollTop - clientHeight <= END_SLACK;
        }}
      >
        {shown.length === 0 ? (
          <p className="log__none">{lines.length === 0 ? "No lines yet" : "No lines at this level"}</p>
        ) : (
          <ol className="log__lines">
            {shown.map((line) => (
              <li key={line.id} className="log__line">
                <StatusMark mark={levelMark(line.level)} variant="bare" />
                <time className="log__time" dateTime={line.time}>
                  {clockOf(line.time)}
                </time>
                <span className="log__message">{line.message}</span>
              </li>
            ))}
          </ol>
        )}
      </div>
    </div>
  );
}

/** The props of {@link LogScreen}. */
export interface LogScreenProps {
  readonly shell: Pick<ShellApi, "invoke" | "onLog" | "onServerState">;
  /** The hash of the view that leads to the log, where Back returns. */
  readonly back: string;
}

/**
 * The Log screen: what the server logged since it started.
 *
 * @remarks The store is made for the visit, and the server sends its new
 * lines only while the screen is shown.
 */
export function LogScreen({ shell, back }: LogScreenProps): ReactElement {
  const [store] = useState(() => createLogStore(shell, copyText));

  useEffect(() => store.getState().follow(), [store]);

  return <LogView store={store} back={back} />;
}
