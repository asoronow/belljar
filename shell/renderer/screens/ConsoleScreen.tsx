import "@xterm/xterm/css/xterm.css";
import { useEffect, useId, useMemo, useRef, useState, type ReactElement, type RefObject } from "react";
import { useStore } from "zustand";

import { isRecord } from "../../api.mjs";
import { parseReference, type ReferenceCommand } from "../../shared/cli-reference.mjs";
import { Banner, BannerSlot } from "../components/Banner.js";
import { Button } from "../components/Button.js";
import { KeyLegend } from "../components/KeyLegend.js";
import { EXAMPLES, optionFacts, searchReference } from "../console-model.mjs";
import type { ConsoleStatus, ConsoleTerminal } from "../console-terminal.mjs";
import { ScreenHeading } from "../frame/Screen.js";
import "./ConsoleScreen.css";

/** Named by a variable so that the module stays beside the script of the window and is not bundled into it. */
const REFERENCE_MODULE = "./generated/cli-reference.mjs";

const KEYS = [{ keys: ["Shift", "Esc"], label: "Leave the terminal" }] as const;

async function loadReference(): Promise<readonly ReferenceCommand[] | null> {
  try {
    const module: unknown = await import(REFERENCE_MODULE);
    return isRecord(module) ? parseReference({ commands: module["commands"] }) : null;
  } catch {
    return null;
  }
}

/** The one thing the console has to tell: that there is no shell, and what answers that. */
function ConsoleBanner({ status, restart }: { readonly status: ConsoleStatus; restart(): void }): ReactElement | null {
  switch (status) {
    case "unavailable":
      return (
        <Banner kind="warning" text="Belljar's Python is not set up yet">
          <Button variant="primary" href="#setup">
            Open Setup
          </Button>
        </Banner>
      );
    case "failed":
      return <Banner kind="error" text="The terminal could not be started" />;
    case "ended":
      return (
        <Banner kind="warning" text="The shell has ended">
          <Button variant="primary" onPress={restart}>
            Restart
          </Button>
        </Banner>
      );
    default:
      return null;
  }
}

/** The props of {@link CommandReference}. */
export interface CommandReferenceProps {
  /** The commands of `belljar`; null when they could not be read. */
  readonly commands: readonly ReferenceCommand[] | null;
  /** Given to the field of the search, for what moves the reader to it. */
  readonly searchRef?: RefObject<HTMLInputElement | null>;
}

/**
 * The command line reference with its search: every command of `belljar`,
 * each opening to its usage and options, narrowed to what the search finds.
 */
export function CommandReference({ commands, searchRef }: CommandReferenceProps): ReactElement {
  const [query, setQuery] = useState("");
  const id = useId();
  const found = useMemo(() => (commands === null ? [] : searchReference(commands, query)), [commands, query]);
  const searching = query.trim() !== "";
  return (
    <section className="reference" aria-labelledby={`${id}-heading`}>
      <h2 className="panel__heading" id={`${id}-heading`}>
        COMMAND REFERENCE
      </h2>
      <div className="reference__search">
        <label className="visually-hidden" htmlFor={`${id}-search`}>
          Search the commands
        </label>
        <input
          id={`${id}-search`}
          ref={searchRef}
          className="input"
          type="search"
          autoComplete="off"
          spellCheck={false}
          placeholder="Search commands and options"
          value={query}
          onChange={(event) => {
            setQuery(event.target.value);
          }}
        />
      </div>
      <div className="reference__commands" tabIndex={0} role="region" aria-label="Commands">
        {commands === null ? <p className="reference__none">The reference could not be read</p> : null}
        {commands !== null && found.length === 0 ? <p className="reference__none">No command or option matches</p> : null}
        {found.map((command) => (
          // Keyed by the search as well: a command opens when a search finds it and closes when the search is cleared.
          <details key={`${command.name}:${String(searching)}`} className="reference__command" open={searching}>
            <summary className="reference__summary">
              <span className="reference__name">{command.name}</span>
              <span className="reference__about">{command.summary}</span>
            </summary>
            <pre className="reference__usage">{command.usage}</pre>
            {command.options.length === 0 ? null : (
              <dl className="reference__options">
                {command.options.map((option) => (
                  <div key={option.flags.join(" ")} className="reference__option">
                    <dt>
                      <code className="reference__flags">{option.flags.join(", ")}</code>
                      <span className="reference__facts">{optionFacts(option)}</span>
                    </dt>
                    <dd>{option.help}</dd>
                  </div>
                ))}
              </dl>
            )}
          </details>
        ))}
      </div>
    </section>
  );
}

/** The props of {@link ConsoleScreen}. */
export interface ConsoleScreenProps {
  readonly terminal: ConsoleTerminal;
}

/**
 * The Console screen: a terminal with the app's Python environment ready,
 * commands to paste into it, and beside it the command line reference.
 *
 * @remarks The terminal takes the keys while it has the focus; Shift and
 * Escape move the reader from it to the search of the reference.
 */
export function ConsoleScreen({ terminal }: ConsoleScreenProps): ReactElement {
  const status = useStore(terminal.store, (state) => state.status);
  const [commands, setCommands] = useState<readonly ReferenceCommand[] | null>([]);
  const host = useRef<HTMLDivElement>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  const search = useRef<HTMLInputElement>(null);

  useEffect(() => {
    let current = true;
    void loadReference().then((read) => {
      if (current) {
        setCommands(read);
      }
    });
    return () => {
      current = false;
    };
  }, []);

  useEffect(() => {
    if (host.current === null) {
      return undefined;
    }
    return terminal.show(host.current, () => {
      search.current?.focus();
    });
  }, [terminal]);

  // A terminal without a shell takes no keys: the reader is moved back to the top of the screen.
  useEffect(() => {
    if ((status === "unavailable" || status === "failed") && host.current?.contains(document.activeElement) === true) {
      heading.current?.focus();
    }
  }, [status]);

  return (
    <div className="screen screen--stage console">
      <div className="screen__top">
        <div className="screen__title">
          <ScreenHeading headingRef={heading}>Console</ScreenHeading>
          <p className="console__about">
            A terminal with Belljar&apos;s Python ready: <code>belljar</code> and <code>python</code> are the app&apos;s own. Type <code>belljar --help</code>, or paste a command:
          </p>
        </div>
        <Button variant="quiet" onPress={terminal.restart} disabled={status === "idle" || status === "unavailable"}>
          Restart
        </Button>
      </div>
      <BannerSlot>
        <ConsoleBanner status={status} restart={terminal.restart} />
      </BannerSlot>
      <div className="console__body">
        <div className="console__side">
          <div className="console__bar">
            <ul className="console__examples" aria-label="Commands to paste">
              {EXAMPLES.map((command) => (
                <li key={command}>
                  <Button
                    variant="quiet"
                    size="small"
                    label={`Paste ${command}`}
                    disabled={status !== "running"}
                    onPress={() => {
                      terminal.paste(command);
                    }}
                  >
                    {command}
                  </Button>
                </li>
              ))}
            </ul>
            <KeyLegend hints={KEYS} />
          </div>
          <div className="console__terminal" ref={host} role="group" aria-label="Terminal" />
        </div>
        <CommandReference commands={commands} searchRef={search} />
      </div>
    </div>
  );
}
