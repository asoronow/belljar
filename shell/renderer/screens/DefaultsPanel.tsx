import { useEffect, useId, useRef, useState, type ReactElement } from "react";

import type { DefaultsField, FieldValue } from "../../shared/defaults-fields.mjs";
import { Checkbox } from "../components/Checkbox.js";
import { Icon } from "../components/Icon.js";
import { StatusMark } from "../components/StatusMark.js";
import { entryText, isChanged, readEntry, shownFields } from "../defaults-model.mjs";
import type { Mark } from "../setup-model.mjs";
import { useSettings, useSetup } from "../stores/context.js";
import type { Settled } from "../stores/settings-store.mjs";

const SAVED: Mark = { tone: "good", icon: "check", word: "SAVED" };

interface SettingProps {
  readonly field: DefaultsField;
  /** The value the server holds. */
  readonly value: FieldValue;
  /** Whether the user set the field, which its reset undoes. */
  readonly changed: boolean;
  /** Whether this field is the one that was saved last. */
  readonly saved: boolean;
  hold(key: string, value: FieldValue | "default"): Promise<Settled>;
  /** Told the key of the field as a change of it is made, and again once it was saved. */
  onChange(key: string, saved: boolean): void;
}

/** One setting: its field, what was said of the last change to it, and the way back to its default. */
function Setting({ field, value, changed, saved, hold, onChange }: SettingProps): ReactElement {
  /** What was entered and the server does not hold: an entry being typed, or one that was turned down. */
  const [entered, setEntered] = useState<string | boolean | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const typed = useRef(false);
  const resetPressed = useRef(false);
  const row = useRef<HTMLDivElement>(null);
  const id = useId();

  useEffect(() => {
    // The reset that was pressed is gone with the change it undid.
    if (!changed && resetPressed.current) {
      row.current?.querySelector<HTMLElement>("input.input, [role='checkbox']")?.focus();
    }
    resetPressed.current = false;
  }, [changed]);

  function settle(wanted: FieldValue | "default"): void {
    void hold(field.key, wanted).then((settled) => {
      if (settled.kind === "failed") {
        setProblem(settled.problem);
        return;
      }
      setProblem(null);
      setEntered(null);
      onChange(field.key, settled.kind === "saved");
    });
  }

  function commit(): void {
    if (field.kind !== "number" || typeof entered !== "string" || !typed.current) {
      return;
    }
    typed.current = false;
    onChange(field.key, false);
    const entry = readEntry(field, entered);
    if (!entry.ok) {
      setProblem(entry.problem);
      return;
    }
    setEntered(entryText(entry.value));
    setProblem(null);
    settle(entry.value);
  }

  const side = (
    <span className="setting__side">
      <span className="setting__note" id={`${id}-note`} role="status">
        {problem !== null ? <span className="setting__problem">{problem}</span> : saved ? <StatusMark mark={SAVED} variant="bare" /> : null}
      </span>
      {changed ? (
        <button
          type="button"
          className="setting__reset"
          aria-label={`Reset ${field.label}`}
          onClick={() => {
            resetPressed.current = true;
            settle("default");
          }}
        >
          <Icon name="ring" size={12} />
          <span>reset</span>
        </button>
      ) : null}
    </span>
  );

  if (field.kind === "toggle") {
    return (
      <div className="setting setting--toggle" ref={row}>
        <div className="setting__main">
          <Checkbox
            label={field.label}
            describedBy={`${id}-note`}
            checked={typeof entered === "boolean" ? entered : value === true}
            onChange={(checked) => {
              onChange(field.key, false);
              setEntered(checked);
              setProblem(null);
              settle(checked);
            }}
          />
        </div>
        {side}
      </div>
    );
  }
  return (
    <div className="setting" ref={row}>
      <label className="setting__label" htmlFor={id}>
        {field.label}
      </label>
      <span className="field__inline">
        <input
          id={id}
          className="input input--number"
          type="text"
          inputMode={field.whole ? "numeric" : "decimal"}
          autoComplete="off"
          spellCheck={false}
          aria-describedby={`${id}-note`}
          aria-invalid={problem !== null}
          value={typeof entered === "string" ? entered : typeof value === "number" ? entryText(value) : ""}
          onChange={(event) => {
            typed.current = true;
            setEntered(event.target.value);
          }}
          onBlur={commit}
          onKeyDown={(event) => {
            if (event.key === "Enter") {
              commit();
            }
          }}
        />
        {field.unit === null ? null : <span className="field__unit">{field.unit}</span>}
      </span>
      {side}
    </div>
  );
}

/**
 * The settings a user changes from the Setup screen. A change is saved when
 * it is made; what the server refuses is told beside the field it refused.
 * Nothing is drawn for a server that told no settings.
 */
export function DefaultsPanel(): ReactElement | null {
  const read = useSetup((state) => state.settingsRead);
  const defaults = useSettings((state) => state.defaults);
  const hold = useSettings((state) => state.hold);
  /** The saved state is of the last change only. */
  const [saved, setSaved] = useState<string | null>(null);
  const id = useId();

  if (!read || defaults === null) {
    return null;
  }
  return (
    <section className="field-panel defaults" aria-labelledby={id}>
      <h2 className="defaults__heading" id={id}>
        DEFAULTS
      </h2>
      {defaults.problem === null ? null : (
        <p className="defaults__problem">
          <Icon name="alert" size={16} />
          <span>{defaults.problem}</span>
        </p>
      )}
      <div className="defaults__body">
        {shownFields(defaults).map((field) => {
          const value = defaults.values[field.key];
          return value === undefined ? null : (
            <Setting
              key={field.key}
              field={field}
              value={value}
              changed={isChanged(defaults, field.key)}
              saved={saved === field.key}
              hold={hold}
              onChange={(key, wasSaved) => {
                setSaved(wasSaved ? key : null);
              }}
            />
          );
        })}
      </div>
    </section>
  );
}
