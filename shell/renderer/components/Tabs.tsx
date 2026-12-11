import { Tabs as RadixTabs } from "radix-ui";
import type { ReactElement, ReactNode } from "react";

import "./Tabs.css";

/** One tab of {@link Tabs}: its name and what it shows. */
export interface Tab<Id extends string> {
  readonly id: Id;
  readonly label: string;
  readonly content: ReactNode;
}

/** The props of {@link Tabs}. */
export interface TabsProps<Id extends string> {
  /** What the tabs are of, for a reader that cannot see them. */
  readonly label: string;
  readonly tabs: readonly Tab<Id>[];
  readonly value: Id;
  /** Called with the tab the user goes to. */
  onChange(id: Id): void;
}

/** Several views of one thing, one shown at a time; the arrow keys move between their names. */
export function Tabs<Id extends string>({ label, tabs, value, onChange }: TabsProps<Id>): ReactElement {
  return (
    <RadixTabs.Root
      className="tabs"
      value={value}
      onValueChange={(next) => {
        const chosen = tabs.find((tab) => tab.id === next);
        if (chosen !== undefined) {
          onChange(chosen.id);
        }
      }}
    >
      <RadixTabs.List className="tabs__list" aria-label={label}>
        {tabs.map((tab) => (
          <RadixTabs.Trigger key={tab.id} className="tabs__tab" value={tab.id}>
            {tab.label}
          </RadixTabs.Trigger>
        ))}
      </RadixTabs.List>
      {tabs.map((tab) => (
        <RadixTabs.Content key={tab.id} className="tabs__panel" value={tab.id}>
          {tab.content}
        </RadixTabs.Content>
      ))}
    </RadixTabs.Root>
  );
}
