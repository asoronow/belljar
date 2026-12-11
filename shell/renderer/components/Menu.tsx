import { DropdownMenu } from "radix-ui";
import { useRef, type ReactElement } from "react";

import { Icon } from "./Icon.js";
import "./Button.css";
import "./Menu.css";

/** One action of a {@link Menu}. */
export interface MenuItem {
  readonly label: string;
  /** True for an action that removes something. */
  readonly danger?: boolean;
  /** Called once the menu has closed and its button has the focus again. */
  onSelect(): void;
}

/** The props of {@link Menu}. */
export interface MenuProps {
  /** The name of the button that opens the menu, which shows no words. */
  readonly label: string;
  readonly items: readonly MenuItem[];
}

/**
 * The lesser actions of a row or a screen, behind one quiet button.
 *
 * @remarks An action runs only after the menu has closed, so that a dialog
 * it opens finds the focus on the button and hands it back there.
 */
export function Menu({ label, items }: MenuProps): ReactElement {
  const chosen = useRef<MenuItem | null>(null);
  return (
    <DropdownMenu.Root>
      <DropdownMenu.Trigger className="button button--quiet menu__button" aria-label={label}>
        <Icon name="more" size={16} />
      </DropdownMenu.Trigger>
      <DropdownMenu.Portal>
        <DropdownMenu.Content
          className="menu"
          align="end"
          sideOffset={6}
          onCloseAutoFocus={() => {
            const item = chosen.current;
            chosen.current = null;
            item?.onSelect();
          }}
        >
          {items.map((item) => (
            <DropdownMenu.Item
              key={item.label}
              className="menu__item"
              {...(item.danger === true ? { "data-danger": "" } : {})}
              onSelect={() => {
                chosen.current = item;
              }}
            >
              {item.label}
            </DropdownMenu.Item>
          ))}
        </DropdownMenu.Content>
      </DropdownMenu.Portal>
    </DropdownMenu.Root>
  );
}
