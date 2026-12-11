/** What is read of an element to tell whether it answers keys itself; a DOM `Element` is one. */
export interface KeyTarget {
  readonly tagName: string;
  /** The value of an attribute of the element, or null when it has none of that name. */
  getAttribute(name: string): string | null;
  readonly parentElement: KeyTarget | null;
  /** Whether the element matches a CSS selector. */
  matches(selector: string): boolean;
}

const TAGS = new Set(["BUTTON", "INPUT", "SELECT", "TEXTAREA", "SUMMARY"]);
const ROLES = new Set(["button", "link", "checkbox", "switch", "radio", "slider", "spinbutton", "tab", "menuitem", "option", "combobox", "textbox"]);

function isKeyTarget(value: unknown): value is KeyTarget {
  return typeof value === "object" && value !== null && "tagName" in value && "getAttribute" in value && typeof value.getAttribute === "function" && "matches" in value && typeof value.matches === "function";
}

function isControl(element: KeyTarget): boolean {
  const tag = element.tagName.toUpperCase();
  const role = element.getAttribute("role");
  return TAGS.has(tag) || (tag === "A" && element.getAttribute("href") !== null) || (role !== null && ROLES.has(role)) || element.getAttribute("contenteditable") === "true";
}

/**
 * Whether Space belongs to the control a key event came from, and not to a
 * shortcut of the screen.
 *
 * @remarks A control reached with the keyboard shows its focus ring and is
 * pressed by Space itself. One that only kept the focus after a click with the
 * pointer shows no ring, and Space there is the screen's shortcut; a field that
 * takes typing always shows it, so it always keeps Space.
 */
export function keepsSpace(target: unknown): boolean {
  for (let element = isKeyTarget(target) ? target : null; element !== null; element = element.parentElement) {
    if (isControl(element)) {
      return element.matches(":focus-visible");
    }
  }
  return false;
}
