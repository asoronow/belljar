/** What is read of an element to tell whether it answers keys itself; a DOM `Element` is one. */
export interface KeyTarget {
  readonly tagName: string;
  /** The value of an attribute of the element, or null when it has none of that name. */
  getAttribute(name: string): string | null;
  readonly parentElement: KeyTarget | null;
}

const TAGS = new Set(["BUTTON", "INPUT", "SELECT", "TEXTAREA", "SUMMARY"]);
const ROLES = new Set(["button", "link", "checkbox", "switch", "radio", "slider", "spinbutton", "tab", "menuitem", "option", "combobox", "textbox"]);

function isKeyTarget(value: unknown): value is KeyTarget {
  return typeof value === "object" && value !== null && "tagName" in value && "getAttribute" in value && typeof value.getAttribute === "function";
}

/**
 * Whether the target of a key event is an interactive control, or inside one:
 * a button, a link, a field, or an element with the role of one. Such a
 * control answers Space and Enter itself, so a shortcut of the screen on those
 * keys is not taken while it has the focus.
 */
export function isInteractive(target: unknown): boolean {
  for (let element = isKeyTarget(target) ? target : null; element !== null; element = element.parentElement) {
    const tag = element.tagName.toUpperCase();
    const role = element.getAttribute("role");
    if (TAGS.has(tag) || (tag === "A" && element.getAttribute("href") !== null) || (role !== null && ROLES.has(role)) || element.getAttribute("contenteditable") === "true") {
      return true;
    }
  }
  return false;
}
