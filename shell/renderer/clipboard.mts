/**
 * Put a text on the clipboard of the system.
 *
 * @remarks Called from the handler of a click or a key: a page may copy only
 * while the user acts on it.
 * @returns Whether the clipboard took it.
 */
export function copyText(text: string): boolean {
  // The window is granted no permission, the one `navigator.clipboard` asks for
  // among them, so the text is given to a copy the page starts itself.
  function give(event: ClipboardEvent): void {
    event.clipboardData?.setData("text/plain", text);
    event.preventDefault();
  }
  document.addEventListener("copy", give);
  try {
    return document.execCommand("copy");
  } finally {
    document.removeEventListener("copy", give);
  }
}
