import { setNonce } from "get-nonce";

/**
 * Hand the libraries that add a style element to the page the nonce the
 * policy of this page lets one in by. The main process writes it into the
 * page as it serves it; a page served without one adds no styles.
 */
export function setStyleNonce(page: Document): void {
  const nonce = page.querySelector('meta[name="style-nonce"]')?.getAttribute("content") ?? "";
  if (nonce !== "") {
    setNonce(nonce);
  }
}
