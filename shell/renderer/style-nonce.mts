import { setNonce } from "get-nonce";

/**
 * The nonce the policy of this page lets a style element in by, which the
 * main process writes into the page as it serves it; empty on a page served
 * without one.
 */
export function styleNonce(page: Document): string {
  return page.querySelector('meta[name="style-nonce"]')?.getAttribute("content") ?? "";
}

/**
 * Hand the libraries that add a style element to the page the nonce the
 * policy of this page lets one in by. A page served without one adds no styles.
 */
export function setStyleNonce(page: Document): void {
  const nonce = styleNonce(page);
  if (nonce !== "") {
    setNonce(nonce);
  }
}
