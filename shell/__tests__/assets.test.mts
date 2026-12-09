import assert from "node:assert/strict";
import { join, resolve } from "node:path";
import { test } from "node:test";

import { CONTENT_SECURITY_POLICY, isAppUrl, resolveAsset } from "../main/assets.mjs";

const ROOT = resolve("/opt/app/shell/renderer");

test("the root of the window is its page", () => {
  assert.deepEqual(resolveAsset(ROOT, "belljar://app/"), {
    path: join(ROOT, "index.html"),
    contentType: "text/html; charset=utf-8",
  });
});

test("scripts, styles, fonts and images under the root are served with their types", () => {
  assert.deepEqual(resolveAsset(ROOT, "belljar://app/app.mjs"), {
    path: join(ROOT, "app.mjs"),
    contentType: "text/javascript; charset=utf-8",
  });
  assert.equal(resolveAsset(ROOT, "belljar://app/styles/tokens.css")?.contentType, "text/css; charset=utf-8");
  assert.equal(resolveAsset(ROOT, "belljar://app/fonts/space-grotesk-latin-400-normal.woff2")?.contentType, "font/woff2");
  assert.equal(resolveAsset(ROOT, "belljar://app/generated/guide-images/figure.png")?.contentType, "image/png");
  assert.equal(resolveAsset(ROOT, "belljar://app/generated/guide-images/figure.jpg")?.contentType, "image/jpeg");
});

for (const url of [
  "belljar://app/..%2Fpreload/preload.cjs",
  "belljar://app/styles/..%5C..%5Cmain%5Cindex.mjs",
  "belljar://app//etc/passwd",
  "belljar://other/index.html",
  "file:///opt/app/shell/renderer/index.html",
  "https://example.com/app.mjs",
  "belljar://app/app.mts",
  "belljar://app/tsconfig.json",
  "belljar://app/fonts/space-grotesk-OFL.txt",
  "belljar://app/%00.html",
  "belljar://app/%E0%A4%A.html",
  "not a url",
]) {
  test(`${url} names no file of the window`, () => {
    assert.equal(resolveAsset(ROOT, url), null);
  });
}

test("a path cannot climb out of the root: its dot segments end at the root", () => {
  for (const url of ["belljar://app/../main/index.mjs", "belljar://app/%2e%2e/%2E%2E/main/index.mjs"]) {
    assert.equal(resolveAsset(ROOT, url)?.path, join(ROOT, "main", "index.mjs"));
  }
});

test("only the page of the window counts as the window", () => {
  assert.equal(isAppUrl("belljar://app/"), true);
  assert.equal(isAppUrl("belljar://app/index.html#setup"), true);
  assert.equal(isAppUrl("belljar://elsewhere/"), false);
  assert.equal(isAppUrl("https://app/"), false);
  assert.equal(isAppUrl("about:blank"), false);
  assert.equal(isAppUrl(undefined), false);
});

test("the policy lets the window load its own files and nothing else", () => {
  assert.equal(
    CONTENT_SECURITY_POLICY,
    "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self'; " +
      "base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
  );
  for (const loose of ["unsafe-inline", "unsafe-eval", "http:", "https:", "data:", "*"]) {
    assert.equal(CONTENT_SECURITY_POLICY.includes(loose), false, loose);
  }
});
