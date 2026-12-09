import assert from "node:assert/strict";
import { mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import { pathToFileURL } from "node:url";

import { buildGuide } from "../tools/generate.mjs";
import { anchorOf, brokenLinks, moduleOf, renderPage, treeOf, unsafeParts } from "../tools/guide.mjs";
import { guideTarget, nodesOf, pageModule, parsePages, settledHash, type GuideNode } from "../renderer/guide-model.mjs";

const ROOT = join(import.meta.dirname, "..", "..");
const GUIDE = join(ROOT, "docs", "guide");
const GENERATED = join(ROOT, "shell", "renderer", "generated");
const CONTEXT = { files: ["one.md", "two.md"], images: ["figure.png"] };

const scratch: string[] = [];
after(async () => {
  for (const directory of scratch) {
    await rm(directory, { recursive: true, force: true });
  }
});

function page(body: string, file = "one.md"): ReturnType<typeof renderPage> {
  return renderPage({ file, markdown: `# Title\n\n${body}\n` }, CONTEXT);
}

function elements(nodes: readonly GuideNode[]): Exclude<GuideNode, string>[] {
  return nodes.flatMap((node) => (typeof node === "string" ? [] : [node, ...elements(node[2])]));
}

function tags(nodes: readonly GuideNode[]): string[] {
  return elements(nodes).map(([tag]) => tag);
}

function textOf(nodes: readonly GuideNode[]): string {
  return nodes.map((node) => (typeof node === "string" ? node : textOf(node[2]))).join("");
}

test("the title of a page is taken out of it, and its sections get anchors", () => {
  const rendered = page("## The first part\n\ntext\n\n## The first part\n\n### `code` & more");

  assert.equal(rendered.slug, "one");
  assert.equal(rendered.title, "Title");
  assert.deepEqual(
    rendered.headings.map((heading) => heading.anchor),
    ["the-first-part", "the-first-part-2", "code-more"],
  );
  assert.equal(tags(rendered.nodes).includes("h1"), false);
  const [first] = elements(rendered.nodes).filter(([tag]) => tag === "h2");
  assert.deepEqual(first?.[1], { id: "guide-the-first-part" });
  const anchor = elements(rendered.nodes).find(([tag, attributes]) => tag === "a" && attributes["class"] === "guide-anchor");
  assert.deepEqual(anchor?.[1], { class: "guide-anchor", href: "#guide/one/the-first-part", "aria-label": "Link to The first part" });
});

test("the title of a page is its text, without the marks of its Markdown", () => {
  const titled = (heading: string): string => renderPage({ file: "one.md", markdown: `# ${heading}\n` }, CONTEXT).title;

  assert.equal(titled("The *sample* dataset"), "The sample dataset");
  assert.equal(titled("Using `belljar` & more"), "Using belljar & more");
  assert.equal(titled("[Setup](two.md) again"), "Setup again");
  assert.equal(titled("A <b>bold</b> claim"), "A <b>bold</b> claim");
  assert.throws(() => titled("![](images/figure.png)"), /title with no text/);
});

test("a hash that names no page is replaced by the hash of the page shown", () => {
  const pages = [
    { slug: "one", title: "One" },
    { slug: "two", title: "Two" },
  ];
  const settle = (hash: string): string | null => {
    const target = guideTarget(hash, pages);
    assert.ok(target !== null);
    return settledHash(hash, target);
  };

  assert.equal(settle("#guide"), "#guide/one");
  assert.equal(settle("#guide/gone"), "#guide/one");
  assert.equal(settle("#guide/gone/a-part"), "#guide/one");
  assert.equal(settle("#guide/two/A%20Part"), "#guide/two");
  assert.equal(settle("#guide/two/a/b"), "#guide/two");
  assert.equal(settle("#guide/two"), null);
  assert.equal(settle("#guide/two/a-part"), null);
});

test("a page without a title, or with two, is refused", () => {
  assert.throws(() => renderPage({ file: "one.md", markdown: "text\n" }, CONTEXT), /does not begin with its title/);
  assert.throws(() => page("# Another"), /second title/);
  assert.throws(() => renderPage({ file: "One Page.md", markdown: "# T\n" }, CONTEXT), /no name for a page/);
});

test("a link to a page of the guide leads there, with or without a heading", () => {
  const rendered = page("[two](two.md) [part](two.md#a-part) [here](#below)\n\n## Below");
  const links = elements(rendered.nodes)
    .filter(([tag, attributes]) => tag === "a" && attributes["class"] === undefined)
    .map(([, attributes]) => attributes["href"]);

  assert.deepEqual(links, ["#guide/two", "#guide/two/a-part", "#guide/one/below"]);
  assert.deepEqual(rendered.links, [
    { slug: "two", anchor: null },
    { slug: "two", anchor: "a-part" },
    { slug: "one", anchor: "below" },
  ]);
});

test("a link to a page the guide does not have stops the build", () => {
  assert.throws(() => page("[gone](three.md)"), /three\.md, which is no page/);
  assert.throws(() => page("[odd](../README.md)"), /not written as a page/);
});

test("a link to a heading a page does not have is reported", () => {
  const one = page("[part](two.md#missing) [part](two.md#there)");
  const two = page("## There", "two.md");

  assert.deepEqual(brokenLinks([one, two]), ["one links to two#missing, and two has no such heading"]);
  assert.deepEqual(brokenLinks([one]).length, 2);
});

test("a link that leaves the guide is shown as text with its address", () => {
  const rendered = page("See [the site](https://example.com/a?b=1&c=2) and <https://example.org/>.");

  assert.equal(tags(rendered.nodes).includes("a"), false);
  assert.equal(textOf(rendered.nodes), "See the site (https://example.com/a?b=1&c=2) and https://example.org/.\n");
});

for (const [name, markdown] of [
  ["a script element", "<script>alert(1)</script>"],
  ["a script in a paragraph", "text <script src=\"https://example.com/x.js\"></script> text"],
  ["an image with a handler", "<img src=x onerror=\"alert(1)\">"],
  ["a frame", "<iframe src=\"https://example.com\"></iframe>"],
  ["a style element", "<style>body { display: none }</style>"],
  ["a link written as HTML", "<a href=\"https://example.com\" onclick=\"go()\">out</a>"],
  ["a script address", "[press](javascript:alert(1))"],
  ["a data address", "[press](data:text/html;base64,PHNjcmlwdD4=)"],
  ["a file address", "[open](file:///etc/passwd)"],
  ["a quote that breaks out of an attribute", "[x](two.md\"onmouseover=\"alert(1))"],
] as const) {
  test(`${name} in a page becomes text and no element`, () => {
    const rendered = page(markdown);
    const made = tags(rendered.nodes);

    for (const tag of ["script", "img", "iframe", "style", "a"]) {
      assert.equal(made.includes(tag), false, `${tag} was made`);
    }
    for (const [, attributes] of elements(rendered.nodes)) {
      assert.deepEqual(Object.keys(attributes).filter((attribute) => attribute.startsWith("on")), []);
    }
    assert.deepEqual(unsafeParts(rendered.html), []);
  });
}

test("an image comes from the images of the guide, or is replaced by its description", () => {
  const rendered = page(
    "![a figure](images/figure.png) ![gone](images/missing.png) ![far](https://example.com/a.png) ![up](../../secret.png) ![data](data:image/png;base64,AAAA)",
  );
  const images = elements(rendered.nodes).filter(([tag]) => tag === "img");

  assert.deepEqual(
    images.map(([, attributes]) => attributes),
    [{ src: "generated/guide-images/figure.png", alt: "a figure" }],
  );
  assert.deepEqual(rendered.images, ["figure.png"]);
  assert.equal(textOf(rendered.nodes).trim(), "gone far up data");
});

test("a table, a list and a block of code keep their shape and carry no style", () => {
  const rendered = page("| A | B |\n| :-- | --: |\n| 1 | 2 |\n\n1. one\n2. two\n\n```python\nif a < b:\n    pass\n```");

  for (const tag of ["table", "thead", "tbody", "tr", "th", "td", "ol", "li", "pre", "code"]) {
    assert.ok(tags(rendered.nodes).includes(tag), tag);
  }
  assert.equal(rendered.html.includes("style="), false);
  const code = elements(rendered.nodes).find(([tag]) => tag === "pre");
  assert.equal(code === undefined ? "" : textOf(code[2]), "if a < b:\n    pass\n");
});

for (const [html, problem] of [
  ["<script>x</script>", "<script>"],
  ["<p onclick=\"x\">a</p>", "onclick"],
  ["<p style=\"color: red\">a</p>", "style"],
  ["<a href=\"https://example.com\">a</a>", "href"],
  ["<a href=\"//example.com\">a</a>", "href"],
  ["<a href=\"javascript:alert(1)\">a</a>", "href"],
  ["<a href=\"#projects\">a</a>", "href"],
  ["<img src=\"https://example.com/a.png\" alt=\"\">", "src"],
  ["<img src=\"generated/guide-images/../../index.html\" alt=\"\">", "src"],
  ["<img src=\"generated/guide-images/a.svg\" alt=\"\">", "src"],
  ["<h2 id=\"main\">a</h2>", "id"],
  ["<span class=\"button button--primary\">a</span>", "class"],
  ["<p>a < b</p>", "angle bracket"],
  ["<p title='x'>a</p>", "angle bracket"],
  ["<svg><p>a</p></svg>", "<svg>"],
  ["<form><input></form>", "<form>"],
] as const) {
  test(`${html} is not a fragment the window is given`, () => {
    const problems = unsafeParts(html);

    assert.ok(problems.some((found) => found.includes(problem)), problems.join(", "));
    assert.throws(() => treeOf(html));
  });
}

test("a fragment becomes the tree of its elements and text", () => {
  assert.deepEqual(treeOf("<p>a &lt;b&gt; &amp; <strong>c</strong></p>\n<hr>\n"), [
    ["p", {}, ["a <b> & ", ["strong", {}, ["c"]]]],
    "\n",
    ["hr", {}, []],
    "\n",
  ]);
  assert.throws(() => treeOf("<p><em>a</p></em>"), /not open/);
  assert.throws(() => treeOf("<p>a"), /never closed/);
});

for (const [name, nodes] of [
  ["an element that is no part of a page", [["script", {}, ["alert(1)"]]]],
  ["a link out of the guide", [["a", { href: "https://example.com" }, ["out"]]]],
  ["a handler", [["p", { onclick: "go()" }, []]]],
  ["an image from elsewhere", [["img", { src: "https://example.com/a.png", alt: "" }, []]]],
  ["an element nested in a good one", [["p", {}, [["iframe", {}, []]]]]],
  ["an attribute that is not text", [["p", { class: 1 }, []]]],
  ["an element that is not a triple", [["p", {}]]],
  ["a name every object has", [["constructor", {}, []]]],
] as const) {
  test(`the window refuses a page that holds ${name}`, () => {
    assert.equal(nodesOf({ nodes }), null);
  });
}

test("the window accepts the tree of a page", () => {
  const rendered = page("text [two](two.md)\n\n## Part\n\n![a figure](images/figure.png)");

  assert.deepEqual(nodesOf({ nodes: rendered.nodes }), rendered.nodes);
  assert.equal(nodesOf({}), null);
  assert.equal(nodesOf(null), null);
});

test("a module of the window is one export, safe inside a script", async () => {
  const directory = await mkdtemp(join(tmpdir(), "belljar-guide-"));
  scratch.push(directory);
  const value = ["</script>", `a${String.fromCharCode(0x2028)}b${String.fromCharCode(0x2029)}c`, { "quoted\"": "back\\slash" }];
  const source = moduleOf("value", value);
  await writeFile(join(directory, "value.mjs"), source);
  const module: unknown = await import(pathToFileURL(join(directory, "value.mjs")).href);

  assert.equal(source.includes("</script>"), false);
  assert.equal(source.includes(String.fromCharCode(0x2028)), false);
  assert.equal(source.includes(String.fromCharCode(0x2029)), false);
  assert.ok(source.includes("a\\u2028b\\u2029c"));
  assert.ok(typeof module === "object" && module !== null && "value" in module);
  assert.deepEqual(module.value, value);
});

test("an anchor is made of the letters and digits of a heading", () => {
  assert.equal(anchorOf("1. Detect the cells"), "1-detect-the-cells");
  assert.equal(anchorOf("  Naming & ordering — your images  "), "naming-ordering-your-images");
  assert.equal(anchorOf("???"), "section");
});

test("the address of the window names a page of the guide and a heading in it", () => {
  const pages = [
    { slug: "one", title: "One" },
    { slug: "two", title: "Two" },
  ];

  assert.deepEqual(guideTarget("#guide", pages), { page: pages[0], anchor: null });
  assert.deepEqual(guideTarget("#guide/two", pages), { page: pages[1], anchor: null });
  assert.deepEqual(guideTarget("#guide/two/a-part", pages), { page: pages[1], anchor: "a-part" });
  assert.deepEqual(guideTarget("#guide/gone/a-part", pages), { page: pages[0], anchor: null });
  assert.deepEqual(guideTarget("#guide/two/A%20Part", pages), { page: pages[1], anchor: null });
  assert.deepEqual(guideTarget("#guide/../app", pages), { page: pages[0], anchor: null });
  assert.equal(guideTarget("#guide", []), null);
  assert.equal(pageModule({ slug: "two", title: "Two" }), "./generated/guide/two.mjs");
  assert.equal(parsePages([{ slug: "../app", title: "x" }]), null);
  assert.equal(parsePages("pages"), null);
  assert.deepEqual(parsePages(pages), pages);
});

test("every page of the contents exists and renders, and no page is left out of them", async () => {
  const contents: unknown = JSON.parse(await readFile(join(GUIDE, "contents.json"), "utf8"));
  assert.ok(Array.isArray(contents) && contents.length > 0);
  const guide = await buildGuide(GUIDE);

  assert.deepEqual(
    guide.pages.map((rendered) => `${rendered.slug}.md`),
    contents,
  );
  assert.deepEqual((await readdir(GUIDE)).filter((file) => file.endsWith(".md")).sort(), [...contents].sort());
  for (const rendered of guide.pages) {
    assert.ok(rendered.title.length > 0, rendered.slug);
    assert.ok(textOf(rendered.nodes).trim().length > 0, `${rendered.slug} is empty`);
    assert.deepEqual(unsafeParts(rendered.html), [], rendered.slug);
  }
});

test("every link between the pages of the guide resolves", async () => {
  const guide = await buildGuide(GUIDE);
  const links = guide.pages.flatMap((rendered) => rendered.links);

  assert.ok(links.length > 0);
  assert.deepEqual(brokenLinks(guide.pages), []);
  for (const rendered of guide.pages) {
    for (const [tag, attributes] of elements(rendered.nodes)) {
      if (tag !== "a") {
        continue;
      }
      const target = guideTarget(attributes["href"] ?? "", guide.pages);
      const [, slug, anchor] = (attributes["href"] ?? "").slice(1).split("/");
      assert.equal(target?.page.slug, slug, `${attributes["href"] ?? ""} in ${rendered.slug}`);
      assert.equal(target?.anchor ?? undefined, anchor);
      if (anchor !== undefined) {
        assert.ok(target?.page !== undefined && guide.pages.find((candidate) => candidate.slug === slug)?.headings.some((heading) => heading.anchor === anchor));
      }
    }
  }
});

test("a guide whose contents and pages disagree is not built", async () => {
  const directory = await mkdtemp(join(tmpdir(), "belljar-guide-"));
  scratch.push(directory);
  await writeFile(join(directory, "one.md"), "# One\n\n[two](two.md#gone)\n");
  await writeFile(join(directory, "two.md"), "# Two\n");

  await writeFile(join(directory, "contents.json"), JSON.stringify(["one.md"]));
  await assert.rejects(buildGuide(directory), /two\.md is not in contents\.json/);
  await writeFile(join(directory, "contents.json"), JSON.stringify(["one.md", "two.md", "three.md"]));
  await assert.rejects(buildGuide(directory), /three\.md, which is not in/);
  await writeFile(join(directory, "contents.json"), JSON.stringify(["one.md", "two.md"]));
  await assert.rejects(buildGuide(directory), /two has no such heading/);
});

test("what the window loads of the guide names nothing on a network", async () => {
  const contents: unknown = await import(pathToFileURL(join(GENERATED, "guide-contents.mjs")).href);
  const pages = parsePages(typeof contents === "object" && contents !== null && "pages" in contents ? contents.pages : null);
  assert.ok(pages !== null && pages.length > 0);
  const built = await buildGuide(GUIDE);
  assert.deepEqual(pages, built.pages.map(({ slug, title }) => ({ slug, title })));

  for (const [index, listed] of pages.entries()) {
    const file = join(GENERATED, "guide", `${listed.slug}.mjs`);
    const source = await readFile(file, "utf8");
    assert.equal(/\bimport\b|\bfetch\b|\brequire\b/.test(source.split("\n")[0] ?? ""), false);
    const nodes = nodesOf(await import(pathToFileURL(file).href));
    assert.ok(nodes !== null, `${listed.slug} is not a page the window accepts`);
    assert.deepEqual(nodes, built.pages[index]?.nodes, `${listed.slug} is not what its Markdown renders to`);
    for (const [tag, attributes] of elements(nodes)) {
      assert.equal(["script", "link", "iframe", "object", "embed", "form", "style"].includes(tag), false);
      for (const [name, value] of Object.entries(attributes)) {
        assert.equal(/^[a-z][a-z0-9+.-]*:|^\/\//i.test(value), false, `${name}="${value}" in ${listed.slug}`);
      }
      if (tag === "a") {
        assert.match(attributes["href"] ?? "", /^#guide\//);
      }
    }
  }
  assert.deepEqual((await readdir(join(GENERATED, "guide"))).sort(), pages.map((listed) => `${listed.slug}.mjs`).sort());
});
