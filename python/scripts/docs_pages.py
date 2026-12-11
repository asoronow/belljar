"""Write the generated pages of the documentation site.

mkdocs-gen-files runs this file during every build; nothing it writes is kept
in the repository. It writes one page per public module of the package, the
command line, settings and server references, and the order of the guide.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mkdocs_gen_files

ROOT = Path(__file__).resolve().parents[2]
PACKAGE_SOURCE = ROOT / "python" / "src"
GUIDE = ROOT / "docs" / "guide"
TYPESCRIPT_PAGES = ROOT / "docs" / "reference" / "typescript"

# mkdocs runs this file by its path, which puts neither the package nor the generators
# beside it on the import path.
sys.path[:0] = [str(PACKAGE_SOURCE), str(Path(__file__).parent)]

from belljar_docs import cli, server, settings  # noqa: E402


def write_python_reference() -> None:
    """Write a page for every public module and the navigation that lists them."""
    nav = mkdocs_gen_files.Nav()
    for source in sorted(PACKAGE_SOURCE.rglob("*.py")):
        parts = source.relative_to(PACKAGE_SOURCE).with_suffix("").parts
        page = Path(*parts).with_suffix(".md")
        if parts[-1] == "__init__":
            parts = parts[:-1]
            page = Path(*parts, "index.md")
        if any(part.startswith("_") for part in parts):
            continue
        nav[parts] = page.as_posix()
        dotted = ".".join(parts)
        with mkdocs_gen_files.open(Path("reference", "python", page), "w") as written:
            written.write(f"---\ntitle: {dotted}\n---\n\n::: {dotted}\n")
    with mkdocs_gen_files.open("reference/python/SUMMARY.md", "w") as written:
        written.writelines(nav.build_literate_nav())


def write_guide_order() -> None:
    """Write the navigation of the guide in the order the app shows its pages."""
    lines = []
    for name in json.loads((GUIDE / "contents.json").read_text(encoding="utf-8")):
        heading = (GUIDE / name).read_text(encoding="utf-8").splitlines()[0]
        lines.append(f"- [{heading.removeprefix('# ')}]({name})\n")
    with mkdocs_gen_files.open("guide/SUMMARY.md", "w") as written:
        written.writelines(lines)


def write_page(path: str, markdown: str) -> None:
    """Write one generated page."""
    with mkdocs_gen_files.open(path, "w") as written:
        written.write(markdown)


def require_typescript_pages() -> None:
    """Refuse to build a site that lacks the pages TypeDoc writes before mkdocs runs."""
    if not (TYPESCRIPT_PAGES / "index.md").is_file():
        raise SystemExit(
            f"{TYPESCRIPT_PAGES.relative_to(ROOT)} has no pages: build the site with "
            "`npm run docs`, which runs TypeDoc first."
        )


require_typescript_pages()
write_python_reference()
write_guide_order()
write_page("reference/cli.md", cli.render())
write_page("reference/settings.md", settings.render())
write_page("reference/server.md", server.render())
