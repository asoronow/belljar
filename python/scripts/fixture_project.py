"""Make a small synthetic project for the tests of the window and for trying the window by hand.

The images and the project are those the Python tests make
(``tests.project_synthetic``): no model is run and nothing is downloaded.
What was made is printed as one line of JSON: ``{"images": str, "project":
str | null, "sections": [str]}``.

Usage, from ``python/``:

```
PYTHONPATH=src:. python scripts/fixture_project.py FOLDER --stage aligned
```

A step stands only for the server whose home the project was made for: start
it with ``HOME=FOLDER/home``, or name the ``.belljar`` folder of its home with
``--belljar-home``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tests import project_synthetic


def main() -> None:
    """Read the command line, make the project and print where it is."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("folder", type=Path, help="an empty folder to make the project in")
    parser.add_argument(
        "--stage",
        choices=project_synthetic.STAGES,
        default="created",
        help="how far the work has come: only the images written, the project created of them "
        "(the default), every section estimated, or every section but the last aligned",
    )
    parser.add_argument(
        "--belljar-home",
        type=Path,
        help="the .belljar folder of the server that opens the project; nothing is written "
        "there (default FOLDER/home/.belljar)",
    )
    parser.add_argument("--sections", type=int, default=3, help="number of sections (default 3)")
    parser.add_argument(
        "--planes",
        type=int,
        default=1,
        help="planes of each image; more than one makes every image a stack (default 1)",
    )
    parser.add_argument("--width", type=int, default=64, help="image width in pixels (default 64)")
    parser.add_argument(
        "--height", type=int, default=48, help="image height in pixels (default 48)"
    )
    asked = parser.parse_args()
    made = project_synthetic.make(
        asked.folder,
        asked.stage,
        asked.belljar_home or asked.folder / "home" / ".belljar",
        sections=asked.sections,
        planes=asked.planes,
        width=asked.width,
        height=asked.height,
    )
    print(json.dumps(made))


if __name__ == "__main__":
    main()
