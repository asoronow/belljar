"""Print the command line reference the app shows in its console, as JSON.

`npm run reference:cli` writes what this prints to ``shell/cli-reference.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from belljar_docs import commands  # noqa: E402

if __name__ == "__main__":
    print(json.dumps(commands.as_json(), indent=2))
