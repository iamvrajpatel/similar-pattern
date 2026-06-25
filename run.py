from __future__ import annotations

import os
import sys
from pathlib import Path

import uvicorn


def main() -> None:
    project_root = Path(__file__).resolve().parent
    src_path = project_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/pattern-find-matplotlib")
    os.environ.setdefault("PATTERN_FIND_SETTINGS", str(project_root / "settings.local.yaml"))

    host = os.getenv("PATTERN_FIND_HOST", "0.0.0.0")
    port = int(os.getenv("PATTERN_FIND_PORT", "8000"))
    reload = os.getenv("PATTERN_FIND_RELOAD", "true").lower() in {"1", "true", "yes", "on"}

    uvicorn.run(
        "pattern_find.main:create_app",
        factory=True,
        host=host,
        port=port,
        reload=reload,
    )


if __name__ == "__main__":
    main()
