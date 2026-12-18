"""Frozen executable entry point for P-Tater."""

from __future__ import annotations

import multiprocessing
import os
from pathlib import Path
import sys


def _prepend_override_paths() -> None:
    """Allow lightweight Python source overrides without rebuilding the frozen runtime."""
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent / "app")
    appdata = os.environ.get("APPDATA")
    if appdata:
        candidates.append(Path(appdata) / "P-Tater" / "app_override")
    for cand in reversed(candidates):
        if (cand / "ptater" / "__init__.py").is_file():
            text = str(cand)
            if text not in sys.path:
                sys.path.insert(0, text)


_prepend_override_paths()

from ptater.__main__ import main


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
