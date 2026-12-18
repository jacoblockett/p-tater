"""Frozen executable entry point for P-Tater."""

from __future__ import annotations

import multiprocessing
import sys

from ptater.__main__ import main


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
