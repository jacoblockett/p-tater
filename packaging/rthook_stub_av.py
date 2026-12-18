"""PyInstaller runtime hook providing a minimal stub for unused PyAV imports."""

from __future__ import annotations

import sys
import types

sys.modules.setdefault("av", types.ModuleType("av"))
