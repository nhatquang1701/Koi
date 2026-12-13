#!/usr/bin/env python3
"""Export a validated Koi-native NNUE container from split corpora."""

from __future__ import annotations

import sys

try:
    from .tune_eval import nnue_main
except ImportError:  # pragma: no cover - script entrypoint
    from tune_eval import nnue_main  # type: ignore[no-redef]


if __name__ == "__main__":
    raise SystemExit(nnue_main(sys.argv[1:]))
