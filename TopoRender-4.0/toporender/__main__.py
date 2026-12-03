"""CLI entry point for `python -m toporender`."""

from __future__ import annotations

import sys

from .cli import main

raise SystemExit(main())
