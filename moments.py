#!/usr/bin/env python
"""Compatibility shim: `moments.py` and `from moments import moments_calc`
keep working from a source checkout. The code lives in src/rotmoments."""
import sys
from pathlib import Path

try:
    import rotmoments  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))

from rotmoments import *  # noqa: F401,F403,E402
from rotmoments import __all__  # noqa: F401,E402
from rotmoments.cli import main  # noqa: E402

if __name__ == '__main__':
    main()
