#!/usr/bin/env python3
"""Run the WiLoR split GPU batch from the repository checkout."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from egowhale.wilor.pipeline.split_wilor_batch import main

if __name__ == '__main__':
    raise SystemExit(main())
