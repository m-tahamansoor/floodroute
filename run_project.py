"""Convenience launcher for the FloodStride command line."""

from pathlib import Path
import sys

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "src"))

from floodstride.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
