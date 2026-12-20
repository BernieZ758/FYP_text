"""Run the integrated FYP CD-ERC baseline."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from lt_mer.cderc import main

if __name__ == "__main__":
    main()
