"""Allow `python -m pii_mask` execution."""

import sys

from pii_mask.cli import main

if __name__ == "__main__":
    sys.exit(main())
