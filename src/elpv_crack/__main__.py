"""`python -m elpv_crack cell.png --type mono` = the `crack-detect` command."""
import sys

from .cli import main

sys.exit(main())
