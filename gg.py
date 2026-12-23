"""Run GraphGauge from a clone without installing it: python gg.py --help"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from graphgauge.cli import main  # noqa: E402

sys.exit(main())
