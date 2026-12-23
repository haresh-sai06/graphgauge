"""Index the sample documents and compare all three systems. Needs Ollama running: python demo.py"""

import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "src"))
os.chdir(root)

from graphgauge.cli import main  # noqa: E402

sys.exit(main(["index", "examples/docs", "--index", ".index/demo"])
         or main(["eval", "examples/cases.yaml", "--index", ".index/demo", "--out", "runs/demo"]))
