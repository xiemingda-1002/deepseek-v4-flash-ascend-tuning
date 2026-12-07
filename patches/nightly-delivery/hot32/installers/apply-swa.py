"""Apply the source patch from the already admitted, sealed experiment kit."""

import json
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    stage = runpy.run_path(str(HERE / "swa/production/install.py"))["stage"]
    blocks = {int(rows): block for rows, block in json.loads((HERE / "blocks.json").read_text()).items()}
    stage(Path(sys.argv[1]), blocks, False)
