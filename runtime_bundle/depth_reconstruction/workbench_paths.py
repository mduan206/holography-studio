"""Default input and output locations for the reconstruction workbench."""

import os
from pathlib import Path


LAB_DATA = Path(os.environ.get("DEPTH_LAB_DATA", "E:/Lab_data")).expanduser()
PROC_DATA = Path(os.environ.get("DEPTH_PROC_DATA", "E:/Proc_data")).expanduser()
