"""Where things live. Override with environment variables:
  SPANCALL_REPO  path to a checkout of the spancall repository (needs results/v4_eval)
  RESCORE_DIR    working folder for downloaded data and outputs
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("SPANCALL_REPO", HERE.parent.parent / "spancall")).resolve()
AUDIT = Path(os.environ.get("RESCORE_DIR", HERE / "work")).resolve()
