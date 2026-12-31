"""Separate persistent tester files from PyInstaller's disposable resources."""
import os
import sys
from pathlib import Path

FROZEN = getattr(sys, 'frozen', False)
ASSETS = Path(sys._MEIPASS) if FROZEN else Path(__file__).resolve().parents[1]
ROOT = Path(os.environ["LOCALAPPDATA"]) / "CardLab" if FROZEN else ASSETS
if FROZEN:
    ROOT.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(ROOT / "config")
    os.environ["MPLCONFIGDIR"] = str(ROOT / "matplotlib")
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["MPLBACKEND"] = "Agg"

