"""
Shared pytest setup. Runs before any test module imports the backend:
redirects the document store to a temp dir and puts backend/ on sys.path.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# ingest.py loads the store at import time, so this must happen first.
os.environ["STORE_PATH"] = str(Path(tempfile.mkdtemp()) / "store.json")
os.environ["ANTHROPIC_API_KEY"] = "test-key"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
