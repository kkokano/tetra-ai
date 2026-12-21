"""テストの間は、会話と覚えたことを一時フォルダに保存する。本人の本物の記録には触らない。"""

import atexit
import tempfile
from pathlib import Path

import tetra_ai.store

_folder = tempfile.TemporaryDirectory()
atexit.register(_folder.cleanup)
tetra_ai.store.DEFAULT_FOLDER = Path(_folder.name) / "tetra"
