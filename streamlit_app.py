"""Public hosting entrypoint for Streamlit Community Cloud (``streamlit run streamlit_app.py``)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for p in (ROOT, ROOT / "src"):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

from app.dashboard import main  # noqa: E402

if __name__ == "__main__":
    main()
