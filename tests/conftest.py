import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["RR_ROOT"] = str(ROOT)
for p in (ROOT, ROOT / "lib", ROOT / "s5_prices" / "code"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
