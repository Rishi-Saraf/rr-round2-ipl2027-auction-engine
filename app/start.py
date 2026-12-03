"""Starts the app with the engine already loaded (start_app.bat runs this).

Streamlit on its own opens the browser first and loads the engine during the first visit. Until then the browser shows only grey bars, which looks like
a page that does not open. Here the engine loads first, and the browser opens after it."""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.environ["RR_ROOT"] = str(ROOT)
# Cookies belong to the host and not to the port, so the browser also sends those of every other project opened on localhost. Above 8 KB the live connection
# is refused (HTTP 431) while the page itself opens, and the browser shows grey bars for ever.
# With this setting the connection accepts as much as the page does (about 65 KB).
os.environ.setdefault("WEBSOCKETS_MAX_LINE_LENGTH", str(1024 * 1024))
for p in (ROOT, ROOT / "lib"):
    sys.path.insert(0, str(p))


def main():
    print("Loading the engine. The browser opens when it is ready. Keep this window open while you use the app.", flush=True)
    t = time.time()
    import run_squad_mode  # noqa: F401
    print(f"Engine loaded in {time.time() - t:.0f} seconds.", flush=True)
    from streamlit.web import cli
    sys.argv = ["streamlit", "run", "app/app.py", *sys.argv[1:]]
    cli.main()


if __name__ == "__main__":
    main()
