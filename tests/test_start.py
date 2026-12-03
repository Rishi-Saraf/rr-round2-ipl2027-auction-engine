"""The start file: the live connection of the page must open whatever cookies other local projects have left on localhost."""
import asyncio
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import websockets

ROOT = Path(__file__).resolve().parents[1]


def test_page_connects_with_many_cookies(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(os.environ, SQUAD_RUNS=str(tmp_path), STREAMLIT_SERVER_ADDRESS="localhost", STREAMLIT_SERVER_PORT=str(port), STREAMLIT_SERVER_HEADLESS="true")
    env.pop("WEBSOCKETS_MAX_LINE_LENGTH", None)
    p = subprocess.Popen([sys.executable, "-X", "utf8", str(ROOT / "app" / "start.py")], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2).read()
                break
            except OSError:
                time.sleep(0.5)

        async def opens(n):
            async with websockets.connect(f"ws://127.0.0.1:{port}/_stcore/stream", origin=f"http://localhost:{port}", subprotocols=["streamlit"], additional_headers={"Cookie": "a=" + "x" * n}, open_timeout=20) as ws:
                return ws.subprotocol == "streamlit"
        for n in (100, 12_000, 60_000):  # above about 65,000 bytes the server refuses the page itself as well
            assert asyncio.run(opens(n)), n
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True) if os.name == "nt" else p.kill()
        p.wait()
