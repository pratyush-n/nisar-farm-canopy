"""Run the farm explorer as a website on this computer.

    python3 website.py

Then open http://localhost:8642 (it opens by itself). Press Ctrl+C to stop.
Only this computer can open it, and only the explorer folder is served.
"""
import functools
import http.server
import sys
import webbrowser
from pathlib import Path

PORT = 8642         # keep this fixed: the browser stores your tree list under this address
FOLDER = Path(__file__).resolve().parent / "explorer"


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")       # show new data after a rebuild
        super().end_headers()

    def log_message(self, *args):
        pass


def main():
    address = f"http://localhost:{PORT}"
    try:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), functools.partial(Handler, directory=FOLDER))
    except OSError:
        print(f"Port {PORT} is busy. The website is probably already running: {address}")
        return
    print(f"Farm radar explorer is running: {address}\nPress Ctrl+C to stop.", flush=True)
    if "--no-browser" not in sys.argv:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
