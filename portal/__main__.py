"""Start the portal:  python -m portal  [--port 8000] [--host 127.0.0.1]"""
import argparse
import os
import socket
import sys
import webbrowser

import uvicorn


def main() -> None:
    p = argparse.ArgumentParser(prog="portal")
    p.add_argument("--host", default="127.0.0.1",
                   help="127.0.0.1 = only this computer (default)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    url = f"http://{'localhost' if a.host in ('127.0.0.1', '0.0.0.0') else a.host}:{a.port}"
    with socket.socket() as s:
        if os.name != "nt":   # like uvicorn: a port left in TIME_WAIT is free
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((a.host, a.port))
        except OSError:
            how = "" if os.name == "nt" else f", atau: kill $(lsof -ti tcp:{a.port})"
            sys.exit(f"\n  Port {a.port} sudah dipakai, mungkin portal lama masih jalan "
                     f"({url}).\n  Hentikan dulu dengan Ctrl+C di terminalnya{how}\n"
                     f"  Atau pakai port lain: --port {a.port + 1}\n")
    print(f"\n  autoclip portal running at {url}\n  (Ctrl+C to stop)\n")
    if not a.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    uvicorn.run("portal.app:app", host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
