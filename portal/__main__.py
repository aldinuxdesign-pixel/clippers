"""Start the portal:  python -m portal  [--port 8000] [--host 127.0.0.1]"""
import argparse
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
    print(f"\n  autoclip portal running at {url}\n  (Ctrl+C to stop)\n")
    if not a.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    uvicorn.run("portal.app:app", host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
