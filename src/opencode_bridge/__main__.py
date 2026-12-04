"""opencode-bridge entrypoint: stdio (local debug) or streamable HTTP (primary)."""

from __future__ import annotations

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(prog="opencode-bridge")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind host (default loopback only)")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    from .server import serve_http, serve_stdio

    if args.transport == "http":
        serve_http(host=args.host, port=args.port)
    else:
        if args.host != "127.0.0.1" or args.port != 8000:
            print("note: --host/--port only apply to --transport http", file=sys.stderr)
        serve_stdio()


if __name__ == "__main__":
    main()
