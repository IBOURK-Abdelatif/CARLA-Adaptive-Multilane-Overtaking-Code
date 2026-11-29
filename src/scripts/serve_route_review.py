"""Serve a built route-review site with Python's local HTTP server."""
from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Serve a Phase 3 Town04 route-review dashboard locally."
    )
    parser.add_argument(
        "--review-root",
        default=str(ROOT / "artifacts" / "route_review" / "town04_v1"),
        help="Built route-review root directory.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Local bind host.")
    parser.add_argument("--port", type=int, default=8080, help="Local bind port.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    review_root = Path(args.review_root).resolve()
    if not review_root.exists():
        raise RuntimeError(f"review root does not exist: {review_root}")
    handler = partial(SimpleHTTPRequestHandler, directory=str(review_root))
    server = ThreadingHTTPServer((str(args.host), int(args.port)), handler)
    print(f"Serving route review from: {review_root}")
    print(f"Local URL: http://{args.host}:{int(args.port)}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
