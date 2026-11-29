"""Build a local browser-based Town04 route-review set from a Phase 3 route bank."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from routing.manual_review import build_route_review_site


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the Phase 3 Town04 manual route-review dashboard from an automatic route bank."
    )
    parser.add_argument(
        "--route-bank-root",
        default=None,
        help="Source route-bank root. Defaults to the latest corrected Town04 diagnostic run.",
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "artifacts" / "route_review" / "town04_v1"),
        help="Output root for the browser review app.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    route_bank_root = Path(args.route_bank_root).resolve() if args.route_bank_root else _latest_corrected_route_bank_root()
    review_manifest = build_route_review_site(route_bank_root, Path(args.output))
    print(f"Route-bank source: {route_bank_root}")
    print(f"Dashboard root: {Path(args.output).resolve()}")
    print(f"Total candidates: {review_manifest['total_candidates']}")
    print(f"AUTO_VALID: {review_manifest['auto_valid_count']}")
    print(f"AUTO_INVALID: {review_manifest['auto_invalid_count']}")
    return 0


def _latest_corrected_route_bank_root() -> Path:
    base = ROOT / "artifacts" / "runs" / "phase3_town04_validator_diagnostic_tightened"
    if not base.exists():
        raise RuntimeError(
            "no corrected Town04 diagnostic bank was found; pass --route-bank-root explicitly"
        )
    route_bank_roots = sorted(base.glob("*/route_bank"))
    if not route_bank_roots:
        raise RuntimeError(
            "no route_bank directory was found under the corrected Town04 diagnostic path"
        )
    return route_bank_roots[-1].resolve()


if __name__ == "__main__":
    raise SystemExit(main())
