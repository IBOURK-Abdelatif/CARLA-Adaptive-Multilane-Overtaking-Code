"""Finalize the reviewed Town04 route bank from manual review exports."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from routing.manual_review import finalize_reviewed_route_bank


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Finalize a manually reviewed Town04 route bank."
    )
    parser.add_argument(
        "--route-bank-root",
        required=True,
        help="Automatic Phase 3 route-bank root used as the technical source.",
    )
    parser.add_argument(
        "--reviews",
        required=True,
        help="Manual review JSON exported from the dashboard.",
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "artifacts" / "route_bank" / "town04_reviewed_v1"),
        help="Output root for the finalized reviewed route bank.",
    )
    parser.add_argument(
        "--minimum-holdout-routes",
        type=int,
        default=3,
        help="Minimum holdout routes to preserve when rebuilding usage splits.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = finalize_reviewed_route_bank(
        route_bank_root=Path(args.route_bank_root),
        reviews_path=Path(args.reviews),
        output_root=Path(args.output),
        minimum_holdout_routes=int(args.minimum_holdout_routes),
    )
    print(f"Output route-bank root: {Path(args.output).resolve()}")
    print(f"Reviewed route count: {manifest['reviewed_route_count']}")
    print(f"Difficulty counts: {manifest['difficulty_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
