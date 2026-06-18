"""Command-line entry points."""

from __future__ import annotations

import argparse
import sys

from src.evaluation.study_runner import StudyRunner
from src.utils.config import load_config
from src.utils.logging import setup_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tfqp",
        description="TimesFM quantile portfolio engine",
    )
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="Download OHLCV via yfinance")
    p_dl.add_argument("--market", choices=["india", "us"], required=True)

    p_feat = sub.add_parser("features", help="Build feature parquet files")
    p_feat.add_argument("--market", choices=["india", "us"], required=True)

    p_bt = sub.add_parser("backtest", help="Run walk-forward backtest")
    p_bt.add_argument("--market", choices=["india", "us"], required=True)
    p_bt.add_argument("--study", choices=["A", "B", "C"], default=None)

    p_cmp = sub.add_parser("compare", help="Run Study C cross-market comparison")
    p_cmp.add_argument("--studies", default="A,B,C")

    p_cfg = sub.add_parser("config", help="Print merged config")
    p_cfg.add_argument("--market", choices=["india", "us"], default="india")

    args = parser.parse_args(argv)
    setup_logging(args.log_level)

    if args.command == "config":
        import json

        cfg = load_config(args.market)
        print(json.dumps(cfg, indent=2, default=str))
        return 0

    if args.command == "download":
        print(f"[stub] download --market {args.market}")
        print("  → implement scripts/download_{market}_data.py")
        return 0

    if args.command == "features":
        print(f"[stub] features --market {args.market}")
        return 0

    if args.command == "backtest":
        study = args.study or ("B" if args.market == "india" else "A")
        runner = StudyRunner(study)
        result = runner.run()
        print(result)
        return 0

    if args.command == "compare":
        runner = StudyRunner("C")
        print(runner.run())
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
