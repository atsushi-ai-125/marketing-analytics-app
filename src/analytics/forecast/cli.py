"""O-3 バックテスト CLI エントリポイント。

使用例:
    .venv\\Scripts\\python.exe -m src.analytics.forecast.cli
    .venv\\Scripts\\python.exe -m src.analytics.forecast.cli --output private/forecast_backtest_report.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from src.analytics.forecast.backtest import run_backtest
from src.analytics.forecast.report_formatter import (
    backtest_report_to_dict,
    format_backtest_markdown,
)
from src.db.repository import load_forecast_inputs_snapshot
from src.db.schema import get_default_db_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.analytics.forecast.cli",
        description="マーケ数値管理App O-3 着地予測 バックテスト検証 CLI",
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="対象 SQLite DB パス（省略時は MARKETING_APP_DB_PATH または既定 DB）",
    )
    parser.add_argument(
        "--reference-date",
        default=None,
        help="基準日 YYYY-MM-DD（省略時は DB 内の最新実績日）",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Markdown レポート出力先ファイルパス（省略時は標準出力のみ）",
    )
    parser.add_argument(
        "--json-output",
        default=None,
        help="JSON レポート出力先ファイルパス",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="標準出力フォーマット（markdown / json）",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    db_path = Path(args.db_path) if args.db_path else get_default_db_path()

    try:
        ref_date, master_df, apps_df = load_forecast_inputs_snapshot(
            db_path, reference_date=args.reference_date
        )
        if not ref_date:
            print("[INFO] 評価可能な実績データが DB に登録されていません。", file=sys.stderr)
            return 1
        report = run_backtest(master_df=master_df, apps_df=apps_df, reference_date=str(ref_date))
    except Exception as exc:
        print(f"[ERROR] バックテスト実行に失敗しました: {exc}", file=sys.stderr)
        return 1

    md_text = format_backtest_markdown(report)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md_text, encoding="utf-8")

    if args.json_output:
        json_path = Path(args.json_output)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(backtest_report_to_dict(report), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    if args.format == "json":
        print(json.dumps(backtest_report_to_dict(report), ensure_ascii=False, indent=2))
    else:
        print(md_text)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
