"""O-1 Push 通知エンジン CLI エントリポイント（UI 非依存・スケジュール実行対応）。

使用例:
    # ドライラン（Slack 未設定でもプレビュー・履歴保存を確認可能）
    .venv\\Scripts\\python.exe -m src.alerts.cli --mode daily --dry-run

    # 本番 Slack 通知（環境変数 SLACK_WEBHOOK_URL が必要）
    .venv\\Scripts\\python.exe -m src.alerts.cli --mode daily
    .venv\\Scripts\\python.exe -m src.alerts.cli --mode weekly
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from src.alerts.evaluator import evaluate_and_notify
from src.alerts.models import DELIVERY_STATUS_FAILED, MODE_DAILY, VALID_MODES
from src.db.schema import get_default_db_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.alerts.cli",
        description="マーケ数値管理App O-1 アラート検知・通知バッチ（Push 層）",
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="対象 SQLite DB パス（省略時は環境変数 MARKETING_APP_DB_PATH または既定 DB）",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="アラート設定 TOML ファイルパス（省略時は config/alert_rules.toml）",
    )
    parser.add_argument(
        "--reference-date",
        default=None,
        help="評価基準日 YYYY-MM-DD（省略時は DB 内の最新実績日）",
    )
    parser.add_argument(
        "--mode",
        choices=list(VALID_MODES),
        default=MODE_DAILY,
        help="配信モード: daily (Critical即時), weekly (週次まとめ), all (全件)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Slack へ送信せずプレビュー出力のみ行う（認証情報不要）",
    )
    parser.add_argument(
        "--no-persist",
        action="store_true",
        help="alert_history テーブルへの履歴保存をスキップする",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="output_json",
        help="Slack Block Kit ペイロードを JSON 形式で標準出力へ表示する",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    db_path = args.db_path or str(get_default_db_path())

    try:
        result = evaluate_and_notify(
            db_path=db_path,
            reference_date=args.reference_date,
            mode=args.mode,
            dry_run=bool(args.dry_run),
            config_path=args.config,
            persist_history=not bool(args.no_persist),
        )
    except Exception as exc:
        print(f"[ERROR] アラート実行に失敗しました: {exc}", file=sys.stderr)
        return 1

    if not result.reference_date:
        print("[INFO] 評価可能な実績データが DB に登録されていません。")
        return 0

    if args.output_json and result.delivery is not None:
        print(json.dumps(result.delivery.payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"[SUMMARY] 基準日={result.reference_date} | モード={result.mode} | "
            f"対象講座={len(result.evaluated_terms)}件 | "
            f"検知={len(result.all_events)}件 (Critical={result.critical_count}, Warning={result.warning_count}) | "
            f"通知対象={len(result.notifiable_events)}件 | 抑止={len(result.suppressed_events)}件 | "
            f"履歴のみ={len(result.recorded_only_events)}件"
        )
        if result.delivery is not None:
            print(
                f"[DELIVERY] mode={result.delivery.delivery_mode} | "
                f"status={result.delivery.delivery_status} | sent={result.delivery.sent_count}"
            )
            if result.delivery.error_message:
                print(f"[DELIVERY_ERROR] {result.delivery.error_message}", file=sys.stderr)
            if result.delivery.preview_text:
                print("")
                print(result.delivery.preview_text)

    if result.delivery is not None and result.delivery.delivery_status == DELIVERY_STATUS_FAILED:
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
