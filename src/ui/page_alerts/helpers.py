"""O-1 Pull 画面（🔔 アラート・通知）向けの整形・設定一覧・遷移ラベル補助。"""

from __future__ import annotations

import json
import os
from typing import Any

import pandas as pd

from src.alerts.models import (
    AlertEvent,
    AlertRulesConfig,
    DELIVERY_MODE_DRY_RUN,
    DELIVERY_MODE_PULL_ONLY,
    DELIVERY_MODE_SLACK,
    DELIVERY_MODE_SUPPRESSED,
    DELIVERY_STATUS_FAILED,
    DELIVERY_STATUS_PREVIEWED,
    DELIVERY_STATUS_RECORDED,
    DELIVERY_STATUS_SENDING,
    DELIVERY_STATUS_SENT,
    DELIVERY_STATUS_SKIPPED,
    MODE_ALL,
    MODE_DAILY,
    MODE_WEEKLY,
    RULE_LABELS,
    RuleEvaluationCoverage,
    SEVERITY_CRITICAL,
    SEVERITY_LABELS,
    TARGET_PAGE_COMPARISON,
    TARGET_PAGE_DASHBOARD,
    TARGET_PAGE_FUNNEL,
    TARGET_PAGE_PROGRESS,
)
from src.alerts.notifier import SLACK_WEBHOOK_ENV_VAR

MODE_UI_LABELS: dict[str, str] = {
    MODE_DAILY: "日次（Critical のみ通知・Warning は履歴記録）",
    MODE_WEEKLY: "週次まとめ（Critical + Warning を 1 通に集約）",
    MODE_ALL: "全件確認（Critical + Warning をすべて対象）",
}

DELIVERY_MODE_LABELS: dict[str, str] = {
    DELIVERY_MODE_SLACK: "Slack 送信",
    DELIVERY_MODE_DRY_RUN: "ドライラン（プレビュー）",
    DELIVERY_MODE_PULL_ONLY: "アプリ内記録のみ",
    DELIVERY_MODE_SUPPRESSED: "クールダウン抑止",
}

DELIVERY_STATUS_LABELS: dict[str, str] = {
    DELIVERY_STATUS_SENDING: "⏳ 送信処理中（要確認）",
    DELIVERY_STATUS_SENT: "✅ 送信済み",
    DELIVERY_STATUS_PREVIEWED: "👁️ プレビュー済み",
    DELIVERY_STATUS_RECORDED: "📝 履歴記録",
    DELIVERY_STATUS_SKIPPED: "⏭️ スキップ",
    DELIVERY_STATUS_FAILED: "❌ 送信失敗",
}

TARGET_PAGE_BUTTON_LABELS: dict[str, str] = {
    TARGET_PAGE_FUNNEL: "🔍 ファネル分析で深掘り",
    TARGET_PAGE_DASHBOARD: "📈 ダッシュボードで深掘り",
    TARGET_PAGE_PROGRESS: "📊 目標進捗一覧で確認",
    TARGET_PAGE_COMPARISON: "🔁 前回募集比較で確認",
}


def has_slack_webhook_configured() -> bool:
    """環境変数 SLACK_WEBHOOK_URL が設定されているかだけを安全に判定する（値自体は返さない）。"""
    return bool((os.getenv(SLACK_WEBHOOK_ENV_VAR) or "").strip())


def format_severity_badge(severity: str) -> str:
    return SEVERITY_LABELS.get(severity, severity)


def format_rule_label(rule_id: str) -> str:
    return RULE_LABELS.get(rule_id, rule_id)


def format_delivery_mode(mode: str) -> str:
    return DELIVERY_MODE_LABELS.get(mode, mode)


def format_delivery_status(status: str) -> str:
    return DELIVERY_STATUS_LABELS.get(status, status)


def get_deep_dive_button_label(target_page: str) -> str:
    return TARGET_PAGE_BUTTON_LABELS.get(target_page, "📈 ダッシュボードで深掘り")


def parse_detail_json(raw: object) -> dict[str, Any]:
    if not raw or not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def build_rules_summary_df(cfg: AlertRulesConfig) -> pd.DataFrame:
    """現在適用中の alert_rules.toml の閾値と根拠を一覧表へ整形する。"""
    rows = [
        {
            "ルール": "②申込完了率（GA4）",
            "Critical（即時）": (
                f"直近{cfg.cvr.completion_rate.critical_window_days}日 vs 前{cfg.cvr.baseline_days}日："
                f"相対 -{cfg.cvr.completion_rate.critical_relative_drop * 100:.0f}% かつ "
                f"-{cfg.cvr.completion_rate.critical_absolute_drop_pt * 100:.1f}pt"
                f"（母数>={cfg.cvr.completion_rate.critical_min_denominator}）"
            ),
            "Warning（週次・注意）": (
                f"直近{cfg.cvr.completion_rate.warning_window_days}日 vs 前{cfg.cvr.baseline_days}日 / 募集累計："
                f"相対 -{cfg.cvr.completion_rate.warning_relative_drop * 100:.0f}% かつ "
                f"-{cfg.cvr.completion_rate.warning_absolute_drop_pt * 100:.1f}pt"
                f"（母数>={cfg.cvr.completion_rate.warning_min_denominator}）"
            ),
        },
        {
            "ルール": "①フォーム遷移率（GA4）",
            "Critical（即時）": (
                f"直近{cfg.cvr.form_start_rate.critical_window_days}日 vs 前{cfg.cvr.baseline_days}日："
                f"相対 -{cfg.cvr.form_start_rate.critical_relative_drop * 100:.0f}% かつ "
                f"-{cfg.cvr.form_start_rate.critical_absolute_drop_pt * 100:.1f}pt"
                f"（母数>={cfg.cvr.form_start_rate.critical_min_denominator}）"
            ),
            "Warning（週次・注意）": (
                f"直近{cfg.cvr.form_start_rate.warning_window_days}日 vs 前{cfg.cvr.baseline_days}日 / 募集累計："
                f"相対 -{cfg.cvr.form_start_rate.warning_relative_drop * 100:.0f}% かつ "
                f"-{cfg.cvr.form_start_rate.warning_absolute_drop_pt * 100:.1f}pt"
                f"（母数>={cfg.cvr.form_start_rate.warning_min_denominator}）"
            ),
        },
        {
            "ルール": "チャネル別 CVR 急落（GA4）",
            "Critical（即時）": "—（全体障害と分離し Warning のみ）",
            "Warning（週次・注意）": (
                (
                    f"申込完了率（直近{cfg.cvr.channel_completion_rate.window_days}日）："
                    f"相対 -{cfg.cvr.channel_completion_rate.relative_drop * 100:.0f}% かつ "
                    f"-{cfg.cvr.channel_completion_rate.absolute_drop_pt * 100:.1f}pt"
                    f"（母数>={cfg.cvr.channel_completion_rate.min_denominator}/基準>={cfg.cvr.channel_completion_rate.baseline_min_denominator}）"
                    if cfg.cvr.channel_completion_rate.enabled
                    else "申込完了率：無効"
                )
                + " ／ "
                + (
                    f"フォーム遷移率（直近{cfg.cvr.channel_form_start_rate.window_days}日）："
                    f"相対 -{cfg.cvr.channel_form_start_rate.relative_drop * 100:.0f}% かつ "
                    f"-{cfg.cvr.channel_form_start_rate.absolute_drop_pt * 100:.1f}pt"
                    f"（母数>={cfg.cvr.channel_form_start_rate.min_denominator}/基準>={cfg.cvr.channel_form_start_rate.baseline_min_denominator}）"
                    if cfg.cvr.channel_form_start_rate.enabled
                    else "フォーム遷移率：無効"
                )
            ),
        },
        {
            "ルール": "目標ペース乖離（参考カーブ）",
            "Critical（即時）": (
                f"R < {cfg.pace.critical_pace_index:.2f}、または 残{cfg.pace.critical_near_deadline_days}日以内かつ "
                f"R < {cfg.pace.critical_near_deadline_pace_index:.2f}"
                f"（経過>={cfg.pace.min_elapsed_days}日 & >={cfg.pace.min_elapsed_ratio * 100:.0f}%）"
            ),
            "Warning（週次・注意）": f"R < {cfg.pace.warning_pace_index:.2f}（Critical 非該当）",
        },
        {
            "ルール": "CPA 高騰・予算超過（広告費÷GA4）",
            "Critical（即時）": (
                f"直近{cfg.cpa.window_days}日 vs 初動{cfg.cpa.spike_exclude_initial_days}日除外後の前{cfg.cpa.baseline_days}日："
                f"+{cfg.cpa.critical_relative_increase * 100:.0f}%以上"
                f"（広告費>=¥{cfg.cpa.critical_min_cost_jpy:,}・直近申込>={cfg.cpa.critical_min_submits}・基準申込>={cfg.cpa.critical_baseline_min_submits}）、"
                f"CV 0浪費（>=¥{cfg.cpa.zero_cv_critical_min_cost_jpy:,}）、"
                f"予算超過（>{cfg.cpa.budget_overrun_critical_ratio * 100:.0f}%）"
            ),
            "Warning（週次・注意）": (
                f"直前比 +{cfg.cpa.warning_relative_increase * 100:.0f}% / 募集累計比 "
                f"+{cfg.cpa.sustained_warning_relative_increase * 100:.0f}%（基準申込>={cfg.cpa.warning_baseline_min_submits}）、"
                f"予算消化先行（+{cfg.cpa.budget_ahead_warning_gap_pt * 100:.0f}pt 以上）"
            ),
        },
    ]
    return pd.DataFrame(rows)


def evaluate_alert_banner(
    reference_date: str,
    evaluated_terms: list[str],
    events: list[AlertEvent],
    coverage: RuleEvaluationCoverage | None = None,
) -> tuple[str, str, str]:
    """冒頭結論サマリー（level, headline, detail）を算出する（判定不能時は安易に緑にしない）。"""
    if not evaluated_terms:
        return (
            "info",
            f"⬜ 基準日 {reference_date} 時点で監視対象の募集中講座がありません",
            "デフォルト設定では募集中の講座のみを監視対象としています（募集終了済み講座は対象外）。",
        )
    crit_cnt = sum(1 for e in events if e.severity == SEVERITY_CRITICAL)
    warn_cnt = len(events) - crit_cnt
    skip_suffix = (
        f"（ほかに母数・データ不足による判定保留 {coverage.skipped_checks} 項目あり）"
        if (coverage is not None and coverage.skipped_checks > 0)
        else ""
    )
    if crit_cnt > 0:
        return (
            "danger",
            f"🔴 即時対応が必要なアラート（Critical）を {crit_cnt} 件検知しています（ほか Warning {warn_cnt} 件）",
            f"監視対象：募集中 {len(evaluated_terms)} 講座（基準日 {reference_date}）{skip_suffix}。下のカードからワンクリックで原因調査画面へ移動できます。",
        )
    if warn_cnt > 0:
        return (
            "warning",
            f"🟡 週次確認・注意レベルのアラート（Warning）を {warn_cnt} 件検知しています（Critical 0 件）",
            f"監視対象：募集中 {len(evaluated_terms)} 講座（基準日 {reference_date}）{skip_suffix}。緊急障害は検知されていませんが、推移の悪化兆候を確認してください。",
        )
    if coverage is not None and coverage.judged_checks == 0:
        return (
            "info",
            f"⬜ 募集中 {len(evaluated_terms)} 講座は判定材料不足のため自動判定を保留しています",
            f"基準日 {reference_date} 時点で、経過日数・母数または実績データの不足により評価可能なルールが 0 件でした（判定保留 {coverage.skipped_checks} 項目）。下の「判定保留の内訳」を確認してください。",
        )
    if coverage is not None and coverage.skipped_checks > 0:
        return (
            "ok",
            f"🟢 判定可能な {coverage.judged_checks} 項目で大きな異常サインは検知されていません（判定保留 {coverage.skipped_checks} 項目）",
            f"基準日 {reference_date} 時点の募集中 {len(evaluated_terms)} 講座。母数・データ不足で未判定の項目があるため、下の「判定保留の内訳」もあわせてご確認ください。",
        )
    return (
        "ok",
        f"🟢 募集中 {len(evaluated_terms)} 講座で大きな異常サインは検知されていません",
        f"基準日 {reference_date} 時点で、評価対象ルール（CVR・目標ペース・CPA）のいずれも閾値内です。",
    )
