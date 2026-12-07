"""画面 4（R-3）前回募集比較の数値フォーマットおよび要因比較表ヘルパー。"""

from __future__ import annotations

import pandas as pd

from src.analytics.constants import LABEL_MISSING, LABEL_NOT_CALCULABLE
from src.analytics.term_comparison import ComparisonSnapshotPair
from src.ui.components import (
    fmt_int,
    fmt_jpy,
    fmt_pct,
    fmt_signed_int,
    fmt_signed_pct_pt,
)


def _fmt_signed_jpy(value: int | None, missing: str = "—") -> str:
    if value is None or pd.isna(value):
        return missing
    v = int(round(float(value)))
    sign = "+" if v > 0 else ("-" if v < 0 else "")
    return f"{sign}¥{abs(v):,}"


def _fmt_signed_pct(value: float | None, digits: int = 1, missing: str = "—") -> str:
    if value is None or pd.isna(value):
        return missing
    v = float(value) * 100.0
    sign = "+" if v > 0 else ""
    return f"{sign}{v:.{digits}f}%"


def _fmt_missing_suffix(missing_days: int) -> str:
    return f" (欠損{missing_days}日)" if missing_days > 0 else ""


def _fmt_snapshot_count(val: int | None, missing_days: int, unit: str = "") -> str:
    if val is None:
        return "未取得（—）"
    return f"{fmt_int(val)}{unit}{_fmt_missing_suffix(missing_days)}"


def _fmt_snapshot_ad_cost(cost: int | None, is_missing: bool, missing_days: int) -> str:
    if is_missing or cost is None:
        return LABEL_MISSING
    return f"{fmt_jpy(cost)}{_fmt_missing_suffix(missing_days)}"


def _fmt_snapshot_budget_util(util: float | None, is_missing: bool, missing_days: int) -> str:
    if is_missing:
        return LABEL_MISSING
    return f"{fmt_pct(util, 1)}{_fmt_missing_suffix(missing_days)}"


def _build_factor_comparison_table(
    pair: ComparisonSnapshotPair,
    cur_label: str,
    prev_label: str,
) -> pd.DataFrame:
    """要因の一次切り分け比較表（実申込・達成率・セッション・全体実申込 CVR・広告費・予算消化率）を生成する。"""
    c = pair.cur
    p = pair.prev

    rows = [
        {
            "指標（区分）": "累積申込数【申込システム実測】",
            cur_label: _fmt_snapshot_count(c.cum_apps, c.apps_missing_days, " 件"),
            prev_label: _fmt_snapshot_count(p.cum_apps, p.apps_missing_days, " 件"),
            "前回差": f"{fmt_signed_int(pair.diff_apps)} 件" if pair.diff_apps is not None else "—",
            "前回比": _fmt_signed_pct(pair.apps_change_rate, 1),
        },
        {
            "指標（区分）": "目標達成率【申込システム実測】",
            cur_label: fmt_pct(c.achievement_rate, 1, "未取得（—）"),
            prev_label: fmt_pct(p.achievement_rate, 1, "未取得（—）"),
            "前回差": fmt_signed_pct_pt(pair.diff_achievement_pt, 1),
            "前回比": "—",
        },
        {
            "指標（区分）": "累積セッション数【GA4計測値】",
            cur_label: _fmt_snapshot_count(c.cum_sessions, c.ga4_missing_days),
            prev_label: _fmt_snapshot_count(p.cum_sessions, p.ga4_missing_days),
            "前回差": fmt_signed_int(pair.diff_sessions) if pair.diff_sessions is not None else "—",
            "前回比": _fmt_signed_pct(pair.sessions_change_rate, 1),
        },
        {
            "指標（区分）": "全体実申込 CVR【実測×GA4複合】",
            cur_label: fmt_pct(c.overall_actual_cvr, 2, LABEL_NOT_CALCULABLE),
            prev_label: fmt_pct(p.overall_actual_cvr, 2, LABEL_NOT_CALCULABLE),
            "前回差": fmt_signed_pct_pt(pair.diff_cvr_pt, 2),
            "前回比": "—",
        },
        {
            "指標（区分）": "累積広告費【広告実測】",
            cur_label: _fmt_snapshot_ad_cost(c.cum_ad_cost, c.ad_cost_is_missing, c.ad_missing_days),
            prev_label: _fmt_snapshot_ad_cost(p.cum_ad_cost, p.ad_cost_is_missing, p.ad_missing_days),
            "前回差": _fmt_signed_jpy(pair.diff_ad_cost),
            "前回比": _fmt_signed_pct(pair.ad_cost_change_rate, 1),
        },
        {
            "指標（区分）": "広告予算消化率【広告実測】",
            cur_label: _fmt_snapshot_budget_util(c.budget_utilization, c.ad_cost_is_missing, c.ad_missing_days),
            prev_label: _fmt_snapshot_budget_util(p.budget_utilization, p.ad_cost_is_missing, p.ad_missing_days),
            "前回差": fmt_signed_pct_pt(pair.diff_budget_util_pt, 1),
            "前回比": "—",
        },
    ]
    return pd.DataFrame(rows)
