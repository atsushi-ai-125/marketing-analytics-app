"""流入チャネル別 CVR（2系統分離）・CPA（主／補助分離）・欠損日両側除外集計パッケージ（M-2）。

docs/metrics_and_policy.md の合意仕様を厳密実装:
- 全体サマリー CVR = 申込システム実数 ÷ GA4合計セッション【実測×GA4複合】（共通日ベースで照合）
- チャネル別 CVR = GA4 3段階（フォーム遷移率・申込完了率・チャネル全体CVR）【GA4計測値】
- 主指標 CPA（Paid Search / Paid Social）= 広告費 ÷ GA4本申込数【実測広告費÷GA4計測】
- 補助指標 CPA（Google広告 / Meta広告 / X広告）= 広告費 ÷ platform_conversions【実測広告費÷媒体計測】
- GA4 計測率（GA4本申込 ÷ 実申込数）は期間累計および週次（共通日ベース）で算出

既存呼び出し元との後方互換のため、公開シンボルおよび共有ヘルパーを本パッケージ直下から再エクスポートする。
"""

from __future__ import annotations

from src.analytics.channel_metrics.channel_series import (
    _rolling_7d_mean,
    _rolling_7d_ratio,
    _week_start_series,
    build_channel_series_by_granularity,
)
from src.analytics.channel_metrics.cpa_series import (
    build_paid_cpa_series_by_granularity,
    build_platform_cpa_series_by_granularity,
)
from src.analytics.channel_metrics.daily_frames import (
    _build_channel_daily_frame,
    _compute_platform_cpa,
)
from src.analytics.channel_metrics.dashboard import analyze_term_dashboard
from src.analytics.channel_metrics.highlights import compute_change_highlights
from src.analytics.channel_metrics.missing_ads import detect_term_missing_ad_days
from src.analytics.channel_metrics.models import (
    ChangeHighlightSummary,
    DashboardAnalysisResult,
    MissingAdContext,
    TermOverallSummary,
    _filter_by_course_term,
    _get_other_term_ranges_for_lp,
    safe_div,
)
from src.analytics.channel_metrics.overall_summary import _compute_weekly_measurement

__all__ = [
    "ChangeHighlightSummary",
    "DashboardAnalysisResult",
    "MissingAdContext",
    "TermOverallSummary",
    "analyze_term_dashboard",
    "build_channel_series_by_granularity",
    "build_paid_cpa_series_by_granularity",
    "build_platform_cpa_series_by_granularity",
    "compute_change_highlights",
    "detect_term_missing_ad_days",
    "safe_div",
]
