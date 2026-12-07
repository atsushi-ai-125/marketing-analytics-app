"""画面 2（M-2）セクション B：流入チャネル別アクセス・3 段階 CVR および集計表の描画。"""

from __future__ import annotations

from typing import Callable

import pandas as pd
import streamlit as st

from src.analytics.channel_metrics import DashboardAnalysisResult
from src.analytics.constants import (
    BADGE_GA4,
    GRANULARITY_ROLLING_7D,
    LABEL_MISSING,
    LABEL_NOT_APPLICABLE,
    LABEL_NOT_CALCULABLE,
)
from src.ui.components import (
    fmt_int,
    fmt_jpy,
    fmt_pct,
    render_section_footer,
    render_section_header,
)
from src.ui.page_dashboard.helpers import _format_cpa_cell
from src.ui.page_dashboard.section_b_charts import (
    _render_section_b_cvr_fragment,
    _render_section_b_sessions_fragment,
)


@st.fragment
def _render_channel_daily_expander_fragment(channel_daily_df: pd.DataFrame) -> None:
    """チャネル別日次詳細テーブルを遅延描画するフラグメント。"""
    with st.expander("📋 チャネル別 日次詳細テーブル（GA4）を開く", expanded=False):
        if st.checkbox(
            f"チャネル別 日次詳細テーブル（{len(channel_daily_df):,} 行）を表示する",
            value=False,
            key="dashboard_show_channel_daily_tbl",
        ):
            d_tbl = pd.DataFrame(
                {
                    "日付": channel_daily_df["date"],
                    "流入チャネル": channel_daily_df["channel_group"],
                    "セッション": [
                        LABEL_MISSING if m else fmt_int(v)
                        for v, m in zip(
                            channel_daily_df["sessions"],
                            channel_daily_df["is_ga4_missing"],
                        )
                    ],
                    "フォーム遷移": [
                        LABEL_MISSING if m else fmt_int(v)
                        for v, m in zip(
                            channel_daily_df["form_start"],
                            channel_daily_df["is_ga4_missing"],
                        )
                    ],
                    "GA4本申込": [
                        LABEL_MISSING if m else fmt_int(v)
                        for v, m in zip(
                            channel_daily_df["application_submit"],
                            channel_daily_df["is_ga4_missing"],
                        )
                    ],
                    "①フォーム遷移率": channel_daily_df["form_start_rate"].map(
                        lambda v: fmt_pct(v, 2, LABEL_NOT_CALCULABLE)
                    ),
                    "②申込完了率": channel_daily_df["submit_completion_rate"].map(
                        lambda v: fmt_pct(v, 2, LABEL_NOT_CALCULABLE)
                    ),
                    "③全体CVR": channel_daily_df["channel_cvr"].map(
                        lambda v: fmt_pct(v, 2, LABEL_NOT_CALCULABLE)
                    ),
                }
            )
            st.dataframe(d_tbl, width="stretch", hide_index=True)


def _render_channel_summary_table(channel_summary_df: pd.DataFrame) -> None:
    """流入チャネル別の期間集計表（GA4＋有料チャネルの広告費・主指標 CPA）を描画する。"""
    st.subheader(f"流入チャネル別 期間集計表 {BADGE_GA4}")
    ch_tbl = pd.DataFrame(
        {
            "流入チャネル": channel_summary_df["channel_group"],
            "セッション": channel_summary_df["sessions"].map(fmt_int),
            "フォーム遷移": channel_summary_df["form_start"].map(fmt_int),
            "本申込": channel_summary_df["application_submit"].map(fmt_int),
            "①フォーム遷移率": channel_summary_df["form_start_rate"].map(
                lambda v: fmt_pct(v, 2, LABEL_NOT_CALCULABLE)
            ),
            "②申込完了率": channel_summary_df["submit_completion_rate"].map(
                lambda v: fmt_pct(v, 2, LABEL_NOT_CALCULABLE)
            ),
            "③全体CVR": channel_summary_df["channel_cvr"].map(
                lambda v: fmt_pct(v, 2, LABEL_NOT_CALCULABLE)
            ),
            "広告費": [
                (LABEL_MISSING if pd.isna(c) and s == LABEL_MISSING else fmt_jpy(c))
                if is_p
                else LABEL_NOT_APPLICABLE
                for c, is_p, s in zip(
                    channel_summary_df["cost_jpy"],
                    channel_summary_df["is_paid"],
                    channel_summary_df["cpa_status"],
                )
            ],
            "主指標 CPA": [
                _format_cpa_cell(v, s)
                for v, s in zip(
                    channel_summary_df["cpa_ga4"],
                    channel_summary_df["cpa_status"],
                )
            ],
        }
    )
    st.dataframe(ch_tbl, width="stretch", hide_index=True)


def _render_section_b(
    res: DashboardAnalysisResult,
    course_name: str,
    period_label: str,
    granularity: str,
    on_open_funnel: Callable[[], None] | None = None,
) -> None:
    """セクション B：流入チャネル別アクセス・3 段階 CVR（すべて GA4 計測値）。

    グラフ 1（セッション）とグラフ 2（CVR）を個別の @st.fragment に分離し、
    片方の操作時にもう片方のグラフを再描画しない設計とする。
    """
    render_section_header(
        title=f"3. 流入チャネル別のアクセスと申込率（{course_name}｜{period_label}）",
        badges=[BADGE_GA4],
        box_variant="ga4",
    )

    if res.channel_daily_df.empty:
        st.warning("選択した条件に該当する GA4 データがありません。チャネルまたは期間を見直してください。")
        return

    ch_src_df = (
        res.rolling_channel_daily_df
        if granularity == GRANULARITY_ROLLING_7D and not res.rolling_channel_daily_df.empty
        else res.channel_daily_df
    )
    _render_section_b_sessions_fragment(
        ch_src_df, granularity, res.overall.start_date, res.calendar_gap_dates
    )
    _render_section_b_cvr_fragment(
        ch_src_df, granularity, res.overall.start_date, res.calendar_gap_dates
    )
    if on_open_funnel is not None:
        if st.button(
            "🔍 段階別に詳しく見る（ファネル分析へ）",
            key="dashboard_open_funnel_btn",
            help="選択中の講座・期間・チャネル・粒度のまま、R-1 ファネル分析画面（上下 2 段連動推移・構成比ギャップ・入口ボリューム診断）を開きます。",
        ):
            on_open_funnel()
            st.rerun()

    _render_channel_summary_table(res.channel_summary_df)
    _render_channel_daily_expander_fragment(res.channel_daily_df)

    render_section_footer(
        short_note="本セクションの申込数・CVR はすべて GA4 計測値（申込システム実数より約 9〜14% 少）／ 率は対象窓の合計分子÷合計分母",
        popover_label="❓ 補足・定義",
        popover_md=(
            "- **1. 講座全体の成績との違い**：上の全体成績は申込システム確定実数ベース、ここは GA4 計測値ベースです（チャネル別比較・段階別離脱の特定用）。\n"
            "- **3 段階の定義**：①フォーム遷移率＝`form_start ÷ sessions` ／ ②申込完了率＝`application_submit ÷ form_start` ／ ③全体CVR＝`application_submit ÷ sessions`。\n"
            "- **単純平均の禁止**：期間集計・週次・7 日ローリングはいずれも対象窓の合計同士で除算しています。"
        ),
    )

    with st.expander("📘 CVR 2 系統の定義・使い分けリファレンス", expanded=False):
        st.markdown(
            """
            | 区分 | 指標名 | 計算式 | データ元 | 役割 |
            |---|---|---|---|---|
            | **セクション A** | 全体実申込 CVR `【実測×GA4複合】` | `申込システム実数 ÷ GA4合計セッション` | `applications_daily` ÷ `ga4_daily` | 目標達成・経営判断用の正確な全体効率 |
            | **セクション B** | ① フォーム遷移率 `【GA4計測値】` | `keyEvents_form_start ÷ sessions` | `ga4_daily` | LP〜申込ボタン押下の効率比較 |
            | **セクション B** | ② 申込完了率 `【GA4計測値】` | `keyEvents_application_submit ÷ keyEvents_form_start` | `ga4_daily` | フォーム遷移後の離脱・障害切り分け |
            | **セクション B** | ③ チャネル全体 CVR `【GA4計測値】` | `keyEvents_application_submit ÷ sessions` | `ga4_daily` | チャネル別のトータル効率比較 |

            ※ 期間集計・週次集計・7 日ローリング合算 CVR は日次 CVR の単純平均ではなく、すべて **`対象窓の合計分子 ÷ 対象窓の合計分母`** で算出しています。
            """
        )
