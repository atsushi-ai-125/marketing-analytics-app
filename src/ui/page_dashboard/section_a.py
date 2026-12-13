"""画面 2（M-2）セクション A：講座全体サマリー（申込システム実数ベース）の描画。"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.analytics.channel_metrics import DashboardAnalysisResult
from src.analytics.constants import (
    BADGE_ACTUAL,
    BADGE_ACTUAL_X_GA4,
    BADGE_AD_ACTUAL,
    BADGE_GA4,
    BADGE_MEASUREMENT_RATE,
    LABEL_MISSING,
    LABEL_NOT_CALCULABLE,
)
from src.ui.components import (
    fmt_int,
    fmt_jpy,
    fmt_pct,
    render_section_footer,
    render_section_header,
)


def _render_section_a_alerts(
    res: DashboardAnalysisResult,
    period_label: str,
    rec_start: str,
    rec_end: str,
) -> None:
    """募集期間外・他募集回重複除外・全ソース欠落日の注意／警告バナーを描画する。"""
    if res.overall.includes_out_of_period:
        extra_msg = (
            f"（同一 LP の他募集回に属する {res.overall.excluded_other_term_ga4_days} 日分は混入防止のため自動除外済み）"
            if res.overall.excluded_other_term_ga4_days > 0
            else ""
        )
        st.warning(
            f"選択期間（{period_label}）に**募集期間外（{rec_start}〜{rec_end} の外）**が含まれています。"
            f"募集期間外は申込フォーム閉鎖中のため、CVR が低く表示されます。{extra_msg}"
        )
    elif res.overall.excluded_other_term_ga4_days > 0:
        st.info(
            f"ℹ️ 同一 LP を共有する他募集回と期間が重複する **{res.overall.excluded_other_term_ga4_days} 日分** の "
            "GA4 流入データは、二重計上防止のため当募集回の集計から自動除外しています（データ未着ではありません）。"
        )
    if res.overall.full_data_gap_dates:
        gap_preview = ", ".join(res.overall.full_data_gap_dates[:5])
        gap_more = (
            f" ほか {len(res.overall.full_data_gap_dates) - 5} 日"
            if len(res.overall.full_data_gap_dates) > 5
            else ""
        )
        st.warning(
            f"⚠️ 選択期間内に**申込・GA4・広告の全データが欠落している日**が "
            f"**{len(res.overall.full_data_gap_dates)} 日** あります（`{gap_preview}`{gap_more}）。"
            "0 補完は行わず、グラフ上は欠損・空白として表示しています。"
        )


def _build_section_a_notes(res: DashboardAnalysisResult) -> list[str]:
    """セクション A フッター用の定義・欠損・対象日ズレ注記リストを組み立てる。"""
    notes_a: list[str] = [
        "定義：全体実申込 CVR ＝ 実申込数 ÷ 合計セッション ／ GA4 計測率 ＝ GA4 本申込数 ÷ 実申込数"
    ]
    if res.overall.actual_applications is None:
        notes_a.append("⚠️ 選択期間の申込実績 CSV が未登録のため、実申込数・全体実申込 CVR・GA4 計測率は算出していません。")
    elif res.overall.date_mismatch_days > 0:
        if res.overall.includes_out_of_period:
            notes_a.append(
                f"⚠️ GA4 と申込の対象日ズレ（{res.overall.date_mismatch_days} 日）を除外し、"
                f"全体実申込 CVR は募集期間外セッションも含む整合集合、GA4 計測率は共通 {res.overall.common_days} 日分で算出しています。"
            )
        else:
            notes_a.append(
                f"⚠️ GA4 と申込実績で対象日が一致しない日が {res.overall.date_mismatch_days} 日あるため、"
                f"全体実申込 CVR・GA4 計測率は両データ共通 {res.overall.common_days} 日分で算出しています。"
            )
    elif res.overall.includes_out_of_period:
        notes_a.append(
            "ℹ️ 募集期間外を含む選択のため、全体実申込 CVR の分母には期間外セッション（申込 0 件前提）も含んでいます（GA4 計測率は共通日ベース）。"
        )
    if res.overall.total_ad_cost_jpy is None:
        notes_a.append("⚠️ 選択期間は広告データ欠損・未登録のため、総広告費は 0 補完せず「欠損（—）」としています。")
    elif res.overall.ad_cost_missing_days > 0:
        notes_a.append(f"⚠️ 総広告費は広告欠損日（{res.overall.ad_cost_missing_days} 日）を除いた集計値です。")
    if res.overall.ga4_measurement_rate is not None and res.overall.ga4_measurement_rate > 1.0:
        notes_a.append("ℹ️ 短期間では計測タイミングのズレにより GA4 計測率が 100% を超える場合があります。")
    return notes_a


@st.fragment
def _render_weekly_measurement_expander(weekly_df: pd.DataFrame) -> None:
    """週次 GA4 計測率テーブルを遅延描画するフラグメント。"""
    with st.expander(f"🔎 {BADGE_MEASUREMENT_RATE} 週次 GA4 計測率と日次ズレに関する補足", expanded=False):
        st.caption(
            "1 日単位では計測タイミングのズレやばらつきにより一時的に GA4 本申込数が申込システム実数を上回る（100% 超）日があります。"
            "誤読を防ぐため、計測率は両データが存在する共通日のみで週次・期間累計算出しています。"
        )
        if weekly_df.empty:
            st.write("表示対象の週次データがありません。")
            return
        if st.checkbox(
            "週次 GA4 計測率テーブルを表示する",
            value=False,
            key="dashboard_show_weekly_measurement_tbl",
        ):
            wk_disp = weekly_df.copy()
            wk_disp["週開始日"] = wk_disp["week_start"]
            wk_disp["共通日数"] = wk_disp["common_days"].map(lambda v: f"{int(v)} 日")
            wk_disp["片側欠損日"] = wk_disp["mismatch_days"].map(lambda v: f"{int(v)} 日")
            wk_disp["申込実数"] = wk_disp["actual_applications"].map(
                lambda v: "未取得（—）" if pd.isna(v) else fmt_int(v)
            )
            wk_disp["GA4本申込"] = wk_disp["ga4_submit"].map(
                lambda v: "未取得（—）" if pd.isna(v) else fmt_int(v)
            )
            wk_disp["週次GA4計測率"] = wk_disp["measurement_rate"].map(
                lambda v: fmt_pct(v, 1, LABEL_NOT_CALCULABLE)
            )
            st.dataframe(
                wk_disp[
                    ["週開始日", "共通日数", "片側欠損日", "申込実数", "GA4本申込", "週次GA4計測率"]
                ],
                width="stretch",
                hide_index=True,
            )


def _render_section_a(
    res: DashboardAnalysisResult,
    course_name: str,
    selected_term_id: str,
    period_label: str,
    rec_start: str,
    rec_end: str,
) -> None:
    """セクション A：講座全体サマリー（申込システム実数ベース・全チャネル合計）を描画する。"""
    _render_section_a_alerts(res, period_label, rec_start, rec_end)
    render_section_header(
        title=f"1. 講座全体の成績（{course_name} / {selected_term_id}｜{period_label}｜全チャネル合計）",
        badges=[BADGE_ACTUAL, BADGE_GA4, BADGE_ACTUAL_X_GA4, BADGE_AD_ACTUAL],
        box_variant="actual",
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    apps_display = (
        "未取得（—）"
        if res.overall.actual_applications is None
        else fmt_int(res.overall.actual_applications)
    )
    k1.metric(
        "実申込数",
        apps_display,
        help="申込システムの確定実数（真値）。申込 CSV 未登録の場合は未取得（—）と表示します。",
    )
    sess_display = fmt_int(res.overall.total_sessions) if res.overall.has_ga4_data else "未取得（—）"
    k2.metric(
        "合計セッション",
        sess_display,
        help="選択期間・全流入チャネル合計の GA4 セッション数（LP 到達・GA4計測値）。GA4 未取得の場合は未取得（—）と表示します。",
    )
    k3.metric(
        "全体実申込 CVR",
        fmt_pct(res.overall.overall_actual_cvr, 2, LABEL_NOT_CALCULABLE),
        help=(
            "計算式: 申込システム実数 ÷ GA4 合計セッション数（募集期間外セッションも含み、募集期間内の片側欠損日のみ除外）。"
            if res.overall.includes_out_of_period
            else "計算式: 申込システム実数 ÷ GA4 合計セッション数（両データ共通日で照合）。下のチャネル別 GA4 CVR とは定義が異なります。"
        ),
    )
    ad_cost_display = (
        LABEL_MISSING
        if res.overall.total_ad_cost_jpy is None
        else fmt_jpy(res.overall.total_ad_cost_jpy)
    )
    k4.metric(
        "総広告費",
        ad_cost_display,
        help="選択期間の広告実績合計費用。全稼働日が広告欠損・未登録の場合は欠損（—）と表示します。",
    )
    k5.metric(
        "GA4 計測率",
        fmt_pct(res.overall.ga4_measurement_rate, 1, LABEL_NOT_CALCULABLE),
        help="計算式: 期間累計 GA4 本申込数 ÷ 期間累計申込システム実数（両データ共通日で照合）。通常 85〜92% 程度になります。",
    )

    notes_a = _build_section_a_notes(res)
    render_section_footer(
        short_note="  \n".join(notes_a),
        popover_label="❓ 補足・定義",
        popover_md=(
            "- **データ元の分離**：本セクションの申込数・全体 CVR は申込システム確定実数（真値）ベース、下のチャネル別セクションは GA4 計測値ベースです（混同防止のため分離表示）。\n"
            "- **全チャネル合計固定**：下の「③ 流入チャネルで絞り込み」を変更しても、講座全体の確定成績としてここは変動しません。\n"
            "- **GA4 計測率**：Cookie 同意等の影響で、通常は 85〜92% 程度になります（週次内訳は下の折りたたみ参照）。"
        ),
    )
    _render_weekly_measurement_expander(res.overall.weekly_measurement_df)
