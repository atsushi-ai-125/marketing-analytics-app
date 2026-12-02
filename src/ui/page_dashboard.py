"""画面 2：流入チャネル別時系列ダッシュボード（M-2）。

重要設計原則（Step 1 / Step 2 合意事項）:
- セクション A（講座全体サマリー：申込システム実数ベース）と
  セクション B（チャネル別アクセス・3段階 CVR：すべて GA4 計測値）を完全に分離し、
  ラベル・バッジ・常設注記により 2 系統の CVR 混同を防ぐ。
- セクション C は主指標（チャネル別 GA4 本申込ベース CPA）と補助指標（媒体別 媒体申告 CPA）を
  タブで明確に分け、非広告チャネルは対象外（—）、広告欠損日（例: 2026-08-25）は
  警告表示＋日次欠損（—）＋期間 CPA 両側除外で集計する。
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Callable

import pandas as pd
import plotly.express as px
import streamlit as st

from src.analytics.channel_metrics import analyze_term_dashboard
from src.analytics.constants import (
    ALL_KNOWN_CHANNELS,
    BADGE_ACTUAL,
    BADGE_ACTUAL_X_GA4,
    BADGE_AD_ACTUAL,
    BADGE_CPA_GA4,
    BADGE_CPA_PLATFORM,
    BADGE_GA4,
    BADGE_MEASUREMENT_RATE,
    LABEL_MISSING,
    LABEL_NOT_APPLICABLE,
    LABEL_NOT_CALCULABLE,
)
from src.ui.components import (
    fmt_int,
    fmt_jpy,
    fmt_pct,
    get_active_db_path,
    load_all_tables_cached,
    render_empty_db_guide,
    render_section_header,
)


def _str_to_date(val: str) -> date:
    return datetime.strptime(val, "%Y-%m-%d").date()


def _format_cpa_cell(value: object, status: str) -> str:
    if value is None or pd.isna(value):
        return status
    return fmt_jpy(value)


def render_page_dashboard(on_go_import: Callable[[], None]) -> None:
    """画面 2：流入チャネル別時系列ダッシュボードを描画する。"""
    st.title("📈 流入チャネル別 時系列ダッシュボード（M-2）")

    db_path = get_active_db_path()
    data = load_all_tables_cached(str(db_path))
    summary: dict[str, object] = data["summary"]  # type: ignore[assignment]
    if not summary.get("has_core_data"):
        render_empty_db_guide(on_go_import)
        return

    master_df: pd.DataFrame = data["master"]  # type: ignore[assignment]
    ga4_df: pd.DataFrame = data["ga4"]  # type: ignore[assignment]
    ads_df: pd.DataFrame = data["ads"]  # type: ignore[assignment]
    apps_df: pd.DataFrame = data["apps"]  # type: ignore[assignment]
    ref_date = str(summary["reference_date"])

    # --- 絞り込みフィルター（講座・チャネル・期間の 3 軸） ---
    term_ids = list(master_df["term_id"])
    term_labels = {
        str(r.term_id): f"{r.course_name} ({r.term_id}｜{r.recruitment_start}〜{r.recruitment_end})"
        for r in master_df.itertuples(index=False)
    }

    if "pending_term_id" in st.session_state:
        pending_tid = st.session_state.pop("pending_term_id")
        if pending_tid in term_ids:
            st.session_state["dashboard_term_select"] = pending_tid

    default_term = st.session_state.get("selected_term_id")
    if "dashboard_term_select" not in st.session_state or st.session_state["dashboard_term_select"] not in term_ids:
        st.session_state["dashboard_term_select"] = (
            default_term if default_term in term_ids else term_ids[0]
        )

    f_col1, f_col2 = st.columns([2, 2])
    with f_col1:
        selected_term_id = st.selectbox(
            "① 講座（募集回）を選択",
            options=term_ids,
            format_func=lambda tid: term_labels[tid],
            key="dashboard_term_select",
        )
        st.session_state["selected_term_id"] = selected_term_id

    term_row = master_df[master_df["term_id"] == selected_term_id].iloc[0]
    lp = str(term_row["landing_page"])
    rec_start = str(term_row["recruitment_start"])
    rec_end = str(term_row["recruitment_end"])
    eff_rec_end = min(rec_end, ref_date) if rec_start <= ref_date else rec_end

    with f_col2:
        include_out = st.checkbox(
            "募集期間外のトラフィックも含めて期間選択可能にする（デフォルト OFF）",
            value=False,
            key=f"include_out_{selected_term_id}",
            help="募集期間外は申込フォーム閉鎖中のため keyEvents=0 です。OFF のままにすると募集期間内の正確な CVR を確認できます。",
        )

    lp_ga4 = ga4_df[ga4_df["landing_page"] == lp]
    if include_out and not lp_ga4.empty:
        min_avail = min(rec_start, str(lp_ga4["date"].min()))
        max_avail = max(eff_rec_end, str(lp_ga4["date"].max()))
    else:
        min_avail = rec_start
        max_avail = max(rec_start, eff_rec_end)

    f_col3, f_col4 = st.columns([2, 3])
    with f_col3:
        date_val = st.date_input(
            "③ 集計期間を選択",
            value=(_str_to_date(rec_start), _str_to_date(max(rec_start, eff_rec_end))),
            min_value=_str_to_date(min_avail),
            max_value=_str_to_date(max_avail),
            key=f"date_range_{selected_term_id}_{include_out}",
        )
        if isinstance(date_val, tuple) and len(date_val) == 2:
            start_dt, end_dt = date_val
        elif isinstance(date_val, tuple) and len(date_val) == 1:
            start_dt = end_dt = date_val[0]
        else:
            start_dt = end_dt = date_val
        start_str = start_dt.strftime("%Y-%m-%d")
        end_str = end_dt.strftime("%Y-%m-%d")
        if start_str > end_str:
            start_str, end_str = end_str, start_str

    available_channels = sorted(
        set(lp_ga4["channel_group"].unique()).union(set(ALL_KNOWN_CHANNELS))
        if not lp_ga4.empty
        else set(ALL_KNOWN_CHANNELS),
        key=lambda c: ALL_KNOWN_CHANNELS.index(c) if c in ALL_KNOWN_CHANNELS else 999,
    )
    with f_col4:
        selected_channels = st.multiselect(
            "② 流入チャネルで絞り込み（セクション B・C のグラフと表に連動）",
            options=available_channels,
            default=available_channels,
            key=f"channels_{selected_term_id}",
        )

    res = analyze_term_dashboard(
        term_row=term_row,
        ga4_full_df=ga4_df,
        ads_full_df=ads_df,
        apps_full_df=apps_df,
        start_date=start_str,
        end_date=end_str,
        selected_channels=selected_channels,
        reference_date=ref_date,
    )

    if res.overall.includes_out_of_period:
        st.warning(
            f"選択期間（{start_str}〜{end_str}）に**募集期間外（{rec_start}〜{rec_end} の外）**が含まれています。"
            "募集期間外は申込フォーム閉鎖中（keyEvents=0）のため、CVR が低く表示されます。"
        )

    # =========================================================================
    # セクション A：講座全体サマリー（申込システム実数ベース）
    # =========================================================================
    render_section_header(
        title=f"セクション A：講座全体サマリー（{term_row['course_name']} / {selected_term_id}）",
        badges=[BADGE_ACTUAL, BADGE_ACTUAL_X_GA4, BADGE_AD_ACTUAL],
        note=(
            "本セクションの申込数・全体 CVR は「申込システム確定実数（applications_daily）」ベースです（選択期間・全チャネル合計）。"
            "下のセクション B（GA4 計測値）とはデータソースが異なるため分離表示しています。"
        ),
        box_variant="actual",
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "実申込数【実測】",
        fmt_int(res.overall.actual_applications),
        help="申込システム (applications_daily) の確定実数（真値）。チャネル別内訳なし。",
    )
    k2.metric(
        "合計セッション【GA4】",
        fmt_int(res.overall.total_sessions),
        help="選択期間・全流入チャネル合計の GA4 セッション数（LP 到達）。",
    )
    k3.metric(
        "全体実申込 CVR【実測×GA4】",
        fmt_pct(res.overall.overall_actual_cvr, 2, LABEL_NOT_CALCULABLE),
        help="計算式: 申込システム実数 ÷ GA4 合計セッション数。下のチャネル別 GA4 CVR とは定義が異なります。",
    )
    k4.metric(
        "総広告費【広告実測】",
        fmt_jpy(res.overall.total_ad_cost_jpy),
        help="選択期間の広告実績 (ads_daily) 合計費用。",
    )
    k5.metric(
        "GA4 計測率【参考：累計】",
        fmt_pct(res.overall.ga4_measurement_rate, 1, LABEL_NOT_CALCULABLE),
        help="計算式: 期間累計 GA4 本申込数 ÷ 期間累計申込システム実数。Cookie 同意・計測漏れにより通常 85〜92% 程度になります。",
    )

    with st.expander(f"🔎 {BADGE_MEASUREMENT_RATE} 週次 GA4 計測率と日次ズレに関する補足", expanded=False):
        st.caption(
            "1 日単位では計測タイミングのズレやばらつきにより一時的に GA4 本申込数が申込システム実数を上回る（100% 超）日があります。"
            "誤読を防ぐため、計測率は期間累計および下の週次単位で確認する設計としています。"
        )
        if not res.overall.weekly_measurement_df.empty:
            wk_disp = res.overall.weekly_measurement_df.copy()
            wk_disp["週開始日"] = wk_disp["week_start"]
            wk_disp["申込実数【実測】"] = wk_disp["actual_applications"].map(fmt_int)
            wk_disp["GA4本申込【GA4】"] = wk_disp["ga4_submit"].map(fmt_int)
            wk_disp["週次GA4計測率"] = wk_disp["measurement_rate"].map(
                lambda v: fmt_pct(v, 1, LABEL_NOT_CALCULABLE)
            )
            st.dataframe(
                wk_disp[["週開始日", "申込実数【実測】", "GA4本申込【GA4】", "週次GA4計測率"]],
                width="stretch",
                hide_index=True,
            )

    # =========================================================================
    # セクション B：流入チャネル別アクセス・3 段階 CVR（すべて GA4 計測値）
    # =========================================================================
    render_section_header(
        title="セクション B：流入チャネル別 アクセス・3 段階 CVR 推移",
        badges=[BADGE_GA4],
        note=(
            "本セクションの申込数・CVR はすべて GA4 計測値（ga4_daily）です。"
            "Cookie 同意や計測漏れにより申込システム実数より約 9〜14% 少なく出ます。"
            "セクション A の「全体実申込 CVR」とは混同せず、チャネル間の比較や段階別の離脱特定にご利用ください。"
        ),
        box_variant="ga4",
    )

    if res.channel_daily_df.empty:
        st.warning("選択した条件に該当する GA4 データがありません。チャネルまたは期間を見直してください。")
    else:
        # グラフ 1：流入チャネル別セッション数（アクセス数）時系列
        fig_sess = px.line(
            res.channel_daily_df,
            x="date",
            y="sessions",
            color="channel_group",
            markers=False,
            title=f"流入チャネル別 アクセス数（セッション数）日次推移 {BADGE_GA4}",
            labels={"date": "日付", "sessions": "セッション数 (LP到達)", "channel_group": "流入チャネル"},
        )
        fig_sess.update_layout(
            hovermode="x unified",
            height=340,
            margin=dict(t=50, b=30, l=40, r=20),
        )
        st.plotly_chart(fig_sess, width="stretch")

        # グラフ 2：3 段階 CVR の切替表示（すべて GA4 計測値・実測 CVR は混載しない）
        cvr_stage_map = {
            "① フォーム遷移率 (form_start ÷ sessions)【GA4計測値】": (
                "form_start_rate",
                "LP から申込フォームへ進んだ割合（LP の訴求力・流入の質）",
            ),
            "② 申込完了率 (application_submit ÷ form_start)【GA4計測値】": (
                "submit_completion_rate",
                "フォーム遷移後に本申込を完了した割合（フォーム画面での離脱・障害検知）",
            ),
            "③ チャネル全体 CVR (application_submit ÷ sessions)【GA4計測値】": (
                "channel_cvr",
                "LP 到達から本申込完了までのトータル転換率（GA4 計測ベース）",
            ),
        }
        selected_cvr_label = st.radio(
            "表示する CVR の段階を選択（すべて GA4 計測値）",
            options=list(cvr_stage_map.keys()),
            horizontal=True,
            key="dashboard_cvr_stage_radio",
        )
        cvr_col, cvr_desc = cvr_stage_map[selected_cvr_label]
        st.caption(f"見方：{cvr_desc} ／ ※分母 0 の日は算出不可のためプロットしません。")

        cvr_plot_df = res.channel_daily_df.copy()
        cvr_plot_df["cvr_pct"] = cvr_plot_df[cvr_col].apply(
            lambda v: float(v) * 100.0 if pd.notna(v) else None
        )
        fig_cvr = px.line(
            cvr_plot_df,
            x="date",
            y="cvr_pct",
            color="channel_group",
            title=f"流入チャネル別 {selected_cvr_label}",
            labels={"date": "日付", "cvr_pct": "CVR (%)", "channel_group": "流入チャネル"},
        )
        fig_cvr.update_traces(connectgaps=False)
        fig_cvr.update_layout(
            hovermode="x unified",
            height=350,
            margin=dict(t=50, b=30, l=40, r=20),
        )
        st.plotly_chart(fig_cvr, width="stretch")

        # チャネル別期間集計表
        st.subheader(f"流入チャネル別 期間集計表 {BADGE_GA4}")
        ch_tbl = pd.DataFrame(
            {
                "流入チャネル": res.channel_summary_df["channel_group"],
                "セッション【GA4】": res.channel_summary_df["sessions"].map(fmt_int),
                "フォーム遷移【GA4】": res.channel_summary_df["form_start"].map(fmt_int),
                "本申込【GA4】": res.channel_summary_df["application_submit"].map(fmt_int),
                "①フォーム遷移率【GA4】": res.channel_summary_df["form_start_rate"].map(
                    lambda v: fmt_pct(v, 2, LABEL_NOT_CALCULABLE)
                ),
                "②申込完了率【GA4】": res.channel_summary_df["submit_completion_rate"].map(
                    lambda v: fmt_pct(v, 2, LABEL_NOT_CALCULABLE)
                ),
                "③チャネル全体CVR【GA4】": res.channel_summary_df["channel_cvr"].map(
                    lambda v: fmt_pct(v, 2, LABEL_NOT_CALCULABLE)
                ),
                "広告費【実測】": [
                    fmt_jpy(c) if is_p else LABEL_NOT_APPLICABLE
                    for c, is_p in zip(
                        res.channel_summary_df["cost_jpy"],
                        res.channel_summary_df["is_paid"],
                    )
                ],
                "主指標 CPA【実測費÷GA4】": [
                    _format_cpa_cell(v, s)
                    for v, s in zip(
                        res.channel_summary_df["cpa_ga4"],
                        res.channel_summary_df["cpa_status"],
                    )
                ],
            }
        )
        st.dataframe(ch_tbl, width="stretch", hide_index=True)

        with st.expander("📋 チャネル別 日次詳細テーブル（GA4）を開く", expanded=False):
            d_tbl = pd.DataFrame(
                {
                    "日付": res.channel_daily_df["date"],
                    "流入チャネル": res.channel_daily_df["channel_group"],
                    "セッション": res.channel_daily_df["sessions"].map(fmt_int),
                    "フォーム遷移": res.channel_daily_df["form_start"].map(fmt_int),
                    "GA4本申込": res.channel_daily_df["application_submit"].map(fmt_int),
                    "①フォーム遷移率": res.channel_daily_df["form_start_rate"].map(
                        lambda v: fmt_pct(v, 2, LABEL_NOT_CALCULABLE)
                    ),
                    "②申込完了率": res.channel_daily_df["submit_completion_rate"].map(
                        lambda v: fmt_pct(v, 2, LABEL_NOT_CALCULABLE)
                    ),
                    "③全体CVR": res.channel_daily_df["channel_cvr"].map(
                        lambda v: fmt_pct(v, 2, LABEL_NOT_CALCULABLE)
                    ),
                }
            )
            st.dataframe(d_tbl, width="stretch", hide_index=True)

        with st.expander("📘 CVR 2 系統の定義・使い分けリファレンス", expanded=False):
            st.markdown(
                """
                | 区分 | 指標名 | 計算式 | データ元 | 役割 |
                |---|---|---|---|---|
                | **セクション A** | 全体実申込 CVR `【実測×GA4複合】` | `申込システム実数 ÷ GA4合計セッション` | `applications_daily` ÷ `ga4_daily` | 目標達成・経営判断用の正確な全体効率 |
                | **セクション B** | ① フォーム遷移率 `【GA4計測値】` | `keyEvents_form_start ÷ sessions` | `ga4_daily` | LP〜申込ボタン押下の効率比較 |
                | **セクション B** | ② 申込完了率 `【GA4計測値】` | `keyEvents_application_submit ÷ keyEvents_form_start` | `ga4_daily` | フォーム遷移後の離脱・障害切り分け |
                | **セクション B** | ③ チャネル全体 CVR `【GA4計測値】` | `keyEvents_application_submit ÷ sessions` | `ga4_daily` | チャネル別のトータル効率比較 |

                ※ 期間集計 CVR は日次 CVR の単純平均ではなく、すべて **`期間合計分子 ÷ 期間合計分母`** で算出しています。
                """
            )

    # =========================================================================
    # セクション C：広告 CPA 分析（主指標：チャネル別 ／ 補助指標：媒体別）
    # =========================================================================
    render_section_header(
        title="セクション C：広告 CPA（1 件あたり獲得単価）分析",
        badges=[BADGE_CPA_GA4, BADGE_CPA_PLATFORM],
        note=(
            "広告費がかからない自然流入チャネル（Organic Search / Organic Social / Direct / Referral / Unassigned）では "
            "CPA を算出せず「対象外（—）」とします。主指標（GA4 本申込ベース）と補助指標（媒体申告 CV ベース）をタブで分離表示しています。"
        ),
        box_variant="cpa",
    )

    if res.missing_ads.all_affected_dates:
        st.warning(
            f"⚠️ **広告実績データの欠損日を検知しました**（対象日：`{', '.join(res.missing_ads.all_affected_dates)}`）。  \n"
            "ルールに従い 0 補完は行わず、日次グラフ・表では **「欠損（—）」** と表示し、"
            "期間合計 CPA は **欠損日の広告費（分子）と GA4 本申込数（分母）の両方を除外** して集計しています。"
        )

    tab_main, tab_sub = st.tabs(
        [
            f"主指標：有料チャネル別 CPA {BADGE_CPA_GA4}",
            f"補助指標：広告媒体別 CPA (Google / Meta / X) {BADGE_CPA_PLATFORM}",
        ]
    )

    with tab_main:
        st.caption(
            "計算式: `広告費 ÷ GA4 有料本申込数`（Google広告 → Paid Search、Meta広告＋X広告 → Paid Social）。"
            "媒体間の重複カウントを避けて比較できる一方、GA4 計測漏れ（約 10%）のぶん CPA は実態よりやや高めに表示されます。"
        )
        if res.paid_cpa_daily_df.empty:
            st.info("選択中のチャネルまたは期間に有料広告チャネル（Paid Search / Paid Social）のデータがありません。")
        else:
            fig_cpa_main = px.line(
                res.paid_cpa_daily_df,
                x="date",
                y="cpa_ga4",
                color="channel_group",
                markers=True,
                title=f"有料チャネル別 日次 CPA 推移 {BADGE_CPA_GA4}",
                labels={"date": "日付", "cpa_ga4": "CPA (円)", "channel_group": "有料チャネル"},
            )
            fig_cpa_main.update_traces(connectgaps=False)
            fig_cpa_main.update_layout(
                hovermode="x unified",
                height=340,
                margin=dict(t=50, b=30, l=40, r=20),
            )
            st.plotly_chart(fig_cpa_main, width="stretch")

            paid_sum_tbl = pd.DataFrame(
                {
                    "有料チャネル": res.paid_cpa_summary_df["channel_group"],
                    "広告費合計（欠損日除外後）": res.paid_cpa_summary_df["cost_jpy"].map(fmt_jpy),
                    "GA4本申込（欠損日除外後）": res.paid_cpa_summary_df["cpa_denominator_ga4_submit"].map(fmt_int),
                    "除外した欠損日数": res.paid_cpa_summary_df["excluded_missing_days"].map(
                        lambda v: f"{int(v)} 日"
                    ),
                    "期間 CPA【実測費÷GA4】": [
                        _format_cpa_cell(v, s)
                        for v, s in zip(
                            res.paid_cpa_summary_df["cpa_ga4"],
                            res.paid_cpa_summary_df["cpa_status"],
                        )
                    ],
                }
            )
            st.dataframe(paid_sum_tbl, width="stretch", hide_index=True)

            with st.expander("📋 有料チャネル別 日次 CPA テーブルを開く", expanded=False):
                paid_d_tbl = pd.DataFrame(
                    {
                        "日付": res.paid_cpa_daily_df["date"],
                        "有料チャネル": res.paid_cpa_daily_df["channel_group"],
                        "広告費": [
                            LABEL_MISSING if m else fmt_jpy(c)
                            for c, m in zip(
                                res.paid_cpa_daily_df["cost_jpy"],
                                res.paid_cpa_daily_df["is_ad_missing"],
                            )
                        ],
                        "GA4本申込": res.paid_cpa_daily_df["application_submit"].map(fmt_int),
                        "日次 CPA": [
                            _format_cpa_cell(v, s)
                            for v, s in zip(
                                res.paid_cpa_daily_df["cpa_ga4"],
                                res.paid_cpa_daily_df["cpa_status"],
                            )
                        ],
                    }
                )
                st.dataframe(paid_d_tbl, width="stretch", hide_index=True)

    with tab_sub:
        st.caption(
            "計算式: `広告費 ÷ 媒体申告 CV (platform_conversions)`。GA4 では分離できない **Meta 広告と X 広告の比較** に有効です。"
            "各媒体のアトリビューション重複・推定補完・クリック日基準集計などにより、媒体申告 CV は GA4 有料本申込より 1.12〜1.20 倍多く出やすく、"
            "主指標 CPA より安めに表示される点にご注意ください。"
        )
        if res.platform_daily_df.empty:
            st.info("選択期間に広告媒体データ（ads_daily）がありません。")
        else:
            fig_cpa_sub = px.line(
                res.platform_daily_df,
                x="date",
                y="cpa_platform",
                color="platform",
                markers=True,
                title=f"広告媒体別 日次 CPA 推移 {BADGE_CPA_PLATFORM}",
                labels={"date": "日付", "cpa_platform": "媒体 CPA (円)", "platform": "広告媒体"},
            )
            fig_cpa_sub.update_traces(connectgaps=False)
            fig_cpa_sub.update_layout(
                hovermode="x unified",
                height=340,
                margin=dict(t=50, b=30, l=40, r=20),
            )
            st.plotly_chart(fig_cpa_sub, width="stretch")

            plat_sum_tbl = pd.DataFrame(
                {
                    "広告媒体": res.platform_summary_df["platform"],
                    "対応GA4チャネル": res.platform_summary_df["mapped_channel"],
                    "表示回数": res.platform_summary_df["impressions"].map(fmt_int),
                    "クリック数": res.platform_summary_df["clicks"].map(fmt_int),
                    "CTR": res.platform_summary_df["ctr"].map(
                        lambda v: fmt_pct(v, 2, LABEL_NOT_CALCULABLE)
                    ),
                    "CPC": res.platform_summary_df["cpc"].map(
                        lambda v: fmt_jpy(v, LABEL_NOT_CALCULABLE)
                    ),
                    "広告費【実測】": res.platform_summary_df["cost_jpy"].map(fmt_jpy),
                    "媒体申告CV": res.platform_summary_df["platform_conversions"].map(fmt_int),
                    "期間 媒体CPA【実測費÷媒体】": [
                        _format_cpa_cell(v, s)
                        for v, s in zip(
                            res.platform_summary_df["cpa_platform"],
                            res.platform_summary_df["cpa_status"],
                        )
                    ],
                    "欠損日数": res.platform_summary_df["excluded_missing_days"].map(
                        lambda v: f"{int(v)} 日"
                    ),
                }
            )
            st.dataframe(plat_sum_tbl, width="stretch", hide_index=True)

            with st.expander("📋 広告媒体別 日次詳細テーブルを開く", expanded=False):
                plat_d_tbl = pd.DataFrame(
                    {
                        "日付": res.platform_daily_df["date"],
                        "広告媒体": res.platform_daily_df["platform"],
                        "広告費": [
                            LABEL_MISSING if m else fmt_jpy(c)
                            for c, m in zip(
                                res.platform_daily_df["cost_jpy"],
                                res.platform_daily_df["is_ad_missing"],
                            )
                        ],
                        "クリック数": [
                            LABEL_MISSING if m else fmt_int(c)
                            for c, m in zip(
                                res.platform_daily_df["clicks"],
                                res.platform_daily_df["is_ad_missing"],
                            )
                        ],
                        "媒体申告CV": [
                            LABEL_MISSING if m else fmt_int(cv)
                            for cv, m in zip(
                                res.platform_daily_df["platform_conversions"],
                                res.platform_daily_df["is_ad_missing"],
                            )
                        ],
                        "日次 媒体CPA": [
                            _format_cpa_cell(v, s)
                            for v, s in zip(
                                res.platform_daily_df["cpa_platform"],
                                res.platform_daily_df["cpa_status"],
                            )
                        ],
                    }
                )
                st.dataframe(plat_d_tbl, width="stretch", hide_index=True)
