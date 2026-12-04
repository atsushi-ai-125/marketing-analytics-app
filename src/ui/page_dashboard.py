"""画面 2：流入チャネル別時系列ダッシュボード（M-2）。

重要設計原則（Step 1 / Step 2 合意事項 + UI/UX 改善反映）:
- 上部の共通フィルタ（①講座・②期間）の直下にセクション A（講座全体サマリー：全チャネル合計・実測ベース）を配置し、
  その下に「③ 流入チャネル絞り込み」とセクション B・C を配置することで、
  「チャネルを変えてもセクション A が動かない」誤認を構造的に防止する。
- セクション B（チャネル別アクセス・3段階 CVR：すべて GA4 計測値）では、全グラフ共通の固定配色を採用し、
  少量チャネル（Unassigned）のノイズ除外や暦日 7 日移動平均（欠損日空白保持）を任意切替できる。
- セクション C は主指標（チャネル別 GA4 本申込ベース CPA）と補助指標（媒体別 媒体申告 CPA）を
  タブで明確に分け、両タブとも選択チャネルに連動させる。広告欠損日・GA4 欠損日は
  警告表示＋グラフ上の欠損帯マーカー＋日次欠損（—）＋期間 CPA 両側除外で集計する。
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Callable

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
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
    CHANNEL_COLOR_MAP,
    LABEL_MISSING,
    LABEL_NOT_APPLICABLE,
    LABEL_NOT_CALCULABLE,
    PLATFORM_COLOR_MAP,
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


def _parse_date_range_selection(date_val: object) -> tuple[str | None, str | None]:
    """st.date_input の戻り値（2日タプル・1日タプル・単日・空タプル・None）を安全に解釈する。"""
    start_str: str | None = None
    end_str: str | None = None
    if isinstance(date_val, (tuple, list)):
        if len(date_val) == 2 and isinstance(date_val[0], date) and isinstance(date_val[1], date):
            start_str = date_val[0].strftime("%Y-%m-%d")
            end_str = date_val[1].strftime("%Y-%m-%d")
        elif len(date_val) == 1 and isinstance(date_val[0], date):
            start_str = end_str = date_val[0].strftime("%Y-%m-%d")
    elif isinstance(date_val, date):
        start_str = end_str = date_val.strftime("%Y-%m-%d")

    if start_str is not None and end_str is not None and start_str > end_str:
        start_str, end_str = end_str, start_str
    return start_str, end_str


def _format_cpa_cell(value: object, status: str) -> str:
    if value is None or pd.isna(value):
        return status
    return fmt_jpy(value)


def _add_missing_date_markers(fig: go.Figure, missing_dates: list[str]) -> None:
    """CPA 折れ線グラフ上に広告データ欠損日を灰色の縦帯＋ラベルで明示する（PDF 静止画対策）。"""
    for idx, d_str in enumerate(missing_dates):
        dt = datetime.strptime(d_str, "%Y-%m-%d")
        x0 = dt - timedelta(hours=12)
        x1 = dt + timedelta(hours=12)
        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor="rgba(148, 163, 184, 0.28)",
            line_width=1,
            line_dash="dot",
            line_color="#64748b",
            annotation_text="欠損" if idx < 5 else None,
            annotation_position="top",
            annotation_font_size=11,
            annotation_font_color="#475569",
        )


def _apply_rolling_7d(
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
) -> pd.DataFrame:
    """グループ別に暦日 7 日移動平均を算出する（元値が欠損・算出不可の日は空白のまま残す）。"""
    out = df.sort_values([group_col, "date"]).copy()
    if out.empty:
        return out
    dt_series = pd.to_datetime(out["date"])
    rolled_parts: list[pd.Series] = []
    for _, grp in out.groupby(group_col, sort=False):
        orig = pd.to_numeric(grp[value_col], errors="coerce")
        indexed = pd.Series(orig.values, index=dt_series.loc[grp.index])
        rolling_mean = indexed.rolling("7D", min_periods=1).mean()
        masked = pd.Series(rolling_mean.values, index=grp.index).where(orig.notna(), float("nan"))
        rolled_parts.append(masked)
    if rolled_parts:
        out[value_col] = pd.concat(rolled_parts).reindex(out.index)
    return out


def _compute_safe_out_of_period_bounds(
    term_row: pd.Series,
    master_df: pd.DataFrame,
    lp_ga4: pd.DataFrame,
    eff_rec_end: str,
) -> tuple[str, str]:
    """同一 LP の別募集回と重ならない範囲で「募集期間外」の選択可能下限・上限日を算出する。"""
    rec_start = str(term_row["recruitment_start"])
    rec_end = str(term_row["recruitment_end"])
    term_id = str(term_row["term_id"])
    lp = str(term_row["landing_page"])

    min_avail = min(rec_start, str(lp_ga4["date"].min())) if not lp_ga4.empty else rec_start
    max_avail = max(eff_rec_end, str(lp_ga4["date"].max())) if not lp_ga4.empty else eff_rec_end

    others = master_df[(master_df["landing_page"] == lp) & (master_df["term_id"] != term_id)]
    if not others.empty:
        prev_ends = [str(r.recruitment_end) for r in others.itertuples(index=False) if str(r.recruitment_end) < rec_start]
        if prev_ends:
            prev_limit = (_str_to_date(max(prev_ends)) + timedelta(days=1)).strftime("%Y-%m-%d")
            min_avail = max(min_avail, min(prev_limit, rec_start))

        next_starts = [str(r.recruitment_start) for r in others.itertuples(index=False) if str(r.recruitment_start) > rec_end]
        if next_starts:
            next_limit = (_str_to_date(min(next_starts)) - timedelta(days=1)).strftime("%Y-%m-%d")
            max_avail = min(max_avail, max(next_limit, eff_rec_end))

    return min_avail, max(min_avail, max_avail)


def render_page_dashboard(on_go_import: Callable[[], None]) -> None:
    """画面 2：流入チャネル別時系列ダッシュボードを描画する。"""
    st.title("📈 流入チャネル別 時系列ダッシュボード")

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

    # --- 共通フィルター（① 講座 ・ ② 集計期間：全セクションに連動） ---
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
    if (
        "dashboard_term_select" not in st.session_state
        or st.session_state["dashboard_term_select"] not in term_ids
    ):
        st.session_state["dashboard_term_select"] = (
            default_term if default_term in term_ids else term_ids[0]
        )

    start_str: str | None = None
    end_str: str | None = None

    with st.container(border=True, key="card_dash_filter_top"):
        f_col1, f_col2 = st.columns([3, 2])
        with f_col1:
            selected_term_id = st.selectbox(
                "① 講座（募集回）を選択",
                options=term_ids,
                format_func=lambda tid: term_labels[tid],
                key="dashboard_term_select",
            )
            st.session_state["selected_term_id"] = selected_term_id

        term_row = master_df[master_df["term_id"] == selected_term_id].iloc[0]
        course_id = str(term_row["course_id"])
        course_name = str(term_row["course_name"])
        lp = str(term_row["landing_page"])
        rec_start = str(term_row["recruitment_start"])
        rec_end = str(term_row["recruitment_end"])
        eff_rec_end = min(rec_end, ref_date) if rec_start <= ref_date else rec_end

        lp_ga4 = ga4_df[ga4_df["landing_page"] == lp]
        term_apps_rec = (
            apps_df[
                (apps_df["term_id"] == selected_term_id)
                & (apps_df["course_id"] == course_id)
                & (apps_df["date"] >= rec_start)
                & (apps_df["date"] <= eff_rec_end)
            ]
            if not apps_df.empty
            else pd.DataFrame()
        )
        term_ga4_rec = (
            lp_ga4[(lp_ga4["date"] >= rec_start) & (lp_ga4["date"] <= eff_rec_end)]
            if not lp_ga4.empty
            else pd.DataFrame()
        )

        # 初期終了日は、GA4 と申込の両方が揃っている共通最新日に合わせる（電卓検算との一致優先）
        default_end = max(rec_start, eff_rec_end)
        if not term_apps_rec.empty and not term_ga4_rec.empty:
            common_max = min(str(term_apps_rec["date"].max()), str(term_ga4_rec["date"].max()))
            if rec_start <= common_max <= default_end:
                default_end = common_max

        include_out_key = f"include_out_{selected_term_id}"
        include_out_current = bool(st.session_state.get(include_out_key, False))
        if include_out_current:
            min_avail, max_avail = _compute_safe_out_of_period_bounds(
                term_row=term_row,
                master_df=master_df,
                lp_ga4=lp_ga4,
                eff_rec_end=max(rec_start, eff_rec_end),
            )
        else:
            min_avail = rec_start
            max_avail = max(rec_start, eff_rec_end)

        with f_col2:
            date_val = st.date_input(
                "② 集計期間を選択",
                value=(_str_to_date(rec_start), _str_to_date(default_end)),
                min_value=_str_to_date(min_avail),
                max_value=_str_to_date(max_avail),
                key=f"date_range_{selected_term_id}_{include_out_current}",
            )
            start_str, end_str = _parse_date_range_selection(date_val)

        st.checkbox(
            "募集期間外のトラフィックも含めて期間選択可能にする（デフォルト OFF）",
            value=False,
            key=include_out_key,
            help="募集期間外は申込フォーム閉鎖中のため本申込 0 件です。同一 LP を使う別募集回の期間は混入防止のため自動で除外されます。",
        )

    if start_str is None or end_str is None:
        st.info("集計期間が未選択です。上の **「② 集計期間を選択」** から開始日・終了日を選択してください。")
        return

    # セクション A 用カード（③ チャネル絞り込みより上に配置し「動かない」誤認を防ぐ）
    sec_a_container = st.container(border=True, key="card_dash_sec_a")

    # --- ③ 流入チャネル絞り込み（セクション B・C のみに連動） ---
    available_channels = sorted(
        set(lp_ga4["channel_group"].unique()).union(set(ALL_KNOWN_CHANNELS))
        if not lp_ga4.empty
        else set(ALL_KNOWN_CHANNELS),
        key=lambda c: ALL_KNOWN_CHANNELS.index(c) if c in ALL_KNOWN_CHANNELS else 999,
    )
    with st.container(border=True, key="card_dash_filter_channel"):
        selected_channels = st.multiselect(
            "③ 流入チャネルで絞り込み（下のセクション B・C に連動）",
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
        master_df=master_df,
    )

    period_label = f"{start_str}〜{end_str}"

    # =========================================================================
    # セクション A：講座全体サマリー（申込システム実数ベース・全チャネル合計）
    # =========================================================================
    with sec_a_container:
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

        render_section_header(
            title=f"セクション A：講座全体サマリー（{course_name} / {selected_term_id}｜{period_label}｜全チャネル合計）",
            badges=[BADGE_ACTUAL, BADGE_ACTUAL_X_GA4, BADGE_AD_ACTUAL],
            note=(
                "本セクションの申込数・全体 CVR は「申込システム確定実数」ベースです（選択期間・全チャネル合計／下のチャネル絞込対象外）。"
                "セクション B（GA4 計測値）とはデータ元が異なるため分離表示しています。"
            ),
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
        k2.metric(
            "合計セッション",
            fmt_int(res.overall.total_sessions),
            help="選択期間・全流入チャネル合計の GA4 セッション数（LP 到達）。",
        )
        k3.metric(
            "全体実申込 CVR",
            fmt_pct(res.overall.overall_actual_cvr, 2, LABEL_NOT_CALCULABLE),
            help="計算式: 申込システム実数 ÷ GA4 合計セッション数（両データ共通日で照合）。下のチャネル別 GA4 CVR とは定義が異なります。",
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

        # PDF 静止画でもホバーなしで式・欠損・日付ズレ・100%超の前提が伝わる常設キャプション
        notes_a: list[str] = [
            "定義：全体実申込 CVR ＝ 実申込数 ÷ 合計セッション ／ GA4 計測率 ＝ GA4 本申込数 ÷ 実申込数"
        ]
        if res.overall.actual_applications is None:
            notes_a.append("⚠️ 選択期間の申込実績 CSV が未登録のため、実申込数・全体実申込 CVR・GA4 計測率は算出していません。")
        elif res.overall.date_mismatch_days > 0:
            notes_a.append(
                f"⚠️ GA4 と申込実績で対象日が一致しない日が {res.overall.date_mismatch_days} 日あるため、"
                f"全体実申込 CVR・GA4 計測率は両データ共通 {res.overall.common_days} 日分で算出しています。"
            )
        if res.overall.total_ad_cost_jpy is None:
            notes_a.append("⚠️ 選択期間は広告データ欠損・未登録のため、総広告費は 0 補完せず「欠損（—）」としています。")
        elif res.overall.ad_cost_missing_days > 0:
            notes_a.append(f"⚠️ 総広告費は広告欠損日（{res.overall.ad_cost_missing_days} 日）を除いた集計値です。")
        if (
            res.overall.ga4_measurement_rate is not None
            and res.overall.ga4_measurement_rate > 1.0
        ):
            notes_a.append(
                "ℹ️ 短期間では計測タイミングのズレにより GA4 計測率が 100% を超える場合があります。"
            )
        st.caption("  \n".join(notes_a))

        with st.expander(f"🔎 {BADGE_MEASUREMENT_RATE} 週次 GA4 計測率と日次ズレに関する補足", expanded=False):
            st.caption(
                "1 日単位では計測タイミングのズレやばらつきにより一時的に GA4 本申込数が申込システム実数を上回る（100% 超）日があります。"
                "誤読を防ぐため、計測率は両データが存在する共通日のみで週次・期間累計算出しています。"
            )
            if not res.overall.weekly_measurement_df.empty:
                wk_disp = res.overall.weekly_measurement_df.copy()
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

    # セクション B・C はそれぞれ独立した白カードで描画する
    with st.container(border=True, key="card_dash_sec_b"):
        _render_section_b(res, course_name, period_label)

    with st.container(border=True, key="card_dash_sec_c"):
        _render_section_c(res, course_name, period_label, selected_channels)


def _render_section_b(res, course_name: str, period_label: str) -> None:
    """セクション B：流入チャネル別アクセス・3 段階 CVR（すべて GA4 計測値）。"""
    render_section_header(
        title=f"セクション B：流入チャネル別 アクセス・3 段階 CVR 推移（{course_name}｜{period_label}）",
        badges=[BADGE_GA4],
        note=(
            "本セクションの申込数・CVR はすべて GA4 計測値です。"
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
            color_discrete_map=CHANNEL_COLOR_MAP,
            markers=False,
            title=f"流入チャネル別 アクセス数（セッション数）日次推移 {BADGE_GA4}",
            labels={"date": "日付", "sessions": "セッション数 (LP到達)", "channel_group": "流入チャネル"},
        )
        fig_sess.update_traces(connectgaps=False)
        fig_sess.update_layout(
            hovermode="x unified",
            height=340,
            margin=dict(t=50, b=30, l=40, r=20),
        )
        st.plotly_chart(fig_sess, width="stretch")

        # グラフ 2：3 段階 CVR の切替表示（すべて GA4 計測値・実測 CVR は混載しない）
        cvr_stage_map = {
            "① フォーム遷移率（LP→フォーム）": (
                "form_start_rate",
                "計算式：フォーム遷移数 ÷ セッション数（LP の訴求力・流入の質）",
            ),
            "② 申込完了率（フォーム→本申込）": (
                "submit_completion_rate",
                "計算式：GA4 本申込数 ÷ フォーム遷移数（フォーム画面での離脱・障害検知）",
            ),
            "③ チャネル全体 CVR（LP→本申込）": (
                "channel_cvr",
                "計算式：GA4 本申込数 ÷ セッション数（LP 到達から本申込完了までのトータル転換率）",
            ),
        }
        selected_cvr_label = st.radio(
            "表示する CVR の段階を選択（すべて GA4 計測値）",
            options=list(cvr_stage_map.keys()),
            horizontal=True,
            key="dashboard_cvr_stage_radio",
        )
        cvr_col, cvr_desc = cvr_stage_map[selected_cvr_label]

        opt_c1, opt_c2 = st.columns([2, 2])
        with opt_c1:
            hide_unassigned_cvr = st.checkbox(
                "少量チャネル（Unassigned）をグラフから除外（ノイズ軽減）",
                value=True,
                key="dashboard_hide_unassigned_cvr",
                help="Unassigned は分母が小さく日次 CVR が 0%〜100% に乱高下しやすいため、グラフ上のみ除外します（下の集計表には表示されます）。",
            )
        with opt_c2:
            smooth_cvr_7d = st.checkbox(
                "7 日移動平均で傾向を表示",
                value=False,
                key="dashboard_smooth_cvr_7d",
            )

        cvr_caption = f"{cvr_desc} ／ ※分母 0・欠損日は算出不可のためプロットしません。"
        if smooth_cvr_7d:
            cvr_caption += " ／ ※暦日 7 日移動平均を表示中（欠損・算出不可日は空白のまま維持）。"
        st.caption(cvr_caption)

        cvr_plot_df = res.channel_daily_df.copy()
        if hide_unassigned_cvr and "Unassigned" in cvr_plot_df["channel_group"].unique():
            non_unassigned = cvr_plot_df[cvr_plot_df["channel_group"] != "Unassigned"]
            if not non_unassigned.empty:
                cvr_plot_df = non_unassigned
        cvr_plot_df["cvr_pct"] = cvr_plot_df[cvr_col].apply(
            lambda v: float(v) * 100.0 if pd.notna(v) else float("nan")
        )
        if smooth_cvr_7d:
            cvr_plot_df = _apply_rolling_7d(cvr_plot_df, "channel_group", "cvr_pct")

        fig_cvr = px.line(
            cvr_plot_df,
            x="date",
            y="cvr_pct",
            color="channel_group",
            color_discrete_map=CHANNEL_COLOR_MAP,
            title=f"流入チャネル別 {selected_cvr_label} {BADGE_GA4}"
            + ("（7日移動平均）" if smooth_cvr_7d else ""),
            labels={"date": "日付", "cvr_pct": "CVR (%)", "channel_group": "流入チャネル"},
        )
        fig_cvr.update_traces(connectgaps=False)
        fig_cvr.update_layout(
            hovermode="x unified",
            height=350,
            margin=dict(t=50, b=30, l=40, r=20),
        )
        st.plotly_chart(fig_cvr, width="stretch")

        # チャネル別期間集計表（見出しに出所バッジがあるため列名は簡潔化）
        st.subheader(f"流入チャネル別 期間集計表 {BADGE_GA4}")
        ch_tbl = pd.DataFrame(
            {
                "流入チャネル": res.channel_summary_df["channel_group"],
                "セッション": res.channel_summary_df["sessions"].map(fmt_int),
                "フォーム遷移": res.channel_summary_df["form_start"].map(fmt_int),
                "本申込": res.channel_summary_df["application_submit"].map(fmt_int),
                "①フォーム遷移率": res.channel_summary_df["form_start_rate"].map(
                    lambda v: fmt_pct(v, 2, LABEL_NOT_CALCULABLE)
                ),
                "②申込完了率": res.channel_summary_df["submit_completion_rate"].map(
                    lambda v: fmt_pct(v, 2, LABEL_NOT_CALCULABLE)
                ),
                "③全体CVR": res.channel_summary_df["channel_cvr"].map(
                    lambda v: fmt_pct(v, 2, LABEL_NOT_CALCULABLE)
                ),
                "広告費": [
                    (LABEL_MISSING if pd.isna(c) and s == LABEL_MISSING else fmt_jpy(c))
                    if is_p
                    else LABEL_NOT_APPLICABLE
                    for c, is_p, s in zip(
                        res.channel_summary_df["cost_jpy"],
                        res.channel_summary_df["is_paid"],
                        res.channel_summary_df["cpa_status"],
                    )
                ],
                "主指標 CPA": [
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
                    "セッション": [
                        LABEL_MISSING if m else fmt_int(v)
                        for v, m in zip(
                            res.channel_daily_df["sessions"],
                            res.channel_daily_df["is_ga4_missing"],
                        )
                    ],
                    "フォーム遷移": [
                        LABEL_MISSING if m else fmt_int(v)
                        for v, m in zip(
                            res.channel_daily_df["form_start"],
                            res.channel_daily_df["is_ga4_missing"],
                        )
                    ],
                    "GA4本申込": [
                        LABEL_MISSING if m else fmt_int(v)
                        for v, m in zip(
                            res.channel_daily_df["application_submit"],
                            res.channel_daily_df["is_ga4_missing"],
                        )
                    ],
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


def _render_section_c(
    res,
    course_name: str,
    period_label: str,
    selected_channels: list[str] | None,
) -> None:
    """セクション C：広告 CPA 分析（主指標：チャネル別 ／ 補助指標：媒体別）。"""
    render_section_header(
        title=f"セクション C：広告 CPA（1 件あたり獲得単価）分析（{course_name}｜{period_label}）",
        badges=[BADGE_CPA_GA4, BADGE_CPA_PLATFORM],
        note=(
            "広告費がかからない自然流入チャネル（Organic Search / Organic Social / Direct / Referral / Unassigned）では "
            "CPA を算出せず「対象外（—）」とします。主指標（GA4 本申込ベース）と補助指標（媒体申告 CV ベース）をタブで分離表示しています（どちらも上のチャネル絞込に連動）。"
        ),
        box_variant="cpa",
    )

    visible_missing_ad_dates = res.missing_ads.affected_dates_for_channels(selected_channels)
    ga4_missing_dates_in_paid = (
        sorted(res.paid_cpa_daily_df.loc[res.paid_cpa_daily_df["is_ga4_missing"], "date"].unique())
        if not res.paid_cpa_daily_df.empty and "is_ga4_missing" in res.paid_cpa_daily_df.columns
        else []
    )
    if visible_missing_ad_dates:
        st.warning(
            f"⚠️ **広告実績データの欠損日を検知しました**（対象日：`{', '.join(visible_missing_ad_dates)}`）。  \n"
            "ルールに従い 0 補完は行わず、日次グラフ・表では **「欠損（—）」** と表示し、"
            "期間合計 CPA は **欠損日の広告費（分子）と GA4 本申込数（分母）の両方を除外** して集計しています。"
        )
    if ga4_missing_dates_in_paid:
        st.warning(
            f"⚠️ **GA4 データの欠損日を検知しました**（対象日：`{', '.join(ga4_missing_dates_in_paid)}`）。  \n"
            "広告費は記録されていますが同日の GA4 データが欠損しているため、期間 CPA の算出からは両側除外しています。"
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
            has_valid_main_cpa = bool(res.paid_cpa_daily_df["cpa_ga4"].notna().any())
            if not has_valid_main_cpa:
                st.info(
                    "選択期間は広告データ欠損（または GA4 本申込 0 件）のため、日次 CPA グラフを表示できません。"
                )
            else:
                smooth_cpa_main = st.checkbox(
                    "7 日移動平均で傾向を表示（主指標 CPA）",
                    value=False,
                    key="dashboard_smooth_cpa_main",
                )
                cpa_main_plot = res.paid_cpa_daily_df.copy()
                if smooth_cpa_main:
                    cpa_main_plot = _apply_rolling_7d(cpa_main_plot, "channel_group", "cpa_ga4")
                fig_cpa_main = px.line(
                    cpa_main_plot,
                    x="date",
                    y="cpa_ga4",
                    color="channel_group",
                    color_discrete_map=CHANNEL_COLOR_MAP,
                    markers=not smooth_cpa_main,
                    title=f"有料チャネル別 日次 CPA 推移 {BADGE_CPA_GA4}"
                    + ("（7日移動平均）" if smooth_cpa_main else ""),
                    labels={"date": "日付", "cpa_ga4": "CPA (円)", "channel_group": "有料チャネル"},
                )
                fig_cpa_main.update_traces(connectgaps=False)
                marker_dates = sorted(set(visible_missing_ad_dates) | set(ga4_missing_dates_in_paid))
                if marker_dates:
                    _add_missing_date_markers(fig_cpa_main, marker_dates)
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
                    "期間 CPA": [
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
                        "GA4本申込": [
                            LABEL_MISSING if gm else fmt_int(v)
                            for v, gm in zip(
                                res.paid_cpa_daily_df["application_submit"],
                                res.paid_cpa_daily_df["is_ga4_missing"],
                            )
                        ],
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
            "計算式: `広告費 ÷ 媒体申告 CV`。GA4 では分離できない **Meta 広告と X 広告の比較** に有効です。"
            "各媒体のアトリビューション重複・推定補完・クリック日基準集計などにより、媒体申告 CV は GA4 有料本申込より 1.12〜1.20 倍多く出やすく、"
            "主指標 CPA より安めに表示される点にご注意ください。"
        )
        if res.platform_daily_df.empty:
            st.info("選択中のチャネルまたは期間に広告媒体データがありません。")
        else:
            has_valid_sub_cpa = bool(res.platform_daily_df["cpa_platform"].notna().any())
            if not has_valid_sub_cpa:
                st.info(
                    "選択期間は広告データ欠損（または媒体申告 CV 0 件）のため、日次 媒体 CPA グラフを表示できません。"
                )
            else:
                smooth_cpa_sub = st.checkbox(
                    "7 日移動平均で傾向を表示（媒体別 CPA）",
                    value=False,
                    key="dashboard_smooth_cpa_sub",
                )
                cpa_sub_plot = res.platform_daily_df.copy()
                if smooth_cpa_sub:
                    cpa_sub_plot = _apply_rolling_7d(cpa_sub_plot, "platform", "cpa_platform")
                fig_cpa_sub = px.line(
                    cpa_sub_plot,
                    x="date",
                    y="cpa_platform",
                    color="platform",
                    color_discrete_map=PLATFORM_COLOR_MAP,
                    markers=not smooth_cpa_sub,
                    title=f"広告媒体別 日次 CPA 推移 {BADGE_CPA_PLATFORM}"
                    + ("（7日移動平均）" if smooth_cpa_sub else ""),
                    labels={"date": "日付", "cpa_platform": "媒体 CPA (円)", "platform": "広告媒体"},
                )
                fig_cpa_sub.update_traces(connectgaps=False)
                if visible_missing_ad_dates:
                    _add_missing_date_markers(fig_cpa_sub, visible_missing_ad_dates)
                fig_cpa_sub.update_layout(
                    hovermode="x unified",
                    height=340,
                    margin=dict(t=50, b=30, l=40, r=20),
                )
                st.plotly_chart(fig_cpa_sub, width="stretch")

            plat_sum_tbl = pd.DataFrame(
                {
                    "広告媒体": res.platform_summary_df["platform"],
                    "対応チャネル": res.platform_summary_df["mapped_channel"],
                    "対象日数": res.platform_summary_df["recorded_days"].map(
                        lambda v: f"{int(v)} 日"
                    ),
                    "表示回数": res.platform_summary_df["impressions"].map(fmt_int),
                    "クリック数": res.platform_summary_df["clicks"].map(fmt_int),
                    "CTR": res.platform_summary_df["ctr"].map(
                        lambda v: fmt_pct(v, 2, LABEL_NOT_CALCULABLE)
                    ),
                    "CPC": res.platform_summary_df["cpc"].map(
                        lambda v: fmt_jpy(v, LABEL_NOT_CALCULABLE)
                    ),
                    "広告費": res.platform_summary_df["cost_jpy"].map(fmt_jpy),
                    "媒体申告CV": res.platform_summary_df["platform_conversions"].map(fmt_int),
                    "期間 媒体CPA": [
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
