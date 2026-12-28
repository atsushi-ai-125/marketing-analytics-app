"""画面 1：目標進捗一覧（M-3・トップ画面）。

遅れている講座を視覚的に最優先強調しつつ、過去実績 U 字カーブ判定が
外的要因で変わりうる【参考基準】であることを明示し、複数指標での総合判断を支援する。
"""

from __future__ import annotations

from typing import Callable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics.constants import (
    BADGE_ACTUAL,
    BADGE_AD_ACTUAL,
    BADGE_ESTIMATE,
    BADGE_REFERENCE_CURVE,
    BADGE_REFERENCE_LINEAR,
    LABEL_MISSING,
    PACE_DELAY_THRESHOLD,
    PACE_WARNING_THRESHOLD,
    STATUS_DELAYED,
    STATUS_INDETERMINATE,
    STATUS_NO_DATA,
    STATUS_ON_TRACK,
    STATUS_WARNING,
)
from src.analytics.forecast import TermForecastResult
from src.analytics.progress import ReferenceCurveModel
from src.ui.components import (
    fmt_float,
    fmt_int,
    fmt_jpy,
    fmt_pct,
    fmt_signed_int,
    fmt_signed_pct_pt,
    fmt_status_badge,
    format_pace_alert_threshold_note,
    get_active_db_path,
    load_alert_config_cached,
    load_forecast_analysis_cached,
    load_progress_analysis_cached,
    load_sidebar_context_cached,
    load_unacknowledged_alert_counts_cached,
    render_empty_db_guide,
    render_missing_reference_date_guide,
    render_page_guide,
    render_section_footer,
    render_section_header,
)
from src.ui.insight_panel import render_insight_panel
from src.ui.page_forecast import format_progress_forecast_cell


def _fmt_apps_cell(val: object, no_data: bool, missing_days: int) -> str:
    if no_data or val is None or pd.isna(val):
        return "未取得（—）"
    base = fmt_int(val)
    if missing_days > 0:
        return f"{base} (欠損{missing_days}日)"
    return base


def _fmt_ad_cost_cell(val: object, is_missing: bool, missing_days: int) -> str:
    if is_missing or val is None or pd.isna(val):
        return LABEL_MISSING
    base = fmt_jpy(val)
    if missing_days > 0:
        return f"{base} (欠損{missing_days}日)"
    return base


def _fmt_budget_util_cell(val: object, is_missing: bool, missing_days: int) -> str:
    if is_missing:
        return LABEL_MISSING
    base = fmt_pct(val, 1)
    if base != "—" and missing_days > 0:
        return f"{base} (欠損{missing_days}日)"
    return base


def _build_display_table(
    df: pd.DataFrame,
    is_active: bool,
    forecast_by_term: dict[str, TermForecastResult] | None = None,
) -> pd.DataFrame:
    """画面表示用に整形した進捗テーブルを返す（見出しに出所バッジがあるため列名は簡潔化）。"""
    rows = []
    for r in df.itertuples(index=False):
        apps_no_data = bool(getattr(r, "apps_no_data", False))
        apps_missing = int(getattr(r, "apps_missing_days", 0) or 0)
        ad_is_missing = bool(getattr(r, "ad_cost_is_missing", False))
        ad_missing = int(getattr(r, "ad_missing_days", 0) or 0)

        actual_txt = _fmt_apps_cell(r.actual_applications, apps_no_data, apps_missing)
        ach_txt = (
            "未取得（—）"
            if apps_no_data
            else f"{fmt_pct(r.achievement_rate, 1)} ({fmt_signed_int(r.gap_applications)}件)"
        )
        row: dict[str, object] = {
            "判定": fmt_status_badge(str(r.status)),
            "講座・募集回": f"{r.course_name} ({r.term_id})",
            "実申込 / 目標": f"{actual_txt} / {fmt_int(r.target_applications)}",
            "達成率 (差:件)": ach_txt,
        }
        if is_active:
            row["経過 (残日)"] = f"{fmt_pct(r.elapsed_ratio, 1)} (残{int(r.remaining_days)}日)"
            row["参考基準 (R)"] = (
                f"{fmt_pct(r.expected_achievement_rate, 1)} (R={fmt_float(r.pace_index, 2)})"
            )
            row["必要/7日(件/日)"] = (
                f"{fmt_float(r.required_daily_pace, 1)} / {fmt_float(r.recent_7d_avg, 1)}"
            )
            if forecast_by_term is not None:
                row["着地見込み【推定】"] = format_progress_forecast_cell(
                    forecast_by_term.get(str(r.term_id))
                )
        else:
            row["募集期間"] = f"{r.recruitment_start} 〜 {r.recruitment_end}"
            row["広告費実績"] = _fmt_ad_cost_cell(r.actual_ad_cost_jpy, ad_is_missing, ad_missing)
        row["予算消化"] = _fmt_budget_util_cell(r.budget_utilization, ad_is_missing, ad_missing)
        rows.append(row)
    return pd.DataFrame(rows)


def _render_active_comparison_chart(
    active_df: pd.DataFrame,
    curve_model: ReferenceCurveModel,
) -> None:
    """募集中講座の「現在達成率（実測）」vs「参考基準達成率」比較グラフ。"""
    labels = [f"{r.course_name} ({r.term_id})" for r in active_df.itertuples(index=False)]
    actual_pct: list[float | None] = [
        float(r.achievement_rate) * 100.0 if pd.notna(r.achievement_rate) else None
        for r in active_df.itertuples(index=False)
    ]
    expected_pct = [
        float(r.expected_achievement_rate) * 100.0 for r in active_df.itertuples(index=False)
    ]
    colors = [
        "#dc2626"
        if r.status == STATUS_DELAYED
        else (
            "#d97706"
            if r.status == STATUS_WARNING
            else ("#16a34a" if r.status == STATUS_ON_TRACK else "#64748b")
        )
        for r in active_df.itertuples(index=False)
    ]

    ref_legend = (
        "参考基準達成率【線形ペース（暫定）】"
        if curve_model.uses_linear_fallback
        else "参考基準達成率【過去実績U字カーブ】"
    )
    chart_title = (
        "募集中講座：現在達成率（実測）と参考基準達成率（線形ペース・暫定）の比較"
        if curve_model.uses_linear_fallback
        else "募集中講座：現在達成率（実測）と参考基準達成率（過去実績U字カーブ）の比較"
    )

    valid_vals = [v for v in actual_pct if v is not None] + expected_pct
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="現在達成率【申込システム実測】",
            x=labels,
            y=actual_pct,
            marker_color=colors,
            text=[f"{v:.1f}%" if v is not None else "未取得" for v in actual_pct],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name=ref_legend,
            x=labels,
            y=expected_pct,
            marker_color="#94a3b8",
            text=[f"{v:.1f}%" for v in expected_pct],
            textposition="outside",
        )
    )
    fig.update_layout(
        barmode="group",
        title=dict(text=chart_title, x=0.0, xanchor="left"),
        yaxis_title="達成率 (%)",
        yaxis_range=[0, max(max(valid_vals, default=100.0) * 1.28, 108.0)],
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5),
        height=350,
        margin=dict(t=48, b=62, l=45, r=20),
    )
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def render_page_progress(
    on_go_import: Callable[[], None],
    on_open_dashboard: Callable[[str], None],
    on_open_comparison: Callable[[str], None] | None = None,
    on_open_alerts: Callable[[], None] | None = None,
    on_navigate_insight: Callable[[str, str | None, str | None, str | None, list[str] | None], None] | None = None,
) -> None:
    """画面 1：目標進捗一覧を描画する。"""
    st.title("📊 目標進捗一覧（進捗・ギャップ確認）")

    db_path = get_active_db_path()
    ctx = load_sidebar_context_cached(str(db_path))
    summary: dict[str, object] = ctx["summary"]  # type: ignore[assignment]
    if not summary.get("has_core_data"):
        render_empty_db_guide(on_go_import)
        return
    if not summary.get("reference_date"):
        render_missing_reference_date_guide(on_go_import, summary)
        return

    render_page_guide(
        summary="本日のインサイト要約と募集中の全講座一覧から、目標に対して遅れている講座をいち早く見つけるトップ画面です。",
        steps=[
            ("1. 本日の要約", "優先課題・根拠・次の確認先"),
            ("2. 今すぐ確認すべき講座", "遅れ講座のハイライトと一覧表"),
            ("3. 終了済み講座・判定根拠", "過去実績とペース判定の計算式"),
        ],
    )

    ref_date = str(summary["reference_date"])
    progress_df, curve_model = load_progress_analysis_cached(str(db_path), ref_date)
    forecast_by_term = load_forecast_analysis_cached(str(db_path), ref_date).by_term_id

    # 未確認の Critical アラートがある場合のみ、1 行の誘導バナーを表示
    alert_counts = load_unacknowledged_alert_counts_cached(str(db_path), ref_date)
    if alert_counts.get("critical", 0) > 0:
        c_al_msg, c_al_btn = st.columns([4.2, 1.4])
        with c_al_msg:
            st.error(
                f"🔔 未確認の緊急アラートが **{alert_counts['critical']} 件** あります（基準日 {ref_date}）。"
            )
        with c_al_btn:
            if on_open_alerts is not None and st.button(
                "🔔 アラートを確認",
                type="primary",
                width="stretch",
                key="progress_open_alerts_btn",
            ):
                on_open_alerts()
                st.rerun()

    # O-2 インサイト要約（コンパクトカード：全体ブリーフィング↔講座別切替・根拠一覧・遷移連携）
    render_insight_panel(
        db_path=db_path,
        ref_date=ref_date,
        progress_df=progress_df,
        on_navigate_insight=on_navigate_insight,
    )

    # 外的要因リスクに関する簡潔な常設注記（線形フォールバック時は暫定適用を明示）
    if curve_model.uses_linear_fallback:
        st.info(
            f"**基準日: {ref_date}** ｜ 有効な完了済み募集回が 0 件のため、進捗判定は **線形ペース基準（暫定）** を適用しています。"
            "広告投下や告知等の外的要因で推移が変わるため、予算消化率やチャネル別推移とあわせて総合判断してください。"
        )
    else:
        st.info(
            f"**基準日: {ref_date}** ｜ 進捗判定は過去実績カーブによる **【参考基準】** です。"
            "広告投下や告知等の外的要因で推移が変わるため、予算消化率やチャネル別推移とあわせて総合判断してください。"
        )

    active_df = progress_df[progress_df["term_state"] == "募集中"].copy()
    finished_df = progress_df[progress_df["term_state"] != "募集中"].copy()

    # サマリー KPI（募集中講座）
    with st.container(border=True, key="card_progress_kpi"):
        c1, c2, c3, c4 = st.columns(4)
        delayed_cnt = int((active_df["status"] == STATUS_DELAYED).sum()) if not active_df.empty else 0
        warning_cnt = int((active_df["status"] == STATUS_WARNING).sum()) if not active_df.empty else 0
        ontrack_cnt = int((active_df["status"] == STATUS_ON_TRACK).sum()) if not active_df.empty else 0
        unjudged_cnt = (
            int(active_df["status"].isin([STATUS_INDETERMINATE, STATUS_NO_DATA]).sum())
            if not active_df.empty
            else 0
        )

        c1.metric("募集中講座数", f"{len(active_df)} 講座")
        c2.metric("🔴 遅れ（最優先）", f"{delayed_cnt} 講座")
        c3.metric("🟡 要注意", f"{warning_cnt} 講座")
        c4.metric("🟢 順調", f"{ontrack_cnt} 講座")
        if unjudged_cnt > 0:
            st.caption(
                f"※ 上記のほかに、申込データ未取得／欠損・参考基準 0 により **判定不可／データ未取得** となっている募集中講座が **{unjudged_cnt} 講座** あります。"
            )

    # 募集中講座セクション（カードでひと塊として分離）
    ref_badge = (
        BADGE_REFERENCE_LINEAR if curve_model.uses_linear_fallback else BADGE_REFERENCE_CURVE
    )
    alert_cfg = load_alert_config_cached()
    threshold_rule_note = (
        f"判定：R＝達成率÷参考基準（🔴 {PACE_DELAY_THRESHOLD:.2f} 未満＝遅れ ／ "
        f"🟡 {PACE_WARNING_THRESHOLD:.2f} 未満＝要注意 ／ 🟢 {PACE_WARNING_THRESHOLD:.2f} 以上＝順調）。"
        f"※ {format_pace_alert_threshold_note(alert_cfg)}"
    )
    sec_note = (
        f"実申込は申込システム確定実数、参考基準は完了済み 0 件のため線形ペース（暫定）。{threshold_rule_note}"
        if curve_model.uses_linear_fallback
        else f"実申込は申込システム確定実数、参考基準は完了済み {curve_model.sample_count} 募集回の中央累積カーブ。{threshold_rule_note}"
    )
    with st.container(border=True, key="card_progress_active"):
        render_section_header(
            title=f"1. 今すぐ対応が必要な講座（募集中・遅れ優先表示｜基準日 {ref_date}）",
            badges=[BADGE_ACTUAL, ref_badge, BADGE_AD_ACTUAL, BADGE_ESTIMATE],
            box_variant="actual",
        )

        if active_df.empty:
            st.warning("基準日時点で募集中の講座はありません。")
        else:
            # 遅れ講座のハイライト警告（2 行構造で 3 秒認知を優先）
            delayed_rows = active_df[active_df["status"] == STATUS_DELAYED]
            for r in delayed_rows.itertuples(index=False):
                budget_txt = _fmt_budget_util_cell(
                    r.budget_utilization,
                    bool(getattr(r, "ad_cost_is_missing", False)),
                    int(getattr(r, "ad_missing_days", 0) or 0),
                )
                st.error(
                    f"🔴 **進捗遅れ：{r.course_name} ({r.term_id})** — "
                    f"達成率 **{fmt_pct(r.achievement_rate, 1)}**（参考基準 {fmt_pct(r.expected_achievement_rate, 1)} / "
                    f"差 **{fmt_signed_pct_pt(r.expected_gap_pt, 1)}** / 残 {int(r.remaining_days)} 日）  \n"
                    f"必要ペース **{fmt_float(r.required_daily_pace, 1, ' 件/日')}**（直近7日平均 {fmt_float(r.recent_7d_avg, 1, ' 件/日')}）"
                    f" ｜ 経過割合 {fmt_pct(r.elapsed_ratio, 1)} に対し 予算消化率 **{budget_txt}**"
                )

            # 申込データ未取得・欠損の募集中講座があれば注意喚起
            missing_app_active = active_df[
                active_df["status"].isin([STATUS_NO_DATA, STATUS_INDETERMINATE])
            ]
            for r in missing_app_active.itertuples(index=False):
                if bool(getattr(r, "apps_no_data", False)):
                    st.warning(
                        f"⚠️ **申込実績データ未取得：{r.course_name} ({r.term_id})** — "
                        "申込 CSV が未登録のため進捗判定を行っていません（0 件とみなして「遅れ」判定はしません）。"
                    )
                elif int(getattr(r, "apps_missing_days", 0) or 0) > 0:
                    st.warning(
                        f"⚠️ **申込実績データ欠損：{r.course_name} ({r.term_id})** — "
                        f"対象期間内に未取得日が {int(r.apps_missing_days)} 日あるため判定不可としています。"
                    )

            st.dataframe(
                _build_display_table(active_df, is_active=True, forecast_by_term=forecast_by_term),
                width="stretch",
                hide_index=True,
            )
            st.caption(
                "※ 申込は募集開始直後と締切直前に伸びる U 字型推移のため、「順調」な講座でも中盤では直近 7 日平均が必要日次ペースを下回ることがあります。"
            )

            # 画面 2（チャネル別ダッシュボード）・画面 4（前回募集比較）へのワンクリック遷移導線
            if on_open_comparison is not None:
                col_sel, col_btn_dash, col_btn_cmp = st.columns([2.6, 1.7, 1.7])
            else:
                col_sel, col_btn_dash = st.columns([3, 2])
                col_btn_cmp = None
            all_term_options = [
                f"{r.course_name} ({r.term_id}) [{fmt_status_badge(str(r.status))}]"
                for r in progress_df.itertuples(index=False)
            ]
            all_term_ids = [str(r.term_id) for r in progress_df.itertuples(index=False)]
            with col_sel:
                chosen_idx = st.selectbox(
                    "詳細要因を確認する講座を選択",
                    options=list(range(len(all_term_ids))),
                    format_func=lambda i: all_term_options[i],
                    index=0,
                    key="progress_drilldown_select",
                )
            with col_btn_dash:
                st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
                if st.button("📈 チャネル別ダッシュボード →", type="primary", width="stretch"):
                    on_open_dashboard(all_term_ids[chosen_idx])
                    st.rerun()
            if col_btn_cmp is not None and on_open_comparison is not None:
                with col_btn_cmp:
                    st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
                    if st.button("🔁 前回比較 →", width="stretch"):
                        on_open_comparison(all_term_ids[chosen_idx])
                        st.rerun()

            _render_active_comparison_chart(active_df, curve_model)

            render_section_footer(
                short_note=sec_note,
                popover_label="❓ 判定の補足",
                popover_md=(
                    "- **色の意味**：🔴 遅れ（参考基準比 -10% 超）／ 🟡 要注意（-5%〜-10%）／ 🟢 順調（-5% 以内）。\n"
                    "- **U 字型推移の注意**：申込は開始直後と締切直前に伸びるため、順調な講座でも中盤では直近 7 日平均が必要日次ペースを下回ることがあります。\n"
                    "- **次のアクション**：遅れている講座を選択して「📈 チャネル別ダッシュボード →」またはサイドバーの「🔍 ファネル分析」へ進み、人数不足・申込率低下・CPA 高騰のいずれが原因かを切り分けます。"
                ),
            )

    # 募集終了・募集前講座一覧（遅延描画＋部分再描画で初回表示の転送量を削減）
    _render_finished_terms_expander(finished_df)

    # 判定基準・計算式・根拠の明示パネル（M-3 必須要件・参考カーブ図は遅延描画）
    _render_formula_reference_expander(curve_model)


@st.fragment
def _render_finished_terms_expander(finished_df: pd.DataFrame) -> None:
    """募集終了済み・募集前講座一覧を遅延描画するフラグメント。"""
    with st.expander(f"募集終了済み・募集前の講座一覧（{len(finished_df)} 件）", expanded=False):
        if finished_df.empty:
            st.write("該当する講座はありません。")
        else:
            if st.checkbox(
                f"終了・募集前講座の一覧テーブル（{len(finished_df)} 件）を表示する",
                value=False,
                key="progress_show_finished_table",
            ):
                st.dataframe(
                    _build_display_table(finished_df, is_active=False),
                    width="stretch",
                    hide_index=True,
                )


@st.fragment
def _render_formula_reference_expander(curve_model: ReferenceCurveModel) -> None:
    """判定基準・計算式・根拠パネル（重いグラフのみトグルで遅延描画）。"""
    with st.expander("📘 進捗ペース判定の計算式・しきい値・根拠を見る", expanded=False):
        excluded_md = ""
        if curve_model.excluded_terms:
            excluded_items = "、".join(
                f"`{tid}`（{reason}）" for tid, reason in curve_model.excluded_terms
            )
            excluded_md = f"\n              - 標本から除外された完了回: {excluded_items}"
        st.markdown(
            f"""
            - **使用基準**: {curve_model.description}
              - 対象となった完了済み募集回: `{", ".join(curve_model.completed_term_ids) if curve_model.completed_term_ids else "なし（線形フォールバック）"}`{excluded_md}
            - **計算式**:
              - 経過割合 $p = \\text{{経過日数}} \\div \\text{{総募集日数}}$（開始日・終了日とも当日含む）
              - 参考基準達成率 $S(p)$：{"有効な完了済み募集回が 0 件のため、暫定的に線形基準 $S(p) = p$ を適用" if curve_model.uses_linear_fallback else "全募集日の申込実績が揃った完了済み募集回について、経過割合 $p$ 時点の累積申込シェアを線形補間した値の**中央値**"}
              - 進捗ペース指数 $R = \\text{{現在達成率}} \\div S(p)$
              - 残期間必要日次ペース $= \\max(\\text{{目標申込数}} - \\text{{現在実申込数}}, 0) \\div \\text{{残日数}}$
            - **しきい値**:
              - 🔴 **遅れ**: $R < {PACE_DELAY_THRESHOLD:.2f}$（参考基準比 -10% 超の遅れ）
              - 🟡 **要注意**: ${PACE_DELAY_THRESHOLD:.2f} \\le R < {PACE_WARNING_THRESHOLD:.2f}$（参考基準比 -5%〜-10%）
              - 🟢 **順調**: $R \\ge {PACE_WARNING_THRESHOLD:.2f}$
            - **根拠と限界**:
              - 提供データの完了済み 5 募集回はいずれも「募集開始直後」と「締切直前」に申込が集中する **U 字型カーブ** を描いています（経過 50% 時点で累積約 46〜49%、経過 67% 時点で約 61%）。単純線形比較では正常な講座でも中盤に遅れ警告が出やすいため、過去実績カーブを参考基準に採用しました。
              - 一方で、広告出稿タイミング・告知施策・季節や市況などの外的要因で過去と異なる推移になりうるため、必ず他の指標やチャネル別推移とあわせて確認する運用とします。
            """
        )
        if st.checkbox(
            "参考基準カーブ S(p) の比較グラフを表示する",
            value=False,
            key="progress_show_curve_chart",
        ):
            curve_df = curve_model.to_summary_dataframe(steps=10)
            fig_curve = go.Figure()
            if curve_model.uses_linear_fallback:
                fig_curve.add_trace(
                    go.Scatter(
                        x=curve_df["elapsed_ratio"] * 100,
                        y=curve_df["linear_share"] * 100,
                        mode="lines+markers",
                        name="暫定基準：線形ペースライン S(p)=p",
                        line=dict(color="#1d4ed8", width=3, dash="dash"),
                    )
                )
                curve_title = "暫定基準：線形ペースライン S(p) = p（有効な完了回が蓄積されると過去実績カーブへ自動切替）"
            else:
                fig_curve.add_trace(
                    go.Scatter(
                        x=curve_df["elapsed_ratio"] * 100,
                        y=curve_df["median_share"] * 100,
                        mode="lines+markers",
                        name="過去実績中央カーブ S(p)【参考基準】",
                        line=dict(color="#1d4ed8", width=3),
                    )
                )
                fig_curve.add_trace(
                    go.Scatter(
                        x=curve_df["elapsed_ratio"] * 100,
                        y=curve_df["linear_share"] * 100,
                        mode="lines",
                        name="単純線形ライン（比較用）",
                        line=dict(color="#94a3b8", dash="dash"),
                    )
                )
                curve_title = "参考基準カーブ S(p) と単純線形ラインの比較"
            fig_curve.update_layout(
                title=curve_title,
                xaxis_title="募集期間の経過割合 (%)",
                yaxis_title="累積申込シェア (%)",
                height=300,
                margin=dict(t=45, b=30, l=40, r=20),
            )
            st.plotly_chart(fig_curve, width="stretch")
