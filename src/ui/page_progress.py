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
    BADGE_REFERENCE_CURVE,
    PACE_DELAY_THRESHOLD,
    PACE_WARNING_THRESHOLD,
    STATUS_DELAYED,
    STATUS_ON_TRACK,
    STATUS_WARNING,
)
from src.analytics.progress import compute_term_progress_table
from src.ui.components import (
    fmt_float,
    fmt_int,
    fmt_jpy,
    fmt_pct,
    fmt_signed_int,
    fmt_signed_pct_pt,
    fmt_status_badge,
    get_active_db_path,
    load_all_tables_cached,
    render_empty_db_guide,
    render_section_header,
)


def _build_display_table(df: pd.DataFrame, is_active: bool) -> pd.DataFrame:
    """画面表示用に整形した進捗テーブルを返す（見出しに出所バッジがあるため列名は簡潔化）。"""
    rows = []
    for r in df.itertuples(index=False):
        row: dict[str, object] = {
            "判定": fmt_status_badge(str(r.status)),
            "講座・募集回": f"{r.course_name} ({r.term_id})",
            "目標": fmt_int(r.target_applications),
            "実申込": fmt_int(r.actual_applications),
            "目標差": fmt_signed_int(r.gap_applications),
            "達成率": fmt_pct(r.achievement_rate, 1),
        }
        if is_active:
            row["経過 (残日数)"] = f"{fmt_pct(r.elapsed_ratio, 1)} (残{int(r.remaining_days)}日)"
            row["参考基準"] = fmt_pct(r.expected_achievement_rate, 1)
            row["基準差"] = fmt_signed_pct_pt(r.expected_gap_pt, 1)
            row["指数 R"] = fmt_float(r.pace_index, 2)
            row["必要/日"] = fmt_float(r.required_daily_pace, 1, " 件")
            row["直近7日/日"] = fmt_float(r.recent_7d_avg, 1, " 件")
        else:
            row["募集期間"] = f"{r.recruitment_start} 〜 {r.recruitment_end}"
            row["広告費実績"] = fmt_jpy(r.actual_ad_cost_jpy)
        row["予算消化"] = fmt_pct(r.budget_utilization, 1)
        rows.append(row)
    return pd.DataFrame(rows)


def _render_active_comparison_chart(active_df: pd.DataFrame) -> None:
    """募集中講座の「現在達成率（実測）」vs「参考基準達成率（過去U字カーブ）」比較グラフ。"""
    labels = [f"{r.course_name} ({r.term_id})" for r in active_df.itertuples(index=False)]
    actual_pct = [float(r.achievement_rate) * 100.0 for r in active_df.itertuples(index=False)]
    expected_pct = [
        float(r.expected_achievement_rate) * 100.0 for r in active_df.itertuples(index=False)
    ]
    colors = [
        "#dc2626" if r.status == STATUS_DELAYED else ("#d97706" if r.status == STATUS_WARNING else "#16a34a")
        for r in active_df.itertuples(index=False)
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="現在達成率【申込システム実測】",
            x=labels,
            y=actual_pct,
            marker_color=colors,
            text=[f"{v:.1f}%" for v in actual_pct],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="参考基準達成率【過去実績U字カーブ】",
            x=labels,
            y=expected_pct,
            marker_color="#94a3b8",
            text=[f"{v:.1f}%" for v in expected_pct],
            textposition="outside",
        )
    )
    fig.update_layout(
        barmode="group",
        title="募集中講座：現在達成率（実測）と参考基準達成率（過去実績U字カーブ）の比較",
        yaxis_title="達成率 (%)",
        yaxis_range=[0, max(max(actual_pct + expected_pct, default=100.0) * 1.25, 100.0)],
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=340,
        margin=dict(t=60, b=30, l=40, r=20),
    )
    st.plotly_chart(fig, width="stretch")


def render_page_progress(
    on_go_import: Callable[[], None],
    on_open_dashboard: Callable[[str], None],
) -> None:
    """画面 1：目標進捗一覧を描画する。"""
    st.title("📊 目標進捗・ギャップ一覧")

    db_path = get_active_db_path()
    data = load_all_tables_cached(str(db_path))
    summary: dict[str, object] = data["summary"]  # type: ignore[assignment]
    if not summary.get("has_core_data"):
        render_empty_db_guide(on_go_import)
        return

    master_df: pd.DataFrame = data["master"]  # type: ignore[assignment]
    apps_df: pd.DataFrame = data["apps"]  # type: ignore[assignment]
    ads_df: pd.DataFrame = data["ads"]  # type: ignore[assignment]
    ref_date = str(summary["reference_date"])

    progress_df, curve_model = compute_term_progress_table(
        master_df=master_df,
        apps_df=apps_df,
        ads_df=ads_df,
        reference_date=ref_date,
    )

    # 外的要因リスクに関する簡潔な常設注記（詳細は下部パネルに集約し 3 秒認知を優先）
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

        c1.metric("募集中講座数", f"{len(active_df)} 講座")
        c2.metric("🔴 遅れ（要優先確認）", f"{delayed_cnt} 講座")
        c3.metric("🟡 要注意", f"{warning_cnt} 講座")
        c4.metric("🟢 順調", f"{ontrack_cnt} 講座")

    # 募集中講座セクション（カードでひと塊として分離）
    with st.container(border=True, key="card_progress_active"):
        render_section_header(
            title=f"募集中講座の進捗状況（遅れ優先表示｜基準日 {ref_date}）",
            badges=[BADGE_ACTUAL, BADGE_REFERENCE_CURVE, BADGE_AD_ACTUAL],
            note="実申込は申込システム確定実数、参考基準は完了済み募集回の中央累積カーブです。",
            box_variant="actual",
        )

        if active_df.empty:
            st.warning("基準日時点で募集中の講座はありません。")
        else:
            # 遅れ講座のハイライト警告（2 行構造で 3 秒認知を優先）
            delayed_rows = active_df[active_df["status"] == STATUS_DELAYED]
            for r in delayed_rows.itertuples(index=False):
                st.error(
                    f"🔴 **進捗遅れ：{r.course_name} ({r.term_id})** — "
                    f"達成率 **{fmt_pct(r.achievement_rate, 1)}**（参考基準 {fmt_pct(r.expected_achievement_rate, 1)} / "
                    f"差 **{fmt_signed_pct_pt(r.expected_gap_pt, 1)}** / 残 {int(r.remaining_days)} 日）  \n"
                    f"必要ペース **{fmt_float(r.required_daily_pace, 1, ' 件/日')}**（直近7日平均 {fmt_float(r.recent_7d_avg, 1, ' 件/日')}）"
                    f" ｜ 経過割合 {fmt_pct(r.elapsed_ratio, 1)} に対し 予算消化率 **{fmt_pct(r.budget_utilization, 1)}**"
                )

            st.dataframe(
                _build_display_table(active_df, is_active=True),
                width="stretch",
                hide_index=True,
            )
            st.caption(
                "※ 申込は募集開始直後と締切直前に伸びる U 字型推移のため、「順調」な講座でも中盤では直近 7 日平均が必要日次ペースを下回ることがあります。"
            )

            # 画面 2（チャネル別ダッシュボード）へのワンクリック遷移導線
            col_sel, col_btn = st.columns([3, 2])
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
            with col_btn:
                st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
                if st.button("📈 選択講座の詳細推移を見る →", type="primary", width="stretch"):
                    on_open_dashboard(all_term_ids[chosen_idx])
                    st.rerun()

            _render_active_comparison_chart(active_df)

    # 募集終了・募集前講座一覧（デフォルト折りたたみで画面下部をすっきりさせる）
    with st.expander(f"募集終了済み・募集前の講座一覧（{len(finished_df)} 件）", expanded=False):
        if finished_df.empty:
            st.write("該当する講座はありません。")
        else:
            st.dataframe(
                _build_display_table(finished_df, is_active=False),
                width="stretch",
                hide_index=True,
            )

    # 判定基準・計算式・根拠の明示パネル（M-3 必須要件）
    with st.expander("📘 進捗ペース判定の計算式・しきい値・根拠を見る", expanded=False):
        st.markdown(
            f"""
            - **使用基準**: {curve_model.description}
              - 対象となった完了済み募集回: `{", ".join(curve_model.completed_term_ids) if curve_model.completed_term_ids else "なし（線形フォールバック）"}`
            - **計算式**:
              - 経過割合 $p = \\text{{経過日数}} \\div \\text{{総募集日数}}$（開始日・終了日とも当日含む）
              - 参考基準達成率 $S(p)$：完了済み募集回それぞれについて、経過割合 $p$ 時点の累積申込シェアを線形補間した値の**中央値**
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
        curve_df = curve_model.to_summary_dataframe(steps=10)
        fig_curve = go.Figure()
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
        fig_curve.update_layout(
            title="参考基準カーブ S(p) と単純線形ラインの比較",
            xaxis_title="募集期間の経過割合 (%)",
            yaxis_title="累積申込シェア (%)",
            height=300,
            margin=dict(t=45, b=30, l=40, r=20),
        )
        st.plotly_chart(fig_curve, width="stretch")
