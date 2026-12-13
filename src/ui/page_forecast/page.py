"""O-3（着地予測・フォーキャスト）ページ描画モジュール（🔮 着地予測）。"""

from __future__ import annotations

from typing import Callable

import streamlit as st

from src.analytics.constants import BADGE_ACTUAL, BADGE_ESTIMATE, BADGE_VERIFICATION
from src.analytics.forecast import (
    FORECAST_STATUS_OK,
    ForecastAnalysisResult,
    TermForecastResult,
)
from src.ui.components import (
    get_active_db_path,
    load_forecast_analysis_cached,
    load_forecast_backtest_cached,
    load_sidebar_context_cached,
    render_conclusion_banner,
    render_empty_db_guide,
    render_missing_reference_date_guide,
    render_page_guide,
    render_section_footer,
    render_section_header,
)
from src.ui.page_forecast.charts import build_forecast_trajectory_figure
from src.ui.page_forecast.helpers import (
    build_active_forecast_table,
    build_backtest_summary_table,
    evaluate_forecast_banner,
    format_backtest_headline_summary,
    format_outlook_badge,
    render_forecast_kpi_cards,
)

PAGE_ID_FORECAST = "forecast"


def _sync_forecast_term_selection(active_results: tuple[TermForecastResult, ...]) -> str:
    """ページ進入・他画面遷移時の募集中講座選択状態を同期する。"""
    just_entered = st.session_state.get("last_rendered_page") != PAGE_ID_FORECAST
    st.session_state["last_rendered_page"] = PAGE_ID_FORECAST

    term_ids = [r.term_id for r in active_results]
    pending_tid = st.session_state.pop("pending_term_id", None)
    if pending_tid and pending_tid in term_ids:
        st.session_state["selected_term_id"] = pending_tid
        st.session_state["forecast_term_select"] = pending_tid
    elif just_entered or st.session_state.get("forecast_term_select") not in term_ids:
        shared_tid = st.session_state.get("selected_term_id")
        if shared_tid in term_ids:
            st.session_state["forecast_term_select"] = shared_tid
        else:
            default_tid = next(
                (r.term_id for r in active_results if r.status == FORECAST_STATUS_OK),
                term_ids[0],
            )
            st.session_state["forecast_term_select"] = default_tid
            st.session_state["selected_term_id"] = default_tid

    labels = {
        r.term_id: f"{r.course_name} ({r.term_id}) [{format_outlook_badge(r.outlook_status)}]"
        for r in active_results
    }
    chosen_tid = st.selectbox(
        "詳細予測・軌道を確認する募集中講座を選択",
        options=term_ids,
        format_func=lambda tid: labels[tid],
        key="forecast_term_select",
    )
    st.session_state["selected_term_id"] = chosen_tid
    return chosen_tid


def _render_section1_overview(
    analysis: ForecastAnalysisResult,
    *,
    on_open_dashboard: Callable[[str], None] | None,
    on_open_funnel: Callable[[str], None] | None,
) -> TermForecastResult | None:
    """セクション 1：募集中講座の着地見込み一覧と選択講座の KPI カード。"""
    active = analysis.active_results
    ref_date = analysis.reference_date
    selected_res: TermForecastResult | None = None

    with st.container(border=True, key="card_forecast_overview"):
        render_section_header(
            title=f"1. このまま進むと何件で着地しそうか？（募集中一覧｜基準日 {ref_date}）",
            badges=[BADGE_ACTUAL, BADGE_ESTIMATE],
            box_variant="actual",
        )
        if not active:
            st.info(f"基準日（{ref_date}）時点で募集中の講座はありません。")
            return None

        table_df = build_active_forecast_table(active)
        st.dataframe(table_df, width="stretch", hide_index=True)

        chosen_tid = _sync_forecast_term_selection(active)
        selected_res = next((r for r in active if r.term_id == chosen_tid), active[0])

        render_forecast_kpi_cards(selected_res)
        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

        if selected_res.status != FORECAST_STATUS_OK:
            st.warning(f"⚠️ **{selected_res.course_name} ({selected_res.term_id})**：{selected_res.status_reason}")
        elif selected_res.uses_linear_fallback:
            st.info(f"ℹ️ **暫定線形外挿**：{selected_res.fallback_reason}")

        col_sp, col_dash, col_fun = st.columns([2.6, 1.8, 1.4])
        with col_dash:
            if on_open_dashboard is not None and st.button(
                "📈 チャネル別ダッシュボード →",
                type="primary",
                width="stretch",
                key="forecast_open_dashboard_btn",
            ):
                on_open_dashboard(selected_res.term_id)
                st.rerun()
        with col_fun:
            if on_open_funnel is not None and st.button(
                "🔍 ファネル分析 →",
                width="stretch",
                key="forecast_open_funnel_btn",
            ):
                on_open_funnel(selected_res.term_id)
                st.rerun()
        _ = col_sp

        ref_cnt = len(analysis.reference_term_ids)
        excl_cnt = len(analysis.excluded_reference_terms)
        render_section_footer(
            short_note=(
                f"基準日 {ref_date} ｜ 確定実績は申込システム実測、着地見込み・過去形状の幅は推定値"
                f"（参照完了回 {ref_cnt} 回・除外 {excl_cnt} 回、欠損日 0 補完なし）。"
                "※ 過去形状の幅は過去の推移形のみから算出した目安であり、広告・告知などの外的要因によるブレは含みません。"
            ),
            popover_label="❓ 判定・用語の補足",
            popover_md=(
                "- **到達見込みの区分（着地予測独自）**：🟢 目標達成見込み（標準予測 ≥ 目標）／ 🟡 ボーダー（幅次第：標準予測 < 目標 かつ 幅上限 ≥ 目標、幅算出不可時は達成率 95% 以上）／ 🔴 目標未達見込み。\n"
                "- **目標進捗一覧との違い**：目標進捗一覧の「順調」は過去ペース比 R ≥ 0.95 であり目標 100% 達成を保証しません。本画面では締切時の目標過不足（見込み − 目標）を直接判定します。\n"
                "- **ガード条件**：データ未取得・欠損日あり・経過 7 日未満または 10% 未満・実績 0 件・カーブ累積シェア 2% 未満の場合は無理に点予測を出しません。"
            ),
        )
    return selected_res


def _render_section2_trajectory(selected_res: TermForecastResult) -> None:
    """セクション 2：選択講座の締切までの累積積み上げ軌道と R-A シナリオ幅。"""
    with st.container(border=True, key="card_forecast_trajectory"):
        render_section_header(
            title=f"2. 締切までにどう積み上がる見込みか？（{selected_res.course_name} {selected_res.term_id}）",
            badges=[BADGE_ACTUAL, BADGE_ESTIMATE],
            box_variant="ga4",
        )
        if selected_res.status != FORECAST_STATUS_OK or not selected_res.daily_trajectory:
            st.info(f"選択講座は予測軌道を描画できません：{selected_res.status_reason}")
        else:
            fig = build_forecast_trajectory_figure(selected_res)
            st.plotly_chart(fig, width="stretch", config={"displaylogo": False})

        if selected_res.status != FORECAST_STATUS_OK:
            model_formula = f"算出保留（{selected_res.status_reason}）"
            range_note = "過去形状の幅は未算出"
        else:
            model_formula = (
                "線形予測 = 確定実績 ÷ 経過割合"
                if selected_res.uses_linear_fallback
                else "標準予測 = 確定実績 ÷ 過去標準カーブ S(p)"
            )
            range_note = (
                f"過去 {len(selected_res.valid_range_term_ids)} 回の推移形状のみから算出した幅（除外 {len(selected_res.excluded_range_terms)} 回／広告・告知等の外的要因によるブレや統計的信頼区間ではありません）"
                if selected_res.range_available
                else f"過去形状の幅は非表示（有効 {len(selected_res.valid_range_term_ids)} 回 < 2 回）"
            )
        render_section_footer(
            short_note=(
                f"対象: {selected_res.course_name} ({selected_res.term_id}) ｜ 基準日: {selected_res.reference_date} ｜ "
                f"計算式: {model_formula} ｜ {range_note} ｜ 欠損日の 0 補完なし。"
            ),
            popover_label="❓ 計算式・幅の定義",
            popover_md=(
                "- **標準予測（モデル M1）**：完了済み過去回の累積シェア中央値 $S(p)$ を用い、基準日実績 $C(t)$ から $C(t) / S(p_t)$ で着地を推定し、残余日次シェア増分 $\\Delta S_d$ で締切まで配分します。\n"
                "- **過去形状の幅（R-A レンジ）**：完了済み各回 $i$ の個別カーブ $S_i(p)$（基準日時点シェア 2% 以上のみ有効）を当てはめた場合の $\\text{min}〜\\text{max}$ です。統計的な信頼区間や将来の保証ではありません。\n"
                "- **外的要因の注意**：大型告知・広告予算増減・障害などの外的要因により、過去の形状から外れる場合があります。"
            ),
        )


@st.fragment
def _render_section3_backtest_fragment(db_path_str: str, ref_date: str) -> None:
    """セクション 3：明示ボタン実行によるバックテスト要約（初期描画では未実行）。"""
    with st.container(border=True, key="card_forecast_backtest"):
        render_section_header(
            title="3. 過去データでどれくらい当たっているか？（過去検証）",
            badges=[BADGE_VERIFICATION],
            box_variant="cpa",
        )
        state_key = f"forecast_bt_visible_{ref_date}"
        if st.button(
            "🧪 過去検証（バックテスト）を実行して精度を表示",
            key="forecast_run_backtest_btn",
        ):
            st.session_state[state_key] = True

        if not st.session_state.get(state_key, False):
            st.caption("※ 初期表示を高速に保つため、ボタンを押したときにのみ完了済み募集回での過去検証を実行します。")
            return

        report = load_forecast_backtest_cached(db_path_str, ref_date)
        if not report.evaluated_term_ids:
            st.info("評価対象となる完了済み募集回（全日実績あり・2 日以上・累計 > 0 件）が存在しません。")
        else:
            st.info(format_backtest_headline_summary(report))
            with st.expander(
                f"📊 評価軸・経過時点ごとの詳細精度表を開く（対象完了回 {len(report.evaluated_term_ids)} 回：{', '.join(report.evaluated_term_ids)}）",
                expanded=True,
            ):
                bt_df = build_backtest_summary_table(report)
                st.dataframe(bt_df, width="stretch", hide_index=True)

        render_section_footer(
            short_note=(
                f"基準日 {ref_date} ｜ 対象回の評価日より後の未来実績は全軸で遮断。"
                "評価日当時の予測精度は「時系列順（主評価）」を参照（1回抜き・別講座検証は後に終了した他回も含む参考比較）。"
            ),
            popover_label="❓ 評価軸・管理者向け詳細検証コマンド",
            popover_md=(
                "- **時系列順（主評価 / Expanding）**：各評価日時点で終了済みの過去回のみを参照（当時の予測精度）。\n"
                "- **1回抜き検証（LOO）**：対象回のみ除外した全完了回で形状の安定性を確認。\n"
                "- **別講座検証（LOCO）**：同一講座の全回を除外し、初見講座での精度を確認。\n"
                "- **全 5 モデル比較 CLI（管理者向け）**：`python -m src.analytics.forecast.cli --output private/forecast_backtest_report.md`"
            ),
        )


def render_page_forecast(
    on_go_import: Callable[[], None],
    on_open_dashboard: Callable[[str], None] | None = None,
    on_open_funnel: Callable[[str], None] | None = None,
) -> None:
    """画面 O-3：着地予測・フォーキャストを描画する。"""
    st.title("🔮 着地予測（フォーキャスト）")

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
        summary="募集中の講座が目標に対して何件で着地しそうかを、過去カーブ基準【推定値】と過去形状の幅で把握する画面です。",
        steps=[
            ("1. 着地見込み", "到達見込み・過去形状の幅・着地過不足"),
            ("2. 積み上げ予測", "基準日から締切までの推移と幅"),
            ("3. 過去検証", "完了済み募集回での予測精度"),
        ],
    )

    ref_date = str(summary["reference_date"])
    analysis = load_forecast_analysis_cached(str(db_path), ref_date)

    level, headline, detail = evaluate_forecast_banner(analysis)
    render_conclusion_banner(level, headline, detail)

    selected_res = _render_section1_overview(
        analysis,
        on_open_dashboard=on_open_dashboard,
        on_open_funnel=on_open_funnel,
    )
    if selected_res is not None:
        _render_section2_trajectory(selected_res)

    _render_section3_backtest_fragment(str(db_path), ref_date)
