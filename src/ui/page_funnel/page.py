"""画面 3：キーイベント別ファネル分析（R-1）のメイン描画エントリ。"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd
import streamlit as st

from src.analytics.constants import GRANULARITY_ROLLING_7D
from src.analytics.funnel import compute_funnel_volume_context
from src.analytics.service import evaluate_funnel_conclusion
from src.ui.components import (
    get_active_db_path,
    load_dashboard_analysis_cached,
    load_funnel_auxiliary_cached,
    load_progress_analysis_cached,
    load_sidebar_context_cached,
    render_conclusion_banner,
    render_empty_db_guide,
    render_missing_reference_date_guide,
    render_page_guide,
)
from src.ui.page_funnel.filters import (
    PAGE_ID_FUNNEL,
    _init_funnel_term_state,
    _render_funnel_channel_granularity_card,
    _render_funnel_top_filter_card,
)
from src.ui.page_funnel.layer1 import _render_layer1_overall_funnel
from src.ui.page_funnel.layer2 import _render_layer2_channel_structure_fragment
from src.ui.page_funnel.layer3 import _render_layer3_dual_timeseries_fragment


def _render_funnel_diagnosis_guide_expander() -> None:
    """画面下部の診断ガイド・指標定義・本番導入フォールバック説明を描画する。"""
    with st.expander("📖 ファネル分析の見方（3 軸診断ガイド）・指標定義・本番導入時の設計", expanded=False):
        st.markdown(
            """
            #### 原因を切り分ける 3 つの軸
            1. **段階（上段 ① vs 下段 ②）**: LP→フォーム遷移（①）の悪化か、フォーム→本申込（②）の悪化かを確認します。
            2. **広がり（全チャネル共通 vs 単一チャネル）**: 個別チャネル線を重ねて、全チャネル一斉に悪化した障害（例：`A-2026A` の 8/12〜16）か、特定チャネル固有の事象＋構成比変化（例：`C-2026` の 6/20〜21 Organic Social）かを切り分けます。
            3. **量の変化（入口ボリューム）**: 転換率 ①・② が平常水準でも、「1. 全体の状況」の「必要日次セッション数【推定値】」を大きく下回っている場合（例：`D-2026A`）は、LP 改修ではなく集客量・広告投下の拡大が優先課題となります。

            #### 本番環境で GA4 本申込イベントが無い場合の設計方針
            - 本アプリは提供ダミーデータ仕様に従い、チャネル別 3 段階（`sessions → form_start → application_submit`）を表示しつつ、全体ファネル第 3 段に申込システム実数【申込システム実測】を並置しています。
            - 本番環境で外部遷移先（Omnicampus）の本申込が GA4 で計測できない場合は、チャネル別は **2 段階（LP到達 → フォーム遷移）** に切り替え、本申込は **講座全体の申込システム実数【申込システム実測】** で突合する構成へそのまま移行できます。
            """
        )


def _load_funnel_page_data(
    db_path: Path | str,
    selected_term_id: str,
    term_row: pd.Series,
    start_str: str,
    end_str: str,
    selected_channels: list[str],
    ref_date: str,
) -> tuple[object, dict[str, object], object]:
    """画面 3 で使用する集計結果・補助データ・入口ボリューム文脈を読み込んで返す。"""
    res = load_dashboard_analysis_cached(
        str(db_path),
        term_id=selected_term_id,
        start_date=start_str,
        end_date=end_str,
        selected_channels=tuple(selected_channels),
        reference_date=ref_date,
    )
    aux = load_funnel_auxiliary_cached(str(db_path), selected_term_id, ref_date)
    progress_df, _ = load_progress_analysis_cached(str(db_path), ref_date)
    prog_matches = progress_df[progress_df["term_id"] == selected_term_id]
    progress_row = prog_matches.iloc[0] if not prog_matches.empty else None

    volume_ctx = compute_funnel_volume_context(
        term_id=selected_term_id,
        selected_period_total_sessions=res.overall.total_sessions,
        selected_period_ga4_days=int(res.overall.ga4_active_days),
        term_all_ch_daily_sessions_df=aux["term_all_ch_daily_sessions"],  # type: ignore[arg-type]
        term_overall_actual_cvr=aux["term_overall_actual_cvr"],  # type: ignore[arg-type]
        progress_row=progress_row,
        completed_overall_summaries_df=aux["completed_overall_summaries"],  # type: ignore[arg-type]
        reference_date=ref_date,
        term_recruitment_end=str(term_row["recruitment_end"]),
    )
    return res, aux, volume_ctx


def _render_funnel_layers(
    master_df: pd.DataFrame,
    selected_term_id: str,
    term_row: pd.Series,
    period_label: str,
    selected_channels: list[str],
    granularity: str,
    ref_date: str,
    res: object,
    aux: dict[str, object],
    volume_ctx: object,
    conclusion_slot: object,
    layer1_container: object,
) -> None:
    """結論バナーおよび第 1〜第 3 層を描画する。"""
    course_name = str(term_row["course_name"])
    rec_start = str(term_row["recruitment_start"])
    rec_end = str(term_row["recruitment_end"])

    banner_hide_unassigned = bool(st.session_state.get("funnel_hide_unassigned", True))
    st.session_state["_funnel_prev_hide_unassigned"] = banner_hide_unassigned
    conclusion = evaluate_funnel_conclusion(
        res=res,  # type: ignore[arg-type]
        volume_ctx=volume_ctx,  # type: ignore[arg-type]
        course_name=course_name,
        selected_channels=selected_channels,
        hide_unassigned=banner_hide_unassigned,
    )
    with conclusion_slot.container():  # type: ignore[attr-defined]
        render_conclusion_banner(
            level=conclusion.level,
            headline=conclusion.headline,
            detail=conclusion.detail,
        )

    with layer1_container:  # type: ignore[attr-defined]
        if res.overall.includes_out_of_period:  # type: ignore[attr-defined]
            st.warning(
                f"選択期間（{period_label}）に**募集期間外（{rec_start}〜{rec_end} の外）**が含まれています。"
                "募集期間外はフォーム閉鎖中のため転換率が低く表示されます。"
            )
        _render_layer1_overall_funnel(
            res=res,  # type: ignore[arg-type]
            volume_ctx=volume_ctx,  # type: ignore[arg-type]
            course_name=course_name,
            period_label=period_label,
            excluded_overlap_days=int(aux.get("excluded_overlap_days", 0)),
        )

    with st.container(border=True, key="card_funnel_layer2"):
        _render_layer2_channel_structure_fragment(
            channel_summary_df=res.channel_summary_df,  # type: ignore[attr-defined]
            master_df=master_df,
            term_channel_summaries_df=aux["term_channel_summaries"],  # type: ignore[arg-type]
            term_id=selected_term_id,
            course_name=course_name,
            period_label=period_label,
            reference_date=ref_date,
        )

    with st.container(border=True, key="card_funnel_layer3"):
        ch_src_df = (
            res.rolling_channel_daily_df  # type: ignore[attr-defined]
            if granularity == GRANULARITY_ROLLING_7D and not res.rolling_channel_daily_df.empty  # type: ignore[attr-defined]
            else res.channel_daily_df  # type: ignore[attr-defined]
        )
        _render_layer3_dual_timeseries_fragment(
            channel_daily_df=ch_src_df,
            granularity=granularity,
            display_start_date=res.overall.start_date,  # type: ignore[attr-defined]
            display_end_date=res.overall.end_date,  # type: ignore[attr-defined]
            gap_dates=res.calendar_gap_dates,  # type: ignore[attr-defined]
            course_name=course_name,
            period_label=period_label,
        )


def render_page_funnel(
    on_go_import: Callable[[], None],
    on_open_dashboard: Callable[[str], None] | None = None,
) -> None:
    """画面 3：キーイベント別ファネル分析（R-1）を描画する。"""
    st.title("🔍 ファネル分析（キーイベント別転換率）")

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
        summary="講座 LP から申込完了までのどの段階で人が減っているかを診断する画面です（上から順に確認します）。",
        steps=[
            ("1. 全体の状況", "人数不足か、申込率の低下か"),
            ("2. チャネル別の特徴", "どの流入元が強く、どこに余地があるか"),
            ("3. 時期別の変化", "いつ・どの段階で急に悪化したか"),
        ],
    )

    master_df: pd.DataFrame = ctx["master"]  # type: ignore[assignment]
    ref_date = str(summary["reference_date"])
    just_entered = _init_funnel_term_state(list(master_df["term_id"]))

    selected_term_id, term_row, lp_channels, start_str, end_str = _render_funnel_top_filter_card(
        db_path=db_path,
        master_df=master_df,
        ref_date=ref_date,
        just_entered=just_entered,
        on_open_dashboard=on_open_dashboard,
    )
    if start_str is None or end_str is None:
        st.info("集計期間が未選択です。上の **「② 集計期間を選択」** から開始日・終了日を選択してください。")
        return

    # 冒頭の「いまの結論サマリー」スロットおよび第 1 層カード（③チャネル絞り込みより上に配置）
    conclusion_slot = st.empty()
    layer1_container = st.container(border=True, key="card_funnel_layer1")

    selected_channels, granularity = _render_funnel_channel_granularity_card(
        selected_term_id=selected_term_id,
        lp_channels=lp_channels,
        just_entered=just_entered,
    )

    res, aux, volume_ctx = _load_funnel_page_data(
        db_path, selected_term_id, term_row, start_str, end_str, selected_channels, ref_date
    )
    _render_funnel_layers(
        master_df=master_df,
        selected_term_id=selected_term_id,
        term_row=term_row,
        period_label=f"{start_str}〜{end_str}",
        selected_channels=selected_channels,
        granularity=granularity,
        ref_date=ref_date,
        res=res,
        aux=aux,
        volume_ctx=volume_ctx,
        conclusion_slot=conclusion_slot,
        layer1_container=layer1_container,
    )
    _render_funnel_diagnosis_guide_expander()
