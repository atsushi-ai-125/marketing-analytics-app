"""O-3（着地予測・フォーキャスト）UI 表示フォーマット・結論バナー・KPI カード補助。"""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from src.analytics.constants import BADGE_ACTUAL, BADGE_ESTIMATE
from src.analytics.forecast import (
    BacktestReport,
    EVAL_AXES,
    EVAL_AXIS_EXPANDING,
    EVAL_AXIS_LOCO,
    EVAL_AXIS_LOO,
    FORECAST_STATUS_INSUFFICIENT_CURVE_SHARE,
    FORECAST_STATUS_INSUFFICIENT_HISTORY,
    FORECAST_STATUS_MISSING_DATA,
    FORECAST_STATUS_NO_DATA,
    FORECAST_STATUS_OK,
    FORECAST_STATUS_ZERO_ACTUAL,
    ForecastAnalysisResult,
    MODEL_M1,
    NOMINAL_EVAL_RATIOS,
    OUTLOOK_BELOW_TARGET,
    OUTLOOK_IN_RANGE,
    OUTLOOK_ON_TARGET,
    OUTLOOK_UNAVAILABLE,
    TermForecastResult,
    is_at_least,
)
from src.ui.components import (
    fmt_int,
    fmt_pct,
    fmt_signed_int,
    render_badge_html,
)

OUTLOOK_BADGE_MAP: dict[str, str] = {
    OUTLOOK_ON_TARGET: f"🟢 {OUTLOOK_ON_TARGET}",
    OUTLOOK_IN_RANGE: f"🟡 {OUTLOOK_IN_RANGE}",
    OUTLOOK_BELOW_TARGET: f"🔴 {OUTLOOK_BELOW_TARGET}",
    OUTLOOK_UNAVAILABLE: f"⬜ {OUTLOOK_UNAVAILABLE}",
}

AXIS_SHORT_LABELS: dict[str, str] = {
    EVAL_AXIS_EXPANDING: "時系列順（主評価）",
    EVAL_AXIS_LOO: "1回抜き検証（LOO）",
    EVAL_AXIS_LOCO: "別講座検証（LOCO）",
}


def format_outlook_badge(outlook_status: str) -> str:
    return OUTLOOK_BADGE_MAP.get(outlook_status, outlook_status)


def _has_downside_risk(res: TermForecastResult) -> bool:
    """達成見込み講座で過去形状の幅下限が目標を下回る（下振れ未達リスク）かを誤差許容で判定する。"""
    return (
        res.outlook_status == OUTLOOK_ON_TARGET
        and res.range_available
        and res.range_low is not None
        and res.target_applications > 0
        and not is_at_least(res.range_low, float(res.target_applications))
    )


def evaluate_forecast_banner(analysis: ForecastAnalysisResult) -> tuple[str, str, str]:
    """全募集中講座の着地予測から冒頭結論サマリー（赤/黄/緑/グレー）を生成する。"""
    active = analysis.active_results
    if not active:
        return (
            "info",
            f"⬜ 基準日（{analysis.reference_date}）時点で募集中の講座はありません",
            "終了済み講座の過去精度は下の「3. 過去データでどれくらい当たっているか？」から確認できます。",
        )

    below = [r for r in active if r.outlook_status == OUTLOOK_BELOW_TARGET]
    in_range = [r for r in active if r.outlook_status == OUTLOOK_IN_RANGE]
    on_target = [r for r in active if r.outlook_status == OUTLOOK_ON_TARGET]
    unavail = [r for r in active if r.outlook_status == OUTLOOK_UNAVAILABLE]

    if below:
        top = below[0]
        gap_txt = fmt_signed_int(top.forecast_minus_target)
        extra = f"ほか {len(below) - 1} 講座" if len(below) > 1 else ""
        return (
            "danger",
            f"🔴 {top.course_name}（{top.term_id}）{extra}が目標未達見込みです（基準日 {analysis.reference_date}）",
            (
                f"最優先 {top.term_id}：着地見込み {fmt_int(top.point_forecast)} 件【推定値】"
                f"（着地過不足 {gap_txt} 件 / 達成率見込み {fmt_pct(top.forecast_achievement_rate, 1)}）。"
                "チャネル別ダッシュボード・ファネル分析で要因を確認してください。"
            ),
        )
    if in_range:
        top = in_range[0]
        gap_txt = fmt_signed_int(top.forecast_minus_target)
        extra = f"ほか {len(in_range) - 1} 講座" if len(in_range) > 1 else ""
        range_reason = (
            "過去形状の幅上限では目標圏内です。"
            if top.range_available
            else "シナリオ幅は算出不可（有効参照回不足）ですが、標準予測が目標の 95% 以上のためボーダー判定です。"
        )
        return (
            "warning",
            f"🟡 {top.course_name}（{top.term_id}）{extra}がボーダー（幅次第）です（基準日 {analysis.reference_date}）",
            (
                f"標準予測は目標未満（着地過不足 {gap_txt} 件【推定値】）。{range_reason}"
                "残期間ペースとチャネル状況を確認してください。"
            ),
        )
    if on_target:
        unavail_note = f"（未判定・算出不可 {len(unavail)} 講座あり）" if unavail else ""
        downside_terms = [r.term_id for r in on_target if _has_downside_risk(r)]
        downside_note = (
            f"※ ただし {', '.join(downside_terms)} は過去形状の幅下限が目標を下回るため、下振れ時は未達リスクがあります。"
            if downside_terms
            else ""
        )
        return (
            "ok",
            f"🟢 判定可能な募集中 {len(on_target)} 講座はすべて目標達成見込みです{unavail_note}",
            f"基準日 {analysis.reference_date} 時点の推定値です。{downside_note}下の推移グラフで過去形状の幅と残期間の積み上げを確認できます。",
        )

    return (
        "info",
        f"⬜ 募集中 {len(active)} 講座はデータ蓄積中または未取得/欠損のため着地予測を算出できません",
        "経過 7 日かつ 10% 到達後、かつ欠損日がない状態で自動算出されます（0 補完は行いません）。",
    )


def format_forecast_value_cell(res: TermForecastResult) -> str:
    """着地見込みセル文字列を返す（状態区分・ガード理由付き）。"""
    if res.status == FORECAST_STATUS_OK and res.point_forecast is not None:
        val_txt = f"{fmt_int(res.point_forecast)} 件"
        return f"{val_txt} (暫定線形)" if res.uses_linear_fallback else val_txt
    if res.status == FORECAST_STATUS_NO_DATA:
        return "算出不可（未取得）"
    if res.status == FORECAST_STATUS_MISSING_DATA:
        return f"算出不可（欠損{res.missing_days}日）"
    if res.status == FORECAST_STATUS_INSUFFICIENT_HISTORY:
        return "蓄積中（—）"
    if res.status == FORECAST_STATUS_ZERO_ACTUAL:
        return "算出不可（実績0件）"
    if res.status == FORECAST_STATUS_INSUFFICIENT_CURVE_SHARE:
        return "保留（基準極小）"
    return "対象外（—）"


def format_progress_forecast_cell(res: TermForecastResult | None) -> str:
    """M-3 目標進捗一覧の「着地見込み【推定】」1 列向けの簡潔フォーマットを返す。"""
    if res is None:
        return "—"
    if res.status == FORECAST_STATUS_OK and res.point_forecast is not None:
        badge = "🟢" if res.outlook_status == OUTLOOK_ON_TARGET else (
            "🟡" if res.outlook_status == OUTLOOK_IN_RANGE else "🔴"
        )
        suffix = " (暫定)" if res.uses_linear_fallback else ""
        return f"{badge} {fmt_int(res.point_forecast)} 件{suffix}"
    if res.status == FORECAST_STATUS_INSUFFICIENT_HISTORY:
        return "⬜ 蓄積中"
    if res.status in (FORECAST_STATUS_NO_DATA, FORECAST_STATUS_MISSING_DATA):
        return "⬜ 算出不可"
    return "—"


def format_range_cell(res: TermForecastResult) -> str:
    if not res.range_available or res.range_low is None or res.range_high is None:
        return "—"
    return f"{fmt_int(res.range_low)} 〜 {fmt_int(res.range_high)} 件"


def _fmt_actual_cell(res: TermForecastResult) -> str:
    if res.status == FORECAST_STATUS_NO_DATA:
        return "未取得（—）"
    if res.status == FORECAST_STATUS_MISSING_DATA and res.recorded_applications is not None:
        return f"{fmt_int(res.recorded_applications)} 件 (欠損{res.missing_days}日)"
    if res.actual_applications is None:
        return "—"
    return f"{fmt_int(res.actual_applications)} 件"


def build_active_forecast_table(active_results: tuple[TermForecastResult, ...]) -> pd.DataFrame:
    """募集中講座の着地見込み一覧テーブルを生成する（簡潔列名・横スクロール抑制）。"""
    rows: list[dict[str, object]] = []
    for r in active_results:
        outlook_txt = format_outlook_badge(r.outlook_status)
        if _has_downside_risk(r):
            outlook_txt = f"{outlook_txt} (下振れ注意)"
        rows.append(
            {
                "到達見込み": outlook_txt,
                "講座・募集回": f"{r.course_name} ({r.term_id})",
                "経過(残日)": f"{fmt_pct(r.elapsed_ratio, 1)} (残{r.remaining_days}日)",
                "実績 / 目標": f"{_fmt_actual_cell(r)} / {fmt_int(r.target_applications)} 件",
                "着地見込み": format_forecast_value_cell(r),
                "過去形状の幅": format_range_cell(r),
                "着地過不足": (
                    f"{fmt_signed_int(r.forecast_minus_target)} 件"
                    if r.forecast_minus_target is not None
                    else "—"
                ),
                "見込み率": fmt_pct(r.forecast_achievement_rate, 1),
            }
        )
    return pd.DataFrame(rows)


def _kpi_card_html(title: str, badge: str, value: str, sub: str, is_estimate: bool) -> str:
    border_style = "1px dashed #64748b" if is_estimate else "1px solid #cbd5e1"
    bg_style = "#ffffff" if is_estimate else "#f8fafc"
    badge_html = render_badge_html(badge)
    return (
        f'<div style="border:{border_style};background-color:{bg_style};border-radius:10px;padding:10px 12px;height:100%;">'
        f'<div style="font-size:0.78rem;color:#475569;font-weight:600;margin-bottom:4px;">{html.escape(title)}{badge_html}</div>'
        f'<div style="font-size:1.38rem;font-weight:700;color:#0f172a;line-height:1.25;">{html.escape(value)}</div>'
        f'<div style="font-size:0.76rem;color:#64748b;margin-top:4px;">{html.escape(sub)}</div>'
        f"</div>"
    )


def render_forecast_kpi_cards(res: TermForecastResult) -> None:
    """実測（実線枠）と推定（点線枠＋モノトーンバッジ）を視覚分離して 5 KPI カードを描画する。"""
    c1, c2, c3, c4, c5 = st.columns(5)
    actual_txt = _fmt_actual_cell(res)
    actual_sub = f"目標 {fmt_int(res.target_applications)} 件 ｜ 経過 {res.elapsed_days}/{res.total_days} 日"

    point_txt = (
        f"{fmt_int(res.point_forecast)} 件"
        if res.status == FORECAST_STATUS_OK and res.point_forecast is not None
        else format_forecast_value_cell(res)
    )
    model_sub = (
        "線形外挿（暫定）"
        if res.uses_linear_fallback
        else (
            f"標準カーブ（過去 {len(res.reference_term_ids)} 回参照）"
            if res.applied_model
            else "予測保留"
        )
    )
    range_txt = format_range_cell(res)
    range_sub = (
        f"過去 {len(res.valid_range_term_ids)} 回の推移形状から算出（除外 {len(res.excluded_range_terms)} 回）"
        if res.range_available
        else ("完了回不足のため非表示" if res.status == FORECAST_STATUS_OK else "算出不可")
    )
    gap_txt = (
        f"{fmt_signed_int(res.forecast_minus_target)} 件"
        if res.forecast_minus_target is not None
        else "—"
    )
    ach_txt = fmt_pct(res.forecast_achievement_rate, 1)
    outlook_sub = format_outlook_badge(res.outlook_status)
    if _has_downside_risk(res):
        outlook_sub = f"{outlook_sub}（下振れ時は未達注意）"

    cards = [
        (c1, "確定実績", BADGE_ACTUAL, actual_txt, actual_sub, False),
        (c2, "着地見込み", BADGE_ESTIMATE, point_txt, model_sub, True),
        (c3, "過去形状の幅", BADGE_ESTIMATE, range_txt, range_sub, True),
        (c4, "着地過不足（見込み−目標）", BADGE_ESTIMATE, gap_txt, "プラスが目標超過見込み", True),
        (c5, "見込み達成率", BADGE_ESTIMATE, ach_txt, outlook_sub, True),
    ]
    for col, title, badge, val, sub, is_est in cards:
        with col:
            st.markdown(_kpi_card_html(title, badge, val, sub, is_est), unsafe_allow_html=True)


def build_backtest_summary_table(report: BacktestReport) -> pd.DataFrame:
    """セクション 3 向けの簡潔な M1 バックテスト要約表（時系列順・LOO・LOCO × 30/50/70%）を生成する。"""
    rows: list[dict[str, object]] = []
    for axis in EVAL_AXES:
        for ratio in NOMINAL_EVAL_RATIOS:
            s = next(
                (
                    item
                    for item in report.summaries
                    if item.eval_axis == axis
                    and item.nominal_ratio is not None
                    and abs(item.nominal_ratio - ratio) < 1e-9
                    and item.model_name == MODEL_M1
                ),
                None,
            )
            if s is None:
                continue
            range_txt = (
                f"{s.range_hit_cases}/{s.range_calculable_cases} ({fmt_pct(s.range_coverage, 0)})"
                if s.range_calculable_cases > 0
                else "—"
            )
            skill_txt = (
                f"{s.skill_score_vs_m0a * 100:+.1f}%"
                if s.skill_score_vs_m0a is not None
                else "—"
            )
            tgt_txt = (
                f"{s.target_match_cases}/{s.target_eval_cases} ({fmt_pct(s.target_match_rate, 0)})"
                if s.target_eval_cases > 0
                else "—"
            )
            rows.append(
                {
                    "評価軸": AXIS_SHORT_LABELS.get(axis, axis),
                    "経過時点": f"{int(ratio * 100)}%",
                    "検証件数": f"{s.common_cases}/{s.total_cases} (線形暫定 {s.linear_fallback_cases})",
                    "平均誤差率": fmt_pct(s.mape, 1),
                    "平均誤差件数": f"{s.mae:,.1f} 件" if s.mae is not None else "—",
                    "幅の的中率": range_txt,
                    "単純線形比の改善": skill_txt,
                    "目標達成一致率": tgt_txt,
                }
            )
    return pd.DataFrame(rows)


def format_backtest_headline_summary(report: BacktestReport) -> str:
    """時系列順（主評価）の総合精度を 1 行の業務要約文にまとめる。"""
    overall = next(
        (
            item
            for item in report.summaries
            if item.eval_axis == EVAL_AXIS_EXPANDING
            and item.nominal_ratio is None
            and item.model_name == MODEL_M1
        ),
        None,
    )
    if overall is None or overall.common_cases == 0:
        return f"対象完了回（{len(report.evaluated_term_ids)} 回）の検証結果を表示しています。"
    mape_txt = fmt_pct(overall.mape, 1)
    cov_txt = (
        f"{overall.range_hit_cases}/{overall.range_calculable_cases}（{fmt_pct(overall.range_coverage, 0)}）"
        if overall.range_calculable_cases > 0
        else "算出なし"
    )
    tgt_txt = (
        f"{overall.target_match_cases}/{overall.target_eval_cases}（{fmt_pct(overall.target_match_rate, 0)}）"
        if overall.target_eval_cases > 0
        else "—"
    )
    return (
        f"過去 {len(report.evaluated_term_ids)} 回の時系列順検証（主評価）："
        f"**平均誤差率 {mape_txt}** ／ **幅の的中率 {cov_txt}** ／ **目標達成一致率 {tgt_txt}**"
        "（※ 完了回が少ないため、幅は狭く出やすく外的要因によるブレは含みません）"
    )
