"""O-3 バックテストレポートの Markdown / JSON 整形ユーティリティ。"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from src.analytics.forecast.models import (
    BacktestMetricSummary,
    BacktestReport,
    EVAL_AXES,
    EVAL_AXIS_EXPANDING,
    EVAL_AXIS_LOCO,
    EVAL_AXIS_LOO,
    MODEL_M1,
    NOMINAL_EVAL_RATIOS,
)

AXIS_LABELS: dict[str, str] = {
    EVAL_AXIS_EXPANDING: "時系列順（Expanding Window：主評価）",
    EVAL_AXIS_LOO: "LOO（1 回抜き：形状比較）",
    EVAL_AXIS_LOCO: "LOCO（同一講座全回抜き：初見講座感度）",
}


def _fmt_pct(val: float | None, digits: int = 1, signed: bool = False) -> str:
    if val is None:
        return "—"
    v = val * 100.0
    return f"{v:+.{digits}f}%" if signed else f"{v:.{digits}f}%"


def _fmt_num(val: float | None, digits: int = 1) -> str:
    if val is None:
        return "—"
    return f"{val:,.{digits}f}"


def _format_summary_row(s: BacktestMetricSummary) -> str:
    max_ape_txt = (
        f"{_fmt_pct(s.max_ape)} ({s.max_ape_term_id})"
        if s.max_ape is not None and s.max_ape_term_id
        else "—"
    )
    range_txt = (
        f"{s.range_hit_cases}/{s.range_calculable_cases} ({_fmt_pct(s.range_coverage)})"
        if s.range_calculable_cases > 0
        else "—"
    )
    tgt_txt = (
        f"{s.target_match_cases}/{s.target_eval_cases} ({_fmt_pct(s.target_match_rate)})"
        if s.target_eval_cases > 0
        else "—"
    )
    return (
        f"| `{s.model_name}` | {s.calculable_cases}/{s.total_cases} (共通 {s.common_cases}) | "
        f"{s.linear_fallback_cases} / {s.m1_fallback_cases} | "
        f"{_fmt_pct(s.mape)} | {_fmt_num(s.mae)} | {max_ape_txt} | "
        f"{_fmt_pct(s.mpe, signed=True)} | {_fmt_pct(s.skill_score_vs_m0a, signed=True)} | "
        f"{range_txt} | {_fmt_pct(s.range_avg_rel_width)} | {tgt_txt} |"
    )


def format_backtest_markdown(report: BacktestReport) -> str:
    """バックテスト結果を Markdown レポート（7 指標・回別誤差・前提注記付き）へ整形する。"""
    cfg = report.config
    lines: list[str] = [
        f"# O-3 着地予測 バックテストレポート（基準日: {report.reference_date}）",
        "",
        "## 1. 実験条件・前提（データリーク防止・過学習対策）",
        f"- **デフォルトモデル**: `{cfg.default_model}`（事前固定パラメータ：$W={cfg.recent_window_days}$ 日, $w={cfg.hybrid_recent_weight:.2f}$, $\\epsilon_S={cfg.min_curve_share:.2f}$, $\\epsilon_{{\\Delta S}}={cfg.min_delta_share:.2f}$, 最小経過 {cfg.min_elapsed_days} 日 & {cfg.min_elapsed_ratio * 100:.0f}%）",
        f"- **評価対象完了回（{len(report.evaluated_term_ids)} 回）**: `{', '.join(report.evaluated_term_ids) if report.evaluated_term_ids else 'なし'}`",
    ]
    if report.excluded_terms:
        excl_txt = "、".join(f"`{t}` ({r})" for t, r in report.excluded_terms)
        lines.append(f"- **除外された完了回**: {excl_txt}")
    lines.extend(
        [
            "- **離散日丸め**: `cut_day = max(1, min(T - 1, round(T * nominal_ratio)))`（Python 標準 ties-to-even）。採点・計算とも実割合 `cut_day / T` を使用。",
            "- **前提注記**: 過去の訂正・取込遅延時点は DB から復元できない前提で `date <= cut_date` スライスを使用。目標達成一致率は現行マスタの目標値を使用。",
            "- **観察目安の位置づけ**: 「経過 30/50/70% で M0a より改善」「50% で MAPE 10% 以内、70% で 5〜7% 以内」は観察目安であり、未達ケースもそのまま記録する。",
            "",
        ]
    )

    if not report.evaluated_term_ids:
        lines.append("> 評価可能な完了済み募集回（全日実績あり・総日数 > 1・最終実績 > 0）が存在しません。")
        return "\n".join(lines)

    for axis in EVAL_AXES:
        lines.append(f"## 2. 評価軸: {AXIS_LABELS.get(axis, axis)}")
        scopes: list[tuple[float | None, str]] = [
            (r, f"経過名目 {int(r * 100)}%") for r in NOMINAL_EVAL_RATIOS
        ] + [(None, "全時点総合（`(term_id, cut_date)` 重複除外）")]
        for ratio, scope_label in scopes:
            lines.append(f"### {scope_label}")
            lines.append(
                "| モデル | 算出数/対象 | 線形FB / M1切替 | MAPE | MAE | Max APE | MPE (Bias) | Skill vs M0a | R-A 的中 | R-A 相対幅 | 目標一致 |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            rows = [
                s
                for s in report.summaries
                if s.eval_axis == axis
                and ((s.nominal_ratio is None and ratio is None) or (s.nominal_ratio is not None and ratio is not None and abs(s.nominal_ratio - ratio) < 1e-9))
            ]
            for s in rows:
                lines.append(_format_summary_row(s))
            lines.append("")

    # 回別誤差内訳（主評価 expanding × M1 と M0a の比較詳細）
    lines.append("## 3. 回別誤差内訳（時系列順 expanding・M1 vs M0a）")
    lines.append(
        "| 募集回 | 名目 | 実割合 (cut_day/T) | 基準日 | 時点実績 | 最終実績 | M0a 予測 | M1 予測 | M1 誤差率 | M1 採用 | R-A レンジ | R-A 的中 |"
    )
    lines.append("|---|---:|---|---|---:|---:|---:|---:|---:|---|---|---|")

    m1_pts = [
        p
        for p in report.point_results
        if p.eval_axis == EVAL_AXIS_EXPANDING and p.model_name == MODEL_M1
    ]
    m0a_map = {
        (p.term_id, p.nominal_ratio): p
        for p in report.point_results
        if p.eval_axis == EVAL_AXIS_EXPANDING and p.model_name == "M0a"
    }
    for p in m1_pts:
        m0 = m0a_map.get((p.term_id, p.nominal_ratio))
        m0_txt = _fmt_num(m0.point_forecast, 0) if m0 else "—"
        m1_txt = _fmt_num(p.point_forecast, 0)
        ape_txt = _fmt_pct(p.signed_pe, signed=True)
        fb_tag = "線形FB" if p.uses_linear_fallback else (p.applied_model or p.status)
        rng_txt = (
            f"{_fmt_num(p.range_low, 0)}〜{_fmt_num(p.range_high, 0)} (有効{p.valid_range_count})"
            if p.range_available
            else "—"
        )
        hit_txt = "的中" if p.in_range is True else ("外れ" if p.in_range is False else "—")
        lines.append(
            f"| `{p.term_id}` | {int(p.nominal_ratio * 100)}% | {p.actual_ratio * 100:.1f}% ({p.cut_day}/{p.total_days}) | "
            f"{p.cut_date} | {_fmt_num(float(p.actual_at_cut), 0) if p.actual_at_cut is not None else '—'} | "
            f"{p.final_actual:,} | {m0_txt} | {m1_txt} | {ape_txt} | {fb_tag} | {rng_txt} | {hit_txt} |"
        )
    lines.append("")
    return "\n".join(lines)


def backtest_report_to_dict(report: BacktestReport) -> dict[str, Any]:
    """バックテスト結果を JSON シリアライズ可能な辞書へ変換する。"""
    return asdict(report)
