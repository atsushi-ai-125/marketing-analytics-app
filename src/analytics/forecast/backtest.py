"""O-3（着地予測・フォーキャスト）のバックテスト評価エンジン（expanding / LOO / LOCO）。"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pandas as pd

from src.analytics.forecast.models import (
    APPS_STATE_COMPLETE,
    APPS_STATE_MISSING,
    APPS_STATE_NO_DATA,
    BACKTEST_MODELS,
    BacktestMetricSummary,
    BacktestPointResult,
    BacktestReport,
    EVAL_AXES,
    EVAL_AXIS_EXPANDING,
    EVAL_AXIS_LOCO,
    EVAL_AXIS_LOO,
    FORECAST_STATUS_OK,
    ForecastConfig,
    MODEL_M0A,
    MODEL_M1,
    MODEL_M2,
    MODEL_M3,
    NOMINAL_EVAL_RATIOS,
)
from src.analytics.forecast.predictors import (
    _exclude_term_from_curve,
    _inspect_term_apps_state,
    _to_date,
    build_forecast_reference_curve,
    forecast_single_term,
    index_apps_up_to_date,
    is_at_least,
    is_within_range,
)
from src.analytics.progress import ReferenceCurveModel


def _select_backtest_eligible_terms(
    master_df: pd.DataFrame,
    apps_indexed_full: tuple[dict[tuple[str, str] | str, dict[str, int]], bool],
    ref_str: str,
) -> tuple[list[tuple[object, int]], tuple[tuple[str, str], ...]]:
    """完了済み・全日揃い・最終実績 > 0・総日数 > 1 の評価対象回を抽出する。"""
    if master_df.empty:
        return [], ()
    ref_dt = _to_date(ref_str)
    apps_map, has_cid = apps_indexed_full
    eligible: list[tuple[object, int]] = []
    excluded: list[tuple[str, str]] = []

    for term in master_df.itertuples(index=False):
        tid = str(term.term_id)
        cid = str(term.course_id)
        start_dt = _to_date(str(term.recruitment_start))
        end_dt = _to_date(str(term.recruitment_end))
        if end_dt > ref_dt:
            continue

        total_days = (end_dt - start_dt).days + 1
        if total_days <= 1:
            excluded.append((tid, f"総募集日数 {total_days} 日 <= 1 のため対象外"))
            continue

        key: tuple[str, str] | str = (cid, tid) if has_cid else tid
        state, missing_days, _, final_total, _ = _inspect_term_apps_state(
            start_dt, end_dt, apps_map.get(key, {})
        )
        if state == APPS_STATE_NO_DATA:
            excluded.append((tid, "申込実績データ未登録"))
            continue
        if state == APPS_STATE_MISSING:
            excluded.append(
                (tid, f"日次申込データ欠損（{total_days - missing_days}/{total_days}日）")
            )
            continue
        if final_total is None or final_total <= 0:
            excluded.append((tid, "最終累計申込数が0件"))
            continue
        eligible.append((term, int(final_total)))

    eligible.sort(key=lambda item: (str(getattr(item[0], "recruitment_end")), str(getattr(item[0], "term_id"))))
    return eligible, tuple(sorted(excluded))


def _evaluate_single_case(
    eval_axis: str,
    term: object,
    final_actual: int,
    nominal_ratio: float,
    cut_day: int,
    total_days: int,
    cut_date: str,
    apps_indexed_cut: tuple[dict[tuple[str, str] | str, dict[str, int]], bool],
    curve_model: ReferenceCurveModel,
    model_name: str,
    config: ForecastConfig,
) -> BacktestPointResult:
    """1 評価時点 × 1 モデルを予測し、正解値と照合した 1 行結果を返す。"""
    res = forecast_single_term(
        term_row=term,
        apps_indexed=apps_indexed_cut,
        curve_model=curve_model,
        reference_date=cut_date,
        config=config,
        model_name=model_name,
    )
    is_ok = res.status == FORECAST_STATUS_OK and res.point_forecast is not None
    abs_err = abs(res.point_forecast - float(final_actual)) if is_ok and res.point_forecast is not None else None
    ape = (abs_err / float(final_actual)) if (abs_err is not None and final_actual > 0) else None
    signed_pe = (
        ((res.point_forecast - float(final_actual)) / float(final_actual))
        if (is_ok and res.point_forecast is not None and final_actual > 0)
        else None
    )
    in_range: bool | None = None
    rel_width: float | None = None
    if res.range_available and res.range_low is not None and res.range_high is not None:
        in_range = is_within_range(float(final_actual), res.range_low, res.range_high)
        if final_actual > 0:
            rel_width = (res.range_high - res.range_low) / float(final_actual)

    target_apps = int(getattr(term, "target_applications"))
    target_match: bool | None = None
    if is_ok and res.point_forecast is not None and target_apps > 0:
        target_match = is_at_least(res.point_forecast, float(target_apps)) == (
            final_actual >= target_apps
        )

    return BacktestPointResult(
        eval_axis=eval_axis,
        term_id=str(getattr(term, "term_id")),
        course_id=str(getattr(term, "course_id")),
        course_name=str(getattr(term, "course_name")),
        model_name=model_name,
        applied_model=res.applied_model,
        status=res.status,
        uses_linear_fallback=res.uses_linear_fallback,
        fallback_reason=res.fallback_reason,
        nominal_ratio=nominal_ratio,
        cut_day=cut_day,
        total_days=total_days,
        cut_date=cut_date,
        actual_ratio=cut_day / total_days,
        actual_at_cut=res.actual_applications,
        final_actual=final_actual,
        target_applications=target_apps,
        point_forecast=res.point_forecast,
        range_available=res.range_available,
        range_low=res.range_low,
        range_high=res.range_high,
        reference_count=len(res.reference_term_ids),
        valid_range_count=len(res.valid_range_term_ids),
        excluded_range_count=len(res.excluded_range_terms),
        abs_error=abs_err,
        ape=ape,
        signed_pe=signed_pe,
        in_range=in_range,
        relative_range_width=rel_width,
        target_match=target_match,
    )


def _dedup_points_for_overall(
    points: list[BacktestPointResult],
) -> list[BacktestPointResult]:
    """全時点総合集計向けに (eval_axis, model_name, term_id, cut_date) 単位で重複除外する。"""
    seen: set[tuple[str, str, str, str]] = set()
    deduped: list[BacktestPointResult] = []
    for pt in points:
        key = (pt.eval_axis, pt.model_name, pt.term_id, pt.cut_date)
        if key not in seen:
            seen.add(key)
            deduped.append(pt)
    return deduped


def _summarize_scope(
    eval_axis: str,
    nominal_ratio: float | None,
    scope_points: list[BacktestPointResult],
    models: tuple[str, ...],
) -> list[BacktestMetricSummary]:
    """単一 (評価軸, 時点または総合) における全モデル共通対象比較を算出する。"""
    if not scope_points:
        return [
            BacktestMetricSummary(
                eval_axis, nominal_ratio, m, 0, 0, 0, 0, 0, 0,
                None, None, None, None, None, None, 0, 0, None, None, 0, 0, None,
            )
            for m in models
        ]

    by_model_case: dict[str, dict[tuple[str, str], BacktestPointResult]] = {m: {} for m in models}
    all_case_keys: set[tuple[str, str]] = set()
    for pt in scope_points:
        if pt.model_name in by_model_case:
            ck = (pt.term_id, pt.cut_date)
            by_model_case[pt.model_name][ck] = pt
            all_case_keys.add(ck)

    common_keys = sorted(
        ck
        for ck in all_case_keys
        if all(
            ck in by_model_case[m]
            and by_model_case[m][ck].status == FORECAST_STATUS_OK
            and by_model_case[m][ck].point_forecast is not None
            for m in models
        )
    )

    mape_by_model: dict[str, float | None] = {}
    interim: dict[str, dict[str, Any]] = {}

    for m in models:
        m_pts = list(by_model_case[m].values())
        calculable = [
            p for p in m_pts if p.status == FORECAST_STATUS_OK and p.point_forecast is not None
        ]
        lin_fb = sum(1 for p in calculable if p.uses_linear_fallback)
        m1_fb = sum(
            1 for p in calculable if m in (MODEL_M2, MODEL_M3) and p.applied_model == MODEL_M1
        )
        c_pts = [by_model_case[m][ck] for ck in common_keys]
        zero_excl = sum(1 for p in c_pts if p.final_actual <= 0)
        rel_pts = [p for p in c_pts if p.final_actual > 0 and p.ape is not None]

        mape = (sum(p.ape for p in rel_pts if p.ape is not None) / len(rel_pts)) if rel_pts else None
        mae = (
            sum(p.abs_error for p in c_pts if p.abs_error is not None) / len(c_pts)
            if c_pts
            else None
        )
        mpe = (
            sum(p.signed_pe for p in rel_pts if p.signed_pe is not None) / len(rel_pts)
            if rel_pts
            else None
        )
        max_pt = max(rel_pts, key=lambda p: float(p.ape or 0.0)) if rel_pts else None

        range_pts = [p for p in c_pts if p.range_available and p.in_range is not None]
        range_hits = sum(1 for p in range_pts if p.in_range)
        range_cov = (range_hits / len(range_pts)) if range_pts else None
        range_rel_pts = [p for p in range_pts if p.relative_range_width is not None]
        range_width = (
            sum(float(p.relative_range_width) for p in range_rel_pts) / len(range_rel_pts)
            if range_rel_pts
            else None
        )

        tgt_pts = [p for p in c_pts if p.target_match is not None]
        tgt_hits = sum(1 for p in tgt_pts if p.target_match)
        tgt_rate = (tgt_hits / len(tgt_pts)) if tgt_pts else None

        mape_by_model[m] = mape
        interim[m] = {
            "total_cases": len(all_case_keys),
            "calculable_cases": len(calculable),
            "common_cases": len(common_keys),
            "zero_excl": zero_excl,
            "lin_fb": lin_fb,
            "m1_fb": m1_fb,
            "mape": mape,
            "mae": mae,
            "max_ape": max_pt.ape if max_pt else None,
            "max_ape_tid": max_pt.term_id if max_pt else None,
            "mpe": mpe,
            "range_calc": len(range_pts),
            "range_hits": range_hits,
            "range_cov": range_cov,
            "range_width": range_width,
            "tgt_eval": len(tgt_pts),
            "tgt_hits": tgt_hits,
            "tgt_rate": tgt_rate,
        }

    m0a_mape = mape_by_model.get(MODEL_M0A)
    out: list[BacktestMetricSummary] = []
    for m in models:
        d = interim[m]
        cur_mape = d["mape"]
        skill: float | None = None
        if cur_mape is not None and m0a_mape is not None and m0a_mape > 0:
            skill = 1.0 - (cur_mape / m0a_mape)
        out.append(
            BacktestMetricSummary(
                eval_axis=eval_axis,
                nominal_ratio=nominal_ratio,
                model_name=m,
                total_cases=d["total_cases"],
                calculable_cases=d["calculable_cases"],
                common_cases=d["common_cases"],
                zero_actual_excluded_cases=d["zero_excl"],
                linear_fallback_cases=d["lin_fb"],
                m1_fallback_cases=d["m1_fb"],
                mape=cur_mape,
                mae=d["mae"],
                max_ape=d["max_ape"],
                max_ape_term_id=d["max_ape_tid"],
                mpe=d["mpe"],
                skill_score_vs_m0a=skill,
                range_calculable_cases=d["range_calc"],
                range_hit_cases=d["range_hits"],
                range_coverage=d["range_cov"],
                range_avg_rel_width=d["range_width"],
                target_eval_cases=d["tgt_eval"],
                target_match_cases=d["tgt_hits"],
                target_match_rate=d["tgt_rate"],
            )
        )
    return out


def aggregate_backtest_metrics(
    point_results: list[BacktestPointResult] | tuple[BacktestPointResult, ...],
    models: tuple[str, ...] = BACKTEST_MODELS,
    nominal_ratios: tuple[float, ...] = NOMINAL_EVAL_RATIOS,
) -> tuple[BacktestMetricSummary, ...]:
    """評価軸ごと・時点別および全時点総合（重複排除済み）の 7 指標を集計する。"""
    summaries: list[BacktestMetricSummary] = []
    for axis in EVAL_AXES:
        axis_pts = [p for p in point_results if p.eval_axis == axis]
        for ratio in nominal_ratios:
            r_pts = [p for p in axis_pts if abs(p.nominal_ratio - ratio) < 1e-9]
            summaries.extend(_summarize_scope(axis, ratio, r_pts, models))
        deduped_all = _dedup_points_for_overall(axis_pts)
        summaries.extend(_summarize_scope(axis, None, deduped_all, models))
    return tuple(summaries)


def _slice_single_term_apps(
    apps_indexed_full: tuple[dict[tuple[str, str] | str, dict[str, int]], bool],
    course_id: str,
    term_id: str,
    cut_date: str,
) -> tuple[dict[tuple[str, str] | str, dict[str, int]], bool]:
    """全期間索引から対象 1 回分のみ date <= cut_date で切り出し、辞書肥大化と未来リークを防ぐ。"""
    apps_map, has_cid = apps_indexed_full
    key: tuple[str, str] | str = (course_id, term_id) if has_cid else term_id
    full_day_map = apps_map.get(key, {})
    return ({key: {d: v for d, v in full_day_map.items() if d <= cut_date}}, has_cid)


def _exclude_course_from_curve(
    base_curve: ReferenceCurveModel,
    term_to_course: dict[str, str],
    exclude_course_id: str,
) -> ReferenceCurveModel:
    """構築済み ReferenceCurveModel から同一 course_id の全回を O(N) 辞書フィルタで除外する。"""
    rem_curves = {
        k: v
        for k, v in base_curve.term_curves.items()
        if term_to_course.get(k) != exclude_course_id
    }
    rem_ids = tuple(
        k
        for k in base_curve.completed_term_ids
        if term_to_course.get(k) != exclude_course_id
    )
    return ReferenceCurveModel(
        completed_term_ids=rem_ids,
        term_curves=rem_curves,
        uses_linear_fallback=(len(rem_ids) == 0),
        excluded_terms=base_curve.excluded_terms,
    )


def run_backtest(
    master_df: pd.DataFrame,
    apps_df: pd.DataFrame,
    reference_date: str,
    config: ForecastConfig | None = None,
) -> BacktestReport:
    """時系列順（主）・LOO・LOCO の 3 評価軸で O-3 バックテストを実行する。"""
    cfg = config or ForecastConfig()
    ref_str = _to_date(reference_date).strftime("%Y-%m-%d")
    apps_indexed_full = index_apps_up_to_date(apps_df, ref_str)
    eligible, excluded_terms = _select_backtest_eligible_terms(master_df, apps_indexed_full, ref_str)
    base_curve = build_forecast_reference_curve(master_df, apps_indexed_full, ref_str)
    term_to_course = (
        {str(r.term_id): str(r.course_id) for r in master_df.itertuples(index=False)}
        if not master_df.empty
        else {}
    )

    point_results: list[BacktestPointResult] = []
    for term, final_actual in eligible:
        tid = str(getattr(term, "term_id"))
        cid = str(getattr(term, "course_id"))
        start_dt = _to_date(str(getattr(term, "recruitment_start")))
        end_dt = _to_date(str(getattr(term, "recruitment_end")))
        total_days = (end_dt - start_dt).days + 1

        loo_curve = _exclude_term_from_curve(base_curve, tid)
        loco_curve = _exclude_course_from_curve(base_curve, term_to_course, cid)

        for ratio in NOMINAL_EVAL_RATIOS:
            cut_day = max(1, min(total_days - 1, round(total_days * ratio)))
            cut_date = (start_dt + timedelta(days=cut_day - 1)).strftime("%Y-%m-%d")
            apps_cut_single = _slice_single_term_apps(apps_indexed_full, cid, tid, cut_date)
            expanding_curve = build_forecast_reference_curve(
                master_df, apps_indexed_full, cut_date, exclude_term_id=tid
            )

            axis_curves = (
                (EVAL_AXIS_EXPANDING, expanding_curve),
                (EVAL_AXIS_LOO, loo_curve),
                (EVAL_AXIS_LOCO, loco_curve),
            )
            for axis, curve in axis_curves:
                for model_name in BACKTEST_MODELS:
                    point_results.append(
                        _evaluate_single_case(
                            axis, term, final_actual, ratio, cut_day, total_days,
                            cut_date, apps_cut_single, curve, model_name, cfg,
                        )
                    )

    summaries = aggregate_backtest_metrics(point_results)
    return BacktestReport(
        reference_date=ref_str,
        config=cfg,
        evaluated_term_ids=tuple(str(getattr(t, "term_id")) for t, _ in eligible),
        excluded_terms=excluded_terms,
        point_results=tuple(point_results),
        summaries=summaries,
    )
