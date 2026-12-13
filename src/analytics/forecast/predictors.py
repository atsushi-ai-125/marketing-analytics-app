"""O-3（着地予測・フォーキャスト）の予測モデル・レンジ・日次軌道ロジック。"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from src.analytics.constants import FLOAT_CMP_TOL
from src.analytics.forecast.models import (
    APPS_STATE_COMPLETE,
    APPS_STATE_MISSING,
    APPS_STATE_NO_DATA,
    APPS_STATE_NOT_APPLICABLE,
    CURVE_MODELS,
    DailyForecastPoint,
    FORECAST_STATUS_COMPLETED,
    FORECAST_STATUS_INSUFFICIENT_CURVE_SHARE,
    FORECAST_STATUS_INSUFFICIENT_HISTORY,
    FORECAST_STATUS_MISSING_DATA,
    FORECAST_STATUS_NO_DATA,
    FORECAST_STATUS_NOT_STARTED,
    FORECAST_STATUS_OK,
    FORECAST_STATUS_ZERO_ACTUAL,
    ForecastAnalysisResult,
    ForecastConfig,
    MODEL_M0A,
    MODEL_M0A_FALLBACK,
    MODEL_M0B,
    MODEL_M1,
    MODEL_M2,
    MODEL_M3,
    OUTLOOK_BELOW_TARGET,
    OUTLOOK_IN_RANGE,
    OUTLOOK_ON_TARGET,
    OUTLOOK_PRIORITY,
    OUTLOOK_UNAVAILABLE,
    TERM_STATE_ACTIVE,
    TERM_STATE_BEFORE,
    TERM_STATE_ENDED,
    TermForecastResult,
)
from src.analytics.progress import ReferenceCurveModel


def _to_date(val: str | date) -> date:
    if isinstance(val, date) and not isinstance(val, datetime):
        return val
    return datetime.strptime(str(val), "%Y-%m-%d").date()


def index_apps_up_to_date(
    apps_df: pd.DataFrame,
    reference_date: str | date,
) -> tuple[dict[tuple[str, str] | str, dict[str, int]], bool]:
    """申込データを date <= reference_date で物理遮断しつつ 1 パス辞書化する。"""
    ref_str = _to_date(reference_date).strftime("%Y-%m-%d")
    has_cid = "course_id" in apps_df.columns
    indexed: dict[tuple[str, str] | str, dict[str, int]] = {}
    if apps_df.empty:
        return indexed, has_cid

    dates = apps_df["date"].astype(str).tolist()
    tids = apps_df["term_id"].astype(str).tolist()
    vals = apps_df["applications"].astype(int).tolist()
    if has_cid:
        cids = apps_df["course_id"].astype(str).tolist()
        for d, cid, tid, v in zip(dates, cids, tids, vals):
            if d > ref_str:
                continue
            key: tuple[str, str] | str = (cid, tid)
            day_map = indexed.setdefault(key, {})
            day_map[d] = day_map.get(d, 0) + v
    else:
        for d, tid, v in zip(dates, tids, vals):
            if d > ref_str:
                continue
            day_map = indexed.setdefault(tid, {})
            day_map[d] = day_map.get(d, 0) + v
    return indexed, has_cid


def _inspect_term_apps_state(
    start_dt: date,
    eff_end_dt: date | None,
    day_map: dict[str, int],
) -> tuple[str, int, list[int], int | None, int | None]:
    """対象期間 [start, eff_end] の申込取得状態（0 補完なし）と実績値を判定する。"""
    if eff_end_dt is None or eff_end_dt < start_dt:
        return APPS_STATE_NOT_APPLICABLE, 0, [], None, None

    rec_start = start_dt.strftime("%Y-%m-%d")
    eff_end_str = eff_end_dt.strftime("%Y-%m-%d")
    in_range = {d: v for d, v in day_map.items() if rec_start <= d <= eff_end_str}
    expected_days = (eff_end_dt - start_dt).days + 1
    if not in_range:
        return APPS_STATE_NO_DATA, expected_days, [], None, None

    recorded_sum = sum(in_range.values())
    if len(in_range) < expected_days:
        missing_days = expected_days - len(in_range)
        return APPS_STATE_MISSING, missing_days, [], None, recorded_sum

    daily_values = [int(v) for _, v in sorted(in_range.items())]
    return APPS_STATE_COMPLETE, 0, daily_values, recorded_sum, recorded_sum


def build_forecast_reference_curve(
    master_df: pd.DataFrame,
    apps_indexed: tuple[dict[tuple[str, str] | str, dict[str, int]], bool],
    reference_date: str | date,
    exclude_term_id: str | None = None,
    exclude_course_id: str | None = None,
) -> ReferenceCurveModel:
    """完了済みかつ全日実績ありの他回のみで標準累積カーブ S(p) を構築する。"""
    ref_dt = _to_date(reference_date)
    apps_map, has_cid = apps_indexed
    term_curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    completed_ids: list[str] = []
    excluded_terms: list[tuple[str, str]] = []

    if master_df.empty:
        return ReferenceCurveModel((), {}, True, ())

    for term in master_df.itertuples(index=False):
        tid = str(term.term_id)
        cid = str(term.course_id)
        if exclude_term_id is not None and tid == exclude_term_id:
            continue
        if exclude_course_id is not None and cid == exclude_course_id:
            continue

        start_dt = _to_date(str(term.recruitment_start))
        end_dt = _to_date(str(term.recruitment_end))
        if end_dt > ref_dt:
            continue

        total_days = (end_dt - start_dt).days + 1
        if total_days <= 0:
            continue

        key: tuple[str, str] | str = (cid, tid) if has_cid else tid
        day_map = apps_map.get(key, {})
        state, missing_days, daily_vals, final_total, _ = _inspect_term_apps_state(
            start_dt, end_dt, day_map
        )
        if state == APPS_STATE_NO_DATA:
            excluded_terms.append((tid, "申込実績データ未登録"))
            continue
        if state == APPS_STATE_MISSING:
            excluded_terms.append(
                (tid, f"日次申込データ欠損（{total_days - missing_days}/{total_days}日）")
            )
            continue
        if final_total is None or final_total <= 0:
            excluded_terms.append((tid, "累計申込数が0件"))
            continue

        xs = np.linspace(0.0, 1.0, total_days + 1, dtype=float)
        ys = np.empty(total_days + 1, dtype=float)
        ys[0] = 0.0
        ys[1:] = np.cumsum(np.asarray(daily_vals, dtype=float)) / float(final_total)
        term_curves[tid] = (xs, ys)
        completed_ids.append(tid)

    if not completed_ids:
        return ReferenceCurveModel((), {}, True, tuple(sorted(excluded_terms)))

    return ReferenceCurveModel(
        completed_term_ids=tuple(sorted(completed_ids)),
        term_curves=term_curves,
        uses_linear_fallback=False,
        excluded_terms=tuple(sorted(excluded_terms)),
    )


def is_at_least(value: float, threshold: float, tol: float = FLOAT_CMP_TOL) -> bool:
    """浮動小数点誤差を許容して value >= threshold を判定する。"""
    return float(value) + tol >= float(threshold)


def is_within_range(
    value: float,
    low: float,
    high: float,
    tol: float = FLOAT_CMP_TOL,
) -> bool:
    """浮動小数点誤差を許容して low <= value <= high を判定する。"""
    v = float(value)
    return (float(low) - tol) <= v <= (float(high) + tol)


def classify_forecast_outlook(
    status: str,
    point_forecast: float | None,
    range_high: float | None,
    target_applications: int,
) -> tuple[str, str]:
    """O-3 独自の到達見込みステータスとセマンティック色レベルを返す。"""
    if status != FORECAST_STATUS_OK or point_forecast is None or target_applications <= 0:
        return OUTLOOK_UNAVAILABLE, "info"
    target = float(target_applications)
    if is_at_least(point_forecast, target):
        return OUTLOOK_ON_TARGET, "ok"
    if (range_high is not None and is_at_least(range_high, target)) or (
        range_high is None and is_at_least(point_forecast, target * 0.95)
    ):
        return OUTLOOK_IN_RANGE, "warning"
    return OUTLOOK_BELOW_TARGET, "danger"


def _compute_model_point_and_scale(
    requested_model: str,
    elapsed_days: int,
    total_days: int,
    actual_apps: int,
    daily_values: list[int],
    curve_model: ReferenceCurveModel,
    config: ForecastConfig,
) -> tuple[str, float, float, bool, str | None]:
    """モデル別の点予測と将来日スケール値を算出する。"""
    p_t = elapsed_days / total_days
    remaining_days = total_days - elapsed_days
    actual_f = float(actual_apps)
    w_days = config.recent_window_days

    if requested_model == MODEL_M0A:
        y_scale = actual_f / p_t
        return MODEL_M0A, y_scale, y_scale, False, None

    if requested_model == MODEL_M0B:
        win = daily_values[-w_days:] if elapsed_days >= w_days else daily_values
        y_bar = float(sum(win)) / float(len(win))
        return MODEL_M0B, actual_f + y_bar * remaining_days, y_bar, False, None

    if curve_model.uses_linear_fallback:
        y_scale = actual_f / p_t
        return (
            MODEL_M0A_FALLBACK,
            y_scale,
            y_scale,
            True,
            "有効な完了済み過去回が 0 件のため線形外挿を暫定適用",
        )

    s_pt = curve_model.expected_share(p_t)
    y_curve = actual_f / s_pt
    if requested_model == MODEL_M1:
        return MODEL_M1, y_curve, y_curve, False, None

    if elapsed_days <= w_days:
        return (
            MODEL_M1,
            y_curve,
            y_curve,
            False,
            f"経過日数 {elapsed_days} 日 <= 直近窓 {w_days} 日のため M1 へ切替",
        )

    p_prev_w = (elapsed_days - w_days) / total_days
    delta_s = s_pt - curve_model.expected_share(p_prev_w)
    if delta_s < config.min_delta_share:
        return (
            MODEL_M1,
            y_curve,
            y_curve,
            False,
            f"直近 {w_days} 日期待シェア増分 ({delta_s:.4f}) < {config.min_delta_share:.2f} のため M1 へ切替",
        )

    delta_c = float(sum(daily_values[-w_days:]))
    y_recent_scale = delta_c / delta_s
    if requested_model == MODEL_M2:
        y_hat = actual_f + y_recent_scale * (1.0 - s_pt)
        return MODEL_M2, y_hat, y_recent_scale, False, None

    # M3 ハイブリッド
    weight = config.hybrid_recent_weight
    y_scale_m3 = (1.0 - weight) * y_curve + weight * y_recent_scale
    y_hat_m3 = actual_f + y_scale_m3 * (1.0 - s_pt)
    return MODEL_M3, y_hat_m3, y_scale_m3, False, None


def _build_trajectory_and_range(
    start_dt: date,
    total_days: int,
    elapsed_days: int,
    daily_values: list[int],
    actual_apps: int,
    applied_model: str,
    point_forecast: float,
    y_scale: float,
    curve_model: ReferenceCurveModel,
    config: ForecastConfig,
) -> tuple[
    tuple[DailyForecastPoint, ...],
    bool,
    float | None,
    float | None,
    tuple[str, ...],
    tuple[tuple[str, str], ...],
]:
    """日次実績・予測軌道および R-A シナリオ幅を構築する。"""
    p_t = elapsed_days / total_days
    valid_range: list[tuple[str, np.ndarray, np.ndarray, float]] = []
    excluded_range: list[tuple[str, str]] = []

    if applied_model in CURVE_MODELS and not curve_model.uses_linear_fallback:
        for tid in curve_model.completed_term_ids:
            xs, ys = curve_model.term_curves[tid]
            s_i_pt = float(np.interp(p_t, xs, ys))
            if s_i_pt < config.min_curve_share:
                excluded_range.append(
                    (tid, f"経過時点累積シェア極小 ({s_i_pt:.4f} < {config.min_curve_share:.2f})")
                )
            else:
                valid_range.append((tid, xs, ys, s_i_pt))

    range_available = len(valid_range) >= config.min_range_samples
    points: list[DailyForecastPoint] = []
    cum_actual = 0
    cum_forecast = float(actual_apps)
    prev_rounded_forecast = actual_apps

    future_days = total_days - elapsed_days
    future_shares: np.ndarray | None = None
    if applied_model in CURVE_MODELS and not curve_model.uses_linear_fallback and future_days > 0:
        future_ratios = np.arange(elapsed_days + 1, total_days + 1, dtype=float) / float(total_days)
        curve_mat = np.vstack(
            [np.interp(future_ratios, xs, ys) for xs, ys in curve_model.term_curves.values()]
        )
        future_shares = np.median(curve_mat, axis=0)
        s_prev = curve_model.expected_share(p_t)
    else:
        s_prev = p_t

    range_lo_arr: np.ndarray | None = None
    range_hi_arr: np.ndarray | None = None
    if range_available and future_days > 0:
        future_ratios = np.arange(elapsed_days + 1, total_days + 1, dtype=float) / float(total_days)
        scen_mat = np.vstack(
            [
                float(actual_apps) * (np.interp(future_ratios, xs, ys) / s_i_pt)
                for _, xs, ys, s_i_pt in valid_range
            ]
        )
        range_lo_arr = np.min(scen_mat, axis=0)
        range_hi_arr = np.max(scen_mat, axis=0)

    for day_idx in range(1, total_days + 1):
        d_str = (start_dt + timedelta(days=day_idx - 1)).strftime("%Y-%m-%d")
        ratio = day_idx / total_days
        if day_idx < elapsed_days:
            val = daily_values[day_idx - 1]
            cum_actual += val
            points.append(
                DailyForecastPoint(d_str, day_idx, ratio, True, val, cum_actual, None, None, None, None)
            )
            continue

        if day_idx == elapsed_days:
            val = daily_values[day_idx - 1]
            cum_actual += val
            r_lo = float(actual_apps) if range_available else None
            r_hi = float(actual_apps) if range_available else None
            points.append(
                DailyForecastPoint(
                    d_str, day_idx, ratio, True, val, cum_actual, float(actual_apps), None, r_lo, r_hi
                )
            )
            continue

        # 将来日 day_idx > elapsed_days
        f_idx = day_idx - elapsed_days - 1
        if applied_model == MODEL_M0B:
            cum_forecast = float(actual_apps) + y_scale * float(day_idx - elapsed_days)
        elif applied_model in (MODEL_M0A, MODEL_M0A_FALLBACK):
            cum_forecast = float(actual_apps) + y_scale * max(0.0, ratio - p_t)
        else:
            assert future_shares is not None
            s_curr = float(future_shares[f_idx])
            cum_forecast += y_scale * max(0.0, s_curr - s_prev)
            s_prev = s_curr

        if day_idx == total_days:
            cum_forecast = point_forecast

        rounded_cum = int(round(cum_forecast))
        daily_rounded = rounded_cum - prev_rounded_forecast
        prev_rounded_forecast = rounded_cum

        lo_val: float | None = None
        hi_val: float | None = None
        if range_available and range_lo_arr is not None and range_hi_arr is not None:
            lo_val = float(range_lo_arr[f_idx])
            hi_val = float(range_hi_arr[f_idx])

        points.append(
            DailyForecastPoint(
                d_str, day_idx, ratio, False, None, None, cum_forecast, daily_rounded, lo_val, hi_val
            )
        )

    final_lo = points[-1].range_low if range_available and points else None
    final_hi = points[-1].range_high if range_available and points else None
    valid_ids = tuple(t[0] for t in valid_range)
    return tuple(points), range_available, final_lo, final_hi, valid_ids, tuple(excluded_range)


def forecast_single_term(
    term_row: object,
    apps_indexed: tuple[dict[tuple[str, str] | str, dict[str, int]], bool],
    curve_model: ReferenceCurveModel,
    reference_date: str | date,
    config: ForecastConfig | None = None,
    model_name: str | None = None,
) -> TermForecastResult:
    """単一募集回の着地予測（ガード判定 1〜8 厳守）を実行する。"""
    cfg = config or ForecastConfig()
    req_model = model_name or cfg.default_model
    ref_dt = _to_date(reference_date)
    ref_str = ref_dt.strftime("%Y-%m-%d")

    tid = str(getattr(term_row, "term_id"))
    cid = str(getattr(term_row, "course_id"))
    cname = str(getattr(term_row, "course_name"))
    tname = str(getattr(term_row, "term_name"))
    rec_start = str(getattr(term_row, "recruitment_start"))
    rec_end = str(getattr(term_row, "recruitment_end"))
    target_apps = int(getattr(term_row, "target_applications"))

    start_dt = _to_date(rec_start)
    end_dt = _to_date(rec_end)
    total_days = (end_dt - start_dt).days + 1

    if ref_dt < start_dt:
        term_state, elapsed_days, remaining_days, elapsed_ratio, eff_end_dt = (
            TERM_STATE_BEFORE, 0, total_days, 0.0, None
        )
    elif ref_dt < end_dt:
        elapsed_days = (ref_dt - start_dt).days + 1
        term_state, remaining_days, elapsed_ratio, eff_end_dt = (
            TERM_STATE_ACTIVE, max((end_dt - ref_dt).days, 0), elapsed_days / total_days, ref_dt
        )
    else:
        term_state, elapsed_days, remaining_days, elapsed_ratio, eff_end_dt = (
            TERM_STATE_ENDED, total_days, 0, 1.0, end_dt
        )

    apps_map, has_cid = apps_indexed
    key: tuple[str, str] | str = (cid, tid) if has_cid else tid
    apps_state, missing_days, daily_vals, actual_apps, recorded_apps = _inspect_term_apps_state(
        start_dt, eff_end_dt, apps_map.get(key, {})
    )

    def _non_forecast_result(status: str, reason: str, curve_share: float | None = None) -> TermForecastResult:
        outlook_status, outlook_level = classify_forecast_outlook(status, None, None, target_apps)
        return TermForecastResult(
            term_id=tid, course_id=cid, course_name=cname, term_name=tname,
            recruitment_start=rec_start, recruitment_end=rec_end, reference_date=ref_str,
            term_state=term_state, apps_data_state=apps_state, missing_days=missing_days,
            total_days=total_days, elapsed_days=elapsed_days, remaining_days=remaining_days,
            elapsed_ratio=elapsed_ratio, target_applications=target_apps,
            actual_applications=actual_apps, recorded_applications=recorded_apps,
            status=status, status_reason=reason, requested_model=req_model,
            applied_model=None, fallback_reason=None, uses_linear_fallback=False,
            reference_term_ids=curve_model.completed_term_ids,
            excluded_reference_terms=curve_model.excluded_terms,
            curve_share_at_ref=curve_share, point_forecast=None,
            range_available=False, range_low=None, range_high=None,
            valid_range_term_ids=(), excluded_range_terms=(),
            forecast_minus_target=None, forecast_achievement_rate=None,
            outlook_status=outlook_status, outlook_level=outlook_level, daily_trajectory=(),
        )

    # ガード判定順序 1〜6
    if term_state == TERM_STATE_BEFORE:
        return _non_forecast_result(FORECAST_STATUS_NOT_STARTED, "募集開始前のため予測対象外です。")
    if term_state == TERM_STATE_ENDED:
        msg = "募集終了済みのため確定実績のみ表示します。" if apps_state == APPS_STATE_COMPLETE else "募集終了済みですが申込データに未取得/欠損日があります。"
        return _non_forecast_result(FORECAST_STATUS_COMPLETED, msg)
    if apps_state == APPS_STATE_NO_DATA:
        return _non_forecast_result(FORECAST_STATUS_NO_DATA, "申込実績データが未取得のため算出不可です。")
    if apps_state == APPS_STATE_MISSING:
        return _non_forecast_result(FORECAST_STATUS_MISSING_DATA, f"申込データ欠損が {missing_days} 日あるため算出不可です。")
    if elapsed_days < cfg.min_elapsed_days or elapsed_ratio < cfg.min_elapsed_ratio:
        return _non_forecast_result(
            FORECAST_STATUS_INSUFFICIENT_HISTORY,
            f"データ蓄積中（経過 {cfg.min_elapsed_days} 日かつ {cfg.min_elapsed_ratio * 100:.0f}% 以降に算出：現在 {elapsed_days} 日 / {elapsed_ratio * 100:.1f}%）。",
        )
    assert actual_apps is not None
    if actual_apps <= 0:
        return _non_forecast_result(FORECAST_STATUS_ZERO_ACTUAL, "基準日時点の確定累計申込数が 0 件のため算出不可です。")

    # ガード 8: 曲線モデルで参照回あり時に S(p_t) < eps_S をチェック
    curve_share: float | None = None
    if req_model in CURVE_MODELS and not curve_model.uses_linear_fallback:
        curve_share = curve_model.expected_share(elapsed_ratio)
        if curve_share < cfg.min_curve_share:
            return _non_forecast_result(
                FORECAST_STATUS_INSUFFICIENT_CURVE_SHARE,
                f"過去カーブの累積シェアが極小（{curve_share * 100:.2f}% < {cfg.min_curve_share * 100:.0f}%）のため点予測を保留します。",
                curve_share=curve_share,
            )

    applied_model, point_forecast, y_scale, uses_lin_fb, fb_reason = _compute_model_point_and_scale(
        req_model, elapsed_days, total_days, actual_apps, daily_vals, curve_model, cfg
    )
    trajectory, range_avail, r_lo, r_hi, valid_r_ids, excl_r_terms = _build_trajectory_and_range(
        start_dt, total_days, elapsed_days, daily_vals, actual_apps,
        applied_model, point_forecast, y_scale, curve_model, cfg,
    )
    outlook_status, outlook_level = classify_forecast_outlook(
        FORECAST_STATUS_OK, point_forecast, r_hi, target_apps
    )
    diff_target = point_forecast - float(target_apps) if target_apps > 0 else None
    ach_rate = point_forecast / float(target_apps) if target_apps > 0 else None

    return TermForecastResult(
        term_id=tid, course_id=cid, course_name=cname, term_name=tname,
        recruitment_start=rec_start, recruitment_end=rec_end, reference_date=ref_str,
        term_state=term_state, apps_data_state=apps_state, missing_days=0,
        total_days=total_days, elapsed_days=elapsed_days, remaining_days=remaining_days,
        elapsed_ratio=elapsed_ratio, target_applications=target_apps,
        actual_applications=actual_apps, recorded_applications=recorded_apps,
        status=FORECAST_STATUS_OK, status_reason=fb_reason or "正常に算出されました。",
        requested_model=req_model, applied_model=applied_model,
        fallback_reason=fb_reason, uses_linear_fallback=uses_lin_fb,
        reference_term_ids=curve_model.completed_term_ids,
        excluded_reference_terms=curve_model.excluded_terms,
        curve_share_at_ref=curve_share, point_forecast=point_forecast,
        range_available=range_avail, range_low=r_lo, range_high=r_hi,
        valid_range_term_ids=valid_r_ids, excluded_range_terms=excl_r_terms,
        forecast_minus_target=diff_target, forecast_achievement_rate=ach_rate,
        outlook_status=outlook_status, outlook_level=outlook_level,
        daily_trajectory=trajectory,
    )


def _exclude_term_from_curve(
    base_curve: ReferenceCurveModel,
    exclude_term_id: str,
) -> ReferenceCurveModel:
    """構築済み ReferenceCurveModel から対象 term_id のみを O(N) 辞書フィルタで除外する。"""
    if exclude_term_id not in base_curve.term_curves:
        return base_curve
    rem_curves = {k: v for k, v in base_curve.term_curves.items() if k != exclude_term_id}
    rem_ids = tuple(k for k in base_curve.completed_term_ids if k != exclude_term_id)
    return ReferenceCurveModel(
        completed_term_ids=rem_ids,
        term_curves=rem_curves,
        uses_linear_fallback=(len(rem_ids) == 0),
        excluded_terms=base_curve.excluded_terms,
    )


def compute_all_term_forecasts(
    master_df: pd.DataFrame,
    apps_df: pd.DataFrame,
    reference_date: str | date,
    config: ForecastConfig | None = None,
    model_name: str | None = None,
) -> ForecastAnalysisResult:
    """全募集回について対象回除外の標準カーブで着地予測を一括算出する。"""
    cfg = config or ForecastConfig()
    ref_str = _to_date(reference_date).strftime("%Y-%m-%d")
    apps_indexed = index_apps_up_to_date(apps_df, ref_str)
    base_curve = build_forecast_reference_curve(master_df, apps_indexed, ref_str)

    if master_df.empty:
        return ForecastAnalysisResult(ref_str, cfg, (), (), ())

    results: list[TermForecastResult] = []
    for term in master_df.itertuples(index=False):
        tid = str(term.term_id)
        term_curve = _exclude_term_from_curve(base_curve, tid)
        results.append(
            forecast_single_term(
                term_row=term,
                apps_indexed=apps_indexed,
                curve_model=term_curve,
                reference_date=ref_str,
                config=cfg,
                model_name=model_name,
            )
        )

    state_rank = {TERM_STATE_ACTIVE: 0, TERM_STATE_ENDED: 1, TERM_STATE_BEFORE: 2}
    results.sort(
        key=lambda r: (
            state_rank.get(r.term_state, 9),
            OUTLOOK_PRIORITY.get(r.outlook_status, 9),
            r.forecast_achievement_rate if r.forecast_achievement_rate is not None else 999.0,
            r.term_id,
        )
    )
    return ForecastAnalysisResult(
        reference_date=ref_str,
        config=cfg,
        term_results=tuple(results),
        reference_term_ids=base_curve.completed_term_ids,
        excluded_reference_terms=base_curve.excluded_terms,
    )
