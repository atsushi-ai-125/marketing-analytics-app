"""O-3（着地予測・フォーキャスト）ロジック・バックテスト・性能テスト。"""

from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path
import time

import pandas as pd
import pytest

from src.analytics.forecast import (
    BACKTEST_MODELS,
    BacktestPointResult,
    EVAL_AXIS_EXPANDING,
    EVAL_AXIS_LOCO,
    EVAL_AXIS_LOO,
    FORECAST_STATUS_COMPLETED,
    FORECAST_STATUS_INSUFFICIENT_CURVE_SHARE,
    FORECAST_STATUS_INSUFFICIENT_HISTORY,
    FORECAST_STATUS_MISSING_DATA,
    FORECAST_STATUS_NOT_STARTED,
    FORECAST_STATUS_NO_DATA,
    FORECAST_STATUS_OK,
    FORECAST_STATUS_ZERO_ACTUAL,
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
    OUTLOOK_UNAVAILABLE,
    aggregate_backtest_metrics,
    build_forecast_reference_curve,
    classify_forecast_outlook,
    compute_all_term_forecasts,
    forecast_single_term,
    index_apps_up_to_date,
    run_backtest,
)
from src.analytics.forecast.cli import main as forecast_cli_main
from src.analytics.service import run_forecast_analysis, run_forecast_backtest
from src.db.repository import (
    load_applications_daily_up_to_date,
    load_forecast_inputs_snapshot,
    upsert_ads_daily,
    upsert_applications_daily,
    upsert_course_master,
    upsert_ga4_daily,
)
from src.db.schema import init_db
from src.ui.page_forecast.helpers import evaluate_forecast_banner


def _make_term_row(
    term_id: str,
    course_id: str,
    start: str,
    end: str,
    target: int = 100,
    course_name: str = "テスト講座",
) -> dict[str, object]:
    end_dt = date.fromisoformat(end)
    return {
        "term_id": term_id,
        "course_id": course_id,
        "course_name": course_name,
        "landing_page": f"/{course_id.lower()}/",
        "term_name": term_id,
        "recruitment_start": start,
        "recruitment_end": end,
        "course_start": (end_dt + timedelta(days=10)).isoformat(),
        "target_applications": target,
        "ad_budget_jpy": 100000,
    }


def _make_daily_apps(
    course_id: str,
    term_id: str,
    start: str,
    values: list[int],
) -> list[dict[str, object]]:
    start_dt = date.fromisoformat(start)
    return [
        {
            "date": (start_dt + timedelta(days=i)).isoformat(),
            "course_id": course_id,
            "term_id": term_id,
            "applications": int(v),
        }
        for i, v in enumerate(values)
    ]


def test_future_row_mutation_invariance() -> None:
    """基準日（cut_date）より後の申込データを改変しても予測・軌道・R-A レンジが 1 bit も変わらないこと。"""
    master_df = pd.DataFrame(
        [
            _make_term_row("REF-1", "C01", "2026-01-01", "2026-01-10", target=100),
            _make_term_row("REF-2", "C02", "2026-02-01", "2026-02-10", target=100),
            _make_term_row("ACT-1", "C03", "2026-04-01", "2026-04-20", target=200),
        ]
    )
    ref1_vals = [10] * 10
    ref2_vals = [20, 10, 5, 5, 5, 5, 10, 10, 15, 15]
    act_base = [12] * 10 + [5] * 10
    act_mutated = [12] * 10 + [99999] * 10

    apps_base = pd.DataFrame(
        _make_daily_apps("C01", "REF-1", "2026-01-01", ref1_vals)
        + _make_daily_apps("C02", "REF-2", "2026-02-01", ref2_vals)
        + _make_daily_apps("C03", "ACT-1", "2026-04-01", act_base)
    )
    apps_mut = pd.DataFrame(
        _make_daily_apps("C01", "REF-1", "2026-01-01", ref1_vals)
        + _make_daily_apps("C02", "REF-2", "2026-02-01", ref2_vals)
        + _make_daily_apps("C03", "ACT-1", "2026-04-01", act_mutated)
    )

    cut_date = "2026-04-10"
    res1 = compute_all_term_forecasts(master_df, apps_base, reference_date=cut_date).by_term_id["ACT-1"]
    res2 = compute_all_term_forecasts(master_df, apps_mut, reference_date=cut_date).by_term_id["ACT-1"]

    assert res1 == res2
    assert res1.actual_applications == 120


def test_mathematical_consistency_and_hand_calculation() -> None:
    """全モデルの独立手計算一致、日次軌道接続・非負・終点・丸め総和・M3 重み境界を検証する。"""
    master_df = pd.DataFrame(
        [
            # 10日間: [20, 10, 10, 10, 10, 5, 5, 10, 10, 10] -> 累積シェア [0.2, 0.3, 0.4, 0.5, 0.6, 0.65, 0.70, 0.80, 0.90, 1.0]
            _make_term_row("REF-A", "C01", "2026-01-01", "2026-01-10", target=100),
            # 10日間: [10, 10, 10, 10, 10, 10, 10, 10, 10, 10] -> 線形 [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
            _make_term_row("REF-B", "C02", "2026-02-01", "2026-02-10", target=100),
            # 10日間: 基準日 Day 8（2026-03-08）まで [10, 10, 10, 10, 10, 10, 10, 20] -> C(8) = 90
            _make_term_row("CUR-1", "C03", "2026-03-01", "2026-03-10", target=120),
        ]
    )
    ref_a = [20, 10, 10, 10, 10, 5, 5, 10, 10, 10]
    ref_b = [10] * 10
    cur_vals = [10, 10, 10, 10, 10, 10, 10, 20]
    apps_df = pd.DataFrame(
        _make_daily_apps("C01", "REF-A", "2026-01-01", ref_a)
        + _make_daily_apps("C02", "REF-B", "2026-02-01", ref_b)
        + _make_daily_apps("C03", "CUR-1", "2026-03-01", cur_vals)
    )
    ref_date = "2026-03-08"
    cfg = ForecastConfig(min_elapsed_days=7, min_elapsed_ratio=0.10, recent_window_days=7, hybrid_recent_weight=0.30)

    # S(0.8) = median(0.80, 0.80) = 0.80
    # S(0.1) = median(0.20, 0.10) = 0.15 -> delta_S_7 = 0.80 - 0.15 = 0.65
    # delta_C_7 = sum(cur_vals[-7:]) = 80
    # M0a = 90 / 0.8 = 112.5
    # M0b = 90 + (80 / 7) * 2 = 90 + 160/7
    # M1 = 90 / 0.80 = 112.5
    # M2 = 90 + (80 / 0.65) * (1 - 0.80) = 90 + 16 / 0.65
    # M3 = 90 + (0.7 * 112.5 + 0.3 * (80 / 0.65)) * 0.20
    expected = {
        MODEL_M0A: 90.0 / 0.8,
        MODEL_M0B: 90.0 + (80.0 / 7.0) * 2.0,
        MODEL_M1: 90.0 / 0.80,
        MODEL_M2: 90.0 + (80.0 / 0.65) * 0.20,
        MODEL_M3: 90.0 + (0.70 * (90.0 / 0.80) + 0.30 * (80.0 / 0.65)) * 0.20,
    }

    for model_name, exp_val in expected.items():
        res = compute_all_term_forecasts(
            master_df, apps_df, reference_date=ref_date, config=cfg, model_name=model_name
        ).by_term_id["CUR-1"]
        assert res.status == FORECAST_STATUS_OK
        assert res.applied_model == model_name
        assert res.point_forecast == pytest.approx(exp_val, abs=1e-10)

        # 軌道整合性：基準日接続、増分非負、終点一致、丸め総和一致
        traj = res.daily_trajectory
        assert len(traj) == 10
        assert traj[7].is_actual is True
        assert traj[7].actual_cumulative == 90
        assert traj[7].forecast_cumulative == pytest.approx(90.0, abs=1e-10)
        assert traj[9].forecast_cumulative == pytest.approx(exp_val, abs=1e-10)
        for idx in range(8, 10):
            assert traj[idx].forecast_cumulative is not None
            assert traj[idx - 1].forecast_cumulative is not None
            assert traj[idx].forecast_cumulative >= traj[idx - 1].forecast_cumulative - 1e-12
        rounded_sum = sum(p.forecast_daily_rounded or 0 for p in traj[8:])
        assert rounded_sum == round(exp_val) - 90

    # R-A レンジ手計算：S_A(0.8)=0.8, S_A(1)=1.0 -> 90/0.8=112.5; S_B(0.8)=0.8, S_B(1)=1.0 -> 112.5
    res_m1 = compute_all_term_forecasts(master_df, apps_df, reference_date=ref_date, config=cfg).by_term_id["CUR-1"]
    assert res_m1.range_available is True
    assert res_m1.range_low == pytest.approx(112.5, abs=1e-10)
    assert res_m1.range_high == pytest.approx(112.5, abs=1e-10)

    # M3 で w=0 -> M1, w=1 -> M2 に厳密一致
    res_w0 = compute_all_term_forecasts(
        master_df, apps_df, ref_date, ForecastConfig(hybrid_recent_weight=0.0), MODEL_M3
    ).by_term_id["CUR-1"]
    res_w1 = compute_all_term_forecasts(
        master_df, apps_df, ref_date, ForecastConfig(hybrid_recent_weight=1.0), MODEL_M3
    ).by_term_id["CUR-1"]
    assert res_w0.point_forecast == pytest.approx(expected[MODEL_M1], abs=1e-10)
    assert res_w1.point_forecast == pytest.approx(expected[MODEL_M2], abs=1e-10)


def test_guards_and_edge_cases() -> None:
    """全ガード条件・フォールバック・レンジ除外・到達見込み分類を網羅確認する。"""
    master_df = pd.DataFrame(
        [
            _make_term_row("BEFORE", "C01", "2026-05-01", "2026-05-10", target=100),
            _make_term_row("ENDED-OK", "C02", "2026-01-01", "2026-01-10", target=100),
            _make_term_row("ENDED-MISS", "C03", "2026-01-01", "2026-01-10", target=100),
            _make_term_row("NODATA", "C04", "2026-04-01", "2026-04-20", target=100),
            _make_term_row("MISSING", "C05", "2026-04-01", "2026-04-20", target=100),
            _make_term_row("SHORT-DAYS", "C06", "2026-04-06", "2026-04-20", target=100),  # 5日経過
            _make_term_row("SHORT-RATIO", "C07", "2026-04-02", "2026-07-31", target=100),  # 9日/121日 = 7.4% < 10%
            _make_term_row("ZERO-ACT", "C08", "2026-04-01", "2026-04-20", target=100),
        ]
    )
    apps_rows = (
        _make_daily_apps("C02", "ENDED-OK", "2026-01-01", [10] * 10)
        + _make_daily_apps("C03", "ENDED-MISS", "2026-01-01", [10] * 9)  # 1日欠損
        + _make_daily_apps("C05", "MISSING", "2026-04-01", [5] * 8)  # 10日経過のうち8日のみ
        + _make_daily_apps("C06", "SHORT-DAYS", "2026-04-06", [5] * 5)
        + _make_daily_apps("C07", "SHORT-RATIO", "2026-04-02", [5] * 9)
        + _make_daily_apps("C08", "ZERO-ACT", "2026-04-01", [0] * 10)
    )
    apps_df = pd.DataFrame(apps_rows)
    res_map = compute_all_term_forecasts(master_df, apps_df, reference_date="2026-04-10").by_term_id

    assert res_map["BEFORE"].status == FORECAST_STATUS_NOT_STARTED
    assert res_map["ENDED-OK"].status == FORECAST_STATUS_COMPLETED
    assert res_map["ENDED-OK"].actual_applications == 100
    assert res_map["ENDED-MISS"].status == FORECAST_STATUS_COMPLETED
    assert res_map["ENDED-MISS"].actual_applications is None
    assert res_map["ENDED-MISS"].missing_days == 1
    assert res_map["NODATA"].status == FORECAST_STATUS_NO_DATA
    assert res_map["MISSING"].status == FORECAST_STATUS_MISSING_DATA
    assert res_map["MISSING"].missing_days == 2
    assert res_map["SHORT-DAYS"].status == FORECAST_STATUS_INSUFFICIENT_HISTORY
    assert res_map["SHORT-RATIO"].status == FORECAST_STATUS_INSUFFICIENT_HISTORY
    assert res_map["ZERO-ACT"].status == FORECAST_STATUS_ZERO_ACTUAL

    # 完了回 0 件 -> 線形フォールバック
    only_active_master = pd.DataFrame([_make_term_row("ACT", "C10", "2026-04-01", "2026-04-20", target=100)])
    only_active_apps = pd.DataFrame(_make_daily_apps("C10", "ACT", "2026-04-01", [5] * 10))
    fb_res = compute_all_term_forecasts(only_active_master, only_active_apps, "2026-04-10").by_term_id["ACT"]
    assert fb_res.status == FORECAST_STATUS_OK
    assert fb_res.uses_linear_fallback is True
    assert fb_res.applied_model == MODEL_M0A_FALLBACK
    assert fb_res.point_forecast == pytest.approx(100.0, abs=1e-10)
    assert fb_res.range_available is False

    # S(p_t) < 0.02 -> insufficient_curve_share / 個別 S_i < 0.02 除外でレンジ不可
    tiny_master = pd.DataFrame(
        [
            _make_term_row("TINY-1", "C20", "2026-01-01", "2026-02-09", target=100),  # 40日
            _make_term_row("TINY-2", "C21", "2026-01-01", "2026-02-09", target=100),  # 40日
            _make_term_row("ACT-2", "C22", "2026-04-01", "2026-05-10", target=100),  # 40日, Day8=20%
        ]
    )
    # TINY-1: 序盤ゼロ・末尾集中 (Day8 時点シェア 0.0)
    t1_vals = [0] * 30 + [10] * 10
    # TINY-2: 序盤1% (Day8 時点で 1/100 = 0.01 < 0.02)
    t2_vals = [0] * 7 + [1] + [0] * 22 + [99] + [0] * 9
    act2_vals = [5] * 8
    tiny_apps = pd.DataFrame(
        _make_daily_apps("C20", "TINY-1", "2026-01-01", t1_vals)
        + _make_daily_apps("C21", "TINY-2", "2026-01-01", t2_vals)
        + _make_daily_apps("C22", "ACT-2", "2026-04-01", act2_vals)
    )
    tiny_res = compute_all_term_forecasts(tiny_master, tiny_apps, "2026-04-08").by_term_id["ACT-2"]
    assert tiny_res.status == FORECAST_STATUS_INSUFFICIENT_CURVE_SHARE

    # 個別 1 回だけ極小 (TINY-1=0.0, NORM-2=0.20, ACT-2=0.20 -> median 0.10 >= 0.02 だが有効レンジ1件 < 2)
    norm_vals = [10] * 40
    mix_apps = pd.DataFrame(
        _make_daily_apps("C20", "TINY-1", "2026-01-01", t1_vals)
        + _make_daily_apps("C21", "TINY-2", "2026-01-01", norm_vals)
        + _make_daily_apps("C22", "ACT-2", "2026-04-01", act2_vals)
    )
    mix_res = compute_all_term_forecasts(tiny_master, mix_apps, "2026-04-08").by_term_id["ACT-2"]
    assert mix_res.status == FORECAST_STATUS_OK
    assert mix_res.range_available is False
    assert len(mix_res.excluded_range_terms) == 1
    assert mix_res.excluded_range_terms[0][0] == "TINY-1"

    # 直近 7 日ゼロ時の M2/M3 挙動（予測が実績を下回らない）と M1 フォールバック
    zero7_apps = pd.DataFrame(
        _make_daily_apps("C20", "TINY-1", "2026-01-01", norm_vals)
        + _make_daily_apps("C21", "TINY-2", "2026-01-01", norm_vals)
        + _make_daily_apps("C22", "ACT-2", "2026-04-01", [50] + [0] * 7)
    )
    m2_z = compute_all_term_forecasts(tiny_master, zero7_apps, "2026-04-08", model_name=MODEL_M2).by_term_id["ACT-2"]
    assert m2_z.applied_model == MODEL_M2
    assert m2_z.point_forecast == pytest.approx(50.0, abs=1e-10)

    # t <= W で M2/M3 は M1 へ切替
    t7_apps = pd.DataFrame(
        _make_daily_apps("C20", "TINY-1", "2026-01-01", norm_vals)
        + _make_daily_apps("C21", "TINY-2", "2026-01-01", norm_vals)
        + _make_daily_apps("C22", "ACT-2", "2026-04-01", [10] * 7)
    )
    m2_t7 = compute_all_term_forecasts(tiny_master, t7_apps, "2026-04-07", model_name=MODEL_M2).by_term_id["ACT-2"]
    assert m2_t7.applied_model == MODEL_M1
    assert m2_t7.fallback_reason is not None

    # delta_S_W < 0.02 で M1 へ切替
    flat_mid_vals = [100] + [0] * 38 + [100]  # 中盤(Day2..Day39)のシェア増分 0
    flat_apps = pd.DataFrame(
        _make_daily_apps("C20", "TINY-1", "2026-01-01", flat_mid_vals)
        + _make_daily_apps("C21", "TINY-2", "2026-01-01", flat_mid_vals)
        + _make_daily_apps("C22", "ACT-2", "2026-04-01", [10] * 10)
    )
    m3_flat = compute_all_term_forecasts(tiny_master, flat_apps, "2026-04-10", model_name=MODEL_M3).by_term_id["ACT-2"]
    assert m3_flat.applied_model == MODEL_M1
    assert m3_flat.fallback_reason is not None

    # O-3 到達見込み 4 区分
    assert classify_forecast_outlook(FORECAST_STATUS_OK, 100.0, 120.0, 100) == (OUTLOOK_ON_TARGET, "ok")
    assert classify_forecast_outlook(FORECAST_STATUS_OK, 90.0, 105.0, 100) == (OUTLOOK_IN_RANGE, "warning")
    assert classify_forecast_outlook(FORECAST_STATUS_OK, 96.0, None, 100) == (OUTLOOK_IN_RANGE, "warning")
    assert classify_forecast_outlook(FORECAST_STATUS_OK, 80.0, 95.0, 100) == (OUTLOOK_BELOW_TARGET, "danger")
    assert classify_forecast_outlook(FORECAST_STATUS_OK, 90.0, None, 100) == (OUTLOOK_BELOW_TARGET, "danger")
    assert classify_forecast_outlook(FORECAST_STATUS_OK, 100.0, 100.0, 0) == (OUTLOOK_UNAVAILABLE, "info")
    assert classify_forecast_outlook(FORECAST_STATUS_NO_DATA, None, None, 100) == (OUTLOOK_UNAVAILABLE, "info")


def test_backtest_leak_prevention_dedup_and_zero_actual() -> None:
    """時系列除外・LOCO 同一講座除外・T=1除外・短期回重複排除・Y=0 処理を検証する。"""
    master_df = pd.DataFrame(
        [
            _make_term_row("A-1", "CA", "2026-01-01", "2026-01-20", target=200),  # 20日
            _make_term_row("A-2", "CA", "2026-02-01", "2026-02-20", target=200),  # 20日
            _make_term_row("B-1", "CB", "2026-03-01", "2026-03-20", target=200),  # 20日
            _make_term_row("ONE-DAY", "CC", "2026-04-01", "2026-04-01", target=50),  # T=1 対象外
            _make_term_row("SHORT-2D", "CD", "2026-04-05", "2026-04-06", target=50),  # T=2 -> 30%,50%重複
        ]
    )
    apps_df = pd.DataFrame(
        _make_daily_apps("CA", "A-1", "2026-01-01", [10] * 20)
        + _make_daily_apps("CA", "A-2", "2026-02-01", [12] * 20)
        + _make_daily_apps("CB", "B-1", "2026-03-01", [8] * 20)
        + _make_daily_apps("CC", "ONE-DAY", "2026-04-01", [10])
        + _make_daily_apps("CD", "SHORT-2D", "2026-04-05", [10, 10])
    )
    report = run_backtest(master_df, apps_df, reference_date="2026-05-01")
    assert "ONE-DAY" not in report.evaluated_term_ids
    assert any(tid == "ONE-DAY" for tid, _ in report.excluded_terms)

    # expanding: A-1 (1月終了) の時点では未来完了回 (A-2, B-1) が一切参照されない（reference_count == 0）
    a1_exp = [
        p for p in report.point_results
        if p.eval_axis == EVAL_AXIS_EXPANDING and p.term_id == "A-1" and p.model_name == MODEL_M1
    ]
    assert all(p.reference_count == 0 for p in a1_exp)
    assert any(p.cut_day == 6 and p.status == FORECAST_STATUS_INSUFFICIENT_HISTORY for p in a1_exp)
    assert all(p.uses_linear_fallback for p in a1_exp if p.status == FORECAST_STATUS_OK)

    # expanding: B-1 (3月終了) の時点では A-1, A-2 の 2 回が参照可能
    b1_exp = [
        p for p in report.point_results
        if p.eval_axis == EVAL_AXIS_EXPANDING and p.term_id == "B-1" and p.model_name == MODEL_M1
    ]
    assert all(p.reference_count == 2 for p in b1_exp)

    # loco: A-1, A-2 は同一 course_id=CA を除外するため B-1, ONE-DAY, SHORT-2D (3件) が参照対象
    a1_loco = [
        p for p in report.point_results
        if p.eval_axis == EVAL_AXIS_LOCO and p.term_id == "A-1" and p.model_name == MODEL_M1
    ]
    assert all(p.reference_count == 3 for p in a1_loco)

    # loo: A-1 は自分以外の 4 回 (A-2, B-1, ONE-DAY, SHORT-2D) が参照対象
    a1_loo = [
        p for p in report.point_results
        if p.eval_axis == EVAL_AXIS_LOO and p.term_id == "A-1" and p.model_name == MODEL_M1
    ]
    assert all(p.reference_count == 4 for p in a1_loo)

    # 短期回 (T=2) は nominal 0.30 と 0.50 がともに cut_day=1 で重複
    # -> 時点別ではそれぞれカウント、総合 (nominal_ratio is None) では重複除外
    overall_exp_m1 = next(
        s for s in report.summaries
        if s.eval_axis == EVAL_AXIS_EXPANDING and s.nominal_ratio is None and s.model_name == MODEL_M1
    )
    # A-1(3) + A-2(3) + B-1(3) + SHORT-2D(1 unique cut_date) = 10
    assert overall_exp_m1.total_cases == 10

    # Y=0 時の相対指標 None 処理・MAE 算出・共通対象比較テスト
    syn_pts: list[BacktestPointResult] = []
    for ratio in (0.30, 0.50, 0.70):
        for model in BACKTEST_MODELS:
            syn_pts.append(
                BacktestPointResult(
                    eval_axis=EVAL_AXIS_EXPANDING,
                    term_id="Z-TERM",
                    course_id="CZ",
                    course_name="ゼロ実績",
                    model_name=model,
                    applied_model=model,
                    status=FORECAST_STATUS_OK,
                    uses_linear_fallback=False,
                    fallback_reason=None,
                    nominal_ratio=ratio,
                    cut_day=int(ratio * 10),
                    total_days=10,
                    cut_date=f"2026-01-0{int(ratio * 10)}",
                    actual_ratio=ratio,
                    actual_at_cut=0,
                    final_actual=0,
                    target_applications=10,
                    point_forecast=5.0,
                    range_available=False,
                    range_low=None,
                    range_high=None,
                    reference_count=0,
                    valid_range_count=0,
                    excluded_range_count=0,
                    abs_error=5.0,
                    ape=None,
                    signed_pe=None,
                    in_range=None,
                    relative_range_width=None,
                    target_match=True,
                )
            )
    zero_summaries = aggregate_backtest_metrics(syn_pts)
    z_m1 = next(
        s for s in zero_summaries
        if s.eval_axis == EVAL_AXIS_EXPANDING and s.nominal_ratio == 0.50 and s.model_name == MODEL_M1
    )
    assert z_m1.zero_actual_excluded_cases == 1
    assert z_m1.mape is None
    assert z_m1.mpe is None
    assert z_m1.skill_score_vs_m0a is None
    assert z_m1.mae == pytest.approx(5.0, abs=1e-10)


def test_db_service_and_cli_smoke(tmp_path: Path) -> None:
    """DB 基準日上限 SQL・サービス層・CLI レポート出力が連動して動作すること。"""
    db = tmp_path / "forecast_smoke.db"
    init_db(db)
    master_df = pd.DataFrame(
        [
            _make_term_row("R1", "C1", "2026-01-01", "2026-01-10", target=100),
            _make_term_row("R2", "C2", "2026-02-01", "2026-02-10", target=100),
            _make_term_row("ACT", "C3", "2026-03-01", "2026-03-20", target=200),
        ]
    )
    apps_df = pd.DataFrame(
        _make_daily_apps("C1", "R1", "2026-01-01", [10] * 10)
        + _make_daily_apps("C2", "R2", "2026-02-01", [10] * 10)
        + _make_daily_apps("C3", "ACT", "2026-03-01", [10] * 15)  # Day15 まで登録
    )
    upsert_course_master(master_df, db_path=db)
    upsert_applications_daily(apps_df, db_path=db)

    # reference_date=2026-03-10 を渡すと SQL 時点で Day11〜15 が取得されない
    sliced = load_applications_daily_up_to_date(db, reference_date="2026-03-10")
    assert sliced["date"].max() == "2026-03-10"

    analysis = run_forecast_analysis(db, reference_date="2026-03-10")
    assert analysis.by_term_id["ACT"].actual_applications == 100
    assert analysis.by_term_id["ACT"].point_forecast == pytest.approx(200.0, abs=1e-10)

    bt = run_forecast_backtest(db, reference_date="2026-03-10")
    assert bt.evaluated_term_ids == ("R1", "R2")

    md_out = tmp_path / "bt.md"
    json_out = tmp_path / "bt.json"
    exit_code = forecast_cli_main(
        ["--db-path", str(db), "--reference-date", "2026-03-10", "--output", str(md_out), "--json-output", str(json_out)]
    )
    assert exit_code == 0
    assert "O-3 着地予測 バックテストレポート" in md_out.read_text(encoding="utf-8")
    parsed_json = json.loads(json_out.read_text(encoding="utf-8"))
    assert parsed_json["evaluated_term_ids"] == ["R1", "R2"]
    db.unlink()


def test_codex_review_regressions_float_ra_banner_snapshot_and_backtest_invariance(
    tmp_path: Path,
) -> None:
    """Codex 指摘 #1〜#5 の回帰テスト（浮動小数点誤差・R-A純粋幅・バナー文言・スナップショット・未来改変不変）。"""
    # #1: 募集25日・7日目実績7件・目標25件（7/(7/25) = 24.999999999999996）が達成見込み＆target_match=Trueになること
    master_25 = pd.DataFrame([_make_term_row("T25", "C25", "2026-01-01", "2026-01-25", target=25)])
    apps_25 = pd.DataFrame(_make_daily_apps("C25", "T25", "2026-01-01", [1] * 25))
    fc_25 = compute_all_term_forecasts(master_25, apps_25, reference_date="2026-01-07").by_term_id["T25"]
    assert fc_25.point_forecast == pytest.approx(25.0, abs=1e-12)
    assert fc_25.outlook_status == OUTLOOK_ON_TARGET

    bt_25 = run_backtest(master_25, apps_25, reference_date="2026-02-01")
    t25_m0a_30 = next(
        p for p in bt_25.point_results
        if p.eval_axis == EVAL_AXIS_EXPANDING and p.nominal_ratio == 0.30 and p.model_name == MODEL_M0A
    )
    assert t25_m0a_30.target_match is True

    # #2: M2 点予測 (~114.62) が過去有効2回 (112.5) の外に出ても R-A レンジは純粋 min〜max (112.5) を維持し拡張されないこと
    master_ra = pd.DataFrame(
        [
            _make_term_row("REF-A", "C01", "2026-01-01", "2026-01-10", target=100),
            _make_term_row("REF-B", "C02", "2026-02-01", "2026-02-10", target=100),
            _make_term_row("CUR-1", "C03", "2026-03-01", "2026-03-10", target=120),
        ]
    )
    apps_ra = pd.DataFrame(
        _make_daily_apps("C01", "REF-A", "2026-01-01", [20, 10, 10, 10, 10, 5, 5, 10, 10, 10])
        + _make_daily_apps("C02", "REF-B", "2026-02-01", [10] * 10)
        + _make_daily_apps("C03", "CUR-1", "2026-03-01", [10, 10, 10, 10, 10, 10, 10, 20])
    )
    res_m2 = compute_all_term_forecasts(
        master_ra, apps_ra, reference_date="2026-03-08", model_name=MODEL_M2
    ).by_term_id["CUR-1"]
    assert res_m2.point_forecast == pytest.approx(90.0 + (80.0 / 0.65) * 0.20, abs=1e-10)
    assert res_m2.range_available is True
    assert res_m2.range_low == pytest.approx(112.5, abs=1e-10)
    assert res_m2.range_high == pytest.approx(112.5, abs=1e-10)

    # #3: レンジ不可（完了回0件）かつ 95%以上100%未満の要注意バナーが「過去形状レンジ上限」と言わないこと
    master_no_ref = pd.DataFrame([_make_term_row("NR-1", "CNR", "2026-04-01", "2026-04-20", target=100)])
    # Day 10 で 48 件 -> 線形予測 96 件 (target*0.95 <= 96 < target)
    apps_no_ref = pd.DataFrame(_make_daily_apps("CNR", "NR-1", "2026-04-01", [4, 5, 5, 5, 5, 4, 5, 5, 5, 5]))
    analysis_nr = compute_all_term_forecasts(master_no_ref, apps_no_ref, reference_date="2026-04-10")
    lvl, _, detail = evaluate_forecast_banner(analysis_nr)
    assert lvl == "warning"
    assert "シナリオ幅は算出不可" in detail
    assert "過去形状レンジ上限" not in detail

    # #4: load_forecast_inputs_snapshot が空 DB・正常 DB で単一スナップショット読取すること
    empty_db = tmp_path / "snap_empty.db"
    ref_e, m_e, a_e = load_forecast_inputs_snapshot(empty_db)
    assert ref_e is None and m_e.empty and a_e.empty

    snap_db = tmp_path / "snap_ok.db"
    upsert_course_master(master_ra, db_path=snap_db)
    upsert_applications_daily(apps_ra, db_path=snap_db)
    ref_ok, m_ok, a_ok = load_forecast_inputs_snapshot(snap_db, reference_date="2026-03-05")
    assert ref_ok == "2026-03-05"
    assert len(m_ok) == 3
    assert a_ok["date"].max() == "2026-03-05"
    empty_db.unlink()
    snap_db.unlink()

    # #5: cut_apps_cache 廃止後のバックテストで対象回・未来完了回の未来行改変不変を検証
    bt_master = pd.DataFrame(
        [
            _make_term_row("BT-1", "CB1", "2026-01-01", "2026-01-20", target=200),
            _make_term_row("BT-2", "CB2", "2026-02-01", "2026-02-20", target=200),
        ]
    )
    apps_bt_base = pd.DataFrame(
        _make_daily_apps("CB1", "BT-1", "2026-01-01", [10] * 20)
        + _make_daily_apps("CB2", "BT-2", "2026-02-01", [10] * 20)
    )
    apps_bt_mut = pd.DataFrame(
        _make_daily_apps("CB1", "BT-1", "2026-01-01", [10] * 20)
        + _make_daily_apps("CB2", "BT-2", "2026-02-01", [10] * 10 + [999] * 10)
    )
    rep1 = run_backtest(bt_master, apps_bt_base, reference_date="2026-03-01")
    rep2 = run_backtest(bt_master, apps_bt_mut, reference_date="2026-03-01")
    bt2_p1 = [
        (p.model_name, p.nominal_ratio, p.point_forecast, p.range_low, p.range_high)
        for p in rep1.point_results
        if p.eval_axis == EVAL_AXIS_EXPANDING and p.term_id == "BT-2" and p.nominal_ratio <= 0.50
    ]
    bt2_p2 = [
        (p.model_name, p.nominal_ratio, p.point_forecast, p.range_low, p.range_high)
        for p in rep2.point_results
        if p.eval_axis == EVAL_AXIS_EXPANDING and p.term_id == "BT-2" and p.nominal_ratio <= 0.50
    ]
    assert bt2_p1 == bt2_p2


@pytest.mark.slow
def test_forecast_1m_rows_performance_under_one_second(tmp_path: Path) -> None:
    """100 万行級 DB に対しキャッシュなし単発予測（SQL 読込＋計算）の中央値・最大値が 1 秒以内であること。"""
    db = tmp_path / "perf_1m_forecast.db"
    init_db(db)

    # 200 募集回（完了 180 回 + 募集中 20 回）、GA4 約 90 万行 + 広告 約 10 万行 + 申込 約 1.5 万行
    n_terms = 200
    base_start = date(2021, 1, 1)
    master_rows: list[dict[str, object]] = []
    apps_rows: list[dict[str, object]] = []
    ads_rows: list[dict[str, object]] = []

    for i in range(n_terms):
        cid = f"C{i % 20:03d}"
        tid = f"T-{i:03d}"
        if i < 180:
            st_dt = base_start + timedelta(days=i * 9)
            rec_days = 30
            act_days = 30
        else:
            st_dt = date(2026, 6, 1)
            rec_days = 30
            act_days = 15
        end_dt = st_dt + timedelta(days=rec_days - 1)
        master_rows.append(
            _make_term_row(tid, cid, st_dt.isoformat(), end_dt.isoformat(), target=300)
        )
        for d_off in range(act_days):
            d_str = (st_dt + timedelta(days=d_off)).isoformat()
            apps_rows.append({"date": d_str, "course_id": cid, "term_id": tid, "applications": 10})
            for plat in ("Google広告", "Meta広告"):
                ads_rows.append(
                    {
                        "date": d_str,
                        "platform": plat,
                        "campaign_name": f"{tid}_{plat}",
                        "course_id": cid,
                        "term_id": tid,
                        "impressions": 1000,
                        "clicks": 30,
                        "cost_jpy": 5000,
                        "platform_conversions": 2,
                    }
                )

    # GA4 900,000 行（20 LP × 6,429 日 × 7 チャネル ≒ 900,060 行）
    channels = ("Organic Search", "Paid Search", "Organic Social", "Paid Social", "Direct", "Referral", "Unassigned")
    ga4_days = 6429
    ga4_rows: list[dict[str, object]] = []
    for lp_idx in range(20):
        lp = f"/c{lp_idx:03d}/"
        for d_off in range(ga4_days):
            d_str = (date(2009, 1, 1) + timedelta(days=d_off)).isoformat()
            for ch in channels:
                ga4_rows.append(
                    {
                        "date": d_str,
                        "landing_page": lp,
                        "channel_group": ch,
                        "sessions": 50,
                        "total_users": 45,
                        "new_users": 35,
                        "engaged_sessions": 25,
                        "form_start": 5,
                        "application_submit": 1,
                    }
                )

    # 合計約 91.7 万〜100 万行になるよう ads を 10 万行へ拡張
    extra_ads = []
    for k in range(88000):
        extra_ads.append(
            {
                "date": (date(2021, 1, 1) + timedelta(days=k % 1800)).isoformat(),
                "platform": "X広告",
                "campaign_name": f"BULK_{k}",
                "course_id": f"C{k % 20:03d}",
                "term_id": f"T-{k % 180:03d}",
                "impressions": 100,
                "clicks": 5,
                "cost_jpy": 500,
                "platform_conversions": 0,
            }
        )

    upsert_course_master(pd.DataFrame(master_rows), db_path=db)
    upsert_applications_daily(pd.DataFrame(apps_rows), db_path=db)
    upsert_ads_daily(pd.DataFrame(ads_rows + extra_ads), db_path=db)
    upsert_ga4_daily(pd.DataFrame(ga4_rows), db_path=db)

    ref_date = "2026-06-15"
    timings: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        res = run_forecast_analysis(db_path=db, reference_date=ref_date)
        timings.append(time.perf_counter() - t0)
        assert len(res.active_results) == 20

    timings.sort()
    median_s = timings[len(timings) // 2]
    max_s = timings[-1]
    assert median_s < 1.0, f"100万行級 DB 単発予測の中央値が 1.0 秒超過: {median_s:.3f}s"
    assert max_s < 1.0, f"100万行級 DB 単発予測の最大値が 1.0 秒超過: {max_s:.3f}s"

    db.unlink()
    assert not db.exists()
