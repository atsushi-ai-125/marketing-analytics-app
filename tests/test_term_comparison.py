"""前回の募集回との比較（R-3）ロジック・境界値・欠損・UI 結合テスト。"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.analytics.progress import ReferenceCurveModel, build_reference_curve_model
from src.analytics.term_comparison import (
    build_term_comparison,
    build_term_elapsed_series,
    find_largest_diff_drop_window,
    list_previous_terms,
    pick_default_comparison_term_id,
)
from src.db.repository import (
    load_ads_daily,
    load_applications_daily,
    load_course_master,
    load_ga4_daily,
    upsert_ads_daily,
    upsert_applications_daily,
    upsert_course_master,
    upsert_ga4_daily,
)
from src.ingestion.loader import ingest_files

APP_FILE = Path(__file__).resolve().parent.parent / "app.py"


def _make_daily_dates(start_str: str, n_days: int) -> list[str]:
    s = date.fromisoformat(start_str)
    return [(s + timedelta(days=i)).isoformat() for i in range(n_days)]


def _build_synthetic_multi_term_frames():
    """複数回あり講座（日数差・5日間急落・広告欠損含む）＋単一回講座（募集中・完了）のテストデータを生成する。"""
    master_df = pd.DataFrame(
        [
            {
                "term_id": "A-2025A",
                "course_id": "C001",
                "course_name": "講座A",
                "landing_page": "/course-a/",
                "term_name": "2025 Autumn",
                "recruitment_start": "2025-07-01",
                "recruitment_end": "2025-07-10",
                "course_start": "2025-08-01",
                "target_applications": 1000,
                "ad_budget_jpy": 500000,
            },
            {
                "term_id": "A-2026S",
                "course_id": "C001",
                "course_name": "講座A",
                "landing_page": "/course-a/",
                "term_name": "2026 Spring",
                "recruitment_start": "2026-01-01",
                "recruitment_end": "2026-01-12",  # 12日間
                "course_start": "2026-02-01",
                "target_applications": 1200,
                "ad_budget_jpy": 600000,
            },
            {
                "term_id": "A-2026A",
                "course_id": "C001",
                "course_name": "講座A",
                "landing_page": "/course-a/",
                "term_name": "2026 Autumn",
                "recruitment_start": "2026-07-01",
                "recruitment_end": "2026-07-10",  # 10日間（2日短い）
                "course_start": "2026-08-01",
                "target_applications": 1400,
                "ad_budget_jpy": 600000,
            },
            {
                "term_id": "D-2026A",
                "course_id": "C004",
                "course_name": "講座D",
                "landing_page": "/course-d/",
                "term_name": "2026 Autumn",
                "recruitment_start": "2026-10-01",
                "recruitment_end": "2026-10-20",  # 20日間、基準日 10/10 で 50% 経過
                "course_start": "2026-11-01",
                "target_applications": 1000,
                "ad_budget_jpy": 500000,
            },
            {
                "term_id": "F-2027S",
                "course_id": "C006",
                "course_name": "講座F",
                "landing_page": "/course-f/",
                "term_name": "2027 Spring",
                "recruitment_start": "2026-11-01",  # 募集前
                "recruitment_end": "2026-11-20",
                "course_start": "2026-12-01",
                "target_applications": 500,
                "ad_budget_jpy": 200000,
            },
        ]
    )

    apps_rows = []
    ga4_rows = []
    ads_rows = []

    # A-2025A: 10日間、毎日 100 件
    for d in _make_daily_dates("2025-07-01", 10):
        apps_rows.append({"date": d, "course_id": "C001", "term_id": "A-2025A", "applications": 100})
        ga4_rows.append(
            {
                "date": d,
                "landing_page": "/course-a/",
                "channel_group": "Paid Search",
                "sessions": 2000,
                "total_users": 1800,
                "new_users": 1200,
                "engaged_sessions": 1000,
                "form_start": 400,
                "application_submit": 90,
            }
        )
        ads_rows.append(
            {
                "date": d,
                "platform": "Google広告",
                "campaign_name": "A-2025A_検索",
                "course_id": "C001",
                "term_id": "A-2025A",
                "impressions": 10000,
                "clicks": 500,
                "cost_jpy": 45000,
                "platform_conversions": 100,
            }
        )

    # A-2026S: 12日間、毎日 100 件（合計 1200, 100%）
    for d in _make_daily_dates("2026-01-01", 12):
        apps_rows.append({"date": d, "course_id": "C001", "term_id": "A-2026S", "applications": 100})
        ga4_rows.append(
            {
                "date": d,
                "landing_page": "/course-a/",
                "channel_group": "Paid Search",
                "sessions": 2000,
                "total_users": 1800,
                "new_users": 1200,
                "engaged_sessions": 1000,
                "form_start": 400,
                "application_submit": 90,
            }
        )
        ads_rows.append(
            {
                "date": d,
                "platform": "Google広告",
                "campaign_name": "A-2026S_検索",
                "course_id": "C001",
                "term_id": "A-2026S",
                "impressions": 10000,
                "clicks": 500,
                "cost_jpy": 45000,
                "platform_conversions": 100,
            }
        )

    # A-2026A: 10日間、Day 1-2 は 110 件、Day 3-7 は急落して 40 件/日（5日間で -300 件悪化）、Day 8-10 は 120 件
    # Day 6 (2026-07-06) は広告データ完全欠損とする
    a26_apps = [110, 110, 40, 40, 40, 40, 40, 120, 120, 120]
    for i, d in enumerate(_make_daily_dates("2026-07-01", 10), start=1):
        apps_rows.append({"date": d, "course_id": "C001", "term_id": "A-2026A", "applications": a26_apps[i - 1]})
        ga4_rows.append(
            {
                "date": d,
                "landing_page": "/course-a/",
                "channel_group": "Paid Search",
                "sessions": 2000,
                "total_users": 1800,
                "new_users": 1200,
                "engaged_sessions": 1000,
                "form_start": 400,
                "application_submit": 80,
            }
        )
        if i != 6:  # Day 6 欠損
            ads_rows.append(
                {
                    "date": d,
                    "platform": "Google広告",
                    "campaign_name": "A-2026A_検索",
                    "course_id": "C001",
                    "term_id": "A-2026A",
                    "impressions": 10000,
                    "clicks": 500,
                    "cost_jpy": 50000,
                    "platform_conversions": 90,
                }
            )

    # D-2026A: 募集中（Day 1..10、毎日 30 件 -> 累計 300/1000 = 30.0%、他講座中央 50.0% に対し -20pt 遅れ）
    for d in _make_daily_dates("2026-10-01", 10):
        apps_rows.append({"date": d, "course_id": "C004", "term_id": "D-2026A", "applications": 30})
        ga4_rows.append(
            {
                "date": d,
                "landing_page": "/course-d/",
                "channel_group": "Organic Search",
                "sessions": 600,
                "total_users": 500,
                "new_users": 300,
                "engaged_sessions": 300,
                "form_start": 100,
                "application_submit": 25,
            }
        )
        ads_rows.append(
            {
                "date": d,
                "platform": "Google広告",
                "campaign_name": "D-2026A_検索",
                "course_id": "C004",
                "term_id": "D-2026A",
                "impressions": 5000,
                "clicks": 200,
                "cost_jpy": 15000,
                "platform_conversions": 20,
            }
        )

    return (
        master_df,
        pd.DataFrame(apps_rows),
        pd.DataFrame(ga4_rows),
        pd.DataFrame(ads_rows),
    )


def test_list_previous_terms_and_default_selection():
    """同一講座の過去回が新しい順で列挙され、初回デフォルトは前回ありの最新回を優先すること。"""
    master_df, _, _, _ = _build_synthetic_multi_term_frames()

    prevs_a = list_previous_terms(master_df, "A-2026A")
    assert list(prevs_a["term_id"]) == ["A-2026S", "A-2025A"]

    prevs_a_old = list_previous_terms(master_df, "A-2025A")
    assert prevs_a_old.empty

    prevs_d = list_previous_terms(master_df, "D-2026A")
    assert prevs_d.empty

    # 前回回ありの最新回（A-2026A）が優先選択されること
    assert pick_default_comparison_term_id(master_df) == "A-2026A"

    # どれも前回回を持たない場合は recruitment_start が最新の先頭を返すこと
    single_only = master_df[master_df["term_id"].isin(["D-2026A", "F-2027S"])].copy()
    assert pick_default_comparison_term_id(single_only) == "F-2027S"


def test_previous_term_comparison_snapshots_drop_and_missing_ad_day():
    """同経過時点・最終実績・5日間急落検出・広告欠損日 0 補完禁止がすべて正確に動作すること。"""
    master_df, apps_df, ga4_df, ads_df = _build_synthetic_multi_term_frames()
    ref_date = "2026-10-10"

    res = build_term_comparison(
        master_df=master_df,
        term_id="A-2026A",
        apps_df=apps_df,
        ga4_df=ga4_df,
        ads_df=ads_df,
        reference_date=ref_date,
    )

    assert res.mode == "previous_term"
    assert res.previous is not None and res.previous.term_id == "A-2026S"
    assert res.common_day == 10
    assert res.total_days_diff == -2  # 10日 vs 12日

    # 同経過時点（Day 10）: 今期 780 件 vs 前回 1000 件（差 -220 件）
    assert res.common_snapshot is not None
    assert res.common_snapshot.cur.cum_apps == 780
    assert res.common_snapshot.prev.cum_apps == 1000
    assert res.common_snapshot.diff_apps == -220
    assert res.common_snapshot.cur.achievement_rate == pytest.approx(780 / 1400)
    assert res.common_snapshot.prev.achievement_rate == pytest.approx(1000 / 1200)

    # 最終実績（今期 Day 10: 780 件 vs 前回 Day 12: 1200 件）
    assert res.final_snapshot is not None
    assert res.final_snapshot.cur.cum_apps == 780
    assert res.final_snapshot.prev.cum_apps == 1200
    assert res.final_snapshot.diff_apps == -420

    # 広告欠損日（Day 6）が 0 補完されず NaN 保持・欠損 1 日カウント・合計 9日分 450,000 円であること
    assert res.current.ad_missing_days == 1
    assert res.current.ad_missing_day_numbers == (6,)
    day6 = res.current.daily_df[res.current.daily_df["day"] == 6].iloc[0]
    assert pd.isna(day6["daily_ad_cost"])
    assert pd.isna(day6["cum_ad_cost"])
    assert bool(day6["ad_missing"]) is True
    assert res.common_snapshot.cur.cum_ad_cost == 450000
    assert res.common_snapshot.cur.ad_missing_days == 1

    # 5 日間の最大悪化区間（Day 3〜7: -300 件悪化）が正確に検出されること
    assert res.largest_drop.available is True
    assert res.largest_drop.start_day == 3
    assert res.largest_drop.end_day == 7
    assert res.largest_drop.delta_diff_apps == -300
    assert res.conclusion_level == "danger"
    assert "Day 3〜7" in res.conclusion_detail

    # 経過割合揃え DataFrame で 0% と 100% が最終実績と一致すること
    r_df = res.aligned_by_ratio_df
    end_row = r_df[r_df["ratio_pct"] == 100.0].iloc[0]
    assert end_row["cur_cum_apps"] == pytest.approx(780.0)
    assert end_row["prev_cum_apps"] == pytest.approx(1200.0)

    # 任意の過去回（A-2025A）へ切替できること
    res_alt = build_term_comparison(
        master_df=master_df,
        term_id="A-2026A",
        apps_df=apps_df,
        ga4_df=ga4_df,
        ads_df=ads_df,
        reference_date=ref_date,
        compare_term_id="A-2025A",
    )
    assert res_alt.previous is not None and res_alt.previous.term_id == "A-2025A"
    assert res_alt.final_snapshot is None  # 同日数（10日 vs 10日）のため最終別枠なし


def test_cross_course_reference_and_self_exclusion_and_pre_start():
    """前回なし講座で他講座参考カーブが機能し、自己除外・募集前・完了回0件を安全処理できること。"""
    master_df, apps_df, ga4_df, ads_df = _build_synthetic_multi_term_frames()
    ref_date = "2026-10-10"
    curve_model = build_reference_curve_model(master_df, apps_df, ref_date)

    # 募集中・前回なし（D-2026A）→ 他講座完了 3 回の中央カーブと比較
    res_d = build_term_comparison(
        master_df=master_df,
        term_id="D-2026A",
        apps_df=apps_df,
        ga4_df=ga4_df,
        ads_df=ads_df,
        reference_date=ref_date,
        curve_model=curve_model,
    )
    assert res_d.mode == "cross_course_reference"
    assert res_d.cross_course_ref is not None and res_d.cross_course_ref.available
    assert set(res_d.cross_course_ref.reference_term_ids) == {"A-2025A", "A-2026S", "A-2026A"}
    assert res_d.cross_course_ref.cur_achievement_rate == pytest.approx(0.30)
    assert res_d.cross_course_ref.cur_snapshot is not None
    assert res_d.cross_course_ref.cur_snapshot.cum_apps == 300
    assert res_d.conclusion_level == "danger"
    # 経過割合 50% より先の今期達成率は NaN、他講座参考カーブは 100% まで存在
    after_now = res_d.cross_course_ref.curve_df[res_d.cross_course_ref.curve_df["ratio_pct"] > 50.1]
    assert after_now["cur_ach"].isna().all()
    assert after_now["ref_median"].notna().all()

    # 完了済み・初回（A-2025A）→ 同一 course_id（C001）の全回が除外され、他講座 0 件のため no_comparison になること（#3）
    res_self = build_term_comparison(
        master_df=master_df,
        term_id="A-2025A",
        apps_df=apps_df,
        ga4_df=ga4_df,
        ads_df=ads_df,
        reference_date=ref_date,
        curve_model=curve_model,
    )
    assert res_self.mode == "no_comparison"
    assert res_self.cross_course_ref is not None
    assert res_self.cross_course_ref.available is False
    assert res_self.cross_course_ref.excluded_self is True
    assert set(res_self.cross_course_ref.excluded_same_course_term_ids) == {
        "A-2025A",
        "A-2026S",
        "A-2026A",
    }
    assert res_self.cross_course_ref.reference_term_ids == ()

    # 募集前（F-2027S）→ no_comparison で安全処理
    res_pre = build_term_comparison(
        master_df=master_df,
        term_id="F-2027S",
        apps_df=apps_df,
        ga4_df=ga4_df,
        ads_df=ads_df,
        reference_date=ref_date,
        curve_model=curve_model,
    )
    assert res_pre.mode == "no_comparison"
    assert res_pre.conclusion_level == "info"


def test_missing_ga4_and_missing_apps_no_crash_and_no_false_green():
    """GA4 全欠損でも結論バナーがクラッシュせず、申込欠損時は偽の緑にならず判定控え(info)になること。"""
    master_df, apps_df, _, ads_df = _build_synthetic_multi_term_frames()
    empty_ga4 = pd.DataFrame(
        columns=[
            "date",
            "landing_page",
            "channel_group",
            "sessions",
            "total_users",
            "new_users",
            "engaged_sessions",
            "form_start",
            "application_submit",
        ]
    )
    res_no_ga4 = build_term_comparison(
        master_df=master_df,
        term_id="A-2026A",
        apps_df=apps_df,
        ga4_df=empty_ga4,
        ads_df=ads_df,
        reference_date="2026-10-10",
    )
    assert res_no_ga4.conclusion_level == "danger"
    assert "セッション差 算出不可" in res_no_ga4.conclusion_detail

    # 申込 1 日欠損時は偽の緑・赤を出さず info になること
    apps_missing = apps_df[~((apps_df["term_id"] == "A-2026A") & (apps_df["date"] == "2026-07-04"))].copy()
    res_app_miss = build_term_comparison(
        master_df=master_df,
        term_id="A-2026A",
        apps_df=apps_missing,
        ga4_df=empty_ga4,
        ads_df=ads_df,
        reference_date="2026-10-10",
    )
    assert res_app_miss.current.apps_missing_days == 1
    assert res_app_miss.conclusion_level == "info"


def test_ad_cost_surge_triggers_warning_conclusion():
    """申込は前回超えでも広告費が大きく膨らんだ回（B-2026A 型）で警告バナーになること。"""
    master_df = pd.DataFrame(
        [
            {
                "term_id": "B-2026S",
                "course_id": "C002",
                "course_name": "講座B",
                "landing_page": "/course-b/",
                "term_name": "2026S",
                "recruitment_start": "2026-02-01",
                "recruitment_end": "2026-02-10",
                "course_start": "2026-03-01",
                "target_applications": 1000,
                "ad_budget_jpy": 500000,
            },
            {
                "term_id": "B-2026A",
                "course_id": "C002",
                "course_name": "講座B",
                "landing_page": "/course-b/",
                "term_name": "2026A",
                "recruitment_start": "2026-08-01",
                "recruitment_end": "2026-08-10",
                "course_start": "2026-09-01",
                "target_applications": 1100,
                "ad_budget_jpy": 500000,
            },
        ]
    )
    apps_df = pd.DataFrame(
        [
            {"date": d, "course_id": "C002", "term_id": "B-2026S", "applications": 105}
            for d in _make_daily_dates("2026-02-01", 10)
        ]
        + [
            {"date": d, "course_id": "C002", "term_id": "B-2026A", "applications": 108}
            for d in _make_daily_dates("2026-08-01", 10)
        ]
    )
    ads_df = pd.DataFrame(
        [
            {
                "date": d,
                "platform": "Google広告",
                "campaign_name": "B-2026S_検索",
                "course_id": "C002",
                "term_id": "B-2026S",
                "impressions": 10000,
                "clicks": 300,
                "cost_jpy": 40000,
                "platform_conversions": 50,
            }
            for d in _make_daily_dates("2026-02-01", 10)
        ]
        + [
            {
                "date": d,
                "platform": "Google広告",
                "campaign_name": "B-2026A_検索",
                "course_id": "C002",
                "term_id": "B-2026A",
                "impressions": 10000,
                "clicks": 300,
                "cost_jpy": 60000,  # 合計 60万（予算比 120%・前回比 +50%）
                "platform_conversions": 50,
            }
            for d in _make_daily_dates("2026-08-01", 10)
        ]
    )
    ga4_df = pd.DataFrame(
        [
            {
                "date": d,
                "landing_page": "/course-b/",
                "channel_group": "Paid Search",
                "sessions": 2000,
                "total_users": 1800,
                "new_users": 1200,
                "engaged_sessions": 1000,
                "form_start": 400,
                "application_submit": 90,
            }
            for d in (_make_daily_dates("2026-02-01", 10) + _make_daily_dates("2026-08-01", 10))
        ]
    )
    res = build_term_comparison(
        master_df=master_df,
        term_id="B-2026A",
        apps_df=apps_df,
        ga4_df=ga4_df,
        ads_df=ads_df,
        reference_date="2026-10-10",
    )
    assert res.conclusion_level == "warning"
    assert "広告費が大きく膨らんでいます" in res.conclusion_headline


def test_codex_review_regressions_final_missing_ratio_gaps_precision_ad_missing_and_zero_ref():
    """Codex クロスレビュー指摘 #1, #3, #4, #5, #6, #7 の全境界ケース回帰テスト。"""
    master_df, apps_df, ga4_df, ads_df = _build_synthetic_multi_term_frames()

    # #1: 前回（A-2026S: 12日）の末尾 2 日（Day 11-12）を欠損させた場合、
    #     同経過時点（Day 10）は欠損 0 日のためバナーは Day 10 基準で評価し、
    #     最終実績側の欠損は detail の補足に明記されること（バナーとセクション 1 KPI の基準一致）。
    #     一方、同経過時点（Day 10）内に欠損がある場合は info（勝敗判定保留）になること。
    apps_tail_miss = apps_df[
        ~((apps_df["term_id"] == "A-2026S") & (apps_df["date"].isin(["2026-01-11", "2026-01-12"])))
    ].copy()
    apps_tail_miss.loc[apps_tail_miss["term_id"] == "A-2026A", "applications"] = 116  # Day 10: 1160 vs 1000
    res_tail = build_term_comparison(
        master_df=master_df,
        term_id="A-2026A",
        apps_df=apps_tail_miss,
        ga4_df=ga4_df,
        ads_df=ads_df,
        reference_date="2026-10-10",
    )
    assert res_tail.common_snapshot is not None and res_tail.common_snapshot.prev.apps_missing_days == 0
    assert res_tail.final_snapshot is not None and res_tail.final_snapshot.prev.apps_missing_days == 2
    assert "同経過時点（Day 10）" in res_tail.conclusion_headline
    assert "比較保留" in res_tail.conclusion_detail

    apps_common_miss = apps_df[
        ~((apps_df["term_id"] == "A-2026S") & (apps_df["date"] == "2026-01-05"))
    ].copy()
    res_common_miss = build_term_comparison(
        master_df=master_df,
        term_id="A-2026A",
        apps_df=apps_common_miss,
        ga4_df=ga4_df,
        ads_df=ads_df,
        reference_date="2026-10-10",
    )
    assert res_common_miss.conclusion_level == "info"
    assert "勝敗判定を保留" in res_common_miss.conclusion_headline

    # #4: 経過割合グラフで Day 4（10日中 40%）が欠損の場合、40% 付近が線形補間されず NaN のままであること
    apps_day4_miss = apps_df[
        ~((apps_df["term_id"] == "A-2026A") & (apps_df["date"] == "2026-07-04"))
    ].copy()
    res_gap = build_term_comparison(
        master_df=master_df,
        term_id="A-2026A",
        apps_df=apps_day4_miss,
        ga4_df=ga4_df,
        ads_df=ads_df,
        reference_date="2026-10-10",
    )
    r_df = res_gap.aligned_by_ratio_df
    row_40 = r_df[np.isclose(r_df["ratio_pct"], 40.0)].iloc[0]
    row_36 = r_df[np.isclose(r_df["ratio_pct"], 36.0)].iloc[0]
    row_30 = r_df[np.isclose(r_df["ratio_pct"], 30.0)].iloc[0]
    row_50 = r_df[np.isclose(r_df["ratio_pct"], 50.0)].iloc[0]
    assert pd.isna(row_40["cur_cum_apps"])
    assert pd.isna(row_40["diff_cum_apps"])
    assert pd.isna(row_36["cur_cum_apps"])  # (Day 3, Day 4) 区間も欠損を跨ぐため NaN
    assert pd.notna(row_30["cur_cum_apps"])
    assert pd.notna(row_50["cur_cum_apps"])

    # #5: 12日間の Day 2（2/12 = 0.1666666...）で丸め誤差による最新点欠落が起きないこと
    res_prec = build_term_comparison(
        master_df=master_df,
        term_id="A-2026S",
        apps_df=apps_df,
        ga4_df=ga4_df,
        ads_df=ads_df,
        reference_date="2026-01-02",  # A-2026S の Day 2 / 12日
    )
    assert res_prec.current.elapsed_days == 2
    exact_p = 2.0 / 12.0
    matched_prec = res_prec.aligned_by_ratio_df[
        np.isclose(res_prec.aligned_by_ratio_df["elapsed_ratio"], exact_p, atol=1e-12)
    ]
    assert len(matched_prec) == 1
    assert matched_prec.iloc[0]["cur_cum_apps"] == pytest.approx(200.0)

    # #6: 前回広告費が 12日中 11日欠損（1日分のみ）で今期が予算内（50%）のとき、
    #     見かけの「前回比 +900%」で広告費急増警告（warning）にならないこと
    ads_prev_sparse = ads_df[
        ~((ads_df["term_id"] == "A-2026S") & (ads_df["date"] != "2026-01-01"))
    ].copy()
    # A-2026A を順調（140件/日 = 1400件 100%・広告費 30,000円/日 = 30万円 予算50%・欠損なし）にする
    apps_ok = apps_df.copy()
    apps_ok.loc[apps_ok["term_id"] == "A-2026A", "applications"] = 140
    ads_prev_sparse.loc[ads_prev_sparse["term_id"] == "A-2026A", "cost_jpy"] = 30000
    res_ad_miss = build_term_comparison(
        master_df=master_df,
        term_id="A-2026A",
        apps_df=apps_ok,
        ga4_df=ga4_df,
        ads_df=ads_prev_sparse,
        reference_date="2026-10-10",
    )
    assert res_ad_miss.final_snapshot is not None
    assert res_ad_miss.final_snapshot.prev.ad_missing_days == 11
    assert res_ad_miss.conclusion_level == "ok"
    assert "広告費が大きく膨らんでいます" not in res_ad_miss.conclusion_headline
    assert "増減判定は保留" in res_ad_miss.conclusion_detail

    # #7: 他講座標準カーブ中央値が 0% のとき、偽の緑にならず info（判定不可）になること
    zero_curve = ReferenceCurveModel(
        completed_term_ids=("A-2026S",),
        term_curves={"A-2026S": (np.array([0.0, 0.5, 1.0]), np.array([0.0, 0.0, 1.0]))},
        uses_linear_fallback=False,
    )
    res_zero_ref = build_term_comparison(
        master_df=master_df,
        term_id="D-2026A",  # elapsed_ratio = 10/20 = 0.5 -> ref_median = 0.0
        apps_df=apps_df,
        ga4_df=ga4_df,
        ads_df=ads_df,
        reference_date="2026-10-10",
        curve_model=zero_curve,
    )
    assert res_zero_ref.mode == "cross_course_reference"
    assert res_zero_ref.cross_course_ref is not None
    assert res_zero_ref.cross_course_ref.ref_median_rate == 0.0
    assert res_zero_ref.conclusion_level == "info"
    assert "判定不可" in res_zero_ref.conclusion_headline


def test_real_dummy_zip_matches_expected_r3_facts(tmp_path: Path):
    """配布ダミーデータ ZIP を一時 DB（tmp_path）へ取り込み、アプリ用 DB に依存せず A/B/D/E の実測一致を検証する（#8）。"""
    zip_candidates = list(Path("private/data").glob("*.zip"))
    if not zip_candidates:
        pytest.skip("private/data にダミーデータ ZIP が無いためスキップ")

    db_path = tmp_path / "r3_dummy_isolated.db"
    files = []
    with zipfile.ZipFile(zip_candidates[0]) as zf:
        for name in zf.namelist():
            if name.endswith(".csv"):
                files.append((Path(name).name, zf.read(name)))
    ingest_files(files, db_path=db_path)

    master_df = load_course_master(db_path)
    apps_df = load_applications_daily(db_path)
    ga4_df = load_ga4_daily(db_path)
    ads_df = load_ads_daily(db_path)
    ref_date = "2026-10-31"
    curve_model = build_reference_curve_model(master_df, apps_df, ref_date)

    # A-2026A vs A-2026S
    res_a = build_term_comparison(master_df, "A-2026A", apps_df, ga4_df, ads_df, ref_date)
    assert res_a.common_snapshot is not None and res_a.final_snapshot is not None
    assert res_a.final_snapshot.cur.cum_apps == 9483
    assert res_a.final_snapshot.prev.cum_apps == 9574
    assert res_a.largest_drop.start_day == 43
    assert res_a.largest_drop.end_day == 47
    assert res_a.largest_drop.delta_diff_apps == -379
    assert res_a.conclusion_level == "danger"

    # B-2026A vs B-2026S（広告欠損1日ありだが取得済み実測だけで予算 112.3% 超過が確定しているため warning）
    res_b = build_term_comparison(master_df, "B-2026A", apps_df, ga4_df, ads_df, ref_date)
    assert res_b.common_snapshot is not None and res_b.final_snapshot is not None
    assert res_b.common_day == 66
    assert res_b.common_snapshot.diff_apps == 869
    assert res_b.final_snapshot.diff_apps == 77
    assert res_b.final_snapshot.cur.budget_utilization == pytest.approx(5053541 / 4500000)
    assert res_b.conclusion_level == "warning"
    assert "予算を超過" in res_b.conclusion_headline

    # D-2026A（前回なし・遅れ） & E-2027S（前回なし・順調）
    res_d = build_term_comparison(master_df, "D-2026A", apps_df, ga4_df, ads_df, ref_date, curve_model)
    assert res_d.mode == "cross_course_reference"
    assert res_d.conclusion_level == "danger"
    assert res_d.cross_course_ref is not None
    assert res_d.cross_course_ref.cur_achievement_rate == pytest.approx(3840 / 9000)

    res_e = build_term_comparison(master_df, "E-2027S", apps_df, ga4_df, ads_df, ref_date, curve_model)
    assert res_e.mode == "cross_course_reference"
    assert res_e.conclusion_level == "ok"


@pytest.mark.ui
def test_ui_comparison_page_previous_cross_and_navigation(tmp_path: Path):
    """Streamlit AppTest で画面 4（前回募集比較）の全モード・軸切替・ページ間遷移が例外なく動くこと。"""
    db = tmp_path / "r3_ui.db"
    master_df, apps_df, ga4_df, ads_df = _build_synthetic_multi_term_frames()
    upsert_course_master(master_df, db_path=db)
    upsert_applications_daily(apps_df, db_path=db)
    upsert_ga4_daily(ga4_df, db_path=db)
    upsert_ads_daily(ads_df, db_path=db)

    at = AppTest.from_file(APP_FILE, default_timeout=25)
    at.session_state["db_path"] = str(db)
    at.run()
    assert not at.exception

    # サイドバーから「🔁 前回募集比較」へ遷移
    at.sidebar.radio(key="sidebar_nav_radio").set_value("🔁 前回募集比較").run()
    assert not at.exception
    assert any("前回の募集回との比較" in t.value for t in at.title)
    # 初期表示は前回回ありの最新回（A-2026A）
    assert at.session_state["selected_term_id"] == "A-2026A"

    # 縦軸（達成率）＆横軸（経過割合）へ切替してもエラーなし
    at.radio(key="r3_metric_radio_A-2026A_A-2026S").set_value("achievement_rate").run()
    assert not at.exception
    at.radio(key="r3_axis_radio_A-2026A_A-2026S").set_value("elapsed_ratio").run()
    assert not at.exception

    # 前回回なし講座（D-2026A）へ切り替えると他講座参考比較がエラーなく描画されること
    at.selectbox(key="r3_term_select").select("D-2026A").run()
    assert not at.exception
    assert any("同一講座" in i.value for i in at.info)

    # 募集前講座（F-2027S）へ切り替えてもエラーなし
    at.selectbox(key="r3_term_select").select("F-2027S").run()
    assert not at.exception

    # 画面 1 の「🔁 前回比較を見る →」ボタンから画面 4 へ遷移できること
    at.sidebar.radio(key="sidebar_nav_radio").set_value("📊 目標進捗一覧").run()
    assert not at.exception
    cmp_btns = [b for b in at.button if "前回比較" in b.label]
    assert len(cmp_btns) == 1
    cmp_btns[0].click().run()
    assert not at.exception
    assert any("前回の募集回との比較" in t.value for t in at.title)
