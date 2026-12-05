"""目標進捗・過去 U 字カーブ基準・境界値判定（M-3）の自動テスト。"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import pytest

from src.analytics.constants import (
    STATUS_ACHIEVED,
    STATUS_DELAYED,
    STATUS_INDETERMINATE,
    STATUS_MISSED,
    STATUS_NO_DATA,
    STATUS_NOT_STARTED,
    STATUS_ON_TRACK,
    STATUS_WARNING,
)
from src.analytics.progress import (
    build_reference_curve_model,
    classify_pace_status,
    compute_term_progress_table,
)
from src.db.repository import (
    get_reference_date,
    load_ads_daily,
    load_applications_daily,
    load_course_master,
)
from src.ingestion.loader import ingest_files


def test_classify_pace_status_exact_boundaries():
    assert classify_pace_status(None) == STATUS_INDETERMINATE
    assert classify_pace_status(0.899) == STATUS_DELAYED
    assert classify_pace_status(0.900) == STATUS_WARNING
    assert classify_pace_status(0.949) == STATUS_WARNING
    assert classify_pace_status(0.950) == STATUS_ON_TRACK
    assert classify_pace_status(1.10) == STATUS_ON_TRACK


def test_linear_fallback_when_no_completed_terms():
    master = pd.DataFrame(
        [
            {
                "term_id": "T-1",
                "course_id": "C001",
                "course_name": "新規講座",
                "landing_page": "/c1/",
                "term_name": "2026A",
                "recruitment_start": "2026-10-01",
                "recruitment_end": "2026-10-10",
                "course_start": "2026-10-20",
                "target_applications": 100,
                "ad_budget_jpy": 100000,
            },
            {
                "term_id": "T-FUTURE",
                "course_id": "C002",
                "course_name": "募集前講座",
                "landing_page": "/c2/",
                "term_name": "2026W",
                "recruitment_start": "2026-11-01",
                "recruitment_end": "2026-11-30",
                "course_start": "2026-12-15",
                "target_applications": 200,
                "ad_budget_jpy": 0,
            },
        ]
    )
    # 10日中5日経過（elapsed_ratio = 0.5）、実績40件（達成率0.4 -> pace_index = 0.8 -> 遅れ）
    apps = pd.DataFrame(
        [
            {"date": f"2026-10-0{d}", "course_id": "C001", "term_id": "T-1", "applications": 8}
            for d in range(1, 6)
        ]
    )
    ads = pd.DataFrame(columns=["date", "platform", "campaign_name", "course_id", "term_id", "impressions", "clicks", "cost_jpy", "platform_conversions"])

    table, model = compute_term_progress_table(master, apps, ads, reference_date="2026-10-05")
    assert model.uses_linear_fallback is True
    assert model.sample_count == 0

    t1 = table[table["term_id"] == "T-1"].iloc[0]
    assert t1["total_days"] == 10
    assert t1["elapsed_days"] == 5
    assert t1["remaining_days"] == 5
    assert pytest.approx(t1["elapsed_ratio"], abs=1e-9) == 0.5
    assert pytest.approx(t1["expected_achievement_rate"], abs=1e-9) == 0.5
    assert pytest.approx(t1["pace_index"], abs=1e-9) == 0.8
    assert t1["status"] == STATUS_DELAYED
    assert pytest.approx(t1["required_daily_pace"], abs=1e-9) == 12.0  # (100 - 40) / 5
    assert pytest.approx(t1["recent_7d_avg"], abs=1e-9) == 8.0

    tf = table[table["term_id"] == "T-FUTURE"].iloc[0]
    assert tf["term_state"] == "募集前"
    assert tf["status"] == STATUS_NOT_STARTED
    assert pd.isna(tf["budget_utilization"])


def test_u_shaped_reference_curve_interpolation():
    # 4日間で [40, 10, 10, 40]（U字型：経過50%時点で累積50%、経過25%時点で40%、75%時点で60%）
    master = pd.DataFrame(
        [
            {
                "term_id": "PAST-1",
                "course_id": "C001",
                "course_name": "過去講座",
                "landing_page": "/c1/",
                "term_name": "Past",
                "recruitment_start": "2026-01-01",
                "recruitment_end": "2026-01-04",
                "course_start": "2026-01-20",
                "target_applications": 100,
                "ad_budget_jpy": 100000,
            }
        ]
    )
    apps = pd.DataFrame(
        [
            {"date": "2026-01-01", "course_id": "C001", "term_id": "PAST-1", "applications": 40},
            {"date": "2026-01-02", "course_id": "C001", "term_id": "PAST-1", "applications": 10},
            {"date": "2026-01-03", "course_id": "C001", "term_id": "PAST-1", "applications": 10},
            {"date": "2026-01-04", "course_id": "C001", "term_id": "PAST-1", "applications": 40},
        ]
    )
    model = build_reference_curve_model(master, apps, reference_date="2026-02-01")
    assert model.uses_linear_fallback is False
    assert model.sample_count == 1
    assert pytest.approx(model.expected_share(0.25), abs=1e-9) == 0.40
    assert pytest.approx(model.expected_share(0.50), abs=1e-9) == 0.50
    assert pytest.approx(model.expected_share(0.75), abs=1e-9) == 0.60
    # 0.625（0.50と0.75の中点）は線形補間で 0.55
    assert pytest.approx(model.expected_share(0.625), abs=1e-9) == 0.55


def test_real_dummy_data_progress_classification(tmp_path: Path):
    """実ダミーデータで D-2026A（遅れ）・E-2027S（順調）・完了5回の数値が仕様と一致することを検証。"""
    zip_candidates = list(Path("private/data").glob("*.zip"))
    if not zip_candidates:
        pytest.skip("private/data にダミーデータ ZIP が無いためスキップ")

    db = tmp_path / "dummy_progress.db"
    files = []
    with zipfile.ZipFile(zip_candidates[0]) as zf:
        for name in zf.namelist():
            if name.endswith(".csv"):
                files.append((Path(name).name, zf.read(name)))
    ingest_files(files, db_path=db)

    ref_date = get_reference_date(db)
    assert ref_date == "2026-10-31"

    table, model = compute_term_progress_table(
        load_course_master(db),
        load_applications_daily(db),
        load_ads_daily(db),
        reference_date=ref_date,
    )
    assert model.sample_count == 5
    assert model.uses_linear_fallback is False

    # 最上位（1行目）が遅れ講座 D-2026A であること
    assert table.iloc[0]["term_id"] == "D-2026A"
    d_row = table[table["term_id"] == "D-2026A"].iloc[0]
    assert d_row["status"] == STATUS_DELAYED
    assert d_row["actual_applications"] == 3840
    assert d_row["target_applications"] == 9000
    assert d_row["gap_applications"] == -5160
    assert d_row["total_days"] == 91
    assert d_row["elapsed_days"] == 61
    assert d_row["remaining_days"] == 30
    assert pytest.approx(d_row["required_daily_pace"], abs=1e-6) == 5160 / 30

    e_row = table[table["term_id"] == "E-2027S"].iloc[0]
    assert e_row["status"] == STATUS_ON_TRACK
    assert e_row["actual_applications"] == 1980
    assert e_row["target_applications"] == 5000
    assert e_row["total_days"] == 81
    assert e_row["elapsed_days"] == 31
    assert e_row["remaining_days"] == 50

    # 終了済み 5 回の達成／未達判定
    b_autumn = table[table["term_id"] == "B-2026A"].iloc[0]
    assert b_autumn["status"] == STATUS_MISSED
    assert b_autumn["actual_ad_cost_jpy"] == 5053541
    assert pytest.approx(b_autumn["budget_utilization"], abs=1e-4) == 5053541 / 4500000

    a_spring = table[table["term_id"] == "A-2026S"].iloc[0]
    assert a_spring["status"] == STATUS_ACHIEVED
    assert a_spring["actual_applications"] == 9574


def test_missing_apps_partial_apps_zero_expected_share_and_deadline_boundary():
    """申込未取得・一部欠損・締切日統一・参考基準0・不完全過去回除外・広告欠損反映を検証する。"""
    master = pd.DataFrame(
        [
            # 申込日次が 1 日しかなく不完全な完了回 -> 標本除外されるべき
            {
                "term_id": "PAST-INCOMPLETE",
                "course_id": "C001",
                "course_name": "不完全過去回",
                "landing_page": "/c1/",
                "term_name": "Past",
                "recruitment_start": "2026-01-01",
                "recruitment_end": "2026-01-04",
                "course_start": "2026-01-20",
                "target_applications": 100,
                "ad_budget_jpy": 100000,
            },
            # 初日 0 件、2〜4日目に申込が集中する完全完了回 -> 経過25%で S(0.25)=0.0
            {
                "term_id": "PAST-ZERO-DAY1",
                "course_id": "C002",
                "course_name": "初日0件過去回",
                "landing_page": "/c2/",
                "term_name": "Past",
                "recruitment_start": "2026-02-01",
                "recruitment_end": "2026-02-04",
                "course_start": "2026-02-20",
                "target_applications": 100,
                "ad_budget_jpy": 100000,
            },
            # 基準日 (2026-10-04) == 募集終了日 -> カーブ・進捗表とも「終了」として統一
            {
                "term_id": "T-DEADLINE",
                "course_id": "C003",
                "course_name": "締切当日回",
                "landing_page": "/c3/",
                "term_name": "2026A",
                "recruitment_start": "2026-10-01",
                "recruitment_end": "2026-10-04",
                "course_start": "2026-10-20",
                "target_applications": 100,
                "ad_budget_jpy": 100000,
            },
            # 募集中（4日中1日経過 -> elapsed_ratio=0.25）で参考基準 S(0.25)=0 になる回
            {
                "term_id": "T-ACTIVE-ZERO-REF",
                "course_id": "C004",
                "course_name": "基準0募集中回",
                "landing_page": "/c4/",
                "term_name": "2026A",
                "recruitment_start": "2026-10-04",
                "recruitment_end": "2026-10-07",
                "course_start": "2026-10-20",
                "target_applications": 100,
                "ad_budget_jpy": 100000,
            },
            # 申込未取得（0行）かつ GA4 有料流入あり・広告 0 行の募集中回
            {
                "term_id": "T-NO-DATA",
                "course_id": "C005",
                "course_name": "申込未取得回",
                "landing_page": "/c5/",
                "term_name": "2026A",
                "recruitment_start": "2026-10-01",
                "recruitment_end": "2026-10-10",
                "course_start": "2026-10-20",
                "target_applications": 100,
                "ad_budget_jpy": 100000,
            },
            # 申込が一部日（10/04）未取得の募集中回 -> 判定不可 & 直近7日平均が有効日数で算出
            {
                "term_id": "T-PARTIAL-APPS",
                "course_id": "C006",
                "course_name": "申込一部欠損回",
                "landing_page": "/c6/",
                "term_name": "2026A",
                "recruitment_start": "2026-10-01",
                "recruitment_end": "2026-10-10",
                "course_start": "2026-10-20",
                "target_applications": 100,
                "ad_budget_jpy": 100000,
            },
        ]
    )
    apps = pd.DataFrame(
        [
            # PAST-INCOMPLETE: 初日のみ
            {"date": "2026-01-01", "course_id": "C001", "term_id": "PAST-INCOMPLETE", "applications": 50},
            # PAST-ZERO-DAY1: 初日 0 件、2〜4日目で計 100 件
            {"date": "2026-02-01", "course_id": "C002", "term_id": "PAST-ZERO-DAY1", "applications": 0},
            {"date": "2026-02-02", "course_id": "C002", "term_id": "PAST-ZERO-DAY1", "applications": 30},
            {"date": "2026-02-03", "course_id": "C002", "term_id": "PAST-ZERO-DAY1", "applications": 30},
            {"date": "2026-02-04", "course_id": "C002", "term_id": "PAST-ZERO-DAY1", "applications": 40},
            # T-DEADLINE: 締切当日までに 96 件（達成率 96% -> 終了（未達））、誤 course_id 行も混入させて除外確認
            {"date": "2026-10-01", "course_id": "C003", "term_id": "T-DEADLINE", "applications": 0},
            {"date": "2026-10-02", "course_id": "C003", "term_id": "T-DEADLINE", "applications": 30},
            {"date": "2026-10-03", "course_id": "C003", "term_id": "T-DEADLINE", "applications": 30},
            {"date": "2026-10-04", "course_id": "C003", "term_id": "T-DEADLINE", "applications": 36},
            {"date": "2026-10-04", "course_id": "C999", "term_id": "T-DEADLINE", "applications": 500},
            # T-ACTIVE-ZERO-REF: 10/04 に 5 件
            {"date": "2026-10-04", "course_id": "C004", "term_id": "T-ACTIVE-ZERO-REF", "applications": 5},
            # T-PARTIAL-APPS: 10/01〜10/03 のみ各 10 件（10/04 が未取得）
            {"date": "2026-10-01", "course_id": "C006", "term_id": "T-PARTIAL-APPS", "applications": 10},
            {"date": "2026-10-02", "course_id": "C006", "term_id": "T-PARTIAL-APPS", "applications": 10},
            {"date": "2026-10-03", "course_id": "C006", "term_id": "T-PARTIAL-APPS", "applications": 10},
        ]
    )
    ga4 = pd.DataFrame(
        [
            {"date": "2026-10-02", "landing_page": "/c5/", "channel_group": "Paid Search", "sessions": 100, "form_start": 10},
            {"date": "2026-10-04", "landing_page": "/c6/", "channel_group": "Organic Search", "sessions": 100, "form_start": 10},
        ]
    )
    ads = pd.DataFrame(
        columns=["date", "platform", "campaign_name", "course_id", "term_id", "impressions", "clicks", "cost_jpy", "platform_conversions"]
    )

    table, model = compute_term_progress_table(
        master, apps, ads, reference_date="2026-10-04", ga4_df=ga4
    )

    # PAST-INCOMPLETE は日次欠損のため標本除外され、PAST-ZERO-DAY1 と T-DEADLINE のみが標本
    assert "PAST-INCOMPLETE" not in model.completed_term_ids
    assert any(tid == "PAST-INCOMPLETE" for tid, _ in model.excluded_terms)
    assert set(model.completed_term_ids) == {"PAST-ZERO-DAY1", "T-DEADLINE"}

    # 締切当日回は終了（未達）であり、誤 course_id の 500 件は二重計上されていない
    dead = table[table["term_id"] == "T-DEADLINE"].iloc[0]
    assert dead["term_state"] == "終了"
    assert dead["actual_applications"] == 96
    assert dead["status"] == STATUS_MISSED

    # 参考基準 S(0.25)=0 の募集中回は「募集前」にならず「判定不可」
    zref = table[table["term_id"] == "T-ACTIVE-ZERO-REF"].iloc[0]
    assert zref["term_state"] == "募集中"
    assert zref["expected_achievement_rate"] == 0.0
    assert zref["status"] == STATUS_INDETERMINATE

    # 申込未取得回は「遅れ」にならず「データ未取得」、広告未登録（GA4有料流入あり）で広告費は欠損扱い
    nodata = table[table["term_id"] == "T-NO-DATA"].iloc[0]
    assert nodata["status"] == STATUS_NO_DATA
    assert pd.isna(nodata["actual_applications"])
    assert bool(nodata["ad_cost_is_missing"]) is True
    assert pd.isna(nodata["actual_ad_cost_jpy"])
    assert pd.isna(nodata["budget_utilization"])

    # 一部日欠損回は判定不可になり、直近7日平均は欠損日を含めず 30/3 = 10.0 件/日
    partial = table[table["term_id"] == "T-PARTIAL-APPS"].iloc[0]
    assert partial["apps_missing_days"] == 1
    assert partial["status"] == STATUS_INDETERMINATE
    assert pytest.approx(partial["recent_7d_avg"], abs=1e-9) == 10.0


def test_sql_lightweight_loaders_match_full_table_and_close_connections(tmp_path):
    """SQL 軽量集約ローダー経由の進捗結果がフルテーブル読込と完全一致し、DB 接続が確実にクローズされること。"""
    from src.db.repository import (
        load_ads_daily,
        load_ads_daily_for_progress,
        load_applications_daily,
        load_course_master,
        load_ga4_daily,
        load_ga4_daily_presence_summary,
        upsert_ads_daily,
        upsert_applications_daily,
        upsert_course_master,
        upsert_ga4_daily,
    )

    db = tmp_path / "progress_sql_pushdown.db"
    master = pd.DataFrame(
        [
            {
                "term_id": "DONE-1",
                "course_id": "C001",
                "course_name": "完了講座",
                "landing_page": "/c1/",
                "term_name": "2026S",
                "recruitment_start": "2026-01-01",
                "recruitment_end": "2026-01-03",
                "course_start": "2026-01-20",
                "target_applications": 100,
                "ad_budget_jpy": 100000,
            },
            {
                "term_id": "ACT-1",
                "course_id": "C002",
                "course_name": "募集中講座",
                "landing_page": "/c2/",
                "term_name": "2026A",
                "recruitment_start": "2026-10-01",
                "recruitment_end": "2026-10-10",
                "course_start": "2026-10-20",
                "target_applications": 100,
                "ad_budget_jpy": 100000,
            },
            {
                "term_id": "ACT-NOADS",
                "course_id": "C003",
                "course_name": "広告未登録講座",
                "landing_page": "/c3/",
                "term_name": "2026A",
                "recruitment_start": "2026-10-01",
                "recruitment_end": "2026-10-10",
                "course_start": "2026-10-20",
                "target_applications": 100,
                "ad_budget_jpy": 100000,
            },
        ]
    )
    apps = pd.DataFrame(
        [
            {"date": "2026-01-01", "course_id": "C001", "term_id": "DONE-1", "applications": 40},
            {"date": "2026-01-02", "course_id": "C001", "term_id": "DONE-1", "applications": 20},
            {"date": "2026-01-03", "course_id": "C001", "term_id": "DONE-1", "applications": 40},
            {"date": "2026-10-01", "course_id": "C002", "term_id": "ACT-1", "applications": 15},
            {"date": "2026-10-02", "course_id": "C002", "term_id": "ACT-1", "applications": 15},
            {"date": "2026-10-01", "course_id": "C003", "term_id": "ACT-NOADS", "applications": 10},
            {"date": "2026-10-02", "course_id": "C003", "term_id": "ACT-NOADS", "applications": 10},
        ]
    )
    ads = pd.DataFrame(
        [
            {"date": "2026-10-01", "platform": "Google広告", "campaign_name": "ACT1_G1", "course_id": "C002", "term_id": "ACT-1", "impressions": 1000, "clicks": 50, "cost_jpy": 5000, "platform_conversions": 5},
            {"date": "2026-10-01", "platform": "Google広告", "campaign_name": "ACT1_G2", "course_id": "C002", "term_id": "ACT-1", "impressions": 1000, "clicks": 50, "cost_jpy": 7000, "platform_conversions": 6},
        ]
    )
    ga4 = pd.DataFrame(
        [
            # 募集期間外ノイズ（SQL 軽量集約では除外されても進捗結果に一切影響しないこと）
            {"date": "2026-09-15", "landing_page": "/c2/", "channel_group": "Organic Search", "sessions": 999, "total_users": 900, "new_users": 800, "engaged_sessions": 500, "form_start": 0, "application_submit": 0},
            {"date": "2026-10-01", "landing_page": "/c2/", "channel_group": "Paid Search", "sessions": 200, "total_users": 180, "new_users": 150, "engaged_sessions": 100, "form_start": 20, "application_submit": 8},
            {"date": "2026-10-02", "landing_page": "/c2/", "channel_group": "Organic Search", "sessions": 200, "total_users": 180, "new_users": 150, "engaged_sessions": 100, "form_start": 20, "application_submit": 8},
            {"date": "2026-10-02", "landing_page": "/c3/", "channel_group": "Paid Social", "sessions": 120, "total_users": 100, "new_users": 90, "engaged_sessions": 60, "form_start": 10, "application_submit": 4},
        ]
    )

    upsert_course_master(master, db_path=db)
    upsert_applications_daily(apps, db_path=db)
    upsert_ads_daily(ads, db_path=db)
    upsert_ga4_daily(ga4, db_path=db)

    m_df = load_course_master(db)
    apps_df = load_applications_daily(db)

    full_tbl, full_model = compute_term_progress_table(
        m_df, apps_df, load_ads_daily(db), reference_date="2026-10-02", ga4_df=load_ga4_daily(db)
    )
    lite_tbl, lite_model = compute_term_progress_table(
        m_df,
        apps_df,
        load_ads_daily_for_progress(db),
        reference_date="2026-10-02",
        ga4_df=load_ga4_daily_presence_summary(db),
    )

    pd.testing.assert_frame_equal(full_tbl, lite_tbl)
    assert full_model.completed_term_ids == lite_model.completed_term_ids

    # コネクションが確実にクローズされていれば Windows でも即座にファイル削除できる（WinError 32 回帰防止）
    db.unlink()
    assert not db.exists()


def test_common_max_date_strict_intersection_and_pragma_close_on_error(tmp_path, monkeypatch):
    """#7: 共通最新日 SQL が厳密な積集合の最大日を返し、#8: PRAGMA 例外時も conn.close() が呼ばれること。"""
    import sqlite3
    from src.db.repository import (
        load_term_common_max_date,
        upsert_applications_daily,
        upsert_course_master,
        upsert_ga4_daily,
    )
    from src.db.schema import get_connection

    # #7: GA4 は {10/01, 10/03}、申込は {10/01, 10/02} -> 共通最新日は 10/02 ではなく 10/01
    db = tmp_path / "common_max.db"
    upsert_course_master(
        pd.DataFrame(
            [
                {
                    "term_id": "T-CM",
                    "course_id": "C001",
                    "course_name": "共通日テスト",
                    "landing_page": "/cm/",
                    "term_name": "2026A",
                    "recruitment_start": "2026-10-01",
                    "recruitment_end": "2026-10-10",
                    "course_start": "2026-10-20",
                    "target_applications": 100,
                    "ad_budget_jpy": 100000,
                }
            ]
        ),
        db_path=db,
    )
    upsert_ga4_daily(
        pd.DataFrame(
            [
                {"date": "2026-10-01", "landing_page": "/cm/", "channel_group": "Organic Search", "sessions": 100, "total_users": 90, "new_users": 80, "engaged_sessions": 50, "form_start": 10, "application_submit": 5},
                {"date": "2026-10-03", "landing_page": "/cm/", "channel_group": "Organic Search", "sessions": 100, "total_users": 90, "new_users": 80, "engaged_sessions": 50, "form_start": 10, "application_submit": 5},
            ]
        ),
        db_path=db,
    )
    upsert_applications_daily(
        pd.DataFrame(
            [
                {"date": "2026-10-01", "course_id": "C001", "term_id": "T-CM", "applications": 5},
                {"date": "2026-10-02", "course_id": "C001", "term_id": "T-CM", "applications": 5},
            ]
        ),
        db_path=db,
    )
    assert (
        load_term_common_max_date(
            db,
            course_id="C001",
            term_id="T-CM",
            landing_page="/cm/",
            start_date="2026-10-01",
            end_date="2026-10-10",
        )
        == "2026-10-01"
    )
    db.unlink()

    # #8: PRAGMA 実行時に例外が発生しても conn.close() が必ず 1 回呼ばれること
    closed_calls = []

    class _FakeConn:
        row_factory = None

        def execute(self, sql):
            raise sqlite3.OperationalError("simulated pragma error")

        def rollback(self):
            pass

        def close(self):
            closed_calls.append(True)

    monkeypatch.setattr(sqlite3, "connect", lambda *_a, **_kw: _FakeConn())
    with pytest.raises(sqlite3.OperationalError):
        with get_connection(tmp_path / "dummy.db"):
            pass
    assert len(closed_calls) == 1
