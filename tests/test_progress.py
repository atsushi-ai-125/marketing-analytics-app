"""目標進捗・過去 U 字カーブ基準・境界値判定（M-3）の自動テスト。"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import pytest

from src.analytics.constants import (
    STATUS_ACHIEVED,
    STATUS_DELAYED,
    STATUS_MISSED,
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
    assert classify_pace_status(None) == STATUS_NOT_STARTED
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
