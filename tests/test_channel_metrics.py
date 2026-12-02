"""CVR（2系統分離）・CPA（主／補助分離）・0除算・欠損日両側除外（M-2）の自動テスト。"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import pytest

from src.analytics.channel_metrics import analyze_term_dashboard
from src.analytics.constants import (
    LABEL_MISSING,
    LABEL_NOT_APPLICABLE,
    LABEL_NOT_CALCULABLE,
)
from src.db.repository import (
    get_reference_date,
    load_ads_daily,
    load_applications_daily,
    load_course_master,
    load_ga4_daily,
)
from src.ingestion.loader import ingest_files


def _build_synthetic_fixture():
    term_row = pd.Series(
        {
            "term_id": "A-2026A",
            "course_id": "C001",
            "course_name": "講座A",
            "landing_page": "/course-a/",
            "term_name": "2026 Autumn",
            "recruitment_start": "2026-08-24",
            "recruitment_end": "2026-08-26",
            "course_start": "2026-09-10",
            "target_applications": 1000,
            "ad_budget_jpy": 500000,
        }
    )
    # 2026-08-23 は募集期間外（sessions=500, keyEvents=0）
    # 2026-08-25 は広告データ欠損日（Paid Search submit=20 を持つ -> 期間CPAでは両側除外されるべき）
    # 2026-08-26 の Paid Social は GA4 submit=0 -> 日次CPAは算出不可（—）
    ga4 = pd.DataFrame(
        [
            {"date": "2026-08-23", "landing_page": "/course-a/", "channel_group": "Organic Search", "sessions": 500, "total_users": 0, "new_users": 0, "engaged_sessions": 0, "form_start": 0, "application_submit": 0},
            {"date": "2026-08-24", "landing_page": "/course-a/", "channel_group": "Paid Search", "sessions": 100, "total_users": 90, "new_users": 70, "engaged_sessions": 60, "form_start": 25, "application_submit": 10},
            {"date": "2026-08-24", "landing_page": "/course-a/", "channel_group": "Paid Social", "sessions": 200, "total_users": 180, "new_users": 150, "engaged_sessions": 100, "form_start": 20, "application_submit": 4},
            {"date": "2026-08-24", "landing_page": "/course-a/", "channel_group": "Organic Search", "sessions": 300, "total_users": 250, "new_users": 200, "engaged_sessions": 180, "form_start": 60, "application_submit": 12},
            {"date": "2026-08-25", "landing_page": "/course-a/", "channel_group": "Paid Search", "sessions": 150, "total_users": 130, "new_users": 100, "engaged_sessions": 90, "form_start": 40, "application_submit": 20},
            {"date": "2026-08-25", "landing_page": "/course-a/", "channel_group": "Paid Social", "sessions": 100, "total_users": 90, "new_users": 70, "engaged_sessions": 50, "form_start": 10, "application_submit": 5},
            {"date": "2026-08-26", "landing_page": "/course-a/", "channel_group": "Paid Search", "sessions": 100, "total_users": 90, "new_users": 70, "engaged_sessions": 60, "form_start": 20, "application_submit": 5},
            {"date": "2026-08-26", "landing_page": "/course-a/", "channel_group": "Paid Social", "sessions": 50, "total_users": 45, "new_users": 40, "engaged_sessions": 25, "form_start": 5, "application_submit": 0},
        ]
    )
    # 2026-08-25 の広告は全媒体欠損、2026-08-26 の X広告 は platform_conversions=0
    ads = pd.DataFrame(
        [
            {"date": "2026-08-24", "platform": "Google広告", "campaign_name": "A-2026A_検索", "course_id": "C001", "term_id": "A-2026A", "impressions": 1000, "clicks": 100, "cost_jpy": 15000, "platform_conversions": 12},
            {"date": "2026-08-24", "platform": "Meta広告", "campaign_name": "A-2026A_SNS", "course_id": "C001", "term_id": "A-2026A", "impressions": 2000, "clicks": 80, "cost_jpy": 8000, "platform_conversions": 4},
            {"date": "2026-08-24", "platform": "X広告", "campaign_name": "A-2026A_SNS", "course_id": "C001", "term_id": "A-2026A", "impressions": 1500, "clicks": 60, "cost_jpy": 4000, "platform_conversions": 2},
            {"date": "2026-08-26", "platform": "Google広告", "campaign_name": "A-2026A_検索", "course_id": "C001", "term_id": "A-2026A", "impressions": 1000, "clicks": 90, "cost_jpy": 15000, "platform_conversions": 6},
            {"date": "2026-08-26", "platform": "Meta広告", "campaign_name": "A-2026A_SNS", "course_id": "C001", "term_id": "A-2026A", "impressions": 800, "clicks": 30, "cost_jpy": 4000, "platform_conversions": 1},
            {"date": "2026-08-26", "platform": "X広告", "campaign_name": "A-2026A_SNS", "course_id": "C001", "term_id": "A-2026A", "impressions": 500, "clicks": 20, "cost_jpy": 2000, "platform_conversions": 0},
        ]
    )
    apps = pd.DataFrame(
        [
            {"date": "2026-08-24", "course_id": "C001", "term_id": "A-2026A", "applications": 30},
            {"date": "2026-08-25", "course_id": "C001", "term_id": "A-2026A", "applications": 28},
            {"date": "2026-08-26", "course_id": "C001", "term_id": "A-2026A", "applications": 12},
        ]
    )
    return term_row, ga4, ads, apps


def test_overall_cvr_and_channel_3stage_cvr_separation():
    term_row, ga4, ads, apps = _build_synthetic_fixture()
    res = analyze_term_dashboard(
        term_row=term_row,
        ga4_full_df=ga4,
        ads_full_df=ads,
        apps_full_df=apps,
        start_date="2026-08-24",
        end_date="2026-08-26",
        selected_channels=None,
        reference_date="2026-08-26",
    )

    # 募集期間外（2026-08-23 の 500 sessions）が含まれていないこと
    assert res.overall.includes_out_of_period is False
    assert res.overall.total_sessions == 1000  # 100+200+300+150+100+100+50
    assert res.overall.actual_applications == 70  # 30+28+12
    assert res.overall.total_ga4_submit == 56  # 10+4+12+20+5+5+0
    # 全体実測ベース CVR = 70 / 1000 = 7.0%（GA4本申込 56 とは明確に分離）
    assert pytest.approx(res.overall.overall_actual_cvr, abs=1e-9) == 70 / 1000
    assert pytest.approx(res.overall.ga4_measurement_rate, abs=1e-9) == 56 / 70

    # チャネル別 3 段階 CVR（GA4 計測値：期間合計同士で算出）
    ps = res.channel_summary_df[res.channel_summary_df["channel_group"] == "Paid Search"].iloc[0]
    assert ps["sessions"] == 350
    assert ps["form_start"] == 85
    assert ps["application_submit"] == 35
    assert pytest.approx(ps["form_start_rate"], abs=1e-9) == 85 / 350
    assert pytest.approx(ps["submit_completion_rate"], abs=1e-9) == 35 / 85
    assert pytest.approx(ps["channel_cvr"], abs=1e-9) == 35 / 350


def test_cpa_both_sided_missing_day_exclusion_zero_division_and_non_paid():
    term_row, ga4, ads, apps = _build_synthetic_fixture()
    res = analyze_term_dashboard(
        term_row=term_row,
        ga4_full_df=ga4,
        ads_full_df=ads,
        apps_full_df=apps,
        start_date="2026-08-24",
        end_date="2026-08-26",
        selected_channels=None,
        reference_date="2026-08-26",
    )

    # 2026-08-25 が欠損日として検知されていること
    assert res.missing_ads.full_missing_dates == ["2026-08-25"]

    # 非広告チャネル (Organic Search) は CPA 対象外（—）
    org = res.channel_summary_df[res.channel_summary_df["channel_group"] == "Organic Search"].iloc[0]
    assert pd.isna(org["cpa_ga4"])
    assert org["cpa_status"] == LABEL_NOT_APPLICABLE

    # Paid Search の期間主指標 CPA は欠損日 2026-08-25（submit=20）を分母からも除外！
    # 分子: 15000 + 15000 = 30000、分母: 10 + 5 = 15 -> 2000円（もし除外しないと 30000/35 = 857円に歪む）
    ps = res.channel_summary_df[res.channel_summary_df["channel_group"] == "Paid Search"].iloc[0]
    assert ps["cost_jpy"] == 30000
    assert ps["cpa_denominator_ga4_submit"] == 15
    assert ps["excluded_missing_days"] == 1
    assert pytest.approx(ps["cpa_ga4"], abs=1e-9) == 2000.0

    # Paid Social: 8/24 (12000円, submit=4) + 8/26 (6000円, submit=0)、8/25 除外 -> 18000 / 4 = 4500円
    psoc = res.channel_summary_df[res.channel_summary_df["channel_group"] == "Paid Social"].iloc[0]
    assert psoc["cost_jpy"] == 18000
    assert psoc["cpa_denominator_ga4_submit"] == 4
    assert pytest.approx(psoc["cpa_ga4"], abs=1e-9) == 4500.0

    # 日次 Paid Search の 2026-08-25 は「欠損（—）」、Paid Social の 2026-08-26 (submit=0) は「算出不可（—）」
    d_ps_missing = res.paid_cpa_daily_df[
        (res.paid_cpa_daily_df["channel_group"] == "Paid Search")
        & (res.paid_cpa_daily_df["date"] == "2026-08-25")
    ].iloc[0]
    assert d_ps_missing["cpa_status"] == LABEL_MISSING
    assert pd.isna(d_ps_missing["cpa_ga4"])

    d_psoc_zero = res.paid_cpa_daily_df[
        (res.paid_cpa_daily_df["channel_group"] == "Paid Social")
        & (res.paid_cpa_daily_df["date"] == "2026-08-26")
    ].iloc[0]
    assert d_psoc_zero["cpa_status"] == LABEL_NOT_CALCULABLE
    assert pd.isna(d_psoc_zero["cpa_ga4"])

    # 補助指標（媒体別）：X広告 2026-08-26 (platform_conversions=0) は日次算出不可（—）、期間は (4000+2000)/2 = 3000円
    x_zero = res.platform_daily_df[
        (res.platform_daily_df["platform"] == "X広告")
        & (res.platform_daily_df["date"] == "2026-08-26")
    ].iloc[0]
    assert x_zero["cpa_status"] == LABEL_NOT_CALCULABLE
    assert pd.isna(x_zero["cpa_platform"])

    x_missing = res.platform_daily_df[
        (res.platform_daily_df["platform"] == "X広告")
        & (res.platform_daily_df["date"] == "2026-08-25")
    ].iloc[0]
    assert x_missing["cpa_status"] == LABEL_MISSING
    assert bool(x_missing["is_ad_missing"]) is True

    x_sum = res.platform_summary_df[res.platform_summary_df["platform"] == "X広告"].iloc[0]
    assert pytest.approx(x_sum["cpa_platform"], abs=1e-9) == 3000.0


def test_real_dummy_data_dashboard_known_events(tmp_path: Path):
    """実ダミーデータの既知事象（A-2026A 欠損日 & フォーム後CVR急落、B-2026A Google CPA高騰）を検証。"""
    zip_candidates = list(Path("private/data").glob("*.zip"))
    if not zip_candidates:
        pytest.skip("private/data にダミーデータ ZIP が無いためスキップ")

    db = tmp_path / "dummy_metrics.db"
    files = []
    with zipfile.ZipFile(zip_candidates[0]) as zf:
        for name in zf.namelist():
            if name.endswith(".csv"):
                files.append((Path(name).name, zf.read(name)))
    ingest_files(files, db_path=db)

    master = load_course_master(db)
    ga4 = load_ga4_daily(db)
    ads = load_ads_daily(db)
    apps = load_applications_daily(db)
    ref_date = get_reference_date(db)
    assert ref_date == "2026-10-31"

    # A-2026A: 2026-08-25 欠損検知、8/12〜8/16 のフォーム後申込完了率急落を検知できること
    a_term = master[master["term_id"] == "A-2026A"].iloc[0]
    res_a = analyze_term_dashboard(
        term_row=a_term,
        ga4_full_df=ga4,
        ads_full_df=ads,
        apps_full_df=apps,
        start_date=a_term["recruitment_start"],
        end_date=a_term["recruitment_end"],
        selected_channels=None,
        reference_date=ref_date,
    )
    assert res_a.missing_ads.full_missing_dates == ["2026-08-25"]
    assert res_a.overall.actual_applications == 9483
    assert res_a.overall.total_ad_cost_jpy == 4855307

    drop_days = res_a.channel_daily_df[
        (res_a.channel_daily_df["date"] >= "2026-08-12")
        & (res_a.channel_daily_df["date"] <= "2026-08-16")
    ]
    drop_comp = drop_days["application_submit"].sum() / drop_days["form_start"].sum()
    assert 0.05 < drop_comp < 0.09  # 平常約20%に対し約6〜8%へ急落

    # B-2026A: Google広告 CPA 高騰（9月以降）が媒体別補助指標に現れること
    b_term = master[master["term_id"] == "B-2026A"].iloc[0]
    res_b_early = analyze_term_dashboard(
        b_term, ga4, ads, apps, "2026-08-01", "2026-08-31", None, ref_date
    )
    res_b_late = analyze_term_dashboard(
        b_term, ga4, ads, apps, "2026-09-01", "2026-10-05", None, ref_date
    )
    g_early = res_b_early.platform_summary_df[
        res_b_early.platform_summary_df["platform"] == "Google広告"
    ].iloc[0]["cpa_platform"]
    g_late = res_b_late.platform_summary_df[
        res_b_late.platform_summary_df["platform"] == "Google広告"
    ].iloc[0]["cpa_platform"]
    assert g_late > g_early * 2.0  # 約1,331円 -> 約3,615円へ 2倍超悪化


def test_missing_ad_day_only_returns_none_total_ad_cost():
    """広告欠損日のみを選択したとき、全体サマリー総広告費が 0 補完されず None（欠損）になること。"""
    term_row, ga4, ads, apps = _build_synthetic_fixture()

    # 欠損日 2026-08-25 のみ選択 -> 総広告費は None、欠損日数は 1
    res_only_missing = analyze_term_dashboard(
        term_row=term_row,
        ga4_full_df=ga4,
        ads_full_df=ads,
        apps_full_df=apps,
        start_date="2026-08-25",
        end_date="2026-08-25",
        selected_channels=None,
        reference_date="2026-08-26",
    )
    assert res_only_missing.overall.total_ad_cost_jpy is None
    assert res_only_missing.overall.ad_cost_missing_days == 1
    assert res_only_missing.paid_cpa_daily_df["cpa_ga4"].isna().all()

    # 欠損日を含む 3 日間 -> 広告費は取得済み合計 48,000 円、欠損日数は 1
    res_full = analyze_term_dashboard(
        term_row=term_row,
        ga4_full_df=ga4,
        ads_full_df=ads,
        apps_full_df=apps,
        start_date="2026-08-24",
        end_date="2026-08-26",
        selected_channels=None,
        reference_date="2026-08-26",
    )
    assert res_full.overall.total_ad_cost_jpy == 48000
    assert res_full.overall.ad_cost_missing_days == 1
