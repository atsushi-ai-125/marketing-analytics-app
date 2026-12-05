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


def test_overall_cvr_and_weekly_measurement_align_common_dates_and_handle_missing_apps():
    """GA4 だけ先行更新された日や申込未登録時に、共通日照合と未取得扱いが行われること（#3）。"""
    term_row, ga4, ads, apps = _build_synthetic_fixture()
    # 申込は 8/24〜8/25 のみ（8/26 が未更新）
    apps_behind = apps[apps["date"] <= "2026-08-25"].copy()

    res = analyze_term_dashboard(
        term_row=term_row,
        ga4_full_df=ga4,
        ads_full_df=ads,
        apps_full_df=apps_behind,
        start_date="2026-08-24",
        end_date="2026-08-26",
        selected_channels=None,
        reference_date="2026-08-26",
    )
    # 共通日は 8/24 と 8/25 の 2 日間（sessions: 600+250=850, submit: 26+25=51, apps: 30+28=58）
    assert res.overall.common_days == 2
    assert res.overall.date_mismatch_days == 1
    assert pytest.approx(res.overall.overall_actual_cvr, abs=1e-9) == 58 / 850
    assert pytest.approx(res.overall.ga4_measurement_rate, abs=1e-9) == 51 / 58
    wk = res.overall.weekly_measurement_df.iloc[0]
    assert wk["common_days"] == 2
    assert wk["mismatch_days"] == 1
    assert pytest.approx(wk["measurement_rate"], abs=1e-9) == 51 / 58

    # 申込 CSV が丸ごと未登録のときは実申込 None、CVR・計測率 None
    empty_apps = apps.iloc[0:0].copy()
    res_no_apps = analyze_term_dashboard(
        term_row=term_row,
        ga4_full_df=ga4,
        ads_full_df=ads,
        apps_full_df=empty_apps,
        start_date="2026-08-24",
        end_date="2026-08-26",
        selected_channels=None,
        reference_date="2026-08-26",
    )
    assert res_no_apps.overall.actual_applications is None
    assert res_no_apps.overall.overall_actual_cvr is None
    assert res_no_apps.overall.ga4_measurement_rate is None
    assert pd.isna(res_no_apps.overall.weekly_measurement_df.iloc[0]["measurement_rate"])


def test_out_of_period_excludes_other_term_on_same_lp():
    """同一 LP を使う別募集回（春回）の GA4 実績が、秋回の期間外表示に混入しないこと（#4）。"""
    term_autumn, ga4, ads, apps = _build_synthetic_fixture()
    master = pd.DataFrame(
        [
            {
                "term_id": "A-2026S",
                "course_id": "C001",
                "course_name": "講座A",
                "landing_page": "/course-a/",
                "term_name": "2026 Spring",
                "recruitment_start": "2026-03-01",
                "recruitment_end": "2026-03-31",
                "course_start": "2026-04-20",
                "target_applications": 1000,
                "ad_budget_jpy": 500000,
            },
            term_autumn.to_dict(),
        ]
    )
    spring_ga4 = pd.DataFrame(
        [
            {
                "date": "2026-03-15",
                "landing_page": "/course-a/",
                "channel_group": "Organic Search",
                "sessions": 9999,
                "total_users": 8000,
                "new_users": 7000,
                "engaged_sessions": 6000,
                "form_start": 500,
                "application_submit": 200,
            }
        ]
    )
    ga4_with_spring = pd.concat([spring_ga4, ga4], ignore_index=True)

    res = analyze_term_dashboard(
        term_row=term_autumn,
        ga4_full_df=ga4_with_spring,
        ads_full_df=ads,
        apps_full_df=apps,
        start_date="2026-03-01",
        end_date="2026-08-26",
        selected_channels=None,
        reference_date="2026-08-26",
        master_df=master,
    )
    assert res.overall.excluded_other_term_ga4_days == 1
    # 春回の 9999 sessions は除外され、秋回の期間外 (8/23: 500) + 期間内 (1000) = 1500 のみ
    assert res.overall.total_sessions == 1500
    assert res.overall.total_ga4_submit == 56


def test_completely_missing_ads_inner_platform_gap_ga4_missing_and_channel_filter():
    """広告全体未登録(#5)・媒体中抜け(#6)・GA4欠損日の広告費保持(#7)・媒体CPA絞込(#14)・7日ローリング(#13)を検証。"""
    term_row, ga4, ads, apps = _build_synthetic_fixture()

    # #5: 広告 0 行でも GA4 に有料流入があれば欠損検知され、総広告費は None・CPA は欠損
    res_no_ads = analyze_term_dashboard(
        term_row=term_row,
        ga4_full_df=ga4,
        ads_full_df=ads.iloc[0:0].copy(),
        apps_full_df=apps,
        start_date="2026-08-24",
        end_date="2026-08-26",
        selected_channels=None,
        reference_date="2026-08-26",
    )
    assert res_no_ads.overall.total_ad_cost_jpy is None
    assert len(res_no_ads.missing_ads.full_missing_dates) == 3
    ps_no_ads = res_no_ads.paid_cpa_summary_df[
        res_no_ads.paid_cpa_summary_df["channel_group"] == "Paid Search"
    ].iloc[0]
    assert ps_no_ads["cpa_status"] == LABEL_MISSING

    # #6: 8/25 に Meta のみ存在し X が中抜け（8/24 と 8/26 に X あり）-> Paid Social の 8/25 は両側除外
    ads_x_gap = pd.concat(
        [
            ads,
            pd.DataFrame(
                [
                    {
                        "date": "2026-08-25",
                        "platform": "Google広告",
                        "campaign_name": "A-2026A_検索",
                        "course_id": "C001",
                        "term_id": "A-2026A",
                        "impressions": 1000,
                        "clicks": 100,
                        "cost_jpy": 15000,
                        "platform_conversions": 12,
                    },
                    {
                        "date": "2026-08-25",
                        "platform": "Meta広告",
                        "campaign_name": "A-2026A_SNS",
                        "course_id": "C001",
                        "term_id": "A-2026A",
                        "impressions": 1000,
                        "clicks": 50,
                        "cost_jpy": 5000,
                        "platform_conversions": 3,
                    },
                ]
            ),
        ],
        ignore_index=True,
    )
    res_gap = analyze_term_dashboard(
        term_row=term_row,
        ga4_full_df=ga4,
        ads_full_df=ads_x_gap,
        apps_full_df=apps,
        start_date="2026-08-24",
        end_date="2026-08-26",
        selected_channels=None,
        reference_date="2026-08-26",
    )
    assert res_gap.missing_ads.missing_by_channel["Paid Search"] == []
    assert res_gap.missing_ads.missing_by_channel["Paid Social"] == ["2026-08-25"]
    psoc_gap = res_gap.paid_cpa_summary_df[
        res_gap.paid_cpa_summary_df["channel_group"] == "Paid Social"
    ].iloc[0]
    assert psoc_gap["excluded_missing_days"] == 1
    assert psoc_gap["cost_jpy"] == 18000  # 8/25 の Meta 5,000円も両側除外

    # #7: GA4 行が丸ごと欠けた日（8/26 の GA4 削除）でも広告費行が落ちず GA4 欠損として除外されること
    ga4_missing_day = ga4[ga4["date"] != "2026-08-26"].copy()
    res_ga4_miss = analyze_term_dashboard(
        term_row=term_row,
        ga4_full_df=ga4_missing_day,
        ads_full_df=ads,
        apps_full_df=apps,
        start_date="2026-08-24",
        end_date="2026-08-26",
        selected_channels=None,
        reference_date="2026-08-26",
    )
    day26_ps = res_ga4_miss.paid_cpa_daily_df[
        (res_ga4_miss.paid_cpa_daily_df["channel_group"] == "Paid Search")
        & (res_ga4_miss.paid_cpa_daily_df["date"] == "2026-08-26")
    ].iloc[0]
    assert bool(day26_ps["is_ga4_missing"]) is True
    assert day26_ps["cost_jpy"] == 15000
    assert day26_ps["cpa_status"] == LABEL_MISSING
    ps_sum_miss = res_ga4_miss.paid_cpa_summary_df[
        res_ga4_miss.paid_cpa_summary_df["channel_group"] == "Paid Search"
    ].iloc[0]
    assert ps_sum_miss["excluded_ga4_missing_days"] == 1

    # #14: Paid Search のみに絞り込むと媒体別 CPA も Google広告 のみになること
    res_filtered = analyze_term_dashboard(
        term_row=term_row,
        ga4_full_df=ga4,
        ads_full_df=ads,
        apps_full_df=apps,
        start_date="2026-08-24",
        end_date="2026-08-26",
        selected_channels=["Paid Search"],
        reference_date="2026-08-26",
    )
    assert list(res_filtered.platform_summary_df["platform"]) == ["Google広告"]

    res_empty_sel = analyze_term_dashboard(
        term_row=term_row,
        ga4_full_df=ga4,
        ads_full_df=ads,
        apps_full_df=apps,
        start_date="2026-08-24",
        end_date="2026-08-26",
        selected_channels=[],
        reference_date="2026-08-26",
    )
    assert res_empty_sel.platform_summary_df.empty

    # #13: 暦日 7 日ローリング合算でも元値が欠損の日は NaN のまま残り、7 暦日を超えた過去日は含まないこと
    from src.analytics.channel_metrics import build_paid_cpa_series_by_granularity
    from src.analytics.constants import GRANULARITY_ROLLING_7D

    roll_in = pd.DataFrame(
        [
            {"date": "2026-08-01", "channel_group": "Paid Search", "cost_jpy": 10000.0, "application_submit": 10.0, "cpa_ga4": 1000.0, "is_ad_missing": False, "is_ga4_missing": False},
            {"date": "2026-08-02", "channel_group": "Paid Search", "cost_jpy": float("nan"), "application_submit": 5.0, "cpa_ga4": float("nan"), "is_ad_missing": True, "is_ga4_missing": False},
            {"date": "2026-08-20", "channel_group": "Paid Search", "cost_jpy": 40000.0, "application_submit": 10.0, "cpa_ga4": 4000.0, "is_ad_missing": False, "is_ga4_missing": False},
        ]
    )
    roll_out, _, _ = build_paid_cpa_series_by_granularity(roll_in, granularity=GRANULARITY_ROLLING_7D)
    assert pd.isna(roll_out.loc[roll_out["date"] == "2026-08-02", "cpa_ga4"].iloc[0])
    # 8/20 は 8/01 から 19 日離れているので 7 暦日窓では 8/01 を含めず 4000.0 になること
    assert pytest.approx(
        roll_out.loc[roll_out["date"] == "2026-08-20", "cpa_ga4"].iloc[0], abs=1e-9
    ) == 4000.0


def test_rolling_7d_aggregated_rate_not_simple_average_and_excludes_missing_both_sides():
    """7日ローリング合算率が単純平均ではなく合計÷合計であり、欠損日が両側除外・空白保持されること。"""
    from src.analytics.channel_metrics import (
        build_channel_series_by_granularity,
        build_paid_cpa_series_by_granularity,
        build_platform_cpa_series_by_granularity,
    )
    from src.analytics.constants import GRANULARITY_ROLLING_7D, GRANULARITY_WEEKLY

    # 1日目: 1/10 (10%)、2日目: 50/100 (50%) -> 単純平均は 30% だが、合算率は 51/110 = 46.3636...%
    ch_daily = pd.DataFrame(
        [
            {"date": "2026-08-24", "channel_group": "Paid Search", "sessions": 10.0, "form_start": 10.0, "application_submit": 1.0, "form_start_rate": 1.0, "submit_completion_rate": 0.1, "channel_cvr": 0.1},
            {"date": "2026-08-25", "channel_group": "Paid Search", "sessions": 100.0, "form_start": 100.0, "application_submit": 50.0, "form_start_rate": 1.0, "submit_completion_rate": 0.5, "channel_cvr": 0.5},
            {"date": "2026-08-26", "channel_group": "Paid Search", "sessions": float("nan"), "form_start": float("nan"), "application_submit": float("nan"), "form_start_rate": float("nan"), "submit_completion_rate": float("nan"), "channel_cvr": float("nan")},
        ]
    )
    series_7d, total_7d, period_avg = build_channel_series_by_granularity(
        ch_daily, granularity=GRANULARITY_ROLLING_7D, hide_unassigned=False
    )
    d25_cvr = series_7d.loc[series_7d["date"] == "2026-08-25", "channel_cvr"].iloc[0]
    assert pytest.approx(d25_cvr, abs=1e-9) == 51.0 / 110.0
    assert pytest.approx(total_7d.loc[total_7d["date"] == "2026-08-25", "channel_cvr"].iloc[0], abs=1e-9) == 51.0 / 110.0
    assert pytest.approx(period_avg["channel_cvr"], abs=1e-9) == 51.0 / 110.0
    # GA4 欠損日 (8/26) は 7日ローリングでも空白保持 (NaN)
    assert pd.isna(series_7d.loc[series_7d["date"] == "2026-08-26", "channel_cvr"].iloc[0])
    assert pd.isna(series_7d.loc[series_7d["date"] == "2026-08-26", "sessions"].iloc[0])

    # 主指標 CPA の 7日ローリング合算：8/25 が広告欠損（cost=NaN だが GA4 submit=100 あり）
    # 8/26 時点の 7日ローリング CPA は 8/25 の submit=100 を分母に含めず (10000+20000)/(5+10) = 2000 円になること
    paid_daily = pd.DataFrame(
        [
            {"date": "2026-08-24", "channel_group": "Paid Search", "cost_jpy": 10000.0, "application_submit": 5.0, "cpa_ga4": 2000.0, "is_ad_missing": False, "is_ga4_missing": False},
            {"date": "2026-08-25", "channel_group": "Paid Search", "cost_jpy": float("nan"), "application_submit": 100.0, "cpa_ga4": float("nan"), "is_ad_missing": True, "is_ga4_missing": False},
            {"date": "2026-08-26", "channel_group": "Paid Search", "cost_jpy": 20000.0, "application_submit": 10.0, "cpa_ga4": 2000.0, "is_ad_missing": False, "is_ga4_missing": False},
        ]
    )
    cpa_7d, avg_by_ch, avg_all = build_paid_cpa_series_by_granularity(paid_daily, granularity=GRANULARITY_ROLLING_7D)
    assert pd.isna(cpa_7d.loc[cpa_7d["date"] == "2026-08-25", "cpa_ga4"].iloc[0])
    assert pytest.approx(cpa_7d.loc[cpa_7d["date"] == "2026-08-26", "cpa_ga4"].iloc[0], abs=1e-9) == 30000.0 / 15.0
    assert pytest.approx(avg_by_ch["Paid Search"], abs=1e-9) == 2000.0
    assert pytest.approx(avg_all, abs=1e-9) == 2000.0

    # 週次集計も 8/24 (月) 始まりで 8/25 を両側除外して 2000 円
    cpa_wk, _, _ = build_paid_cpa_series_by_granularity(paid_daily, granularity=GRANULARITY_WEEKLY)
    assert len(cpa_wk) == 1
    assert cpa_wk.iloc[0]["date"] == "2026-08-24"
    assert pytest.approx(cpa_wk.iloc[0]["cpa_ga4"], abs=1e-9) == 2000.0

    # 補助指標（媒体別）CPA も同様に両側除外・空白保持
    plat_daily = pd.DataFrame(
        [
            {"date": "2026-08-24", "platform": "Google広告", "cost_jpy": 10000.0, "platform_conversions": 10.0, "cpa_platform": 1000.0, "is_ad_missing": False},
            {"date": "2026-08-25", "platform": "Google広告", "cost_jpy": float("nan"), "platform_conversions": float("nan"), "cpa_platform": float("nan"), "is_ad_missing": True},
            {"date": "2026-08-26", "platform": "Google広告", "cost_jpy": 30000.0, "platform_conversions": 10.0, "cpa_platform": 3000.0, "is_ad_missing": False},
        ]
    )
    plat_7d, plat_avg_map, plat_avg_all = build_platform_cpa_series_by_granularity(
        plat_daily, granularity=GRANULARITY_ROLLING_7D
    )
    assert pd.isna(plat_7d.loc[plat_7d["date"] == "2026-08-25", "cpa_platform"].iloc[0])
    assert pytest.approx(plat_7d.loc[plat_7d["date"] == "2026-08-26", "cpa_platform"].iloc[0], abs=1e-9) == 2000.0
    assert pytest.approx(plat_avg_map["Google広告"], abs=1e-9) == 2000.0
    assert pytest.approx(plat_avg_all, abs=1e-9) == 2000.0


def test_change_highlights_detects_drop_and_handles_short_periods():
    """変化ハイライトが直近7日 vs 前7日の悪化を検知し、短期・単日も安全に扱えること。"""
    from datetime import date, timedelta
    from src.analytics.channel_metrics import compute_change_highlights

    base = date(2026, 8, 1)
    ch_rows = []
    paid_rows = []
    for i in range(14):
        d = (base + timedelta(days=i)).strftime("%Y-%m-%d")
        is_recent = i >= 7
        # 直近 7 日で完了率が 20% -> 10% に半減、CPA が 1000円 -> 2000円 に悪化
        sub = 5 if is_recent else 10
        cost = 10000.0
        ch_rows.append(
            {
                "date": d,
                "channel_group": "Paid Search",
                "sessions": 200.0,
                "form_start": 50.0,
                "application_submit": float(sub),
            }
        )
        paid_rows.append(
            {
                "date": d,
                "channel_group": "Paid Search",
                "cost_jpy": cost,
                "application_submit": float(sub),
                "is_ad_missing": False,
                "is_ga4_missing": False,
            }
        )

    ch_df = pd.DataFrame(ch_rows)
    paid_df = pd.DataFrame(paid_rows)
    hl = compute_change_highlights(ch_df, paid_df, "2026-08-01", "2026-08-14")
    assert hl.available is True
    assert hl.comparison_label == "直近 7 日 vs その前 7 日"
    assert pytest.approx(hl.submit_completion_rate_diff_pt, abs=1e-9) == -0.10
    assert pytest.approx(hl.paid_cpa_diff_jpy, abs=1e-9) == 1000.0
    assert "申込完了率" in hl.headline_note
    assert "CPA" in hl.headline_note

    # 短期（6日間 -> 後半3日 vs 前半3日）
    hl_short = compute_change_highlights(ch_df.iloc[:6], paid_df.iloc[:6], "2026-08-01", "2026-08-06")
    assert hl_short.available is True
    assert "後半 3 日 vs 前半 3 日" == hl_short.comparison_label

    # 単日（比較不可）
    hl_single = compute_change_highlights(ch_df.iloc[:1], paid_df.iloc[:1], "2026-08-01", "2026-08-01")
    assert hl_single.available is False

    # #6: チャネル未選択と片側窓欠損（比較可能指標 0 件）を明確に区別すること
    hl_no_ch = compute_change_highlights(
        ch_df.iloc[0:0], paid_df.iloc[0:0], "2026-08-01", "2026-08-14", selected_channels=[]
    )
    assert hl_no_ch.available is False
    assert "チャネル未選択" in hl_no_ch.comparison_label

    # 後半 7 日のみデータあり・前半 7 日はデータ無し -> 全比較指標 None -> 「比較データ不足」
    hl_one_side = compute_change_highlights(
        ch_df.iloc[7:], paid_df.iloc[7:], "2026-08-01", "2026-08-14", selected_channels=["Paid Search"]
    )
    assert hl_one_side.available is False
    assert "比較データ不足" in hl_one_side.comparison_label
    assert "悪化サインは検知されていません" not in hl_one_side.headline_note


def test_codex_review_regression_partial_ga4_missing_stacked_avg_gaps_and_lookback():
    """Codex レビュー指摘 #1, #2, #4, #5 の完全回帰テスト。"""
    from src.analytics.channel_metrics import (
        build_channel_series_by_granularity,
        build_paid_cpa_series_by_granularity,
        compute_change_highlights,
    )
    from src.analytics.constants import (
        GRANULARITY_DAILY,
        GRANULARITY_ROLLING_7D,
        GRANULARITY_WEEKLY,
    )
    from src.ui.page_dashboard import (
        _has_isolated_valid_point,
        _split_contiguous_valid_segments,
    )

    term_row = pd.Series(
        {
            "term_id": "T-REG",
            "course_id": "C001",
            "course_name": "回帰検証講座",
            "landing_page": "/reg/",
            "term_name": "2026A",
            "recruitment_start": "2026-08-01",
            "recruitment_end": "2026-08-20",
            "course_start": "2026-09-01",
            "target_applications": 500,
            "ad_budget_jpy": 500000,
        }
    )

    # --- #1: 同日に Organic Search の GA4 行はあるが Paid Search の GA4 行だけ欠落 ---
    # 8/01: Paid Search 正常 (cost=10000, submit=10 -> CPA 1000)
    # 8/02: Organic Search のみ GA4 あり、Paid Search は広告費 10000 のみで GA4 行欠落 -> 両側除外されるべき
    # 8/03: Paid Search GA4 行ありだが submit=0 (記録上の 0 件 -> 期間・ローリング分母に含める)
    ga4_partial = pd.DataFrame(
        [
            {"date": "2026-08-01", "landing_page": "/reg/", "channel_group": "Paid Search", "sessions": 100, "total_users": 90, "new_users": 80, "engaged_sessions": 60, "form_start": 20, "application_submit": 10},
            {"date": "2026-08-01", "landing_page": "/reg/", "channel_group": "Organic Search", "sessions": 200, "total_users": 180, "new_users": 150, "engaged_sessions": 100, "form_start": 30, "application_submit": 10},
            {"date": "2026-08-02", "landing_page": "/reg/", "channel_group": "Organic Search", "sessions": 200, "total_users": 180, "new_users": 150, "engaged_sessions": 100, "form_start": 30, "application_submit": 10},
        ]
    )
    ads_partial = pd.DataFrame(
        [
            {"date": "2026-08-01", "platform": "Google広告", "campaign_name": "G1", "course_id": "C001", "term_id": "T-REG", "impressions": 1000, "clicks": 50, "cost_jpy": 10000, "platform_conversions": 10},
            {"date": "2026-08-02", "platform": "Google広告", "campaign_name": "G1", "course_id": "C001", "term_id": "T-REG", "impressions": 1000, "clicks": 50, "cost_jpy": 10000, "platform_conversions": 10},
        ]
    )
    apps_partial = pd.DataFrame(
        [
            {"date": "2026-08-01", "course_id": "C001", "term_id": "T-REG", "applications": 20},
            {"date": "2026-08-02", "course_id": "C001", "term_id": "T-REG", "applications": 20},
            # #4: 8/03 は GA4 も広告も欠損し申込のみ存在 -> calendar_gap_dates に入るべき
            {"date": "2026-08-03", "course_id": "C001", "term_id": "T-REG", "applications": 15},
        ]
    )
    res_p = analyze_term_dashboard(
        term_row=term_row,
        ga4_full_df=ga4_partial,
        ads_full_df=ads_partial,
        apps_full_df=apps_partial,
        start_date="2026-08-01",
        end_date="2026-08-03",
        selected_channels=None,
        reference_date="2026-08-03",
    )
    # 8/02 は Paid Search の GA4 行欠落として両側除外され、期間・週次・ローリングとも CPA = 1,000円（2,000円にならない）
    ps_sum = res_p.paid_cpa_summary_df[res_p.paid_cpa_summary_df["channel_group"] == "Paid Search"].iloc[0]
    assert pytest.approx(ps_sum["cpa_ga4"], abs=1e-9) == 1000.0
    assert ps_sum["excluded_ga4_missing_days"] == 1

    cpa_7d, _, avg_7d = build_paid_cpa_series_by_granularity(
        res_p.paid_cpa_daily_df, GRANULARITY_ROLLING_7D, gap_dates=res_p.calendar_gap_dates
    )
    cpa_wk, _, _ = build_paid_cpa_series_by_granularity(res_p.paid_cpa_daily_df, GRANULARITY_WEEKLY)
    assert pytest.approx(avg_7d, abs=1e-9) == 1000.0
    assert pytest.approx(cpa_7d.loc[cpa_7d["date"] == "2026-08-01", "cpa_ga4"].iloc[0], abs=1e-9) == 1000.0
    assert pd.isna(cpa_7d.loc[cpa_7d["date"] == "2026-08-02", "cpa_ga4"].iloc[0])
    assert pytest.approx(cpa_wk.iloc[0]["cpa_ga4"], abs=1e-9) == 1000.0

    # #4: 8/03 が calendar_gap_dates に入り、系列に NaN 行として保持され、単独有効点が検知されること
    assert res_p.calendar_gap_dates == ["2026-08-03"]
    assert "2026-08-03" in set(cpa_7d["date"])
    assert pd.isna(cpa_7d.loc[cpa_7d["date"] == "2026-08-03", "cpa_ga4"].iloc[0])
    assert _has_isolated_valid_point(cpa_7d["cpa_ga4"]) is True

    # 記録上の submit=0（GA4 行あり）は欠損扱いせず広告費を含めること
    ga4_zero_sub = pd.concat(
        [
            ga4_partial[ga4_partial["date"] == "2026-08-01"],
            pd.DataFrame(
                [
                    {"date": "2026-08-02", "landing_page": "/reg/", "channel_group": "Paid Search", "sessions": 50, "total_users": 45, "new_users": 40, "engaged_sessions": 20, "form_start": 5, "application_submit": 0},
                ]
            ),
        ],
        ignore_index=True,
    )
    res_z = analyze_term_dashboard(
        term_row=term_row,
        ga4_full_df=ga4_zero_sub,
        ads_full_df=ads_partial,
        apps_full_df=apps_partial[apps_partial["date"] <= "2026-08-02"],
        start_date="2026-08-01",
        end_date="2026-08-02",
        selected_channels=None,
        reference_date="2026-08-02",
    )
    ps_z = res_z.paid_cpa_summary_df[res_z.paid_cpa_summary_df["channel_group"] == "Paid Search"].iloc[0]
    assert ps_z["excluded_ga4_missing_days"] == 0
    assert pytest.approx(ps_z["cpa_ga4"], abs=1e-9) == 2000.0  # (10000+10000)/(10+0)

    # --- #2: 7日ローリング積み上げ上端 == 全体日平均 & 欠損日での積み上げ分割 ---
    ch_stack = pd.DataFrame(
        [
            {"date": "2026-08-01", "channel_group": "Direct", "sessions": 100.0, "form_start": 10.0, "application_submit": 2.0, "form_start_rate": 0.1, "submit_completion_rate": 0.2, "channel_cvr": 0.02},
            {"date": "2026-08-02", "channel_group": "Direct", "sessions": 100.0, "form_start": 10.0, "application_submit": 2.0, "form_start_rate": 0.1, "submit_completion_rate": 0.2, "channel_cvr": 0.02},
            {"date": "2026-08-02", "channel_group": "Referral", "sessions": 100.0, "form_start": 10.0, "application_submit": 2.0, "form_start_rate": 0.1, "submit_completion_rate": 0.2, "channel_cvr": 0.02},
            # 8/03 は gap_date（全欠損日）、8/04 に再開
            {"date": "2026-08-04", "channel_group": "Direct", "sessions": 100.0, "form_start": 10.0, "application_submit": 2.0, "form_start_rate": 0.1, "submit_completion_rate": 0.2, "channel_cvr": 0.02},
        ]
    )
    s_df, tot_df, _ = build_channel_series_by_granularity(
        ch_stack, GRANULARITY_ROLLING_7D, gap_dates=["2026-08-03"]
    )
    # 8/02: Direct=100, Referral=50 -> 積み上げ上端 150 == 全体日平均 150
    d2_stack_sum = float(s_df.loc[s_df["date"] == "2026-08-02", "sessions"].sum())
    d2_tot_avg = float(tot_df.loc[tot_df["date"] == "2026-08-02", "sessions"].iloc[0])
    assert pytest.approx(d2_stack_sum, abs=1e-9) == 150.0
    assert pytest.approx(d2_tot_avg, abs=1e-9) == 150.0
    # 8/03（全欠損日）は NaN で、積み上げセグメントが [8/01..8/02] と [8/04] の 2 区間に分割されること
    assert s_df.loc[s_df["date"] == "2026-08-03", "sessions"].isna().all()
    direct_segs = _split_contiguous_valid_segments(
        s_df[s_df["channel_group"] == "Direct"], "sessions"
    )
    assert len(direct_segs) == 2

    # --- #5: 開始日を後ろへ動かしても先行 6 日コンテキストにより同じ日の 7 日ローリング CVR が不変 ---
    ga4_lb = pd.DataFrame(
        [
            {"date": "2026-08-01", "landing_page": "/reg/", "channel_group": "Paid Search", "sessions": 100, "total_users": 90, "new_users": 80, "engaged_sessions": 60, "form_start": 10, "application_submit": 1},
            {"date": "2026-08-02", "landing_page": "/reg/", "channel_group": "Paid Search", "sessions": 10, "total_users": 10, "new_users": 10, "engaged_sessions": 5, "form_start": 10, "application_submit": 5},
        ]
    )
    res_full_start = analyze_term_dashboard(
        term_row=term_row,
        ga4_full_df=ga4_lb,
        ads_full_df=ads_partial.iloc[0:0],
        apps_full_df=apps_partial.iloc[0:0],
        start_date="2026-08-01",
        end_date="2026-08-02",
        selected_channels=None,
        reference_date="2026-08-02",
    )
    res_late_start = analyze_term_dashboard(
        term_row=term_row,
        ga4_full_df=ga4_lb,
        ads_full_df=ads_partial.iloc[0:0],
        apps_full_df=apps_partial.iloc[0:0],
        start_date="2026-08-02",
        end_date="2026-08-02",
        selected_channels=None,
        reference_date="2026-08-02",
    )
    s1, _, avg1 = build_channel_series_by_granularity(
        res_full_start.rolling_channel_daily_df,
        GRANULARITY_ROLLING_7D,
        display_start_date=res_full_start.overall.start_date,
    )
    s2, _, avg2 = build_channel_series_by_granularity(
        res_late_start.rolling_channel_daily_df,
        GRANULARITY_ROLLING_7D,
        display_start_date=res_late_start.overall.start_date,
    )
    cvr_0802_from_01 = float(s1.loc[s1["date"] == "2026-08-02", "channel_cvr"].iloc[0])
    cvr_0802_from_02 = float(s2.loc[s2["date"] == "2026-08-02", "channel_cvr"].iloc[0])
    # どちらも 8/01..8/02 の合算 (1+5)/(100+10) = 6/110 で完全一致！
    assert pytest.approx(cvr_0802_from_01, abs=1e-9) == 6.0 / 110.0
    assert pytest.approx(cvr_0802_from_02, abs=1e-9) == 6.0 / 110.0
    # 一方、水平点線の期間平均 (avg2) は表示期間 (8/02 のみ = 5/10 = 0.5) に一致する
    assert pytest.approx(avg1["channel_cvr"], abs=1e-9) == 6.0 / 110.0
    assert pytest.approx(avg2["channel_cvr"], abs=1e-9) == 0.5
    # 表示行には先行日 (8/01) が混入していないこと
    assert list(s2["date"]) == ["2026-08-02"]
    _ = GRANULARITY_DAILY
    _ = compute_change_highlights
