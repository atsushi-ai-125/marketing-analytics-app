"""クロスレビュー統合整備（WS-1〜WS-4）の回帰自動テスト。

Codex および Antigravity の第三者レビューで指摘された以下を網羅検証する:
- WS-1: マスタ CSV 再取込の LP 保護、UPSERT+ログの原子的トランザクション、未登録 term_id 拒否・基準日汚染防止
- WS-2: 3種全ソース欠落日の検知（M-1/M-2）、R-3期間外広告による誤検知防止、データ源別最終日と UI 案内
- WS-3: SQL 集約版 run_post_import_checks の正確性、R-1 完了回ベンチマーク分離
- WS-4: Streamlit 非依存ヘッドレスサービス層、R-1 fragment バナー同期、pandas FutureWarning 0 件、Apache 2.0 LICENSE
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.analytics.channel_metrics import analyze_term_dashboard
from src.analytics.progress import compute_term_progress_table
from src.analytics.service import (
    evaluate_funnel_conclusion,
    load_completed_funnel_benchmarks,
    load_term_filter_metadata,
    run_dashboard_analysis,
    run_funnel_auxiliary_analysis,
    run_progress_analysis,
    run_term_comparison_analysis,
)
from src.analytics.term_comparison import build_term_comparison
from src.db.repository import (
    get_database_summary,
    get_reference_date,
    load_applications_daily,
    load_course_master,
    load_cross_check_sql_snapshot,
    load_term_common_max_date,
    load_term_source_max_dates,
    upsert_ads_daily,
    upsert_applications_daily,
    upsert_course_master,
    upsert_ga4_daily,
)
from src.db import repository as repo_mod
from src.ui.components import clear_shared_term_state
from src.ingestion import loader as loader_mod
from src.ingestion.loader import ingest_files, ingest_single_csv, run_post_import_checks

ROOT = Path(__file__).resolve().parent.parent
APP_FILE = ROOT / "app.py"


def _seed_basic_term(db_path: Path) -> None:
    upsert_course_master(
        pd.DataFrame(
            [
                {
                    "term_id": "A-2026A",
                    "course_id": "C001",
                    "course_name": "講座A",
                    "landing_page": "/course-a/",
                    "term_name": "2026 Autumn",
                    "recruitment_start": "2026-08-24",
                    "recruitment_end": "2026-08-30",
                    "course_start": "2026-09-10",
                    "target_applications": 500,
                    "ad_budget_jpy": 300000,
                }
            ]
        ),
        db_path=db_path,
    )
    upsert_ga4_daily(
        pd.DataFrame(
            [
                {
                    "date": "2026-08-24",
                    "landing_page": "/course-a/",
                    "channel_group": "Paid Search",
                    "sessions": 100,
                    "total_users": 90,
                    "new_users": 80,
                    "engaged_sessions": 60,
                    "form_start": 25,
                    "application_submit": 10,
                }
            ]
        ),
        db_path=db_path,
    )
    upsert_applications_daily(
        pd.DataFrame(
            [{"date": "2026-08-24", "course_id": "C001", "term_id": "A-2026A", "applications": 12}]
        ),
        db_path=db_path,
    )


def test_ws1_master_csv_reimport_protects_lp_and_course_id_with_actuals(tmp_path: Path):
    """実績紐づき済み募集回の landing_page をマスタ CSV 再取込で変更できないこと（GA4 消失防止）。"""
    db = tmp_path / "lp_protect.db"
    _seed_basic_term(db)

    bad_master_csv = (
        "course_id,course_name,landing_page,term_id,term_name,"
        "recruitment_start,recruitment_end,course_start,target_applications,ad_budget_jpy\n"
        "C001,講座A,/course-changed/,A-2026A,2026 Autumn,"
        "2026-08-24,2026-08-30,2026-09-10,500,300000\n"
    ).encode("utf-8")

    res = ingest_single_csv(bad_master_csv, file_name="course_master.csv", db_path=db)
    assert res.success is False
    assert any("landing_page" in e for e in res.errors)

    # DB の LP と GA4 集計結果が無傷であること
    assert load_course_master(db).iloc[0]["landing_page"] == "/course-a/"
    dash = run_dashboard_analysis(
        db_path=db,
        term_id="A-2026A",
        start_date="2026-08-24",
        end_date="2026-08-24",
        reference_date="2026-08-24",
    )
    assert dash.overall.total_sessions == 100


def test_ws1_ingest_single_csv_rolls_back_upsert_when_log_insert_fails(
    tmp_path: Path, monkeypatch
):
    """取込履歴の書き込みが失敗した場合、同一トランザクションで実績 UPSERT も ROLLBACK されること。"""
    db = tmp_path / "atomic_rollback.db"
    _seed_basic_term(db)

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated import_logs write failure")

    monkeypatch.setattr(loader_mod, "insert_import_log_in_conn", _boom)

    update_apps_csv = (
        "date,course_id,term_id,applications\n"
        "2026-08-24,C001,A-2026A,90\n"
    ).encode("utf-8")

    with pytest.raises(RuntimeError, match="simulated import_logs write failure"):
        ingest_single_csv(update_apps_csv, file_name="applications_daily.csv", db_path=db)

    # 90 に更新されておらず元の 12 のまま無傷であること
    apps_after = load_applications_daily(db)
    assert int(apps_after.iloc[0]["applications"]) == 12


def test_ws1_unknown_term_rejected_and_reference_date_isolated_from_orphan_future_dates(
    tmp_path: Path,
):
    """マスタ未登録 term_id の CSV は拒否され、万一 DB に孤立未来日が入っても基準日が汚染されないこと。"""
    db = tmp_path / "ref_date_safe.db"
    _seed_basic_term(db)
    assert get_reference_date(db) == "2026-08-24"

    # 1) マスタ未登録 term_id を含む申込 CSV は取込エラーで拒否される
    unknown_csv = (
        "date,course_id,term_id,applications\n"
        "2036-01-01,C999,UNKNOWN-2036,5\n"
    ).encode("utf-8")
    res = ingest_single_csv(unknown_csv, file_name="applications_daily.csv", db_path=db)
    assert res.success is False
    assert any("未登録の term_id" in e for e in res.errors)
    assert get_reference_date(db) == "2026-08-24"

    # 2) DB 直接挿入で未登録 term_id の 2036-01-01 が入っても、基準日と募集中判定は汚染されない
    upsert_applications_daily(
        pd.DataFrame(
            [{"date": "2036-01-01", "course_id": "C999", "term_id": "UNKNOWN-2036", "applications": 5}]
        ),
        db_path=db,
    )
    assert get_reference_date(db) == "2026-08-24"
    summary = get_database_summary(db)
    assert summary["reference_date"] == "2026-08-24"
    prog_df, _ = run_progress_analysis(db)
    assert prog_df.iloc[0]["term_state"] == "募集中"

    # 横断検証では未登録 term_id として警告検知されること
    checks = run_post_import_checks(db)
    assert any("UNKNOWN-2036" in w for w in checks.warnings)


def test_ws2_full_all_source_missing_day_detected_and_r3_out_of_period_ads_fixed(tmp_path: Path):
    """3 種実績すべてが抜けた日を M-1 横断検証と M-2 ダッシュボードの両方で検知し、R-3 期間外広告誤検知も起きないこと。"""
    db = tmp_path / "full_gap.db"
    upsert_course_master(
        pd.DataFrame(
            [
                {
                    "term_id": "T1",
                    "course_id": "C1",
                    "course_name": "講座1",
                    "landing_page": "/c1/",
                    "term_name": "2026A",
                    "recruitment_start": "2026-10-01",
                    "recruitment_end": "2026-10-03",
                    "course_start": "2026-10-15",
                    "target_applications": 100,
                    "ad_budget_jpy": 100000,
                }
            ]
        ),
        db_path=db,
    )
    # 10/01 と 10/03 のみ 3 種データあり、10/02 は 3 種すべて完全欠落
    upsert_applications_daily(
        pd.DataFrame(
            [
                {"date": "2026-10-01", "course_id": "C1", "term_id": "T1", "applications": 10},
                {"date": "2026-10-03", "course_id": "C1", "term_id": "T1", "applications": 12},
            ]
        ),
        db_path=db,
    )
    upsert_ga4_daily(
        pd.DataFrame(
            [
                {
                    "date": d,
                    "landing_page": "/c1/",
                    "channel_group": "Paid Search",
                    "sessions": 100,
                    "total_users": 90,
                    "new_users": 80,
                    "engaged_sessions": 60,
                    "form_start": 20,
                    "application_submit": 8,
                }
                for d in ("2026-10-01", "2026-10-03")
            ]
        ),
        db_path=db,
    )
    upsert_ads_daily(
        pd.DataFrame(
            [
                {
                    "date": d,
                    "platform": "Google広告",
                    "campaign_name": "T1_search",
                    "course_id": "C1",
                    "term_id": "T1",
                    "impressions": 2000,
                    "clicks": 80,
                    "cost_jpy": 12000,
                    "platform_conversions": 9,
                }
                for d in ("2026-10-01", "2026-10-03")
            ]
            + [
                # 募集期間外の Meta 誤計測行（R-3 の中抜け誤検知検証用）
                {
                    "date": "2026-10-01",
                    "platform": "Meta広告",
                    "campaign_name": "T1_meta",
                    "course_id": "C1",
                    "term_id": "T1",
                    "impressions": 1000,
                    "clicks": 40,
                    "cost_jpy": 5000,
                    "platform_conversions": 3,
                },
                {
                    "date": "2026-10-06",
                    "platform": "Meta広告",
                    "campaign_name": "T1_meta",
                    "course_id": "C1",
                    "term_id": "T1",
                    "impressions": 1000,
                    "clicks": 40,
                    "cost_jpy": 5000,
                    "platform_conversions": 3,
                },
            ]
        ),
        db_path=db,
    )

    checks = run_post_import_checks(db)
    assert ("T1", "2026-10-02") in checks.full_missing_days
    assert any("全データ（申込・GA4・広告）が欠落" in w and "2026-10-02" in w for w in checks.warnings)

    dash = run_dashboard_analysis(
        db_path=db,
        term_id="T1",
        start_date="2026-10-01",
        end_date="2026-10-03",
        reference_date="2026-10-03",
    )
    assert "2026-10-02" in dash.overall.full_data_gap_dates
    assert "2026-10-02" in dash.calendar_gap_dates

    # R-3 で期間外 Meta 行（10/06）により 10/03 が中抜け欠損扱いにならないこと
    r3 = run_term_comparison_analysis(db_path=db, term_id="T1", reference_date="2026-10-03")
    assert 3 not in r3.current.ad_missing_day_numbers


@pytest.mark.ui
def test_ws2_and_ws4_source_date_sync_notice_and_headless_service(tmp_path: Path):
    """申込だけ翌日更新された場合にデータ源別最終日の差がメタ情報・UI で明示され、ヘッドレス層が Streamlit 非依存であること。"""
    # service.py が streamlit を import していないこと（O-1〜O-3 ヘッドレス利用保証）
    service_src = (ROOT / "src" / "analytics" / "service.py").read_text(encoding="utf-8")
    assert "import streamlit" not in service_src

    db = tmp_path / "sync_notice.db"
    _seed_basic_term(db)
    # 申込だけ翌日 (2026-08-25) を追加（GA4 は 2026-08-24 まで）
    upsert_applications_daily(
        pd.DataFrame(
            [{"date": "2026-08-25", "course_id": "C001", "term_id": "A-2026A", "applications": 50}]
        ),
        db_path=db,
    )

    summary = get_database_summary(db)
    assert summary["reference_date"] == "2026-08-25"
    assert summary["source_max_dates"]["applications_daily"] == "2026-08-25"
    assert summary["source_max_dates"]["ga4_daily"] == "2026-08-24"

    meta = load_term_filter_metadata(
        db_path=db,
        course_id="C001",
        term_id="A-2026A",
        landing_page="/course-a/",
        rec_start="2026-08-24",
        eff_rec_end="2026-08-25",
    )
    assert meta["apps_max_date"] == "2026-08-25"
    assert meta["ga4_max_date"] == "2026-08-24"
    assert meta["common_max_date"] == "2026-08-24"

    # R-1 完了回ベンチマークのヘッドレス取得と結論評価が動作すること
    comp_ch, comp_ov = load_completed_funnel_benchmarks(db, reference_date="2026-08-25")
    aux = run_funnel_auxiliary_analysis(
        db_path=db,
        term_id="A-2026A",
        reference_date="2026-08-25",
        completed_channel_summaries=comp_ch,
        completed_overall_summaries=comp_ov,
    )
    assert aux["term_overall_actual_cvr"] == pytest.approx(12 / 100)

    # UI: M-2 でデータ源別最新日の差と共通最新日調整理由が案内表示されること
    at = AppTest.from_file(APP_FILE, default_timeout=25)
    at.session_state["db_path"] = str(db)
    at.run()
    assert not at.exception
    at.sidebar.radio[0].set_value("📈 チャネル別ダッシュボード").run()
    assert not at.exception
    assert any("データ源ごとの最新日に差があり" in i.value for i in at.info)


def test_ws4_no_pandas_future_warning_and_apache_license_present():
    """pace_index 全 None 時も FutureWarning が出ないこと、および Apache 2.0 LICENSE が存在すること。"""
    master = pd.DataFrame(
        [
            {
                "term_id": "PRE-2027",
                "course_id": "C099",
                "course_name": "募集前講座",
                "landing_page": "/pre/",
                "term_name": "2027",
                "recruitment_start": "2027-01-01",
                "recruitment_end": "2027-02-28",
                "course_start": "2027-03-15",
                "target_applications": 500,
                "ad_budget_jpy": 300000,
            }
        ]
    )
    empty_apps = pd.DataFrame(columns=["date", "course_id", "term_id", "applications"])
    empty_ads = pd.DataFrame(columns=["date", "course_id", "term_id", "platform", "cost_jpy"])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        prog_df, _ = compute_term_progress_table(
            master, empty_apps, empty_ads, reference_date="2026-10-31"
        )
    assert len(prog_df) == 1
    assert len(caught) == 0

    license_path = ROOT / "LICENSE"
    assert license_path.exists()
    license_txt = license_path.read_text(encoding="utf-8")
    assert "Apache License" in license_txt and "Version 2.0" in license_txt


@pytest.mark.ui
def test_codex_high_unlinked_ga4_and_out_of_period_future_do_not_crash_or_advance_ref_date(
    tmp_path: Path,
):
    """未紐づけ GA4 のみや期間外未来日では基準日が進まず、全分析画面が例外なくガイド表示すること。"""
    db = tmp_path / "unlinked_and_future.db"
    upsert_course_master(
        pd.DataFrame(
            [
                {
                    "term_id": "T-2026",
                    "course_id": "C001",
                    "course_name": "講座A",
                    "landing_page": "/course-a/",
                    "term_name": "2026秋",
                    "recruitment_start": "2026-10-01",
                    "recruitment_end": "2026-10-31",
                    "course_start": "2026-11-15",
                    "target_applications": 100,
                    "ad_budget_jpy": 100000,
                }
            ]
        ),
        db_path=db,
    )
    # 1) マスタと別 LP の GA4 のみ投入 -> has_core_data=True, reference_date=None
    upsert_ga4_daily(
        pd.DataFrame(
            [
                {
                    "date": "2026-10-10",
                    "landing_page": "/unrelated-lp/",
                    "channel_group": "Organic Search",
                    "sessions": 50,
                    "total_users": 45,
                    "new_users": 40,
                    "engaged_sessions": 30,
                    "form_start": 5,
                    "application_submit": 1,
                }
            ]
        ),
        db_path=db,
    )
    summary = get_database_summary(db)
    assert summary["has_core_data"] is True
    assert summary["reference_date"] is None

    # 起動画面（進捗一覧）および他 3 分析画面が例外にならずガイドを表示すること
    at = AppTest.from_file(APP_FILE, default_timeout=25)
    at.session_state["db_path"] = str(db)
    at.run()
    assert not at.exception
    assert any("基準日を確定できません" in w.value for w in at.warning)

    for page_label in (
        "📈 チャネル別ダッシュボード",
        "🔍 ファネル分析",
        "🔁 前回募集比較",
    ):
        at.sidebar.radio[0].set_value(page_label).run()
        assert not at.exception
        assert any("基準日を確定できません" in w.value for w in at.warning)

    # 2) 期間内実績ゼロのまま既存募集回に期間外の未来日（2036-01-01）を 1 行追加しても基準日は進まない
    upsert_applications_daily(
        pd.DataFrame(
            [{"date": "2036-01-01", "course_id": "C001", "term_id": "T-2026", "applications": 1}]
        ),
        db_path=db,
    )
    assert get_reference_date(db) is None
    summary2 = get_database_summary(db)
    assert summary2["reference_date"] is None


def test_codex_medium_single_full_gap_day_zoom_keeps_warning_and_missing_ad_cost(tmp_path: Path):
    """全ソース欠落日（2日目）だけに絞っても欠落警告が維持され、総広告費が 0 円ではなく欠損（None）になること。"""
    db = tmp_path / "single_gap_zoom.db"
    upsert_course_master(
        pd.DataFrame(
            [
                {
                    "term_id": "T-GAP",
                    "course_id": "C001",
                    "course_name": "講座G",
                    "landing_page": "/lp-g/",
                    "term_name": "2026秋",
                    "recruitment_start": "2026-10-01",
                    "recruitment_end": "2026-10-05",
                    "course_start": "2026-10-20",
                    "target_applications": 100,
                    "ad_budget_jpy": 100000,
                }
            ]
        ),
        db_path=db,
    )
    upsert_applications_daily(
        pd.DataFrame(
            [
                {"date": "2026-10-01", "course_id": "C001", "term_id": "T-GAP", "applications": 10},
                {"date": "2026-10-03", "course_id": "C001", "term_id": "T-GAP", "applications": 12},
            ]
        ),
        db_path=db,
    )
    upsert_ga4_daily(
        pd.DataFrame(
            [
                {
                    "date": d,
                    "landing_page": "/lp-g/",
                    "channel_group": "Paid Search",
                    "sessions": 100,
                    "total_users": 90,
                    "new_users": 80,
                    "engaged_sessions": 60,
                    "form_start": 20,
                    "application_submit": 10,
                }
                for d in ("2026-10-01", "2026-10-03")
            ]
        ),
        db_path=db,
    )
    upsert_ads_daily(
        pd.DataFrame(
            [
                {
                    "date": d,
                    "platform": "Google Ads",
                    "campaign_name": "cmp",
                    "course_id": "C001",
                    "term_id": "T-GAP",
                    "impressions": 1000,
                    "clicks": 100,
                    "cost_jpy": 10000,
                    "platform_conversions": 8.0,
                }
                for d in ("2026-10-01", "2026-10-03")
            ]
        ),
        db_path=db,
    )

    # 2日目（2026-10-02）単日に絞り込み
    res_day2 = run_dashboard_analysis(
        db_path=db,
        term_id="T-GAP",
        start_date="2026-10-02",
        end_date="2026-10-02",
        selected_channels=["Paid Search"],
        reference_date="2026-10-03",
    )
    assert res_day2.overall.full_data_gap_dates == ("2026-10-02",)
    assert res_day2.overall.actual_applications is None
    assert res_day2.overall.total_ad_cost_jpy is None
    assert res_day2.overall.ad_cost_missing_days == 1


def test_codex_medium_same_lp_overlap_ga4_attribution_unified_and_not_false_gap(tmp_path: Path):
    """同一 LP で期間重複する 2 募集回において、共通最新日・M-1 横断チェック・M-2 集計の GA4 帰属が一致し、
    重複除外日を『全データ欠落』と誤認しないこと。"""
    db = tmp_path / "lp_overlap.db"
    upsert_course_master(
        pd.DataFrame(
            [
                {
                    "term_id": "T1",
                    "course_id": "C001",
                    "course_name": "講座A",
                    "landing_page": "/shared/",
                    "term_name": "1期",
                    "recruitment_start": "2026-10-01",
                    "recruitment_end": "2026-10-05",
                    "course_start": "2026-10-20",
                    "target_applications": 100,
                    "ad_budget_jpy": 100000,
                },
                {
                    "term_id": "T2",
                    "course_id": "C001",
                    "course_name": "講座A",
                    "landing_page": "/shared/",
                    "term_name": "2期",
                    "recruitment_start": "2026-10-04",
                    "recruitment_end": "2026-10-10",
                    "course_start": "2026-10-25",
                    "target_applications": 100,
                    "ad_budget_jpy": 100000,
                },
            ]
        ),
        db_path=db,
    )
    # GA4 は 10/01〜10/05 すべて到着。T1 の申込は 10/01〜10/04（10/05 は申込なし）、広告は 10/01〜10/03
    upsert_ga4_daily(
        pd.DataFrame(
            [
                {
                    "date": f"2026-10-0{d}",
                    "landing_page": "/shared/",
                    "channel_group": "Paid Search",
                    "sessions": 100,
                    "total_users": 90,
                    "new_users": 80,
                    "engaged_sessions": 60,
                    "form_start": 20,
                    "application_submit": 10,
                }
                for d in range(1, 6)
            ]
        ),
        db_path=db,
    )
    upsert_applications_daily(
        pd.DataFrame(
            [
                {"date": f"2026-10-0{d}", "course_id": "C001", "term_id": "T1", "applications": 10}
                for d in range(1, 5)
            ]
        ),
        db_path=db,
    )
    upsert_ads_daily(
        pd.DataFrame(
            [
                {
                    "date": f"2026-10-0{d}",
                    "platform": "Google Ads",
                    "campaign_name": "cmp",
                    "course_id": "C001",
                    "term_id": "T1",
                    "impressions": 1000,
                    "clicks": 100,
                    "cost_jpy": 10000,
                    "platform_conversions": 8.0,
                }
                for d in range(1, 4)
            ]
        ),
        db_path=db,
    )

    # SQL の共通最新日・GA4 最新日は重複日 10/04・10/05 を除外し 10/03 を返すこと
    common_max = load_term_common_max_date(
        db, course_id="C001", term_id="T1", landing_page="/shared/",
        start_date="2026-10-01", end_date="2026-10-05",
    )
    assert common_max == "2026-10-03"
    src_max = load_term_source_max_dates(
        db, course_id="C001", term_id="T1", landing_page="/shared/",
        start_date="2026-10-01", end_date="2026-10-05",
    )
    assert src_max["ga4_max_date"] == "2026-10-03"

    # ダッシュボードは 10/04〜10/05 を重複除外とし、10/05 を「全データ欠落」と誤認しないこと
    dash = run_dashboard_analysis(
        db, term_id="T1", start_date="2026-10-01", end_date="2026-10-05",
        selected_channels=["Paid Search"], reference_date="2026-10-05",
    )
    assert dash.overall.excluded_other_term_ga4_days == 2
    assert dash.overall.full_data_gap_dates == ()
    assert dash.overall.overall_actual_cvr == pytest.approx(30 / 300)

    # M-1 横断チェックも 10/05 を全データ欠落にも広告欠損（GA4重複分）にも誤認しないこと
    checks = run_post_import_checks(db)
    assert ("T1", "2026-10-05") not in checks.full_missing_days
    assert not any(m.term_id == "T1" and m.date == "2026-10-05" for m in checks.missing_ad_days)


def test_codex_medium_cross_check_read_txn_and_funnel_pre_start_ref_date(
    tmp_path: Path, monkeypatch
):
    """横断チェックが明示的読み取りトランザクション内で実行され、ファネル補助分析が基準日後の未来実績を返さないこと。"""
    db = tmp_path / "read_txn_and_funnel.db"
    upsert_course_master(
        pd.DataFrame(
            [
                {
                    "term_id": "T-FEB",
                    "course_id": "C001",
                    "course_name": "2月講座",
                    "landing_page": "/feb/",
                    "term_name": "2026冬",
                    "recruitment_start": "2026-02-01",
                    "recruitment_end": "2026-02-28",
                    "course_start": "2026-03-10",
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
                {
                    "date": "2026-02-01",
                    "landing_page": "/feb/",
                    "channel_group": "Organic Search",
                    "sessions": 100,
                    "total_users": 90,
                    "new_users": 80,
                    "engaged_sessions": 60,
                    "form_start": 15,
                    "application_submit": 7,
                }
            ]
        ),
        db_path=db,
    )
    upsert_applications_daily(
        pd.DataFrame(
            [{"date": "2026-02-01", "course_id": "C001", "term_id": "T-FEB", "applications": 7}]
        ),
        db_path=db,
    )

    # 1) load_cross_check_sql_snapshot がトランザクション内で実行されることを検証
    orig_loader = repo_mod.load_course_master_in_conn
    in_txn_flags: list[bool] = []

    def _spy_master(conn):
        in_txn_flags.append(bool(conn.in_transaction))
        return orig_loader(conn)

    monkeypatch.setattr(repo_mod, "load_course_master_in_conn", _spy_master)
    snap = load_cross_check_sql_snapshot(db)
    assert in_txn_flags == [True]
    assert snap["reference_date"] == "2026-02-01"

    # 2) 基準日 2026-01-31（募集開始前）でヘッドレスファネル補助分析を呼んでも 2/1 の未来実績が漏れないこと
    aux = run_funnel_auxiliary_analysis(
        db_path=db, term_id="T-FEB", reference_date="2026-01-31"
    )
    assert aux["term_all_ch_daily_sessions"].empty
    assert aux["term_overall_actual_cvr"] is None


@pytest.mark.ui
def test_codex_low_exact_term_state_clear_and_missing_ga4_notice(tmp_path: Path, monkeypatch):
    """T の状態クリアが T_NEXT を消さないこと、および GA4 未登録（申込・広告同日）でも案内が表示されること。"""
    import streamlit as st

    fake_state = {
        "shared_include_out": {"T": True, "T_NEXT": True},
        "shared_channels": {"T": ["Paid Search"], "T_NEXT": ["Organic Search"]},
        "shared_date_ranges": {
            "T_False": ("2026-10-01", "2026-10-05"),
            "T_NEXT_False": ("2026-11-01", "2026-11-05"),
        },
        "date_range_T_False": ("2026-10-01", "2026-10-05"),
        "date_range_T_NEXT_False": ("2026-11-01", "2026-11-05"),
        "channels_T": ["Paid Search"],
        "channels_T_NEXT": ["Organic Search"],
        "include_out_T": True,
        "include_out_T_NEXT": True,
        "r3_compare_select_T": "PREV",
        "r3_compare_select_T_NEXT": "PREV2",
    }
    with monkeypatch.context() as m:
        m.setattr(st, "session_state", fake_state)
        clear_shared_term_state("T")

    assert "T" not in fake_state["shared_include_out"]
    assert "T" not in fake_state["shared_channels"]
    assert "T_False" not in fake_state["shared_date_ranges"]
    assert "date_range_T_False" not in fake_state
    assert "channels_T" not in fake_state
    assert "include_out_T" not in fake_state
    assert "r3_compare_select_T" not in fake_state

    # T_NEXT は一切消えていないこと
    assert fake_state["shared_include_out"]["T_NEXT"] is True
    assert fake_state["shared_channels"]["T_NEXT"] == ["Organic Search"]
    assert fake_state["shared_date_ranges"]["T_NEXT_False"] == ("2026-11-01", "2026-11-05")
    assert fake_state["date_range_T_NEXT_False"] == ("2026-11-01", "2026-11-05")
    assert fake_state["channels_T_NEXT"] == ["Organic Search"]
    assert fake_state["include_out_T_NEXT"] is True
    assert fake_state["r3_compare_select_T_NEXT"] == "PREV2"

    # GA4 未登録・申込と広告が同日のケースでサイドバー内訳とダッシュボード未着案内が出ること
    db = tmp_path / "missing_ga4_notice.db"
    upsert_course_master(
        pd.DataFrame(
            [
                {
                    "term_id": "T-NOGA4",
                    "course_id": "C001",
                    "course_name": "講座N",
                    "landing_page": "/lp-n/",
                    "term_name": "2026秋",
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
    upsert_applications_daily(
        pd.DataFrame(
            [{"date": "2026-10-05", "course_id": "C001", "term_id": "T-NOGA4", "applications": 10}]
        ),
        db_path=db,
    )
    upsert_ads_daily(
        pd.DataFrame(
            [
                {
                    "date": "2026-10-05",
                    "platform": "Google Ads",
                    "campaign_name": "cmp",
                    "course_id": "C001",
                    "term_id": "T-NOGA4",
                    "impressions": 1000,
                    "clicks": 100,
                    "cost_jpy": 10000,
                    "platform_conversions": 8.0,
                }
            ]
        ),
        db_path=db,
    )
    at = AppTest.from_file(APP_FILE, default_timeout=25)
    at.session_state["db_path"] = str(db)
    at.run()
    assert not at.exception
    assert any("GA4 `未登録`" in c.value for c in at.sidebar.caption)
    at.sidebar.radio[0].set_value("📈 チャネル別ダッシュボード").run()
    assert not at.exception
    assert any("GA4 データが未登録です" in i.value for i in at.info)
