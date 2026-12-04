"""データ取り込み・検証・正規化・冪等性・欠損検知（M-1）の自動テスト。"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from src.analytics.constants import (
    DATASET_ADS_DAILY,
    DATASET_APPLICATIONS_DAILY,
    DATASET_COURSE_MASTER,
    DATASET_CROSS_CHECK,
    DATASET_GA4_DAILY,
)
from src.db.repository import (
    get_database_summary,
    load_ads_daily,
    load_applications_daily,
    load_course_master,
    load_ga4_daily,
    load_import_logs,
    upsert_applications_daily,
)
from src.ingestion.loader import ingest_files, ingest_single_csv, run_post_import_checks


SAMPLE_MASTER = (
    "course_id,course_name,landing_page,term_id,term_name,"
    "recruitment_start,recruitment_end,course_start,target_applications,ad_budget_jpy\n"
    "C001,講座A,/course-a/,A-2026A,2026 Autumn,2026-08-24,2026-08-26,2026-09-10,1000,500000\n"
)

SAMPLE_GA4 = (
    "date,landingPage,sessionDefaultChannelGroup,sessions,totalUsers,newUsers,"
    "engagedSessions,keyEvents_form_start,keyEvents_application_submit\n"
    "20260824,/course-a/,Paid Search,100,90,70,60,25,10\n"
    "20260825,/course-a/,Paid Search,120,100,80,70,30,12\n"
    "20260826,/course-a/,Organic Search,200,180,140,120,40,8\n"
)

# 2026-08-25 が欠損している広告データ（プラットフォーム CV=0 の行も含む）
SAMPLE_ADS = (
    "date,platform,campaign_name,course_id,term_id,impressions,clicks,cost_jpy,platform_conversions\n"
    "2026-08-24,Google広告,A-2026A_検索,C001,A-2026A,5000,110,10000,11\n"
    "2026-08-24,Meta広告,A-2026A_SNS,C001,A-2026A,4000,50,5000,0\n"
    "2026-08-24,X広告,A-2026A_SNS,C001,A-2026A,3000,40,4000,2\n"
    "2026-08-26,Google広告,A-2026A_検索,C001,A-2026A,5500,120,12000,12\n"
)

SAMPLE_APPS = (
    "date,course_id,term_id,applications\n"
    "2026-08-24,C001,A-2026A,12\n"
    "2026-08-25,C001,A-2026A,14\n"
    "2026-08-26,C001,A-2026A,10\n"
)


def test_ingest_batch_auto_orders_master_normalizes_dates_and_detects_missing_ad_day(tmp_path: Path):
    db = tmp_path / "test.db"
    # あえて course_master を最後に渡しても自動で先頭処理されること
    files = [
        ("ga4_daily.csv", SAMPLE_GA4.encode("utf-8")),
        ("ads_daily.csv", SAMPLE_ADS.encode("utf-8")),
        ("applications_daily.csv", SAMPLE_APPS.encode("utf-8")),
        ("course_master.csv", SAMPLE_MASTER.encode("utf-8")),
    ]
    report = ingest_files(files, db_path=db)

    assert report.all_succeeded is True
    assert report.file_results[0].dataset_type == DATASET_COURSE_MASTER

    # GA4 日付が YYYYMMDD -> YYYY-MM-DD に正規化されていること
    ga4_df = load_ga4_daily(db)
    assert list(ga4_df["date"]) == ["2026-08-24", "2026-08-25", "2026-08-26"]

    # Meta広告と X広告は同一 campaign_name (A-2026A_SNS) でも platform 含めた PK で両方保存されること
    ads_df = load_ads_daily(db)
    assert len(ads_df) == 4
    assert set(ads_df.loc[ads_df["date"] == "2026-08-24", "platform"]) == {
        "Google広告",
        "Meta広告",
        "X広告",
    }

    # 2026-08-25 の広告欠損日が 0 補完されず警告検知されること
    assert any(
        m.term_id == "A-2026A" and m.date == "2026-08-25" and m.scope == "全広告媒体"
        for m in report.cross_checks.missing_ad_days
    )
    assert any("2026-08-25" in w for w in report.cross_checks.warnings)
    assert len(ads_df[ads_df["date"] == "2026-08-25"]) == 0


def test_reimport_is_idempotent_no_double_counting(tmp_path: Path):
    db = tmp_path / "idempotent.db"
    files = [
        ("course_master.csv", SAMPLE_MASTER.encode("utf-8")),
        ("ga4_daily.csv", SAMPLE_GA4.encode("utf-8")),
        ("ads_daily.csv", SAMPLE_ADS.encode("utf-8")),
        ("applications_daily.csv", SAMPLE_APPS.encode("utf-8")),
    ]
    first = ingest_files(files, db_path=db)
    second = ingest_files(files, db_path=db)

    assert first.all_succeeded and second.all_succeeded
    assert all(r.stats is not None and r.stats.inserted_rows > 0 and r.stats.updated_rows == 0 for r in first.file_results)
    assert all(r.stats is not None and r.stats.inserted_rows == 0 and r.stats.updated_rows > 0 for r in second.file_results)

    assert len(load_course_master(db)) == 1
    assert len(load_ga4_daily(db)) == 3
    assert len(load_ads_daily(db)) == 4
    assert len(load_applications_daily(db)) == 3
    assert int(load_applications_daily(db)["applications"].sum()) == 36
    # 各回 4 ファイル + 横断検証警告 1 件 = 計 10 件の履歴が記録されること
    logs = load_import_logs(db)
    assert len(logs) == 10
    assert (logs["dataset_type"] == DATASET_CROSS_CHECK).sum() == 2


def test_validation_rejects_missing_column_null_negative_invalid_date_and_duplicates(tmp_path: Path):
    db = tmp_path / "invalid.db"

    # 必須列不足
    bad_cols = "date,course_id,term_id\n2026-08-24,C001,A-2026A\n".encode("utf-8")
    r1 = ingest_single_csv(bad_cols, file_name="applications_daily.csv", db_path=db)
    assert r1.success is False
    assert any("必須列" in e for e in r1.errors)

    # 欠損セル（自動補完せず拒否）
    bad_null = "date,course_id,term_id,applications\n2026-08-24,C001,A-2026A,\n".encode("utf-8")
    r2 = ingest_single_csv(bad_null, file_name="applications_daily.csv", db_path=db)
    assert r2.success is False
    assert any("欠損" in e for e in r2.errors)

    # 負数
    bad_neg = "date,course_id,term_id,applications\n2026-08-24,C001,A-2026A,-5\n".encode("utf-8")
    r3 = ingest_single_csv(bad_neg, file_name="applications_daily.csv", db_path=db)
    assert r3.success is False
    assert any("不正な数値" in e for e in r3.errors)

    # 存在しない日付 (GA4)
    bad_date = (
        "date,landingPage,sessionDefaultChannelGroup,sessions,totalUsers,newUsers,"
        "engagedSessions,keyEvents_form_start,keyEvents_application_submit\n"
        "20260230,/course-a/,Direct,10,9,8,7,2,1\n"
    ).encode("utf-8")
    r4 = ingest_single_csv(bad_date, file_name="ga4_daily.csv", db_path=db)
    assert r4.success is False
    assert any("不正な日付" in e for e in r4.errors)

    # ファイル内主キー重複
    dup_apps = (
        "date,course_id,term_id,applications\n"
        "2026-08-24,C001,A-2026A,10\n"
        "2026-08-24,C001,A-2026A,12\n"
    ).encode("utf-8")
    r5 = ingest_single_csv(dup_apps, file_name="applications_daily.csv", db_path=db)
    assert r5.success is False
    assert any("重複" in e for e in r5.errors)

    # 不正データはいずれも DB に書き込まれていないこと
    assert load_applications_daily(db).empty
    assert load_ga4_daily(db).empty


def test_real_dummy_zip_ingestion_if_present(tmp_path: Path):
    """ローカル private/data/ に配布ダミーデータがある場合、全 4 CSV の完全整合を検証する。"""
    zip_candidates = list(Path("private/data").glob("*.zip"))
    if not zip_candidates:
        pytest.skip("private/data にダミーデータ ZIP が無いためスキップ")

    db = tmp_path / "dummy.db"
    files: list[tuple[str, bytes]] = []
    with zipfile.ZipFile(zip_candidates[0]) as zf:
        for name in zf.namelist():
            if name.endswith(".csv"):
                files.append((Path(name).name, zf.read(name)))

    report = ingest_files(files, db_path=db)
    assert report.all_succeeded is True

    summary = get_database_summary(db)
    assert summary["reference_date"] == "2026-10-31"
    assert summary["tables"][DATASET_COURSE_MASTER]["rows"] == 7
    assert summary["tables"][DATASET_GA4_DAILY]["rows"] == 11656
    assert summary["tables"][DATASET_ADS_DAILY]["rows"] == 1407
    assert summary["tables"][DATASET_APPLICATIONS_DAILY]["rows"] == 472

    # 配布データ内の既知欠損日 2026-08-25 (A-2026A, B-2026A, C-2026) を漏れなく検知すること
    missing_pairs = {(m.term_id, m.date) for m in report.cross_checks.missing_ad_days}
    assert missing_pairs == {
        ("A-2026A", "2026-08-25"),
        ("B-2026A", "2026-08-25"),
        ("C-2026", "2026-08-25"),
    }


def test_validation_rejects_width_mismatch_duplicate_headers_and_int64_overflow(tmp_path: Path):
    """列数不一致・空白除去後重複ヘッダー・SQLite int64 上限超をファイル単体エラーとして拒否すること。"""
    db = tmp_path / "robust_csv.db"

    # 列数不一致（データ行に余分な先頭列があり、暗黙の Index 変換を誘発するケース）
    bad_width = (
        "date,course_id,term_id,applications\n"
        "EXTRA,2026-08-24,C001,A-2026A,12\n"
    ).encode("utf-8")
    r_w = ingest_single_csv(bad_width, file_name="applications_daily.csv", db_path=db)
    assert r_w.success is False
    assert any("列数" in e for e in r_w.errors)

    # 空白除去後に重複するヘッダー（一括取込で他ファイルまで中断させないことも確認）
    dup_header = (
        "date,course_id,term_id, term_id ,applications\n"
        "2026-08-24,C001,A-2026A,A-2026A,12\n"
    ).encode("utf-8")
    batch = ingest_files(
        [
            ("bad_apps.csv", dup_header),
            ("course_master.csv", SAMPLE_MASTER.encode("utf-8")),
        ],
        db_path=db,
    )
    assert batch.all_succeeded is False
    master_res = [r for r in batch.file_results if r.file_name == "course_master.csv"][0]
    bad_res = [r for r in batch.file_results if r.file_name == "bad_apps.csv"][0]
    assert master_res.success is True
    assert bad_res.success is False
    assert any("重複する列名" in e for e in bad_res.errors)

    # SQLite 符号付き 64bit 整数上限超
    overflow_csv = (
        "date,course_id,term_id,applications\n"
        "2026-08-24,C001,A-2026A,9223372036854775808\n"
    ).encode("utf-8")
    r_ov = ingest_single_csv(overflow_csv, file_name="applications_daily.csv", db_path=db)
    assert r_ov.success is False
    assert any("不正な数値" in e for e in r_ov.errors)
    assert load_applications_daily(db).empty


def test_course_term_pair_mismatch_rejected_and_failed_import_does_not_advance_last_updated(tmp_path: Path):
    """マスタと (course_id, term_id) 不一致の実績を拒否し、失敗取込で最終更新日時を進めないこと。"""
    import pandas as pd

    db = tmp_path / "pair_check.db"
    # マスタ登録前は最終更新日時が None
    assert get_database_summary(db)["last_imported_at"] is None

    # 失敗のみでは最終更新日時が None のまま
    bad_csv = "date,course_id,term_id,applications\n2026-08-24,C001,A-2026A,-1\n".encode("utf-8")
    r_fail = ingest_single_csv(bad_csv, file_name="applications_daily.csv", db_path=db)
    assert r_fail.success is False
    assert get_database_summary(db)["last_imported_at"] is None

    # マスタ登録後に誤った course_id (C999) で申込 CSV を投入 -> エラー拒否
    ingest_single_csv(SAMPLE_MASTER.encode("utf-8"), file_name="course_master.csv", db_path=db)
    last_ok_at = get_database_summary(db)["last_imported_at"]
    assert last_ok_at is not None

    wrong_course_apps = (
        "date,course_id,term_id,applications\n"
        "2026-08-24,C999,A-2026A,12\n"
    ).encode("utf-8")
    r_mis = ingest_single_csv(wrong_course_apps, file_name="applications_daily.csv", db_path=db)
    assert r_mis.success is False
    assert any("course_id, term_id" in e for e in r_mis.errors)
    assert load_applications_daily(db).empty
    assert get_database_summary(db)["last_imported_at"] == last_ok_at

    # 直接 DB に不整合行が入った場合も横断検証で警告されること
    upsert_applications_daily(
        pd.DataFrame([{"date": "2026-08-24", "course_id": "C999", "term_id": "A-2026A", "applications": 99}]),
        db_path=db,
    )
    checks = run_post_import_checks(db)
    assert any("course_id と一致しない" in w for w in checks.warnings)


def test_cross_check_detects_completely_missing_ads_when_paid_ga4_exists_and_inner_platform_gap(tmp_path: Path):
    """広告全体未登録（GA4有料流入あり）および媒体中抜け欠損を検知すること。"""
    db1 = tmp_path / "no_ads.db"
    rep1 = ingest_files(
        [
            ("course_master.csv", SAMPLE_MASTER.encode("utf-8")),
            ("ga4_daily.csv", SAMPLE_GA4.encode("utf-8")),
            ("applications_daily.csv", SAMPLE_APPS.encode("utf-8")),
        ],
        db_path=db1,
    )
    assert rep1.all_succeeded is True
    assert any("広告実績データが未登録" in w for w in rep1.cross_checks.warnings)
    assert any(m.scope == "全広告媒体（未登録）" for m in rep1.cross_checks.missing_ad_days)

    # 媒体中抜け（X広告が 8/24 と 8/26 にあるのに 8/25 だけ欠落）
    db2 = tmp_path / "inner_gap.db"
    ads_inner_gap = (
        "date,platform,campaign_name,course_id,term_id,impressions,clicks,cost_jpy,platform_conversions\n"
        "2026-08-24,Meta広告,A-2026A_SNS,C001,A-2026A,4000,50,5000,2\n"
        "2026-08-24,X広告,A-2026A_SNS,C001,A-2026A,3000,40,4000,2\n"
        "2026-08-25,Meta広告,A-2026A_SNS,C001,A-2026A,4000,50,5000,2\n"
        "2026-08-26,Meta広告,A-2026A_SNS,C001,A-2026A,4000,50,5000,2\n"
        "2026-08-26,X広告,A-2026A_SNS,C001,A-2026A,3000,40,4000,2\n"
    ).encode("utf-8")
    rep2 = ingest_files(
        [
            ("course_master.csv", SAMPLE_MASTER.encode("utf-8")),
            ("ga4_daily.csv", SAMPLE_GA4.encode("utf-8")),
            ("ads_daily.csv", ads_inner_gap),
            ("applications_daily.csv", SAMPLE_APPS.encode("utf-8")),
        ],
        db_path=db2,
    )
    assert any(
        m.date == "2026-08-25" and "X広告" in m.scope for m in rep2.cross_checks.missing_ad_days
    )
