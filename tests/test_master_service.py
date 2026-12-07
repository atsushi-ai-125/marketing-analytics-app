"""推奨要件 R-2（講座・目標管理画面およびマスタ管理ロジック）の自動テスト。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.analytics.constants import DATASET_COURSE_MASTER, DATASET_MASTER_EDIT
from src.analytics.progress import compute_term_progress_table
from src.db.repository import (
    get_reference_date,
    get_term_actual_data_summary,
    load_ads_daily_for_progress,
    load_applications_daily,
    load_course_master,
    load_ga4_daily_presence_summary,
    load_master_edit_logs,
    upsert_ads_daily,
    upsert_applications_daily,
    upsert_course_master,
    upsert_ga4_daily,
)
from src.ingestion.master_service import (
    LIFECYCLE_ACTIVE,
    LIFECYCLE_COMPLETED,
    LIFECYCLE_UPCOMING,
    build_master_overview,
    create_course_term,
    delete_course_term,
    detect_master_csv_overwrite_diffs,
    export_course_master_csv_bytes,
    normalize_and_validate_lp_path,
    suggest_next_course_id,
    suggest_next_term_defaults,
    update_course_term,
    validate_edit_term_input,
    validate_new_term_input,
)
from src.ingestion.validators import read_raw_csv, validate_csv

APP_FILE = Path(__file__).resolve().parent.parent / "app.py"


def _seed_sample_db(db_path: Path) -> None:
    """完了回（A-2026S）、募集中・実績あり（A-2026A）、募集中・実績なし（D-2026A）、募集前（E-2027S）を投入。"""
    upsert_course_master(
        pd.DataFrame(
            [
                {
                    "term_id": "A-2026S",
                    "course_id": "C001",
                    "course_name": "講座A",
                    "landing_page": "/course-a/",
                    "term_name": "2026 Spring",
                    "recruitment_start": "2026-01-15",
                    "recruitment_end": "2026-03-31",
                    "course_start": "2026-04-20",
                    "target_applications": 9000,
                    "ad_budget_jpy": 6000000,
                },
                {
                    "term_id": "A-2026A",
                    "course_id": "C001",
                    "course_name": "講座A",
                    "landing_page": "/course-a/",
                    "term_name": "2026 Autumn",
                    "recruitment_start": "2026-09-01",
                    "recruitment_end": "2026-11-30",
                    "course_start": "2026-12-15",
                    "target_applications": 10000,
                    "ad_budget_jpy": 7000000,
                },
                {
                    "term_id": "D-2026A",
                    "course_id": "C004",
                    "course_name": "講座D",
                    "landing_page": "/course-d/",
                    "term_name": "2026 Autumn",
                    "recruitment_start": "2026-10-01",
                    "recruitment_end": "2026-11-30",
                    "course_start": "2026-12-20",
                    "target_applications": 5000,
                    "ad_budget_jpy": 3000000,
                },
                {
                    "term_id": "E-2027S",
                    "course_id": "C005",
                    "course_name": "講座E",
                    "landing_page": "/course-e/",
                    "term_name": "2027 Spring",
                    "recruitment_start": "2026-11-15",
                    "recruitment_end": "2027-01-31",
                    "course_start": "2027-02-15",
                    "target_applications": 4000,
                    "ad_budget_jpy": 2000000,
                },
            ]
        ),
        db_path=db_path,
    )
    # 基準日 = 2026-10-31
    upsert_applications_daily(
        pd.DataFrame(
            [
                {"date": "2026-01-15", "course_id": "C001", "term_id": "A-2026S", "applications": 4000},
                {"date": "2026-03-31", "course_id": "C001", "term_id": "A-2026S", "applications": 5500},
                {"date": "2026-09-05", "course_id": "C001", "term_id": "A-2026A", "applications": 1200},
                {"date": "2026-10-31", "course_id": "C001", "term_id": "A-2026A", "applications": 1800},
            ]
        ),
        db_path=db_path,
    )
    upsert_ads_daily(
        pd.DataFrame(
            [
                {
                    "date": "2026-09-05",
                    "platform": "Google広告",
                    "campaign_name": "A-2026A_検索",
                    "course_id": "C001",
                    "term_id": "A-2026A",
                    "impressions": 10000,
                    "clicks": 500,
                    "cost_jpy": 120000,
                    "platform_conversions": 30,
                }
            ]
        ),
        db_path=db_path,
    )
    # D-2026A は申込・広告 0 件だが期間内 GA4 が 1 日だけ存在（LP ロック保護の対象、削除は可）
    upsert_ga4_daily(
        pd.DataFrame(
            [
                {
                    "date": "2026-10-10",
                    "landing_page": "/course-d/",
                    "channel_group": "Organic Search",
                    "sessions": 120,
                    "total_users": 100,
                    "new_users": 80,
                    "engaged_sessions": 60,
                    "form_start": 10,
                    "application_submit": 2,
                }
            ]
        ),
        db_path=db_path,
    )


def test_lp_path_validation():
    """LP パス形式検証が正常パスを通し、スラッシュ抜け・URL・空白等を拒否すること。"""
    assert normalize_and_validate_lp_path("/course-f/") == ("/course-f/", [])
    assert normalize_and_validate_lp_path(" /course_a/2027/ ") == ("/course_a/2027/", [])

    for bad in (
        "",
        "course-f",
        "/course-f",
        "course-f/",
        "https://example.com/course-f/",
        "/course f/",
        "/course//f/",
        "/course-f/?utm=1",
    ):
        _, errs = normalize_and_validate_lp_path(bad)
        assert errs, f"期待どおりエラーにならない LP: {bad}"


def test_overview_sorting_and_status_locks(tmp_path: Path):
    """一覧が募集中→募集前→終了の優先順になり、実績・終了済みロックが正しく判定されること。"""
    db = tmp_path / "overview.db"
    _seed_sample_db(db)

    master = load_course_master(db)
    actuals = get_term_actual_data_summary(db)
    ref_date = get_reference_date(db)
    assert ref_date == "2026-10-31"

    overview, status_map = build_master_overview(master, actuals, ref_date)
    # 並び順: 募集中（D-2026A 10/01, A-2026A 09/01）→ 募集前（E-2027S）→ 終了（A-2026S）
    assert overview["term_id"].tolist() == ["D-2026A", "A-2026A", "E-2027S", "A-2026S"]
    assert status_map["A-2026S"].lifecycle_status == LIFECYCLE_COMPLETED
    assert status_map["A-2026S"].is_completed is True
    assert status_map["A-2026S"].lock_course_and_lp is True
    assert status_map["A-2026S"].can_delete is False

    assert status_map["A-2026A"].lifecycle_status == LIFECYCLE_ACTIVE
    assert status_map["A-2026A"].lock_course_and_lp is True
    assert status_map["A-2026A"].can_delete is False

    # D-2026A は GA4 のみあり → LP/course_id はロックされるが申込・広告 0 件のため削除は可能
    assert status_map["D-2026A"].lifecycle_status == LIFECYCLE_ACTIVE
    assert status_map["D-2026A"].has_ga4_in_period is True
    assert status_map["D-2026A"].has_apps_or_ads is False
    assert status_map["D-2026A"].lock_course_and_lp is True
    assert status_map["D-2026A"].can_delete is True

    # E-2027S は募集前・実績完全 0 件 → ロックなし・削除可能
    assert status_map["E-2027S"].lifecycle_status == LIFECYCLE_UPCOMING
    assert status_map["E-2027S"].lock_course_and_lp is False
    assert status_map["E-2027S"].can_delete is True

    # 基準日 None（マスタのみ DB）では終了ロックにならないこと
    _, status_no_ref = build_master_overview(master, actuals, None)
    assert all(not info.is_completed for info in status_no_ref.values())


def test_suggest_next_course_and_term_defaults(tmp_path: Path):
    """新規講座ID候補および既存講座の次回募集回サジェストが期間重複なく生成されること。"""
    db = tmp_path / "suggest.db"
    _seed_sample_db(db)
    master = load_course_master(db)

    assert suggest_next_course_id(master) == "C006"

    sug = suggest_next_term_defaults(master, "C001")
    assert sug is not None
    assert sug.source_term_id == "A-2026A"
    assert sug.suggested_term_id == "A-2027S"
    assert sug.suggested_term_name == "2027 Spring"
    assert sug.suggested_target_applications == 10000
    assert sug.suggested_ad_budget_jpy == 7000000
    assert sug.suggested_recruitment_start.strftime("%Y-%m-%d") > "2026-11-30"

    # サジェスト値をそのまま新規登録バリデーションに通すと 100% 正常通過すること
    rec = {
        "course_id": sug.course_id,
        "course_name": sug.course_name,
        "landing_page": sug.landing_page,
        "term_id": sug.suggested_term_id,
        "term_name": sug.suggested_term_name,
        "recruitment_start": sug.suggested_recruitment_start.strftime("%Y-%m-%d"),
        "recruitment_end": sug.suggested_recruitment_end.strftime("%Y-%m-%d"),
        "course_start": sug.suggested_course_start.strftime("%Y-%m-%d"),
        "target_applications": sug.suggested_target_applications,
        "ad_budget_jpy": sug.suggested_ad_budget_jpy,
    }
    outcome = validate_new_term_input(rec, master, mode="existing_course")
    assert outcome.is_valid, outcome.errors


def test_create_validation_errors_and_success(tmp_path: Path):
    """新規登録での重複エラー・同一LP期間重複エラー・正常登録＆ログ記録を検証する。"""
    db = tmp_path / "create.db"
    _seed_sample_db(db)
    master = load_course_master(db)

    # 1. 同一 LP の期間重複は画面入力ではエラーとして止める
    overlap_rec = {
        "course_id": "C001",
        "course_name": "講座A",
        "landing_page": "/course-a/",
        "term_id": "A-2026W",
        "term_name": "2026 Winter",
        "recruitment_start": "2026-11-15",
        "recruitment_end": "2027-01-15",
        "course_start": "2027-02-01",
        "target_applications": 8000,
        "ad_budget_jpy": 5000000,
    }
    res_ov = create_course_term(overlap_rec, mode="existing_course", db_path=db)
    assert not res_ov.success
    assert any("重複" in e for e in res_ov.errors)

    # 2. 新規講座モードで別講座使用中の LP を指定するとエラー
    dup_lp_rec = {
        "course_id": "C006",
        "course_name": "講座F",
        "landing_page": "/course-a/",
        "term_id": "F-2027S",
        "term_name": "2027 Spring",
        "recruitment_start": "2027-03-01",
        "recruitment_end": "2027-05-01",
        "course_start": "2027-05-20",
        "target_applications": 5000,
        "ad_budget_jpy": 3000000,
    }
    res_lp = create_course_term(dup_lp_rec, mode="new_course", db_path=db)
    assert not res_lp.success
    assert any("別講座" in e for e in res_lp.errors)

    # 3. 正常な新規講座登録
    ok_rec = dict(dup_lp_rec, landing_page="/course-f/")
    res_ok = create_course_term(ok_rec, mode="new_course", db_path=db)
    assert res_ok.success
    updated_master = load_course_master(db)
    assert "F-2027S" in set(updated_master["term_id"])

    logs = load_master_edit_logs(db)
    assert len(logs) == 1
    assert logs.iloc[0]["dataset_type"] == DATASET_MASTER_EDIT
    assert int(logs.iloc[0]["warning_count"]) == 0
    assert "[新規追加] F-2027S" in str(logs.iloc[0]["file_name"])


def test_edit_guards_sync_course_name_and_progress_reflection(tmp_path: Path):
    """編集保護（終了ロック・LP/IDロック・実績はみ出し警告）、講座名一括同期、M-3即時反映を検証する。"""
    db = tmp_path / "edit.db"
    _seed_sample_db(db)

    master = load_course_master(db)
    actuals = get_term_actual_data_summary(db)
    ref_date = get_reference_date(db)
    _, status_map = build_master_overview(master, actuals, ref_date)

    # 1. 終了済み回（A-2026S）は unlock_completed=False だと編集拒否
    row_comp = master[master["term_id"] == "A-2026S"].iloc[0].to_dict()
    res_locked = update_course_term(
        "A-2026S",
        dict(row_comp, target_applications=9500),
        unlock_completed=False,
        db_path=db,
    )
    assert not res_locked.success
    assert any("ロック" in e for e in res_locked.errors)

    # ロック解除しても警告確認チェックなしでは保存不可
    res_no_ack = update_course_term(
        "A-2026S",
        dict(row_comp, target_applications=9500),
        unlock_completed=True,
        warning_acknowledged=False,
        db_path=db,
    )
    assert not res_no_ack.success
    assert any("基準カーブ" in w for w in res_no_ack.warnings)

    # 2. 実績あり回（A-2026A）は landing_page や course_id の変更を拒否
    row_active = master[master["term_id"] == "A-2026A"].iloc[0].to_dict()
    out_lp = validate_edit_term_input(
        original_row=row_active,
        updated_record=dict(row_active, landing_page="/course-a-v2/"),
        existing_master_df=master,
        status_info=status_map["A-2026A"],
    )
    assert not out_lp.is_valid
    assert any("LP パス" in e for e in out_lp.errors)

    # 3. 実績あり回の期間短縮（2026-09-05 の実績がはみ出す）→ 警告＆確認チェック必須
    out_range = validate_edit_term_input(
        original_row=row_active,
        updated_record=dict(row_active, recruitment_start="2026-09-10"),
        existing_master_df=master,
        status_info=status_map["A-2026A"],
    )
    assert out_range.is_valid
    assert out_range.requires_warning_ack is True
    assert any("期間外" in w for w in out_range.warnings)

    # 4. 目標申込数と講座名を変更 → 同一 course_id（C001）の A-2026S にも講座名が同期され、M-3 集計にも即反映
    res_ok = update_course_term(
        "A-2026A",
        dict(row_active, course_name="講座A（改定）", target_applications=12000),
        db_path=db,
    )
    assert res_ok.success
    assert res_ok.synced_other_terms == 1

    new_master = load_course_master(db)
    c001_names = set(new_master.loc[new_master["course_id"] == "C001", "course_name"])
    assert c001_names == {"講座A（改定）"}
    assert int(new_master.loc[new_master["term_id"] == "A-2026A", "target_applications"].iloc[0]) == 12000

    # M-3 進捗テーブルへ即反映されていること
    prog_df, _ = compute_term_progress_table(
        master_df=new_master,
        apps_df=load_applications_daily(db),
        ads_df=load_ads_daily_for_progress(db),
        reference_date=ref_date,
        ga4_df=load_ga4_daily_presence_summary(db),
    )
    row_m3 = prog_df[prog_df["term_id"] == "A-2026A"].iloc[0]
    assert int(row_m3["target_applications"]) == 12000
    assert str(row_m3["course_name"]) == "講座A（改定）"


def test_delete_protection_and_allowed_delete(tmp_path: Path):
    """実績あり・終了済み回は削除ブロックされ、未終了かつ申込・広告 0 件の回のみ削除できること。"""
    db = tmp_path / "delete.db"
    _seed_sample_db(db)

    # 終了済み（A-2026S）・実績あり（A-2026A）は削除不可
    assert not delete_course_term("A-2026S", db_path=db).success
    assert not delete_course_term("A-2026A", db_path=db).success

    # 募集前・実績 0 件（E-2027S）は削除成功
    res_del = delete_course_term("E-2027S", db_path=db)
    assert res_del.success
    assert "E-2027S" not in set(load_course_master(db)["term_id"])

    logs = load_master_edit_logs(db)
    assert any("[削除] E-2027S" in str(fn) for fn in logs["file_name"])


def test_csv_export_roundtrip_and_overwrite_diff_detection(tmp_path: Path):
    """CSV 出力が M-1 検証を無警告通過し、UI 編集後の古い CSV 再取込差分を検知できること。"""
    db = tmp_path / "csv_sync.db"
    _seed_sample_db(db)

    # 編集前の CSV をエクスポート（古い CSV の再現）
    old_csv_bytes = export_course_master_csv_bytes(load_course_master(db))
    val = validate_csv(old_csv_bytes, file_name="course_master.csv", dataset_type=DATASET_COURSE_MASTER)
    assert val.is_valid
    assert not val.errors
    assert not val.warnings

    # 画面操作で A-2026A の目標値を 10,000 → 12,500 へ変更
    master = load_course_master(db)
    row_a = master[master["term_id"] == "A-2026A"].iloc[0].to_dict()
    assert update_course_term("A-2026A", dict(row_a, target_applications=12500), db_path=db).success

    # 古い CSV を取り込もうとした際に上書き差分（12,500 件 → 10,000 件）を事前検知できること
    raw_old = read_raw_csv(old_csv_bytes)
    ov_diffs = detect_master_csv_overwrite_diffs(raw_old, load_course_master(db))
    assert len(ov_diffs) == 1
    assert ov_diffs[0].term_id == "A-2026A"
    assert len(ov_diffs[0].changed_fields) == 1
    assert ov_diffs[0].changed_fields[0].field_key == "target_applications"
    assert ov_diffs[0].changed_fields[0].before_display == "12,500 件"
    assert ov_diffs[0].changed_fields[0].after_display == "10,000 件"


@pytest.mark.ui
def test_ui_master_page_sidebar_groups_edit_and_create(tmp_path: Path):
    """AppTest でサイドバー 2 グループ遷移・目標値編集・新規講座登録が例外なく動作すること。"""
    db = tmp_path / "ui_r2.db"
    _seed_sample_db(db)

    at = AppTest.from_file(APP_FILE, default_timeout=20)
    at.session_state["db_path"] = str(db)
    at.run()
    assert not at.exception
    assert any("目標進捗" in t.value for t in at.title)

    # サイドバーの管理グループから「⚙️ 講座・目標管理」へ遷移
    at.sidebar.radio(key="sidebar_nav_manage").set_value("⚙️ 講座・目標管理").run()
    assert not at.exception
    assert any("講座・目標管理" in t.value for t in at.title)

    # D-2026A（先頭・募集中）の目標申込数を 5,000 → 6,500 へ編集して保存
    at.number_input(key="edit_D-2026A_0_target_apps").set_value(6500).run()
    assert not at.exception
    at.button(key="edit_D-2026A_0_save_btn").click().run()
    assert not at.exception
    assert any("保存しました" in s.value for s in at.success)

    # DB に保存され、新規追加モードへ切り替えて新しい講座を登録できること
    master_after_edit = load_course_master(db)
    assert int(
        master_after_edit.loc[master_after_edit["term_id"] == "D-2026A", "target_applications"].iloc[0]
    ) == 6500

    at.radio(key="master_mode_radio").set_value("➕ 新しい講座・募集回を追加").run()
    assert not at.exception
    at.radio(key="master_add_submode_radio").set_value("新しい講座を初回登録").run()
    assert not at.exception

    # form_rev は 1 回保存したので 1
    at.text_input(key="add_new_1_course_name").set_value("講座F").run()
    at.text_input(key="add_new_1_landing_page").set_value("/course-f/").run()
    at.text_input(key="add_new_1_term_id").set_value("F-2027S").run()
    at.text_input(key="add_new_1_term_name").set_value("2027 Spring").run()
    at.button(key="add_new_1_create_btn").click().run()
    assert not at.exception
    assert any("F-2027S" in s.value for s in at.success)
    assert "F-2027S" in set(load_course_master(db)["term_id"])

    # 分析グループへ戻って目標進捗一覧が例外なく描画されること
    at.sidebar.radio(key="sidebar_nav_radio").set_value("📊 目標進捗一覧").run()
    assert not at.exception
    assert any("目標進捗" in t.value for t in at.title)


def test_codex_regression_optimistic_lock_and_warning_reack(tmp_path: Path):
    """楽観ロックによる先行変更保護と、警告内容変化時の再確認強制を検証する。"""
    from src.ui.page_master import _build_warning_ack_signature

    db = tmp_path / "opt_lock.db"
    _seed_sample_db(db)

    master = load_course_master(db)
    row_snapshot = master[master["term_id"] == "A-2026A"].iloc[0].to_dict()

    # 別セッションが先に広告予算を 7,000,000 → 8,000,000 へ更新
    res_other = update_course_term(
        "A-2026A",
        dict(row_snapshot, ad_budget_jpy=8000000),
        expected_original=row_snapshot,
        db_path=db,
    )
    assert res_other.success

    # 古いフォーム（予算 7,000,000 のまま目標だけ 11,000 に変更）で保存 → 競合拒否され予算が守られる
    res_stale = update_course_term(
        "A-2026A",
        dict(row_snapshot, target_applications=11000),
        expected_original=row_snapshot,
        db_path=db,
    )
    assert not res_stale.success
    assert res_stale.conflict is True
    assert any("先に更新されています" in e for e in res_stale.errors)

    latest = load_course_master(db)
    latest_row = latest[latest["term_id"] == "A-2026A"].iloc[0]
    assert int(latest_row["ad_budget_jpy"]) == 8000000
    assert int(latest_row["target_applications"]) == 10000

    # 警告確認チェックの署名ハッシュは期間をさらに動かすと変化し、未確認の新警告も拒否されること
    actuals = get_term_actual_data_summary(db)
    ref_date = get_reference_date(db)
    _, status_map = build_master_overview(latest, actuals, ref_date)
    latest_dict = latest_row.to_dict()

    out1 = validate_edit_term_input(
        latest_dict,
        dict(latest_dict, recruitment_start="2026-09-10"),
        latest,
        status_map["A-2026A"],
    )
    out2 = validate_edit_term_input(
        latest_dict,
        dict(latest_dict, recruitment_start="2026-09-20"),
        latest,
        status_map["A-2026A"],
    )
    assert _build_warning_ack_signature(out1.diffs, out1.warnings) != _build_warning_ack_signature(
        out2.diffs, out2.warnings
    )

    res_unseen_warn = update_course_term(
        "A-2026A",
        dict(latest_dict, recruitment_start="2026-09-20"),
        warning_acknowledged=True,
        expected_original=latest_dict,
        expected_warnings=out1.warnings,
        db_path=db,
    )
    assert not res_unseen_warn.success
    assert res_unseen_warn.conflict is True


def test_codex_regression_atomic_log_rollback_and_delete_direct_term_guard(
    tmp_path: Path, monkeypatch
):
    """履歴書込失敗時の原子的ロールバック、残存実績行での削除保護、CSV経由course_id変更拒否を検証する。"""
    import pytest
    import src.ingestion.master_service as ms
    from src.ingestion.loader import ingest_single_csv

    db = tmp_path / "atomic_guard.db"
    _seed_sample_db(db)

    # 1. 履歴書込が失敗した場合、UPDATE / DELETE がロールバックされ DB に部分反映されないこと
    def _boom(*args, **kwargs):
        raise RuntimeError("simulated log write failure")

    monkeypatch.setattr(ms, "insert_import_log_in_conn", _boom)
    master = load_course_master(db)
    row_d = master[master["term_id"] == "D-2026A"].iloc[0].to_dict()

    with pytest.raises(RuntimeError, match="simulated log write failure"):
        ms.update_course_term("D-2026A", dict(row_d, target_applications=7777), db_path=db)
    assert int(
        load_course_master(db).loc[lambda df: df["term_id"] == "D-2026A", "target_applications"].iloc[0]
    ) == 5000

    with pytest.raises(RuntimeError, match="simulated log write failure"):
        ms.delete_course_term("E-2027S", db_path=db)
    assert "E-2027S" in set(load_course_master(db)["term_id"])
    monkeypatch.undo()

    # 2. CSV 経由で実績あり回（A-2026A）の course_id を別 ID へ変えようとすると拒否されること
    bad_master_csv = (
        "course_id,course_name,landing_page,term_id,term_name,recruitment_start,recruitment_end,course_start,target_applications,ad_budget_jpy\n"
        "C999,講座A,/course-a/,A-2026A,2026 Autumn,2026-09-01,2026-11-30,2026-12-15,10000,7000000\n"
    ).encode("utf-8")
    imp_res = ingest_single_csv(bad_master_csv, file_name="course_master.csv", db_path=db)
    assert imp_res.success is False
    assert any("course_id を変更" in e for e in imp_res.errors)

    # 3. 仮に DB に course_id 不一致の申込行が直接残存していても、term_id 単位で削除ブロックされること
    upsert_applications_daily(
        pd.DataFrame(
            [{"date": "2026-11-20", "course_id": "C999_OLD", "term_id": "E-2027S", "applications": 5}]
        ),
        db_path=db,
    )
    del_res = delete_course_term("E-2027S", db_path=db)
    assert del_res.success is False
    assert any("残存" in e for e in del_res.errors)
    assert "E-2027S" in set(load_course_master(db)["term_id"])


def test_codex_regression_legacy_csv_edit_selective_name_sync_and_none_dates(tmp_path: Path):
    """CSV由来レガシー（末尾/なしLP・重複期間・講座名不揃い）の目標編集、日付None安全変換、一覧署名を検証する。"""
    from src.ui.page_master import _build_overview_signature, _format_date_input

    db = tmp_path / "legacy.db"
    # 末尾スラッシュなし LP、同一 LP 期間重複、同一 course_id 内で講座名が不揃いな既存 DB を再現
    upsert_course_master(
        pd.DataFrame(
            [
                {
                    "term_id": "L-2026S",
                    "course_id": "C010",
                    "course_name": "旧講座L",
                    "landing_page": "/legacy-l",
                    "term_name": "2026 Spring",
                    "recruitment_start": "2026-01-01",
                    "recruitment_end": "2026-04-10",
                    "course_start": "2026-04-20",
                    "target_applications": 1000,
                    "ad_budget_jpy": 500000,
                },
                {
                    "term_id": "L-2026A",
                    "course_id": "C010",
                    "course_name": "新講座L",
                    "landing_page": "/legacy-l",
                    "term_name": "2026 Autumn",
                    "recruitment_start": "2026-04-01",
                    "recruitment_end": "2026-12-31",
                    "course_start": "2027-01-15",
                    "target_applications": 2000,
                    "ad_budget_jpy": 800000,
                },
            ]
        ),
        db_path=db,
    )
    upsert_applications_daily(
        pd.DataFrame(
            [{"date": "2026-05-01", "course_id": "C010", "term_id": "L-2026A", "applications": 50}]
        ),
        db_path=db,
    )

    master = load_course_master(db)
    row_a = master[master["term_id"] == "L-2026A"].iloc[0].to_dict()

    # LP や期間を変えていない目標申込数だけの編集はエラーにならず成功し、別回の「旧講座L」も勝手に上書きされない
    res = update_course_term(
        "L-2026A",
        dict(row_a, target_applications=2500),
        expected_original=row_a,
        db_path=db,
    )
    assert res.success, res.errors
    assert res.synced_other_terms == 0

    after = load_course_master(db)
    assert int(after.loc[after["term_id"] == "L-2026A", "target_applications"].iloc[0]) == 2500
    assert str(after.loc[after["term_id"] == "L-2026S", "course_name"].iloc[0]) == "旧講座L"

    # 日付空欄（None）はクラッシュせず空文字になり必須エラーとして検証で止まること
    assert _format_date_input(None) == ""
    out_empty_date = validate_new_term_input(
        dict(row_a, term_id="L-2027S", landing_page="/legacy-l/", recruitment_start=_format_date_input(None)),
        after,
        mode="new_course",
    )
    assert not out_empty_date.is_valid
    assert any("recruitment_start" in e for e in out_empty_date.errors)

    # 一覧署名は行構成が変わると別キーになり、旧選択位置による IndexError を防げること
    sig1 = _build_overview_signature(after)
    sig2 = _build_overview_signature(after.iloc[:1])
    assert sig1 != sig2

