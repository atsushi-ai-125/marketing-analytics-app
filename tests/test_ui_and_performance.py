"""Streamlit UI（3 画面の遷移・描画）および 5 万行データ耐性（M-5）の自動テスト。"""

from __future__ import annotations

import time
import zipfile
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.analytics.channel_metrics import analyze_term_dashboard
from src.analytics.constants import ALL_KNOWN_CHANNELS
from src.analytics.progress import compute_term_progress_table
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
from src.ingestion.loader import ingest_files


APP_FILE = Path(__file__).resolve().parent.parent / "app.py"


@pytest.mark.ui
def test_ui_empty_db_renders_onboarding_and_navigates_to_import(tmp_path: Path):
    """空の DB 状態で起動してもエラーにならず、画面 3（データ取り込み）へ誘導できること。"""
    db = tmp_path / "empty.db"
    at = AppTest.from_file(APP_FILE, default_timeout=20)
    at.session_state["db_path"] = str(db)
    at.run()

    assert not at.exception
    assert any("まだデータが取り込まれていません" in m.value for m in at.info)

    # 案内ボタンをクリックするとデータ取り込み画面へ遷移すること
    at.button[0].click().run()
    assert not at.exception
    assert any("データ取り込み" in t.value for t in at.title)


@pytest.mark.ui
def test_ui_all_three_pages_with_synthetic_data_always_runs(tmp_path: Path):
    """Git 管理外 ZIP が無いクリーン環境でも、3 画面の遷移・欠損日描画・線形フォールバック・空期間を常時検証する（#12, #15, #21）。"""
    # 1. 完了回が 0 件の DB で画面 1 が「線形ペース基準（暫定）」を表示すること（#12）
    db_lin = tmp_path / "ui_linear.db"
    upsert_course_master(
        pd.DataFrame(
            [
                {
                    "term_id": "LIN-2026A",
                    "course_id": "C010",
                    "course_name": "新規線形講座",
                    "landing_page": "/lin/",
                    "term_name": "2026A",
                    "recruitment_start": "2026-10-01",
                    "recruitment_end": "2026-10-10",
                    "course_start": "2026-10-20",
                    "target_applications": 100,
                    "ad_budget_jpy": 100000,
                }
            ]
        ),
        db_path=db_lin,
    )
    upsert_applications_daily(
        pd.DataFrame(
            [
                {"date": f"2026-10-0{d}", "course_id": "C010", "term_id": "LIN-2026A", "applications": 8}
                for d in range(1, 6)
            ]
        ),
        db_path=db_lin,
    )
    at_lin = AppTest.from_file(APP_FILE, default_timeout=20)
    at_lin.session_state["db_path"] = str(db_lin)
    at_lin.run()
    assert not at_lin.exception
    assert any("線形ペース基準（暫定）" in i.value for i in at_lin.info)

    # 2. 完了回 + 募集中回（同一 LP 共有・広告欠損日あり）+ 遅れ回で全 3 画面を通し検証
    db = tmp_path / "ui_synth.db"
    upsert_course_master(
        pd.DataFrame(
            [
                {
                    "term_id": "A-2026S",
                    "course_id": "C001",
                    "course_name": "講座A",
                    "landing_page": "/course-a/",
                    "term_name": "2026 Spring",
                    "recruitment_start": "2026-03-01",
                    "recruitment_end": "2026-03-04",
                    "course_start": "2026-03-20",
                    "target_applications": 100,
                    "ad_budget_jpy": 200000,
                },
                {
                    "term_id": "A-2026A",
                    "course_id": "C001",
                    "course_name": "講座A",
                    "landing_page": "/course-a/",
                    "term_name": "2026 Autumn",
                    "recruitment_start": "2026-08-24",
                    "recruitment_end": "2026-08-30",
                    "course_start": "2026-09-10",
                    "target_applications": 100,
                    "ad_budget_jpy": 200000,
                },
                {
                    "term_id": "D-2026A",
                    "course_id": "C004",
                    "course_name": "講座D",
                    "landing_page": "/course-d/",
                    "term_name": "2026 Autumn",
                    "recruitment_start": "2026-08-24",
                    "recruitment_end": "2026-08-30",
                    "course_start": "2026-09-10",
                    "target_applications": 100,
                    "ad_budget_jpy": 200000,
                },
            ]
        ),
        db_path=db,
    )
    upsert_applications_daily(
        pd.DataFrame(
            [
                {"date": "2026-03-01", "course_id": "C001", "term_id": "A-2026S", "applications": 30},
                {"date": "2026-03-02", "course_id": "C001", "term_id": "A-2026S", "applications": 20},
                {"date": "2026-03-03", "course_id": "C001", "term_id": "A-2026S", "applications": 20},
                {"date": "2026-03-04", "course_id": "C001", "term_id": "A-2026S", "applications": 30},
                {"date": "2026-08-24", "course_id": "C001", "term_id": "A-2026A", "applications": 20},
                {"date": "2026-08-25", "course_id": "C001", "term_id": "A-2026A", "applications": 20},
                {"date": "2026-08-26", "course_id": "C001", "term_id": "A-2026A", "applications": 20},
                {"date": "2026-08-24", "course_id": "C004", "term_id": "D-2026A", "applications": 3},
                {"date": "2026-08-25", "course_id": "C004", "term_id": "D-2026A", "applications": 3},
                {"date": "2026-08-26", "course_id": "C004", "term_id": "D-2026A", "applications": 3},
            ]
        ),
        db_path=db,
    )
    upsert_ga4_daily(
        pd.DataFrame(
            [
                {"date": "2026-03-02", "landing_page": "/course-a/", "channel_group": "Organic Search", "sessions": 500, "total_users": 400, "new_users": 300, "engaged_sessions": 250, "form_start": 50, "application_submit": 20},
                {"date": "2026-08-23", "landing_page": "/course-a/", "channel_group": "Organic Search", "sessions": 80, "total_users": 70, "new_users": 60, "engaged_sessions": 40, "form_start": 0, "application_submit": 0},
                {"date": "2026-08-24", "landing_page": "/course-a/", "channel_group": "Paid Search", "sessions": 120, "total_users": 100, "new_users": 80, "engaged_sessions": 70, "form_start": 30, "application_submit": 10},
                {"date": "2026-08-25", "landing_page": "/course-a/", "channel_group": "Paid Search", "sessions": 130, "total_users": 110, "new_users": 90, "engaged_sessions": 75, "form_start": 32, "application_submit": 12},
                {"date": "2026-08-26", "landing_page": "/course-a/", "channel_group": "Paid Search", "sessions": 140, "total_users": 120, "new_users": 95, "engaged_sessions": 80, "form_start": 35, "application_submit": 11},
                {"date": "2026-08-24", "landing_page": "/course-d/", "channel_group": "Organic Search", "sessions": 100, "total_users": 90, "new_users": 70, "engaged_sessions": 60, "form_start": 10, "application_submit": 2},
            ]
        ),
        db_path=db,
    )
    # A-2026A は 2026-08-25 が広告欠損日
    upsert_ads_daily(
        pd.DataFrame(
            [
                {"date": "2026-08-24", "platform": "Google広告", "campaign_name": "A-2026A_検索", "course_id": "C001", "term_id": "A-2026A", "impressions": 2000, "clicks": 100, "cost_jpy": 15000, "platform_conversions": 12},
                {"date": "2026-08-26", "platform": "Google広告", "campaign_name": "A-2026A_検索", "course_id": "C001", "term_id": "A-2026A", "impressions": 2100, "clicks": 110, "cost_jpy": 16000, "platform_conversions": 11},
            ]
        ),
        db_path=db,
    )

    at = AppTest.from_file(APP_FILE, default_timeout=20)
    at.session_state["db_path"] = str(db)
    at.run()

    # 画面 1: 遅れ講座 D-2026A が強調され、ドリルダウンできること
    assert not at.exception
    assert any("目標進捗" in t.value for t in at.title)
    assert any("D-2026A" in e.value for e in at.error)

    dash_btn = next(b for b in at.button if "チャネル別ダッシュボード" in b.label)
    dash_btn.click().run()
    assert not at.exception
    assert any("チャネル別" in t.value for t in at.title)
    assert at.session_state["selected_term_id"] == "D-2026A"

    # A-2026A へ切替 -> 2026-08-25 広告欠損日警告＋欠損帯グラフ描画が例外なく通ること
    at.selectbox(key="dashboard_term_select").select("A-2026A").run()
    assert not at.exception
    assert any("2026-08-25" in w.value for w in at.warning)

    # 共通粒度（7日ローリング合算→週次→日次）・表示形式・期間外チェックの操作でも例外が起きないこと
    gran_radio = at.radio(key="dashboard_granularity_radio")
    gran_radio.set_value(gran_radio.options[1]).run()  # 週次集計
    assert not at.exception
    gran_radio = at.radio(key="dashboard_granularity_radio")
    gran_radio.set_value(gran_radio.options[2]).run()  # 日次（詳細）
    assert not at.exception
    sess_radio = at.radio(key="dashboard_sessions_chart_mode")
    sess_radio.set_value(sess_radio.options[1]).run()  # 折れ線切替
    assert not at.exception
    at.checkbox(key="include_out_A-2026A").check().run()
    assert not at.exception

    # 単日選択（欠損日 2026-08-25 のみ）でもクラッシュせず欠損案内が出ること
    at.date_input(key="date_range_A-2026A_True").set_value((date(2026, 8, 25),)).run()
    assert not at.exception
    assert any("2026-08-25" in w.value for w in at.warning)

    # データ取り込み画面へ遷移して現在データの横断警告が表示されること
    nav_radio = at.sidebar.radio(key="sidebar_nav_manage")
    nav_radio.set_value("📥 データ取り込み").run()
    assert not at.exception
    assert any("データ取り込み" in t.value for t in at.title)


def test_dashboard_empty_date_range_does_not_crash(tmp_path: Path, monkeypatch):
    """集計期間を空タプル・None にしたときにクラッシュせず期間選択の案内を返すこと（#15）。"""
    import streamlit as st
    from src.ui.page_dashboard import _parse_date_range_selection, render_page_dashboard

    assert _parse_date_range_selection(()) == (None, None)
    assert _parse_date_range_selection(None) == (None, None)
    assert _parse_date_range_selection((date(2026, 8, 25),)) == ("2026-08-25", "2026-08-25")
    assert _parse_date_range_selection((date(2026, 8, 26), date(2026, 8, 24))) == (
        "2026-08-24",
        "2026-08-26",
    )

    # 画面描画関数でも st.date_input が空タプル () を返した際に例外なく案内文を出すこと
    db = tmp_path / "empty_date_ui.db"
    upsert_course_master(
        pd.DataFrame(
            [
                {
                    "term_id": "A-2026A",
                    "course_id": "C001",
                    "course_name": "講座A",
                    "landing_page": "/course-a/",
                    "term_name": "2026A",
                    "recruitment_start": "2026-08-24",
                    "recruitment_end": "2026-08-30",
                    "course_start": "2026-09-10",
                    "target_applications": 100,
                    "ad_budget_jpy": 100000,
                }
            ]
        ),
        db_path=db,
    )
    upsert_applications_daily(
        pd.DataFrame([{"date": "2026-08-24", "course_id": "C001", "term_id": "A-2026A", "applications": 10}]),
        db_path=db,
    )

    info_messages: list[str] = []
    monkeypatch.setattr(st, "date_input", lambda *a, **kw: ())
    monkeypatch.setattr(st, "info", lambda msg, *a, **kw: info_messages.append(str(msg)))
    st.session_state["db_path"] = str(db)
    render_page_dashboard(on_go_import=lambda: None)
    assert any("集計期間が未選択" in m for m in info_messages)


@pytest.mark.ui
def test_ui_all_three_pages_with_real_dummy_data(tmp_path: Path):
    """配布ダミーデータ取込後、画面 1→画面 2（ドリルダウン・欠損日警告・CVR切替）→画面 3 がエラー 0 で動作すること。"""
    zip_candidates = list(Path("private/data").glob("*.zip"))
    if not zip_candidates:
        pytest.skip("private/data にダミーデータ ZIP が無いためスキップ")

    db = tmp_path / "ui_dummy.db"
    files = []
    with zipfile.ZipFile(zip_candidates[0]) as zf:
        for name in zf.namelist():
            if name.endswith(".csv"):
                files.append((Path(name).name, zf.read(name)))
    ingest_files(files, db_path=db)

    at = AppTest.from_file(APP_FILE, default_timeout=20)
    at.session_state["db_path"] = str(db)
    at.run()

    # 画面 1：目標進捗一覧（D-2026A の遅れ強調・外的要因注意バナーが表示されること）
    assert not at.exception
    assert any("目標進捗" in t.value for t in at.title)
    assert any("D-2026A" in e.value for e in at.error)
    assert any("外的要因" in i.value for i in at.info)

    # ドリルダウンボタンで画面 2 へ遷移（D-2026A が選択状態になること）
    dash_btn = next(b for b in at.button if "チャネル別ダッシュボード" in b.label)
    dash_btn.click().run()
    assert not at.exception
    assert any("チャネル別" in t.value for t in at.title)
    assert at.session_state["selected_term_id"] == "D-2026A"

    # A-2026A へ切り替えて 2026-08-25 広告欠損日警告バナーが表示されること
    at.selectbox(key="dashboard_term_select").select("A-2026A").run()
    assert not at.exception
    assert any("2026-08-25" in w.value for w in at.warning)

    # CVR 段階切替ラジオ・共通粒度ラジオ・個別線チェックを変更してもエラーが起きないこと
    cvr_radio = at.radio(key="dashboard_cvr_stage_radio")
    cvr_radio.set_value(cvr_radio.options[1]).run()
    assert not at.exception
    gran_radio = at.radio(key="dashboard_granularity_radio")
    gran_radio.set_value(gran_radio.options[1]).run()
    assert not at.exception
    at.checkbox(key="dashboard_show_individual_cvr").uncheck().run()
    assert not at.exception

    # サイドバーでデータ取り込み画面へ切り替え、未選択時は取込ボタンが disabled であること
    nav_radio = at.sidebar.radio(key="sidebar_nav_manage")
    nav_radio.set_value("📥 データ取り込み").run()
    assert not at.exception
    assert any("データ取り込み" in t.value for t in at.title)
    assert any(b.disabled for b in at.button)


@pytest.mark.slow
def test_performance_50k_rows_within_m5_target(tmp_path: Path):
    """M-5 性能目標：約 5 万行（20 講座 × 365 日 × 7 チャネル = 51,100 行）でも集計・切替が 1 秒以内であること。"""
    db = tmp_path / "perf_50k.db"
    n_courses = 20
    n_days = 365
    start_base = date(2025, 11, 1)
    dates = [(start_base + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(n_days)]

    master_rows = []
    apps_rows = []
    ads_rows = []
    ga4_rows = []

    for c in range(1, n_courses + 1):
        cid = f"C{c:03d}"
        tid = f"T{c:02d}-2026"
        lp = f"/course-{c:02d}/"
        rec_start = dates[100] if c > 5 else dates[20]
        rec_end = dates[250] if c <= 15 else dates[364]
        master_rows.append(
            {
                "term_id": tid,
                "course_id": cid,
                "course_name": f"講座{c:02d}",
                "landing_page": lp,
                "term_name": "2026",
                "recruitment_start": rec_start,
                "recruitment_end": rec_end,
                "course_start": dates[364],
                "target_applications": 5000,
                "ad_budget_jpy": 3000000,
            }
        )
        for d in dates:
            if rec_start <= d <= rec_end:
                apps_rows.append({"date": d, "course_id": cid, "term_id": tid, "applications": 40})
                ads_rows.append(
                    {
                        "date": d,
                        "platform": "Google広告",
                        "campaign_name": f"{tid}_検索",
                        "course_id": cid,
                        "term_id": tid,
                        "impressions": 5000,
                        "clicks": 150,
                        "cost_jpy": 15000,
                        "platform_conversions": 12,
                    }
                )
            for ch in ALL_KNOWN_CHANNELS:
                ga4_rows.append(
                    {
                        "date": d,
                        "landing_page": lp,
                        "channel_group": ch,
                        "sessions": 120,
                        "total_users": 100,
                        "new_users": 80,
                        "engaged_sessions": 70,
                        "form_start": 20 if rec_start <= d <= rec_end else 0,
                        "application_submit": 5 if rec_start <= d <= rec_end else 0,
                    }
                )

    assert len(ga4_rows) == 51100
    upsert_course_master(pd.DataFrame(master_rows), db_path=db)
    upsert_applications_daily(pd.DataFrame(apps_rows), db_path=db)
    upsert_ads_daily(pd.DataFrame(ads_rows), db_path=db)
    upsert_ga4_daily(pd.DataFrame(ga4_rows), db_path=db)

    # DB 読込（SQL 軽量集約）＋全講座進捗計算（初回表示のバックエンド処理時間）
    t0 = time.perf_counter()
    master_df = load_course_master(db)
    ga4_presence_df = load_ga4_daily_presence_summary(db)
    ads_prog_df = load_ads_daily_for_progress(db)
    apps_df = load_applications_daily(db)
    progress_df, _ = compute_term_progress_table(
        master_df, apps_df, ads_prog_df, reference_date=dates[-1], ga4_df=ga4_presence_df
    )
    t_initial_backend = time.perf_counter() - t0

    assert len(progress_df) == n_courses
    assert t_initial_backend < 3.0, f"5万行読込+進捗計算が目標 3.0 秒超過: {t_initial_backend:.3f}s"

    # 絞り込み切替相当（SQL プッシュダウンで選択講座・期間のみ取得し 1 講座分析を実行）
    t1 = time.perf_counter()
    target_term = master_df.iloc[0]
    t_start = str(target_term["recruitment_start"])
    t_end = str(target_term["recruitment_end"])
    res = analyze_term_dashboard(
        term_row=target_term,
        ga4_full_df=load_ga4_daily(
            db, landing_page=str(target_term["landing_page"]), start_date=t_start, end_date=t_end
        ),
        ads_full_df=load_ads_daily(db, term_id=str(target_term["term_id"])),
        apps_full_df=load_applications_daily(
            db, term_id=str(target_term["term_id"]), start_date=t_start, end_date=t_end
        ),
        start_date=t_start,
        end_date=t_end,
        selected_channels=list(ALL_KNOWN_CHANNELS),
        reference_date=dates[-1],
        master_df=master_df,
    )
    t_filter_switch = time.perf_counter() - t1

    assert not res.channel_summary_df.empty
    assert t_filter_switch < 1.0, f"5万行でのフィルタ切替計算が目標 1.0 秒超過: {t_filter_switch:.3f}s"

    # DB コネクションの確実なクローズ確認（Windows で即削除可能）
    db.unlink()
    assert not db.exists()


def test_cache_auto_invalidates_on_external_db_update(tmp_path: Path):
    """#9: 画面 3 以外の経路で同じ DB・同じ基準日の数値を更新してもキャッシュが自動失効すること。"""
    from src.ui.components import clear_data_cache, load_dashboard_analysis_cached

    clear_data_cache()
    db = tmp_path / "ext_update.db"
    upsert_course_master(
        pd.DataFrame(
            [
                {
                    "term_id": "EXT-1",
                    "course_id": "C001",
                    "course_name": "外部更新テスト",
                    "landing_page": "/ext/",
                    "term_name": "2026A",
                    "recruitment_start": "2026-10-01",
                    "recruitment_end": "2026-10-10",
                    "course_start": "2026-10-20",
                    "target_applications": 500,
                    "ad_budget_jpy": 100000,
                }
            ]
        ),
        db_path=db,
    )
    upsert_ga4_daily(
        pd.DataFrame(
            [
                {"date": "2026-10-01", "landing_page": "/ext/", "channel_group": "Organic Search", "sessions": 1000, "total_users": 900, "new_users": 800, "engaged_sessions": 500, "form_start": 200, "application_submit": 90}
            ]
        ),
        db_path=db,
    )
    upsert_applications_daily(
        pd.DataFrame(
            [{"date": "2026-10-01", "course_id": "C001", "term_id": "EXT-1", "applications": 100}]
        ),
        db_path=db,
    )

    res1 = load_dashboard_analysis_cached(
        str(db), "EXT-1", "2026-10-01", "2026-10-01", None, "2026-10-01"
    )
    assert res1.overall.actual_applications == 100

    # clear_data_cache() を呼ばずに別経路で同じ基準日 (2026-10-01) の申込数を 100 -> 200 に上書き
    upsert_applications_daily(
        pd.DataFrame(
            [{"date": "2026-10-01", "course_id": "C001", "term_id": "EXT-1", "applications": 200}]
        ),
        db_path=db,
    )
    res2 = load_dashboard_analysis_cached(
        str(db), "EXT-1", "2026-10-01", "2026-10-01", None, "2026-10-01"
    )
    assert res2.overall.actual_applications == 200
    db.unlink()
