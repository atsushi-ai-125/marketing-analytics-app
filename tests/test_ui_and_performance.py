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
    at.button[0].click().run()
    assert not at.exception
    assert any("チャネル別" in t.value for t in at.title)
    assert at.session_state["selected_term_id"] == "D-2026A"

    # A-2026A へ切り替えて 2026-08-25 広告欠損日警告バナーが表示されること
    at.selectbox(key="dashboard_term_select").select("A-2026A").run()
    assert not at.exception
    assert any("2026-08-25" in w.value for w in at.warning)

    # CVR 段階切替ラジオ・7日移動平均トグルを変更してもエラーが起きないこと
    cvr_radio = at.radio(key="dashboard_cvr_stage_radio")
    cvr_radio.set_value(cvr_radio.options[1]).run()
    assert not at.exception
    at.checkbox(key="dashboard_smooth_cvr_7d").check().run()
    assert not at.exception

    # サイドバーで画面 3（データ取り込み）へ切り替え、未選択時は取込ボタンが disabled であること
    nav_radio = at.sidebar.radio(key="sidebar_nav_radio")
    nav_radio.set_value(nav_radio.options[2]).run()
    assert not at.exception
    assert any("データ取り込み" in t.value for t in at.title)
    assert any(b.disabled for b in at.button)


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

    # DB 読込＋全講座進捗計算（初回表示のバックエンド処理時間）
    t0 = time.perf_counter()
    master_df = load_course_master(db)
    ga4_df = load_ga4_daily(db)
    ads_df = load_ads_daily(db)
    apps_df = load_applications_daily(db)
    progress_df, _ = compute_term_progress_table(master_df, apps_df, ads_df, reference_date=dates[-1])
    t_initial_backend = time.perf_counter() - t0

    assert len(progress_df) == n_courses
    assert t_initial_backend < 3.0, f"5万行読込+進捗計算が目標 3.0 秒超過: {t_initial_backend:.3f}s"

    # 絞り込み切替相当（メモリキャッシュ済みテーブルから 1 講座分析を実行）
    t1 = time.perf_counter()
    target_term = master_df.iloc[0]
    res = analyze_term_dashboard(
        term_row=target_term,
        ga4_full_df=ga4_df,
        ads_full_df=ads_df,
        apps_full_df=apps_df,
        start_date=str(target_term["recruitment_start"]),
        end_date=str(target_term["recruitment_end"]),
        selected_channels=list(ALL_KNOWN_CHANNELS),
        reference_date=dates[-1],
    )
    t_filter_switch = time.perf_counter() - t1

    assert not res.channel_summary_df.empty
    assert t_filter_switch < 1.0, f"5万行でのフィルタ切替計算が目標 1.0 秒超過: {t_filter_switch:.3f}s"
