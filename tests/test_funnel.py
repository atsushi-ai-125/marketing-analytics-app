"""R-1（キーイベント別ファネル分析）集計ロジック・ベンチマーク・量の視点・UI 結合テスト。"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.analytics.channel_metrics import analyze_term_dashboard
from src.analytics.constants import (
    GRANULARITY_DAILY,
    GRANULARITY_ROLLING_7D,
    GRANULARITY_WEEKLY,
)
from src.analytics.funnel import (
    build_channel_funnel_table,
    build_funnel_benchmark,
    build_funnel_timeseries_bundle,
    compute_funnel_volume_context,
    find_completed_terms,
    find_lowest_completion_7d_window,
    find_previous_term,
)
from src.db.repository import (
    load_term_channel_funnel_summaries,
    load_term_ga4_overall_summaries,
    upsert_ads_daily,
    upsert_applications_daily,
    upsert_course_master,
    upsert_ga4_daily,
)

APP_FILE = Path(__file__).resolve().parent.parent / "app.py"


def _sample_master() -> pd.DataFrame:
    return pd.DataFrame(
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
                "recruitment_start": "2026-07-01",
                "recruitment_end": "2026-09-15",
                "course_start": "2026-10-01",
                "target_applications": 10000,
                "ad_budget_jpy": 7000000,
            },
            {
                "term_id": "D-2026A",
                "course_id": "C004",
                "course_name": "講座D",
                "landing_page": "/course-d/",
                "term_name": "2026 Autumn",
                "recruitment_start": "2026-09-01",
                "recruitment_end": "2026-11-30",
                "course_start": "2026-12-10",
                "target_applications": 9000,
                "ad_budget_jpy": 6000000,
            },
        ]
    )


def test_find_previous_and_completed_terms():
    master = _sample_master()

    prev_a = find_previous_term(master, "A-2026A")
    assert prev_a is not None
    assert prev_a["term_id"] == "A-2026S"

    assert find_previous_term(master, "A-2026S") is None
    assert find_previous_term(master, "D-2026A") is None
    assert find_previous_term(master, "UNKNOWN") is None

    completed = find_completed_terms(master, reference_date="2026-10-31")
    assert list(completed["term_id"]) == ["A-2026S", "A-2026A"]

    completed_excl = find_completed_terms(
        master, reference_date="2026-10-31", exclude_term_id="A-2026A"
    )
    assert list(completed_excl["term_id"]) == ["A-2026S"]


def test_build_funnel_benchmark_modes_and_weighted_ratio():
    master = _sample_master()
    summaries = pd.DataFrame(
        [
            {
                "term_id": "A-2026S",
                "course_id": "C001",
                "channel_group": "Organic Search",
                "sessions": 1000,
                "form_start": 200,
                "application_submit": 40,
            },
            {
                "term_id": "A-2026A",
                "course_id": "C001",
                "channel_group": "Organic Search",
                "sessions": 3000,
                "form_start": 900,
                "application_submit": 180,
            },
        ]
    )

    # auto: 前回回あり → previous_term
    b_prev = build_funnel_benchmark(master, summaries, "A-2026A", "2026-10-31", mode="auto")
    assert b_prev.mode == "previous_term"
    assert b_prev.previous_term_id == "A-2026S"
    assert b_prev.overall_form_start_rate == pytest.approx(0.20)
    assert b_prev.overall_submit_completion_rate == pytest.approx(0.20)

    # auto: 前回回なし → none
    b_none = build_funnel_benchmark(master, summaries, "D-2026A", "2026-10-31", mode="auto")
    assert b_none.mode == "none"
    assert b_none.previous_term_id is None

    # completed_all: 単純平均 (0.20+0.30)/2=0.25 ではなく合計同士 (200+900)/(1000+3000)=0.275
    b_all = build_funnel_benchmark(
        master, summaries, "D-2026A", "2026-10-31", mode="completed_all"
    )
    assert b_all.mode == "completed_all"
    assert b_all.is_reference_cross_course is True
    assert b_all.overall_form_start_rate == pytest.approx(1100 / 4000)


def test_build_channel_funnel_table_untransitioned_share_gap_and_thresholds():
    master = _sample_master()
    bench_summaries = pd.DataFrame(
        [
            # Organic Search: ① 20.0%, ② 20.0%
            {
                "term_id": "A-2026S",
                "course_id": "C001",
                "channel_group": "Organic Search",
                "sessions": 1000,
                "form_start": 200,
                "application_submit": 40,
            },
            # Paid Search: ① 24.0%, ② 20.0%
            {
                "term_id": "A-2026S",
                "course_id": "C001",
                "channel_group": "Paid Search",
                "sessions": 500,
                "form_start": 120,
                "application_submit": 24,
            },
            # Unassigned: 分母 20 (< 30) → 母数不足
            {
                "term_id": "A-2026S",
                "course_id": "C001",
                "channel_group": "Unassigned",
                "sessions": 20,
                "form_start": 5,
                "application_submit": 1,
            },
        ]
    )
    bench = build_funnel_benchmark(master, bench_summaries, "A-2026A", "2026-10-31", mode="previous_term")

    cur_summary = pd.DataFrame(
        [
            # Organic Search: ① 21.0% (+1.0pt → 同水準), ② 16.0% (-4.0pt → 低下)
            {
                "channel_group": "Organic Search",
                "sessions": 1000,
                "form_start": 210,
                "application_submit": 34,  # 34/210 = 16.19%
                "form_start_rate": 0.21,
                "submit_completion_rate": 34 / 210,
                "channel_cvr": 34 / 1000,
            },
            # Paid Search: ① 27.0% (+3.0pt → 上昇), ② 23.0% (+3.0pt → 上昇)
            {
                "channel_group": "Paid Search",
                "sessions": 500,
                "form_start": 135,
                "application_submit": 31,  # 31/135 = 22.96%
                "form_start_rate": 0.27,
                "submit_completion_rate": 31 / 135,
                "channel_cvr": 31 / 500,
            },
            # Unassigned: 母数不足 + 不整合 (form_start > sessions) を丸めず検知
            {
                "channel_group": "Unassigned",
                "sessions": 10,
                "form_start": 12,
                "application_submit": 2,
                "form_start_rate": 1.2,
                "submit_completion_rate": 2 / 12,
                "channel_cvr": 0.2,
            },
        ]
    )

    tbl = build_channel_funnel_table(cur_summary, benchmark=bench)
    assert tbl["share_gap_pt"].sum() == pytest.approx(0.0, abs=1e-9)

    org = tbl[tbl["channel_group"] == "Organic Search"].iloc[0]
    assert org["untransitioned_lp"] == 790
    assert org["untransitioned_form"] == 176
    assert org["bench_form_level"] == "同水準"
    assert org["bench_submit_level"] == "低下"

    ps = tbl[tbl["channel_group"] == "Paid Search"].iloc[0]
    assert ps["bench_form_level"] == "上昇"
    assert ps["bench_submit_level"] == "上昇"
    assert ps["share_gap_pt"] > 0

    un = tbl[tbl["channel_group"] == "Unassigned"].iloc[0]
    assert un["untransitioned_lp"] == -2
    assert bool(un["has_count_inversion"]) is True
    assert un["bench_form_level"] == "母数不足"
    assert pd.isna(un["bench_form_diff_pt"])


def test_compute_funnel_volume_context_active_and_zero_cvr():
    daily_sess = pd.DataFrame(
        [
            {"date": f"2026-10-{d:02d}", "sessions": 1400}
            for d in range(25, 32)  # 7日間
        ]
    )
    completed_overall = pd.DataFrame(
        [
            {"term_id": "A-2026S", "course_id": "C001", "active_days": 10, "sessions": 28000},
            {"term_id": "B-2026S", "course_id": "C002", "active_days": 10, "sessions": 22000},
        ]
    )
    prog_row = pd.Series(
        {
            "term_state": "募集中",
            "remaining_days": 30,
            "required_daily_pace": 172.0,
            "recent_7d_avg": 53.0,
        }
    )

    vol = compute_funnel_volume_context(
        term_id="D-2026A",
        selected_period_total_sessions=9800,
        selected_period_ga4_days=7,
        term_all_ch_daily_sessions_df=daily_sess,
        term_overall_actual_cvr=0.045,
        progress_row=prog_row,
        completed_overall_summaries_df=completed_overall,
        reference_date="2026-10-31",
    )
    assert vol.is_active_term is True
    assert vol.recent_7d_daily_sessions == pytest.approx(1400.0)
    assert vol.required_daily_sessions_estimate == pytest.approx(172.0 / 0.045)
    assert vol.daily_session_gap_estimate == pytest.approx(1400.0 - 172.0 / 0.045)
    assert vol.daily_session_sufficiency_ratio == pytest.approx(1400.0 / (172.0 / 0.045))
    assert vol.completed_avg_daily_sessions == pytest.approx(2500.0)
    assert vol.completed_term_count == 2

    # CVR=0 や達成済み境界
    vol_zero = compute_funnel_volume_context(
        term_id="D-2026A",
        selected_period_total_sessions=9800,
        selected_period_ga4_days=7,
        term_all_ch_daily_sessions_df=daily_sess,
        term_overall_actual_cvr=0.0,
        progress_row=prog_row,
        completed_overall_summaries_df=completed_overall,
        reference_date="2026-10-31",
    )
    assert vol_zero.required_daily_sessions_estimate is None

    prog_done = pd.Series(
        {"term_state": "募集中", "remaining_days": 10, "required_daily_pace": 0.0, "recent_7d_avg": 50.0}
    )
    vol_done = compute_funnel_volume_context(
        term_id="D-2026A",
        selected_period_total_sessions=9800,
        selected_period_ga4_days=7,
        term_all_ch_daily_sessions_df=daily_sess,
        term_overall_actual_cvr=0.045,
        progress_row=prog_done,
        completed_overall_summaries_df=completed_overall,
        reference_date="2026-10-31",
    )
    assert vol_done.required_daily_sessions_estimate == pytest.approx(0.0)


def test_find_lowest_completion_7d_window_and_timeseries_bundle():
    # 2026-08-01〜08-25 の合成データ（8/12〜8/16 の 5 日間だけ ② が 20% → 6% に急落）
    rows = []
    start = date(2026, 8, 1)
    for i in range(25):
        d_str = (start + timedelta(days=i)).strftime("%Y-%m-%d")
        is_drop = "2026-08-12" <= d_str <= "2026-08-16"
        # Organic Search: 十分母数
        rows.append(
            {
                "date": d_str,
                "channel_group": "Organic Search",
                "sessions": 1000.0,
                "form_start": 200.0,
                "application_submit": 12.0 if is_drop else 40.0,
                "form_start_rate": 0.20,
                "submit_completion_rate": 0.06 if is_drop else 0.20,
                "channel_cvr": 0.012 if is_drop else 0.040,
            }
        )
        # Referral: 低母数テスト用に form_start=5 (< 10)
        rows.append(
            {
                "date": d_str,
                "channel_group": "Referral",
                "sessions": 20.0,
                "form_start": 5.0,
                "application_submit": 1.0,
                "form_start_rate": 0.25,
                "submit_completion_rate": 0.20,
                "channel_cvr": 0.05,
            }
        )
    ch_daily = pd.DataFrame(rows)

    worst = find_lowest_completion_7d_window(ch_daily, display_start_date="2026-08-01")
    assert worst.available is True
    assert worst.window_start is not None and worst.window_end is not None
    # 5 日障害が含まれる 7 日窓（8/12〜16 を全て含む窓）が最小になる
    assert worst.window_start <= "2026-08-12"
    assert worst.window_end >= "2026-08-16"
    assert worst.completion_rate is not None and worst.completion_rate < 0.12
    assert worst.diff_pt is not None and worst.diff_pt < -0.05

    # 時系列バンドル（3 粒度＋低母数判定＋日次オーバーレイ）
    for gran in (GRANULARITY_ROLLING_7D, GRANULARITY_WEEKLY, GRANULARITY_DAILY):
        b = build_funnel_timeseries_bundle(
            ch_daily, granularity=gran, hide_unassigned=True, display_start_date="2026-08-01"
        )
        assert not b.channel_series_df.empty
        assert not b.total_series_df.empty
        assert not b.daily_total_overlay_df.empty
        assert {"denom_sessions", "denom_form_start", "is_low_n_form", "is_low_n_submit"}.issubset(
            b.channel_series_df.columns
        )
        if gran == GRANULARITY_DAILY:
            ref_rows = b.channel_series_df[b.channel_series_df["channel_group"] == "Referral"]
            assert ref_rows["is_low_n_submit"].all()
            org_rows = b.channel_series_df[b.channel_series_df["channel_group"] == "Organic Search"]
            assert not org_rows["is_low_n_submit"].any()


def test_overall_and_weekly_actual_per_form_start_rate():
    master = _sample_master()
    term_row = master[master["term_id"] == "A-2026A"].iloc[0]
    ga4 = pd.DataFrame(
        [
            {
                "date": "2026-08-10",
                "landing_page": "/course-a/",
                "channel_group": "Organic Search",
                "sessions": 1000,
                "total_users": 900,
                "new_users": 600,
                "engaged_sessions": 500,
                "form_start": 200,
                "application_submit": 40,
            },
            {
                "date": "2026-08-11",
                "landing_page": "/course-a/",
                "channel_group": "Organic Search",
                "sessions": 1000,
                "total_users": 900,
                "new_users": 600,
                "engaged_sessions": 500,
                "form_start": 200,
                "application_submit": 44,
            },
        ]
    )
    apps = pd.DataFrame(
        [
            {"date": "2026-08-10", "course_id": "C001", "term_id": "A-2026A", "applications": 46},
            {"date": "2026-08-11", "course_id": "C001", "term_id": "A-2026A", "applications": 46},
        ]
    )
    ads = pd.DataFrame(
        columns=[
            "date",
            "platform",
            "campaign_name",
            "course_id",
            "term_id",
            "impressions",
            "clicks",
            "cost_jpy",
            "platform_conversions",
        ]
    )
    res = analyze_term_dashboard(
        term_row=term_row,
        ga4_full_df=ga4,
        ads_full_df=ads,
        apps_full_df=apps,
        start_date="2026-08-10",
        end_date="2026-08-11",
        selected_channels=None,
        reference_date="2026-10-31",
        master_df=master,
    )
    # 実申込 92 / form_start 400 = 23.0%
    assert res.overall.overall_actual_per_form_start_rate == pytest.approx(92 / 400)
    wk = res.overall.weekly_measurement_df
    assert len(wk) == 1
    assert wk.iloc[0]["ga4_submit_completion_rate"] == pytest.approx(84 / 400)
    assert wk.iloc[0]["actual_per_form_start_rate"] == pytest.approx(92 / 400)


def test_sql_funnel_summary_queries_exclude_out_of_period(tmp_path: Path):
    db = tmp_path / "funnel_sql.db"
    upsert_course_master(_sample_master(), db_path=db)
    upsert_ga4_daily(
        pd.DataFrame(
            [
                # A-2026S 募集期間内
                {
                    "date": "2026-02-01",
                    "landing_page": "/course-a/",
                    "channel_group": "Organic Search",
                    "sessions": 500,
                    "total_users": 450,
                    "new_users": 300,
                    "engaged_sessions": 250,
                    "form_start": 100,
                    "application_submit": 20,
                },
                # A-2026S と A-2026A の間の募集期間外（除外されるべき）
                {
                    "date": "2026-05-01",
                    "landing_page": "/course-a/",
                    "channel_group": "Organic Search",
                    "sessions": 9999,
                    "total_users": 9000,
                    "new_users": 8000,
                    "engaged_sessions": 4000,
                    "form_start": 0,
                    "application_submit": 0,
                },
            ]
        ),
        db_path=db,
    )

    ch_sum = load_term_channel_funnel_summaries(db, term_ids=["A-2026S"])
    assert len(ch_sum) == 1
    assert int(ch_sum.iloc[0]["sessions"]) == 500

    ov_sum = load_term_ga4_overall_summaries(db, term_ids=["A-2026S"])
    assert len(ov_sum) == 1
    assert int(ov_sum.iloc[0]["active_days"]) == 1
    assert int(ov_sum.iloc[0]["sessions"]) == 500


@pytest.mark.ui
def test_ui_funnel_page_and_m2_state_sharing(tmp_path: Path):
    """M-2 ↔ R-1 の相互遷移と講座・チャネル・粒度の状態共有、全 3 層のエラーなし描画を検証する。"""
    db = tmp_path / "ui_funnel.db"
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
                    "recruitment_end": "2026-03-10",
                    "course_start": "2026-04-01",
                    "target_applications": 200,
                    "ad_budget_jpy": 300000,
                },
                {
                    "term_id": "A-2026A",
                    "course_id": "C001",
                    "course_name": "講座A",
                    "landing_page": "/course-a/",
                    "term_name": "2026 Autumn",
                    "recruitment_start": "2026-08-01",
                    "recruitment_end": "2026-08-15",
                    "course_start": "2026-09-01",
                    "target_applications": 300,
                    "ad_budget_jpy": 400000,
                },
                {
                    "term_id": "D-2026A",
                    "course_id": "C004",
                    "course_name": "講座D",
                    "landing_page": "/course-d/",
                    "term_name": "2026 Autumn",
                    "recruitment_start": "2026-09-01",
                    "recruitment_end": "2026-11-30",
                    "course_start": "2026-12-10",
                    "target_applications": 9000,
                    "ad_budget_jpy": 6000000,
                },
            ]
        ),
        db_path=db,
    )

    ga4_rows = []
    app_rows = []
    ads_rows = []
    # A-2026S (10日)
    for d in range(1, 11):
        ds = f"2026-03-{d:02d}"
        ga4_rows.append(
            {
                "date": ds,
                "landing_page": "/course-a/",
                "channel_group": "Organic Search",
                "sessions": 600,
                "total_users": 500,
                "new_users": 300,
                "engaged_sessions": 300,
                "form_start": 120,
                "application_submit": 24,
            }
        )
        app_rows.append({"date": ds, "course_id": "C001", "term_id": "A-2026S", "applications": 26})
    # A-2026A (15日・8/06〜8/10 フォーム障害)
    for d in range(1, 16):
        ds = f"2026-08-{d:02d}"
        drop = 6 <= d <= 10
        for ch, s, f, a in [
            ("Organic Search", 600, 120, 8 if drop else 24),
            ("Paid Search", 400, 96, 6 if drop else 20),
            ("Organic Social", 250, 30, 2 if drop else 6),
        ]:
            ga4_rows.append(
                {
                    "date": ds,
                    "landing_page": "/course-a/",
                    "channel_group": ch,
                    "sessions": s,
                    "total_users": int(s * 0.85),
                    "new_users": int(s * 0.6),
                    "engaged_sessions": int(s * 0.5),
                    "form_start": f,
                    "application_submit": a,
                }
            )
        app_rows.append(
            {"date": ds, "course_id": "C001", "term_id": "A-2026A", "applications": 18 if drop else 55}
        )
        ads_rows.append(
            {
                "date": ds,
                "platform": "Google広告",
                "campaign_name": "A-2026A_検索",
                "course_id": "C001",
                "term_id": "A-2026A",
                "impressions": 5000,
                "clicks": 450,
                "cost_jpy": 30000,
                "platform_conversions": 22,
            }
        )
    # D-2026A (募集中 10日分・基準日 2026-09-10)
    for d in range(1, 11):
        ds = f"2026-09-{d:02d}"
        ga4_rows.append(
            {
                "date": ds,
                "landing_page": "/course-d/",
                "channel_group": "Organic Search",
                "sessions": 1200,
                "total_users": 1000,
                "new_users": 700,
                "engaged_sessions": 600,
                "form_start": 240,
                "application_submit": 48,
            }
        )
        app_rows.append({"date": ds, "course_id": "C004", "term_id": "D-2026A", "applications": 52})

    upsert_ga4_daily(pd.DataFrame(ga4_rows), db_path=db)
    upsert_applications_daily(pd.DataFrame(app_rows), db_path=db)
    upsert_ads_daily(pd.DataFrame(ads_rows), db_path=db)

    at = AppTest.from_file(APP_FILE, default_timeout=25)
    at.session_state["db_path"] = str(db)
    at.run()
    assert not at.exception

    # 画面 2（M-2）へ移動し A-2026A を選択し、期間・期間外トグル・チャネル・粒度を変更
    at.sidebar.radio[0].set_value("📈 チャネル別ダッシュボード").run()
    assert not at.exception
    at.selectbox(key="dashboard_term_select").select("A-2026A").run()
    assert not at.exception
    at.checkbox(key="include_out_A-2026A").check().run()
    assert not at.exception
    at.date_input(key="date_range_A-2026A_True").set_value(
        (date(2026, 8, 2), date(2026, 8, 12))
    ).run()
    assert not at.exception
    at.multiselect(key="channels_A-2026A").set_value(["Organic Search", "Paid Search"]).run()
    assert not at.exception
    at.radio(key="dashboard_granularity_radio").set_value(GRANULARITY_WEEKLY).run()
    assert not at.exception

    # M-2 の「🔍 段階別に詳しく見る（ファネル分析へ）」ボタンで R-1 へ遷移 → 全フィルタ状態が引き継がれる
    at.button(key="dashboard_open_funnel_btn").click().run()
    assert not at.exception
    assert any("ファネル分析" in t.value for t in at.title)
    assert at.selectbox(key="funnel_term_select").value == "A-2026A"
    assert at.checkbox(key="funnel_include_out_A-2026A").value is True
    assert at.date_input(key="funnel_date_range_A-2026A_True").value == (
        date(2026, 8, 2),
        date(2026, 8, 12),
    )
    assert set(at.multiselect(key="funnel_channels_A-2026A").value) == {
        "Organic Search",
        "Paid Search",
    }
    assert at.radio(key="funnel_granularity_radio").value == GRANULARITY_WEEKLY

    # R-1 比較表に GA4 各段階件数（フォーム(GA4)・本申込(GA4)）が含まれていること（#9）
    assert any(
        {"セッション", "フォーム(GA4)", "本申込(GA4)"}.issubset(set(df.value.columns))
        for df in at.dataframe
    )

    # R-1 で粒度・チャネルを変更し、D-2026A（募集中・前回なし）へ切替
    at.radio(key="funnel_granularity_radio").set_value(GRANULARITY_DAILY).run()
    assert not at.exception
    at.selectbox(key="funnel_term_select").select("D-2026A").run()
    assert not at.exception
    assert any("同一講座の前回募集データがありません" in i.value for i in at.info)

    # R-1 から M-2 へ戻る → D-2026A と粒度が引き継がれる
    at.button(key="funnel_go_dashboard_btn").click().run()
    assert not at.exception
    assert at.selectbox(key="dashboard_term_select").value == "D-2026A"
    assert at.radio(key="dashboard_granularity_radio").value == GRANULARITY_DAILY


def test_real_dummy_data_r1_three_scenarios_if_present(tmp_path: Path):
    """配布ダミーデータで R-1 の 3 業務シナリオ（A-2026A / C-2026 / D-2026A）を数値検証する。"""
    import zipfile
    from src.analytics.progress import compute_term_progress_table
    from src.db.repository import (
        load_ads_daily,
        load_ads_daily_for_progress,
        load_applications_daily,
        load_course_master,
        load_ga4_daily,
        load_ga4_daily_presence_summary,
    )
    from src.ingestion.loader import ingest_files

    zip_candidates = list(Path("private/data").glob("*.zip"))
    if not zip_candidates:
        pytest.skip("private/data にダミーデータ ZIP が無いためスキップ")

    db = tmp_path / "r1_dummy.db"
    files = []
    with zipfile.ZipFile(zip_candidates[0]) as zf:
        for name in zf.namelist():
            if name.endswith(".csv"):
                files.append((Path(name).name, zf.read(name)))
    ingest_files(files, db_path=db)

    master = load_course_master(db)
    ref_date = "2026-10-31"

    # 1) A-2026A: 8/12〜16 障害が最小 7 日間（8/12〜8/18, 約 11.0%）として検知され、前回回 A-2026S が選ばれる
    a_row = master[master["term_id"] == "A-2026A"].iloc[0]
    res_a = analyze_term_dashboard(
        term_row=a_row,
        ga4_full_df=load_ga4_daily(db, landing_page="/course-a/"),
        ads_full_df=load_ads_daily(db, term_id="A-2026A"),
        apps_full_df=load_applications_daily(db, term_id="A-2026A"),
        start_date="2026-07-01",
        end_date="2026-09-15",
        selected_channels=None,
        reference_date=ref_date,
        master_df=master,
    )
    worst_a = find_lowest_completion_7d_window(res_a.channel_daily_df, display_start_date="2026-07-01")
    assert worst_a.available is True
    assert worst_a.window_start == "2026-08-12"
    assert worst_a.window_end == "2026-08-18"
    assert worst_a.completion_rate == pytest.approx(0.110, abs=0.005)
    assert res_a.overall.overall_actual_per_form_start_rate == pytest.approx(0.220, abs=0.003)

    bench_a = build_funnel_benchmark(
        master,
        load_term_channel_funnel_summaries(db, term_ids=["A-2026S"]),
        term_id="A-2026A",
        reference_date=ref_date,
        mode="auto",
    )
    assert bench_a.mode == "previous_term"
    assert bench_a.previous_term_id == "A-2026S"

    # 2) C-2026: 6/20〜21 Organic Social は ① 平常・② 急落（約 1.9% / 2.6%）
    c_row = master[master["term_id"] == "C-2026"].iloc[0]
    res_c = analyze_term_dashboard(
        term_row=c_row,
        ga4_full_df=load_ga4_daily(db, landing_page="/course-c/"),
        ads_full_df=load_ads_daily(db, term_id="C-2026"),
        apps_full_df=load_applications_daily(db, term_id="C-2026"),
        start_date="2026-06-01",
        end_date="2026-08-31",
        selected_channels=["Organic Social"],
        reference_date=ref_date,
        master_df=master,
    )
    bundle_c_daily = build_funnel_timeseries_bundle(
        res_c.channel_daily_df,
        granularity=GRANULARITY_DAILY,
        hide_unassigned=True,
        display_start_date="2026-06-01",
    )
    buzz = bundle_c_daily.channel_series_df[
        bundle_c_daily.channel_series_df["date"].isin(["2026-06-20", "2026-06-21"])
    ]
    assert len(buzz) == 2
    assert (buzz["form_start_rate"] >= 0.09).all()
    assert (buzz["submit_completion_rate"] <= 0.03).all()

    # 3) D-2026A: 必要日次セッション数【推定値】が直近 7 日平均を大きく上回る（入口ボリューム不足）
    prog_df, _ = compute_term_progress_table(
        master_df=master,
        apps_df=load_applications_daily(db),
        ads_df=load_ads_daily_for_progress(db),
        reference_date=ref_date,
        ga4_df=load_ga4_daily_presence_summary(db),
    )
    d_prog = prog_df[prog_df["term_id"] == "D-2026A"].iloc[0]
    d_ga4 = load_ga4_daily(db, landing_page="/course-d/", start_date="2026-09-01", end_date="2026-10-31")
    d_daily_sess = d_ga4.groupby("date", as_index=False)["sessions"].sum()
    d_apps = load_applications_daily(db, term_id="D-2026A", start_date="2026-09-01", end_date="2026-10-31")
    d_cvr = float(d_apps["applications"].sum()) / float(d_daily_sess["sessions"].sum())

    vol_d = compute_funnel_volume_context(
        term_id="D-2026A",
        selected_period_total_sessions=int(d_daily_sess["sessions"].sum()),
        selected_period_ga4_days=len(d_daily_sess),
        term_all_ch_daily_sessions_df=d_daily_sess,
        term_overall_actual_cvr=d_cvr,
        progress_row=d_prog,
        completed_overall_summaries_df=load_term_ga4_overall_summaries(
            db, term_ids=["A-2026S", "A-2026A", "B-2026S", "B-2026A", "C-2026"]
        ),
        reference_date=ref_date,
    )
    assert vol_d.is_active_term is True
    assert vol_d.required_daily_sessions_estimate is not None
    assert vol_d.required_daily_sessions_estimate > 3500.0
    assert vol_d.daily_session_sufficiency_ratio is not None
    assert vol_d.daily_session_sufficiency_ratio < 0.50


def test_codex_review_regressions_missing_overlap_calendar_low_n_and_float_boundary(tmp_path: Path):
    """Codex Step 2 レビュー指摘（#1〜#8, #10）を一括で回帰検証する。"""
    import streamlit as st
    from src.ui.components import load_funnel_auxiliary_cached, sanitize_date_range_state

    # --- #10: 浮動小数点誤差 (0.29 - 0.27 = 0.01999999999999999) でも ±2.0pt ちょうどを上昇/低下判定 ---
    master = _sample_master()
    bench_summaries = pd.DataFrame(
        [
            {
                "term_id": "A-2026S",
                "course_id": "C001",
                "channel_group": "Organic Search",
                "sessions": 100,
                "form_start": 27,  # 27.0%
                "application_submit": 10,
            },
            {
                "term_id": "A-2026S",
                "course_id": "C001",
                "channel_group": "Paid Search",
                "sessions": 100,
                "form_start": 29,  # 29.0%
                "application_submit": 10,
            },
        ]
    )
    bench = build_funnel_benchmark(master, bench_summaries, "A-2026A", "2026-10-31", mode="previous_term")
    cur_tbl_src = pd.DataFrame(
        [
            {
                "channel_group": "Organic Search",
                "has_ga4_data": True,
                "sessions": 100,
                "form_start": 29,  # 29.0% vs 27.0% -> +2.0pt ちょうど
                "application_submit": 10,
                "form_start_rate": 0.29,
                "submit_completion_rate": 10 / 29,
                "channel_cvr": 0.10,
            },
            {
                "channel_group": "Paid Search",
                "has_ga4_data": True,
                "sessions": 100,
                "form_start": 27,  # 27.0% vs 29.0% -> -2.0pt ちょうど
                "application_submit": 10,
                "form_start_rate": 0.27,
                "submit_completion_rate": 10 / 27,
                "channel_cvr": 0.10,
            },
            # #1: 広告行のみ存在し GA4 未取得のチャネル → 0 件ではなく None（未取得）
            {
                "channel_group": "Paid Social",
                "has_ga4_data": False,
                "sessions": 0,
                "form_start": 0,
                "application_submit": 0,
                "form_start_rate": None,
                "submit_completion_rate": None,
                "channel_cvr": None,
            },
        ]
    )
    ftbl = build_channel_funnel_table(cur_tbl_src, benchmark=bench)
    assert ftbl.loc[ftbl["channel_group"] == "Organic Search", "bench_form_level"].iloc[0] == "上昇"
    assert ftbl.loc[ftbl["channel_group"] == "Paid Search", "bench_form_level"].iloc[0] == "低下"
    psoc = ftbl.loc[ftbl["channel_group"] == "Paid Social"].iloc[0]
    assert bool(psoc["has_ga4_data"]) is False
    assert pd.isna(psoc["sessions"])
    assert pd.isna(psoc["untransitioned_lp"])

    # --- #1 & #2 & #4: 全ソース未取得日は None、共通日 GA4② 比較、全チャネル稼働日数の絞込不変性 ---
    a_row = master[master["term_id"] == "A-2026A"].iloc[0]
    empty_ga4 = pd.DataFrame(
        columns=[
            "date", "landing_page", "channel_group", "sessions",
            "total_users", "new_users", "engaged_sessions", "form_start", "application_submit",
        ]
    )
    empty_ads = pd.DataFrame(
        columns=[
            "date", "platform", "campaign_name", "course_id", "term_id",
            "impressions", "clicks", "cost_jpy", "platform_conversions",
        ]
    )
    empty_apps = pd.DataFrame(columns=["date", "course_id", "term_id", "applications"])
    res_nodata = analyze_term_dashboard(
        term_row=a_row,
        ga4_full_df=empty_ga4,
        ads_full_df=empty_ads,
        apps_full_df=empty_apps,
        start_date="2026-08-01",
        end_date="2026-08-03",
        selected_channels=None,
        reference_date="2026-10-31",
        master_df=master,
    )
    assert res_nodata.overall.actual_applications is None
    assert res_nodata.overall.has_ga4_data is False
    assert res_nodata.overall.has_apps_data is False

    # #2: 8/01 は両ソース共通（GA4②=20%）、8/02 は GA4 のみ異常日（GA4②=1%）→ 共通日 GA4② は 20% になること
    # #4: 期間外 6/30 は Organic Search のみ → Paid Search に絞っても overall.ga4_active_days=3 で不変
    ga4_mix = pd.DataFrame(
        [
            {
                "date": "2026-06-30", "landing_page": "/course-a/", "channel_group": "Organic Search",
                "sessions": 100, "total_users": 90, "new_users": 60, "engaged_sessions": 50,
                "form_start": 0, "application_submit": 0,
            },
            {
                "date": "2026-08-01", "landing_page": "/course-a/", "channel_group": "Organic Search",
                "sessions": 500, "total_users": 400, "new_users": 300, "engaged_sessions": 250,
                "form_start": 100, "application_submit": 20,
            },
            {
                "date": "2026-08-02", "landing_page": "/course-a/", "channel_group": "Organic Search",
                "sessions": 5000, "total_users": 4000, "new_users": 3000, "engaged_sessions": 2500,
                "form_start": 1000, "application_submit": 10,
            },
        ]
    )
    apps_mix = pd.DataFrame(
        [{"date": "2026-08-01", "course_id": "C001", "term_id": "A-2026A", "applications": 22}]
    )
    res_mix = analyze_term_dashboard(
        term_row=a_row,
        ga4_full_df=ga4_mix,
        ads_full_df=empty_ads,
        apps_full_df=apps_mix,
        start_date="2026-06-30",
        end_date="2026-08-02",
        selected_channels=["Paid Search"],
        reference_date="2026-10-31",
        master_df=master,
    )
    assert res_mix.overall.common_ga4_submit_completion_rate == pytest.approx(20 / 100)
    assert res_mix.overall.overall_actual_per_form_start_rate == pytest.approx(22 / 100)
    assert res_mix.overall.ga4_active_days == 3

    # --- #3: 同一 LP の募集期間重複日を SQL 集約と補助読込の両方から除外＋course_id 厳密照合 ---
    db_ov = tmp_path / "overlap.db"
    upsert_course_master(
        pd.DataFrame(
            [
                {
                    "term_id": "OV-1", "course_id": "C100", "course_name": "講座X",
                    "landing_page": "/course-x/", "term_name": "1st",
                    "recruitment_start": "2026-01-01", "recruitment_end": "2026-01-10",
                    "course_start": "2026-02-01", "target_applications": 100, "ad_budget_jpy": 100000,
                },
                {
                    "term_id": "OV-2", "course_id": "C100", "course_name": "講座X",
                    "landing_page": "/course-x/", "term_name": "2nd",
                    "recruitment_start": "2026-01-08", "recruitment_end": "2026-01-20",
                    "course_start": "2026-03-01", "target_applications": 100, "ad_budget_jpy": 100000,
                },
            ]
        ),
        db_path=db_ov,
    )
    upsert_ga4_daily(
        pd.DataFrame(
            [
                # OV-1 単独日
                {
                    "date": "2026-01-05", "landing_page": "/course-x/", "channel_group": "Organic Search",
                    "sessions": 100, "total_users": 90, "new_users": 60, "engaged_sessions": 50,
                    "form_start": 20, "application_submit": 4,
                },
                # OV-1 / OV-2 重複日（両回から除外されるべき）
                {
                    "date": "2026-01-09", "landing_page": "/course-x/", "channel_group": "Organic Search",
                    "sessions": 999, "total_users": 900, "new_users": 600, "engaged_sessions": 500,
                    "form_start": 200, "application_submit": 40,
                },
                # OV-2 単独日
                {
                    "date": "2026-01-15", "landing_page": "/course-x/", "channel_group": "Organic Search",
                    "sessions": 200, "total_users": 180, "new_users": 120, "engaged_sessions": 100,
                    "form_start": 40, "application_submit": 8,
                },
            ]
        ),
        db_path=db_ov,
    )
    upsert_applications_daily(
        pd.DataFrame(
            [
                {"date": "2026-01-15", "course_id": "C100", "term_id": "OV-2", "applications": 10},
                # 不正に course_id が異なる行（除外されるべき）
                {"date": "2026-01-15", "course_id": "C999", "term_id": "OV-2", "applications": 500},
            ]
        ),
        db_path=db_ov,
    )
    ch_ov = load_term_channel_funnel_summaries(db_ov, term_ids=["OV-1", "OV-2"])
    assert int(ch_ov.loc[ch_ov["term_id"] == "OV-1", "sessions"].sum()) == 100
    assert int(ch_ov.loc[ch_ov["term_id"] == "OV-2", "sessions"].sum()) == 200
    ov_all = load_term_ga4_overall_summaries(db_ov, term_ids=["OV-1", "OV-2"])
    assert int(ov_all.loc[ov_all["term_id"] == "OV-2", "active_days"].iloc[0]) == 1

    aux_ov = load_funnel_auxiliary_cached(str(db_ov), "OV-2", "2026-01-20")
    assert aux_ov["excluded_overlap_days"] == 1
    assert aux_ov["term_overall_actual_cvr"] == pytest.approx(10 / 200)

    # --- #5: 基準日前 7 日間にデータがない講座は過去値で代替せず算出不可 ---
    old_sess = pd.DataFrame([{"date": "2026-10-01", "sessions": 1500}])
    vol_stale = compute_funnel_volume_context(
        term_id="D-2026A",
        selected_period_total_sessions=1500,
        selected_period_ga4_days=1,
        term_all_ch_daily_sessions_df=old_sess,
        term_overall_actual_cvr=0.045,
        progress_row=pd.Series(
            {"term_state": "募集中", "remaining_days": 30, "required_daily_pace": 100.0, "recent_7d_avg": 50.0}
        ),
        completed_overall_summaries_df=pd.DataFrame(),
        reference_date="2026-10-31",
        term_recruitment_end="2026-11-30",
    )
    assert vol_stale.recent_7d_days == 0
    assert vol_stale.recent_7d_daily_sessions is None
    assert vol_stale.daily_session_gap_estimate is None

    # --- #6 & #7: 全ソース中抜け日の暦日 NaN 保持・終日欠損 7 日窓検知・合計線/日次点の低母数フラグ ---
    # 8/01〜8/10 のうち 8/03（中抜け）と 8/09（終日欠損）が全ソース欠損、8/04〜8/08 が 5 日障害
    gap_rows = []
    for d in [1, 2, 4, 5, 6, 7, 8, 10]:
        drop = 4 <= d <= 8
        gap_rows.append(
            {
                "date": f"2026-08-{d:02d}",
                "channel_group": "Organic Search",
                "sessions": 100.0,
                "form_start": 8.0 if d == 1 else 20.0,  # 8/01 は form_start=8 (<10 低母数)
                "application_submit": 1.0 if drop else 4.0,
                "form_start_rate": 0.08 if d == 1 else 0.20,
                "submit_completion_rate": (1.0 / 20.0) if drop else (4.0 / (8.0 if d == 1 else 20.0)),
                "channel_cvr": 0.01 if drop else 0.04,
            }
        )
    gap_df = pd.DataFrame(gap_rows)
    b_gap = build_funnel_timeseries_bundle(
        gap_df,
        granularity=GRANULARITY_DAILY,
        hide_unassigned=True,
        display_start_date="2026-08-01",
        display_end_date="2026-08-10",
    )
    # 8/03 と 8/09 が NaN 行として保持されていること
    tot_03 = b_gap.total_series_df[b_gap.total_series_df["date"] == "2026-08-03"]
    assert len(tot_03) == 1 and pd.isna(tot_03.iloc[0]["submit_completion_rate"])
    # #7: 8/01 の合計線および日次オーバーレイで低母数フラグが True
    tot_01 = b_gap.total_series_df[b_gap.total_series_df["date"] == "2026-08-01"].iloc[0]
    ov_01 = b_gap.daily_total_overlay_df[b_gap.daily_total_overlay_df["date"] == "2026-08-01"].iloc[0]
    assert bool(tot_01["is_low_n_submit"]) is True
    assert bool(ov_01["is_low_n_submit"]) is True

    # #6: 終日 8/09 が欠損でも [8/03〜8/09]（有効 5 日：8/04〜8/08 すべて障害、5/100=5.0%）を最小窓として拾えること
    worst_gap = find_lowest_completion_7d_window(
        gap_df,
        display_start_date="2026-08-01",
        display_end_date="2026-08-10",
        min_form_start=30,
        min_active_days=5,
    )
    assert worst_gap.available is True
    assert worst_gap.window_start == "2026-08-03"
    assert worst_gap.window_end == "2026-08-09"
    assert worst_gap.completion_rate == pytest.approx(5 / 100)

    # --- #8: 上下限縮小時に範囲外日付を安全にリセット ---
    st.session_state["test_range_key"] = (date(2026, 6, 1), date(2026, 8, 15))
    fallback = (date(2026, 7, 1), date(2026, 8, 10))
    sanitize_date_range_state(
        widget_key="test_range_key",
        min_avail="2026-07-01",
        max_avail="2026-08-10",
        fallback_range=fallback,
    )
    assert st.session_state["test_range_key"] == fallback


def test_evaluate_funnel_conclusion_volume_three_tiers():
    """入口ボリューム充足率が <70% で赤、70〜95% で黄、>=95% で緑になること（E-2027S 83.6% 誤赤の回帰防止）。"""
    from src.analytics.channel_metrics import (
        DashboardAnalysisResult,
        MissingAdContext,
        TermOverallSummary,
    )
    from src.analytics.funnel import FunnelVolumeContext
    from src.analytics.service import evaluate_funnel_conclusion

    overall = TermOverallSummary(
        term_id="E-2027S",
        course_name="AIビジネス基礎",
        start_date="2026-10-01",
        end_date="2026-10-31",
        actual_applications=1500,
        total_sessions=30000,
        total_ga4_form_start=6000,
        total_ga4_submit=1350,
        overall_actual_cvr=0.05,
        total_ad_cost_jpy=500000,
        ga4_measurement_rate=0.90,
        weekly_measurement_df=pd.DataFrame(),
        includes_out_of_period=False,
        ad_cost_missing_days=0,
        common_days=31,
        date_mismatch_days=0,
        overall_actual_per_form_start_rate=0.25,
        common_ga4_submit_completion_rate=0.225,
        has_ga4_data=True,
        ga4_active_days=31,
    )
    res = DashboardAnalysisResult(
        overall=overall,
        missing_ads=MissingAdContext(),
        channel_daily_df=pd.DataFrame(),
        channel_summary_df=pd.DataFrame(),
        paid_cpa_daily_df=pd.DataFrame(),
        paid_cpa_summary_df=pd.DataFrame(),
        platform_daily_df=pd.DataFrame(),
        platform_summary_df=pd.DataFrame(),
    )

    def _make_vol(ratio: float) -> FunnelVolumeContext:
        return FunnelVolumeContext(
            term_id="E-2027S",
            is_active_term=True,
            recent_7d_daily_sessions=1000.0 * ratio,
            recent_7d_days=7,
            recent_7d_window_end="2026-10-31",
            selected_period_avg_daily_sessions=1000.0,
            selected_period_active_days=31,
            required_daily_applications=50.0,
            recent_7d_daily_applications=45.0,
            term_overall_actual_cvr=0.05,
            required_daily_sessions_estimate=1000.0,
            daily_session_gap_estimate=1000.0 * (ratio - 1.0),
            daily_session_sufficiency_ratio=ratio,
            remaining_days=30,
            completed_avg_daily_sessions=1200.0,
            completed_term_count=5,
        )

    c_red = evaluate_funnel_conclusion(res, _make_vol(0.319), "AIビジネス基礎", ["Organic Search"])
    assert c_red.level == "danger"
    assert "大きく不足" in c_red.headline

    c_warn = evaluate_funnel_conclusion(res, _make_vol(0.836), "AIビジネス基礎", ["Organic Search"])
    assert c_warn.level == "warning"
    assert "やや下回っています" in c_warn.headline

    c_ok = evaluate_funnel_conclusion(res, _make_vol(0.98), "AIビジネス基礎", ["Organic Search"])
    assert c_ok.level == "ok"

    # #4 境界誤差許容: 0.70 - 1e-12 は赤ではなく黄、0.95 - 1e-12 は黄ではなく緑
    c_bound_70 = evaluate_funnel_conclusion(
        res, _make_vol(0.70 - 1e-12), "AIビジネス基礎", ["Organic Search"]
    )
    assert c_bound_70.level == "warning"

    c_bound_95 = evaluate_funnel_conclusion(
        res, _make_vol(0.95 - 1e-12), "AIビジネス基礎", ["Organic Search"]
    )
    assert c_bound_95.level == "ok"
