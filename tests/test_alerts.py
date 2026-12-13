"""O-1 アラート・通知（Push 層・検知ロジック・通知 I/F・CLI）の軽量合成単体テスト。

実データ・ダミー CSV には一切依存せず、pytest の tmp_path 上に独立した合成 SQLite DB を
構築して 6 パターン（正常・CVR・目標ペース・CPA＆欠損・クールダウン/昇格・通知I/F＆分離）を検証する。
"""

from __future__ import annotations

import ast
from datetime import date, timedelta
import io
import json
from pathlib import Path
from unittest import mock
from urllib import error as urllib_error

import pandas as pd
import pytest

from src.alerts.cli import main as cli_main
from src.alerts.config import load_alert_config
from src.alerts.evaluator import (
    evaluate_alerts_for_db,
    evaluate_alerts_with_coverage,
    evaluate_and_notify,
)
from src.alerts.models import (
    DELIVERY_MODE_DRY_RUN,
    DELIVERY_MODE_PULL_ONLY,
    DELIVERY_MODE_SLACK,
    DELIVERY_MODE_SUPPRESSED,
    DELIVERY_STATUS_FAILED,
    DELIVERY_STATUS_PREVIEWED,
    DELIVERY_STATUS_RECORDED,
    DELIVERY_STATUS_SENDING,
    DELIVERY_STATUS_SENT,
    DELIVERY_STATUS_SKIPPED,
    MODE_ALL,
    MODE_DAILY,
    MODE_WEEKLY,
    RULE_CPA_SPIKE,
    RULE_CVR_DROP,
    RULE_PACE_DEVIATION,
    SEVERITY_CRITICAL,
    SEVERITY_WARNING,
)
from src.alerts.notifier import (
    DryRunNotifier,
    MAX_SLACK_DETAIL_EVENTS,
    SlackWebhookNotifier,
    validate_slack_webhook_url,
)
from src.ui.page_alerts.helpers import build_rules_summary_df, evaluate_alert_banner
from src.db.repository import (
    count_unacknowledged_alerts,
    load_alert_history,
    update_alert_acknowledged,
    upsert_ads_daily,
    upsert_applications_daily,
    upsert_course_master,
    upsert_ga4_daily,
)
from src.db.schema import init_db


def _date_seq(start: str, days: int) -> list[str]:
    base = date.fromisoformat(start)
    return [(base + timedelta(days=i)).isoformat() for i in range(days)]


def _seed_synthetic_db(
    db_path: Path,
    *,
    master_rows: list[dict[str, object]],
    ga4_rows: list[dict[str, object]],
    ads_rows: list[dict[str, object]],
    app_rows: list[dict[str, object]],
) -> None:
    init_db(db_path)
    if master_rows:
        upsert_course_master(pd.DataFrame(master_rows), db_path=db_path)
    if ga4_rows:
        upsert_ga4_daily(pd.DataFrame(ga4_rows), db_path=db_path)
    if ads_rows:
        upsert_ads_daily(pd.DataFrame(ads_rows), db_path=db_path)
    if app_rows:
        upsert_applications_daily(pd.DataFrame(app_rows), db_path=db_path)


def _make_baseline_term_data(
    *,
    term_id: str = "SYN-01",
    course_id: str = "C-SYN",
    course_name: str = "合成テスト講座",
    lp: str = "/lp/syn-01",
    start_date: str = "2026-01-01",
    total_days: int = 40,
    elapsed_days: int = 25,
    target_apps: int = 400,
    ad_budget_jpy: int = 500_000,
    daily_apps: int = 10,
    daily_sessions: int = 200,
    daily_form_start: int = 40,
    daily_submit: int = 16,
    daily_ad_cost: int = 10_000,
    paid_submit_ratio: float = 0.5,
) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """安定推移する合成 1 募集回データ（Organic Search + Paid Search）を生成する。"""
    rec_start = date.fromisoformat(start_date)
    rec_end = rec_start + timedelta(days=total_days - 1)
    course_start = rec_end + timedelta(days=7)
    master = {
        "term_id": term_id,
        "course_id": course_id,
        "course_name": course_name,
        "landing_page": lp,
        "term_name": "2026期",
        "recruitment_start": rec_start.isoformat(),
        "recruitment_end": rec_end.isoformat(),
        "course_start": course_start.isoformat(),
        "target_applications": target_apps,
        "ad_budget_jpy": ad_budget_jpy,
    }
    dates = _date_seq(start_date, elapsed_days)
    ga4_rows: list[dict[str, object]] = []
    ads_rows: list[dict[str, object]] = []
    app_rows: list[dict[str, object]] = []

    paid_sess = daily_sessions // 2
    org_sess = daily_sessions - paid_sess
    paid_form = daily_form_start // 2
    org_form = daily_form_start - paid_form
    paid_sub = int(round(daily_submit * paid_submit_ratio))
    org_sub = daily_submit - paid_sub

    for d in dates:
        ga4_rows.append(
            {
                "date": d,
                "landing_page": lp,
                "channel_group": "Organic Search",
                "sessions": org_sess,
                "total_users": org_sess,
                "new_users": org_sess,
                "engaged_sessions": org_sess,
                "form_start": org_form,
                "application_submit": org_sub,
            }
        )
        ga4_rows.append(
            {
                "date": d,
                "landing_page": lp,
                "channel_group": "Paid Search",
                "sessions": paid_sess,
                "total_users": paid_sess,
                "new_users": paid_sess,
                "engaged_sessions": paid_sess,
                "form_start": paid_form,
                "application_submit": paid_sub,
            }
        )
        ads_rows.append(
            {
                "date": d,
                "platform": "Google広告",
                "campaign_name": f"{term_id}_search",
                "course_id": course_id,
                "term_id": term_id,
                "impressions": 1000,
                "clicks": 100,
                "cost_jpy": daily_ad_cost,
                "platform_conversions": paid_sub,
            }
        )
        app_rows.append(
            {
                "date": d,
                "course_id": course_id,
                "term_id": term_id,
                "applications": daily_apps,
            }
        )
    return master, ga4_rows, ads_rows, app_rows


# ---------------------------------------------------------------------------
# パターン 1: 正常系（非検知）
# ---------------------------------------------------------------------------
def test_normal_stable_term_produces_no_alerts(tmp_path: Path) -> None:
    db_path = tmp_path / "normal.db"
    master, ga4, ads, apps = _make_baseline_term_data(
        term_id="SYN-NORM",
        start_date="2026-01-01",
        total_days=40,
        elapsed_days=25,
        target_apps=400,
        ad_budget_jpy=500_000,
        daily_apps=10,  # 25日で250件 = 62.5% vs 線形62.5% (R=1.0)
        daily_ad_cost=10_000,  # 25日で25万 = 予算消化50%
    )
    _seed_synthetic_db(db_path, master_rows=[master], ga4_rows=ga4, ads_rows=ads, app_rows=apps)

    result = evaluate_and_notify(db_path, reference_date="2026-01-25", mode=MODE_ALL, dry_run=True)
    assert result.evaluated_terms == ("SYN-NORM",)
    assert result.all_events == ()
    assert result.critical_count == 0
    assert result.warning_count == 0
    assert result.delivery is not None
    assert result.delivery.delivery_status == DELIVERY_STATUS_SKIPPED


# ---------------------------------------------------------------------------
# パターン 2: CVR 悪化（Critical 急落 / Warning 中期 / Warning 継続 / 母数不足スキップ）
# ---------------------------------------------------------------------------
def test_cvr_critical_drop_warning_and_denominator_guard(tmp_path: Path) -> None:
    # 2a. 直近 3 日で ②申込完了率が 40% -> 15% に急落 => Critical
    db_crit = tmp_path / "cvr_crit.db"
    master, ga4, ads, apps = _make_baseline_term_data(
        term_id="SYN-CVR-C", start_date="2026-01-01", elapsed_days=25, daily_form_start=40, daily_submit=16
    )
    drop_dates = {"2026-01-23", "2026-01-24", "2026-01-25"}
    for row in ga4:
        if row["date"] in drop_dates:
            row["application_submit"] = 3  # 2チャネル計 6 / 40 = 15% (基準 40% 比 -62.5%, -25pt)
    _seed_synthetic_db(db_crit, master_rows=[master], ga4_rows=ga4, ads_rows=ads, app_rows=apps)

    _, _, events, _ = evaluate_alerts_for_db(db_crit, reference_date="2026-01-25")
    cvr_events = [e for e in events if e.rule_id == RULE_CVR_DROP and e.scope_key == "completion_rate"]
    assert len(cvr_events) == 1
    assert cvr_events[0].severity == SEVERITY_CRITICAL
    assert cvr_events[0].detail["trigger"] == "short_term_drop"
    assert "GA4" in cvr_events[0].metric_badge

    # 2b. 直近 7 日で緩やかに 40% -> 30% (-25%, -10pt) => 3日急落(-30%未満)には届かず Warning
    db_warn = tmp_path / "cvr_warn.db"
    master_w, ga4_w, ads_w, apps_w = _make_baseline_term_data(
        term_id="SYN-CVR-W", start_date="2026-01-01", elapsed_days=25, daily_form_start=40, daily_submit=16
    )
    warn_dates = set(_date_seq("2026-01-19", 7))
    for row in ga4_w:
        if row["date"] in warn_dates:
            row["application_submit"] = 6  # 2チャネル計 12 / 40 = 30% (-25%, -10pt)
    _seed_synthetic_db(db_warn, master_rows=[master_w], ga4_rows=ga4_w, ads_rows=ads_w, app_rows=apps_w)

    _, _, events_w, _ = evaluate_alerts_for_db(db_warn, reference_date="2026-01-25")
    cvr_w = [e for e in events_w if e.rule_id == RULE_CVR_DROP and e.scope_key == "completion_rate"]
    assert len(cvr_w) == 1
    assert cvr_w[0].severity == SEVERITY_WARNING
    assert cvr_w[0].detail["trigger"] == "rolling_7d_drop"

    # 2c. 継続的（じわじわ）悪化: 35日かけて段階的に低下し、直前14日との差は小さいが募集累計比で明確に悪化 => Warning (sustained_drop)
    db_sust = tmp_path / "cvr_sust.db"
    master_s, ga4_s, ads_s, apps_s = _make_baseline_term_data(
        term_id="SYN-CVR-S",
        start_date="2026-01-01",
        total_days=50,
        elapsed_days=35,
        target_apps=500,
        ad_budget_jpy=800_000,
        daily_form_start=40,
        daily_submit=20,  # 初期 50%
    )
    # Day 1-14: 50% (sub=20), Day 15-28: 35% (sub=14), Day 29-35: 32.5% (sub=13)
    # -> 直近7日(32.5%) vs 直前14日(35%)は相対 -7.1%（通常Warning未満）だが、
    #    募集累計(Day 1-28 = 42.5%)比では相対 -23.5% / -10.0pt で継続悪化 Warning!
    mid_dates = set(_date_seq("2026-01-15", 14))
    late_dates = set(_date_seq("2026-01-29", 7))
    for row in ga4_s:
        if row["date"] in mid_dates:
            row["application_submit"] = 7
        elif row["date"] in late_dates:
            row["application_submit"] = 7 if row["channel_group"] == "Organic Search" else 6
    _seed_synthetic_db(db_sust, master_rows=[master_s], ga4_rows=ga4_s, ads_rows=ads_s, app_rows=apps_s)

    _, _, events_s, _ = evaluate_alerts_for_db(db_sust, reference_date="2026-02-04")
    cvr_s = [e for e in events_s if e.rule_id == RULE_CVR_DROP and e.scope_key == "completion_rate"]
    assert len(cvr_s) == 1
    assert cvr_s[0].severity == SEVERITY_WARNING
    assert cvr_s[0].detail["trigger"] == "sustained_drop"

    # 2d. 母数不足ガード（直近 3 日の form_start 合計 = 12 < 30）=> 非検知
    db_small = tmp_path / "cvr_small.db"
    master_sm, ga4_sm, ads_sm, apps_sm = _make_baseline_term_data(
        term_id="SYN-CVR-SM", start_date="2026-01-01", elapsed_days=25, daily_form_start=4, daily_submit=2
    )
    for row in ga4_sm:
        if row["date"] in drop_dates:
            row["application_submit"] = 0
    _seed_synthetic_db(db_small, master_rows=[master_sm], ga4_rows=ga4_sm, ads_rows=ads_sm, app_rows=apps_sm)

    _, _, events_sm, _ = evaluate_alerts_for_db(db_small, reference_date="2026-01-25")
    assert not any(e.rule_id == RULE_CVR_DROP for e in events_sm)


# ---------------------------------------------------------------------------
# パターン 3: 目標ペース乖離（Critical / 締切近接 / Warning / 初期ガード / 終了済み除外）
# ---------------------------------------------------------------------------
def test_pace_deviation_boundaries_and_guards(tmp_path: Path) -> None:
    db_path = tmp_path / "pace.db"
    masters, ga4s, adss, appss = [], [], [], []

    # 1. R < 0.80 (大幅遅れ -> Critical): 20/40日経過(50%), 達成率 35% -> R = 0.70
    m1, g1, a1, p1 = _make_baseline_term_data(
        term_id="PACE-CRIT", course_id="C1", lp="/lp/p1",
        start_date="2026-01-01", total_days=40, elapsed_days=20, target_apps=400, daily_apps=7,
    )
    # 2. R = 0.86 & 残10日 (締切近接遅れ -> Critical): 30/40日(75%), 達成率 64.5% (258件)
    m2, g2, a2, p2 = _make_baseline_term_data(
        term_id="PACE-NEAR", course_id="C2", lp="/lp/p2",
        start_date="2025-12-22", total_days=40, elapsed_days=30, target_apps=400, daily_apps=8,
    )
    # 調整: 30*8=240 -> 60% / 75% = 0.80、あと18件足して258件 -> 64.5% / 75% = 0.86
    p2[-1]["applications"] = 26

    # 3. R = 0.88 & 残20日 (中盤遅れ -> Warning): 20/40日(50%), 達成率 44% (176件)
    m3, g3, a3, p3 = _make_baseline_term_data(
        term_id="PACE-WARN", course_id="C3", lp="/lp/p3",
        start_date="2026-01-01", total_days=40, elapsed_days=20, target_apps=400, daily_apps=8,
    )
    p3[-1]["applications"] = 24  # 19*8 + 24 = 176 -> 44% / 50% = 0.88

    # 4. 初期ガード内（経過5日 < 7日）-> 非検知
    m4, g4, a4, p4 = _make_baseline_term_data(
        term_id="PACE-EARLY", course_id="C4", lp="/lp/p4",
        start_date="2026-01-16", total_days=40, elapsed_days=5, target_apps=400, daily_apps=1,
    )

    # 5. 募集終了済み（2025-12-31 終了）-> 評価対象外
    m5, g5, a5, p5 = _make_baseline_term_data(
        term_id="PACE-DONE", course_id="C5", lp="/lp/p5",
        start_date="2025-11-22", total_days=40, elapsed_days=40, target_apps=400, daily_apps=5,
    )

    for m, g, a, p in ((m1, g1, a1, p1), (m2, g2, a2, p2), (m3, g3, a3, p3), (m4, g4, a4, p4), (m5, g5, a5, p5)):
        masters.append(m)
        ga4s.extend(g)
        adss.extend(a)
        appss.extend(p)

    _seed_synthetic_db(db_path, master_rows=masters, ga4_rows=ga4s, ads_rows=adss, app_rows=appss)

    _, evaluated_terms, events, _ = evaluate_alerts_for_db(db_path, reference_date="2026-01-20")
    assert "PACE-DONE" not in evaluated_terms

    pace_by_term = {e.term_id: e for e in events if e.rule_id == RULE_PACE_DEVIATION}
    assert pace_by_term["PACE-CRIT"].severity == SEVERITY_CRITICAL
    assert pace_by_term["PACE-CRIT"].detail["trigger"] == "severe_pace_delay"
    assert pace_by_term["PACE-NEAR"].severity == SEVERITY_CRITICAL
    assert pace_by_term["PACE-NEAR"].detail["trigger"] == "near_deadline_delay"
    assert pace_by_term["PACE-WARN"].severity == SEVERITY_WARNING
    assert "PACE-EARLY" not in pace_by_term
    assert "PACE-DONE" not in pace_by_term


# ---------------------------------------------------------------------------
# パターン 4: CPA 高騰・広告欠損日両側除外・CVゼロ浪費・予算超過/先行・上限CPA
# ---------------------------------------------------------------------------
def test_cpa_spike_missing_ad_day_zero_cv_and_budget(tmp_path: Path) -> None:
    # 4a. CPA 急騰 (+65% -> Critical) かつ 広告欠損日1日混在でも 0 補完せず正確に評価
    db_cpa = tmp_path / "cpa_spike.db"
    master, ga4, ads, apps = _make_baseline_term_data(
        term_id="CPA-SPIKE", start_date="2026-01-01", elapsed_days=25,
        daily_ad_cost=10_000, daily_submit=16, paid_submit_ratio=0.5, ad_budget_jpy=600_000,
    )
    # 直近7日のうち1日を広告欠損日（行なし）にし、残り6日で広告費 16,500円/日（CPA 1250 -> 2062.5: +65%、6日合計 99,000円 >= 50,000円）
    recent_7 = _date_seq("2026-01-19", 7)
    missing_day = "2026-01-22"
    ads_filtered = []
    for row in ads:
        if row["date"] == missing_day:
            continue
        if row["date"] in recent_7:
            row["cost_jpy"] = 16_500
        ads_filtered.append(row)
    _seed_synthetic_db(db_cpa, master_rows=[master], ga4_rows=ga4, ads_rows=ads_filtered, app_rows=apps)

    _, _, events, _ = evaluate_alerts_for_db(db_cpa, reference_date="2026-01-25")
    cpa_ev = [e for e in events if e.rule_id == RULE_CPA_SPIKE and e.scope_key == "Paid Search"]
    assert len(cpa_ev) == 1
    assert cpa_ev[0].severity == SEVERITY_CRITICAL
    # 欠損日1日が両側除外されているため、有効日数は 6 日（7 日ではない）かつ広告費は 99,000 円・申込は 48 件
    assert cpa_ev[0].detail["recent_active_days"] == 6
    assert cpa_ev[0].detail["recent_cost_jpy"] == 99_000
    assert cpa_ev[0].detail["recent_submits"] == 48
    assert pytest.approx(cpa_ev[0].current_value, rel=1e-3) == 2062.5

    # 4b. CV ゼロ浪費（広告費 70,000 円 & GA4 本申込 0 件：独立 scope Paid Search:zero_cv）＆ 予算超過（125%）=> 両方 Critical
    db_zero = tmp_path / "cpa_zero.db"
    m_z, g_z, a_z, p_z = _make_baseline_term_data(
        term_id="CPA-ZERO", start_date="2026-01-01", elapsed_days=25,
        daily_ad_cost=10_000, ad_budget_jpy=200_000,  # 累積 250,000 > 200,000 (125%)
    )
    for row in g_z:
        if row["channel_group"] == "Paid Search" and row["date"] in recent_7:
            row["application_submit"] = 0
    _seed_synthetic_db(db_zero, master_rows=[m_z], ga4_rows=g_z, ads_rows=a_z, app_rows=p_z)

    _, _, events_z, _ = evaluate_alerts_for_db(db_zero, reference_date="2026-01-25")
    by_scope = {e.scope_key: e for e in events_z if e.rule_id == RULE_CPA_SPIKE}
    assert by_scope["Paid Search:zero_cv"].severity == SEVERITY_CRITICAL
    assert by_scope["Paid Search:zero_cv"].detail["trigger"] == "zero_cv_spend"
    assert by_scope["budget"].severity == SEVERITY_CRITICAL
    assert by_scope["budget"].detail["trigger"] == "budget_overrun"

    # 4c. 予算消化先行（消化 75% vs 達成率 50% -> +25pt >= +20pt）=> Warning
    db_ahead = tmp_path / "budget_ahead.db"
    m_a, g_a, a_a, p_a = _make_baseline_term_data(
        term_id="BUDGET-AHEAD", start_date="2026-01-01", total_days=40, elapsed_days=20,
        target_apps=400, daily_apps=10,  # 達成 50%
        ad_budget_jpy=200_000, daily_ad_cost=7_500,  # 20日=150,000 -> 消化 75%
    )
    _seed_synthetic_db(db_ahead, master_rows=[m_a], ga4_rows=g_a, ads_rows=a_a, app_rows=p_a)
    _, _, events_a, _ = evaluate_alerts_for_db(db_ahead, reference_date="2026-01-20")
    budget_ev = [e for e in events_a if e.rule_id == RULE_CPA_SPIKE and e.scope_key == "budget"]
    assert len(budget_ev) == 1
    assert budget_ev[0].severity == SEVERITY_WARNING
    assert budget_ev[0].detail["trigger"] == "budget_ahead_of_achievement"


# ---------------------------------------------------------------------------
# パターン 5: 配信モード・クールダウン抑止・Warning -> Critical エスカレーション
# ---------------------------------------------------------------------------
def test_mode_filtering_cooldown_suppression_and_escalation(tmp_path: Path) -> None:
    db_path = tmp_path / "cooldown.db"
    # まず Warning 状態（PACE: R = 0.88, 残20日）を作る
    m, g, a, p = _make_baseline_term_data(
        term_id="CD-01", start_date="2026-01-01", total_days=40, elapsed_days=20,
        target_apps=400, daily_apps=8,
    )
    p[-1]["applications"] = 24  # 176件 (44% vs 50% -> R=0.88: Warning)
    _seed_synthetic_db(db_path, master_rows=[m], ga4_rows=g, ads_rows=a, app_rows=p)

    # 1. daily モードでは Warning は Push 送信せず recorded_only（pull_only / recorded）になる
    res_daily = evaluate_and_notify(db_path, reference_date="2026-01-20", mode=MODE_DAILY, dry_run=True)
    assert len(res_daily.notifiable_events) == 0
    assert len(res_daily.recorded_only_events) == 1
    assert res_daily.recorded_only_events[0].severity == SEVERITY_WARNING

    hist = load_alert_history(db_path)
    assert len(hist) == 1
    assert hist.iloc[0]["delivery_mode"] == DELIVERY_MODE_PULL_ONLY
    assert hist.iloc[0]["delivery_status"] == DELIVERY_STATUS_RECORDED

    # 2. weekly モード（モック送信）で Warning を送信 -> sent 記録
    class _FakeSlackNotifier:
        delivery_mode = DELIVERY_MODE_SLACK

        def __init__(self) -> None:
            self.sent_batches: list[list[str]] = []

        def send(self, events, *, mode, reference_date, escalated_fingerprints=()):
            from src.alerts.models import DeliveryResult

            self.sent_batches.append([e.fingerprint for e in events])
            return DeliveryResult(
                delivery_mode=DELIVERY_MODE_SLACK,
                delivery_status=DELIVERY_STATUS_SENT if events else DELIVERY_STATUS_SKIPPED,
                sent_count=len(events),
                payload={"count": len(events)},
                preview_text="ok",
            )

    fake_slack = _FakeSlackNotifier()
    res_week1 = evaluate_and_notify(
        db_path, reference_date="2026-01-20", mode=MODE_WEEKLY, dry_run=False, notifier=fake_slack
    )
    assert len(res_week1.notifiable_events) == 1
    assert res_week1.notifiable_events[0].severity == SEVERITY_WARNING

    # 3. 3 日後（2026-01-23）に同じ Warning（クールダウン 7 日未満）-> 抑止される
    extra_dates = ["2026-01-21", "2026-01-22", "2026-01-23"]
    upsert_applications_daily(
        pd.DataFrame(
            [{"date": d, "course_id": "C-SYN", "term_id": "CD-01", "applications": 9} for d in extra_dates]
        ),
        db_path=db_path,
    )
    # 累積 176 + 27 = 203 (50.75% vs 23/40=57.5% -> R=0.883: 引き続き Warning)
    res_week2 = evaluate_and_notify(
        db_path, reference_date="2026-01-23", mode=MODE_WEEKLY, dry_run=False, notifier=fake_slack
    )
    assert len(res_week2.notifiable_events) == 0
    assert len(res_week2.suppressed_events) == 1
    assert res_week2.suppressed_events[0].event.fingerprint == "pace_deviation:CD-01:pace"

    # 4. さらに 2 日後（2026-01-25）申込が 0 件で悪化し R < 0.80 (Critical) -> クールダウン中でもエスカレーション即時通知！
    upsert_applications_daily(
        pd.DataFrame(
            [
                {"date": "2026-01-24", "course_id": "C-SYN", "term_id": "CD-01", "applications": 0},
                {"date": "2026-01-25", "course_id": "C-SYN", "term_id": "CD-01", "applications": 0},
            ]
        ),
        db_path=db_path,
    )
    # 累積 203 / 400 = 50.75% vs 25/40 = 62.5% -> R = 0.812 なのであと 1 日 0 件で 26/40=65% -> R = 0.781 < 0.80
    upsert_applications_daily(
        pd.DataFrame([{"date": "2026-01-26", "course_id": "C-SYN", "term_id": "CD-01", "applications": 0}]),
        db_path=db_path,
    )
    res_esc = evaluate_and_notify(
        db_path, reference_date="2026-01-26", mode=MODE_DAILY, dry_run=False, notifier=fake_slack
    )
    assert len(res_esc.notifiable_events) == 1
    assert res_esc.notifiable_events[0].severity == SEVERITY_CRITICAL
    assert "pace_deviation:CD-01:pace" in res_esc.escalated_fingerprints


# ---------------------------------------------------------------------------
# パターン 6: 通知 I/F・セキュリティ・TOML 外出し・CLI・Push/Pull 分離
# ---------------------------------------------------------------------------
def test_notifier_security_mock_http_toml_cli_and_no_streamlit_import(tmp_path: Path) -> None:
    # 6a. Webhook URL バリデーション（SSRF 防止・エラー文に秘密 URL 非露出）
    secret_bad_url = "http://evil.example.com/services/SECRET_TOKEN_XYZ"
    with pytest.raises(ValueError) as exc_info:
        validate_slack_webhook_url(secret_bad_url)
    assert "SECRET_TOKEN_XYZ" not in str(exc_info.value)

    with pytest.raises(ValueError):
        validate_slack_webhook_url("https://example.com/services/T00/B00/XXX")

    valid_url = "https://hooks.slack.com/services/T00000000/B00000000/SECRET_TEST_TOKEN"
    assert validate_slack_webhook_url(valid_url) == valid_url

    # 6b. カスタム TOML で上限 CPA を設定し、設定外出しが反映されることを検証
    custom_toml = tmp_path / "custom_rules.toml"
    custom_toml.write_text(
        "[cpa]\nmax_cpa_jpy_default = 1000\n",
        encoding="utf-8",
    )
    cfg = load_alert_config(custom_toml)
    assert cfg.cpa.max_cpa_jpy_default == 1000

    db_path = tmp_path / "cli_and_slack.db"
    m, g, a, p = _make_baseline_term_data(
        term_id="CFG-01", start_date="2026-01-01", elapsed_days=25, daily_ad_cost=10_000
    )
    # CPA = 10,000 / 8 = 1,250 円 > 設定上限 1,000 円 -> Critical
    _seed_synthetic_db(db_path, master_rows=[m], ga4_rows=g, ads_rows=a, app_rows=p)

    # 6c. SlackWebhookNotifier 成功＆HTTP 500 失敗（URL 非露出）のモック検証
    slack_notifier = SlackWebhookNotifier(webhook_url=valid_url, timeout_seconds=5.0)

    class _MockResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    with mock.patch("urllib.request.urlopen", return_value=_MockResp()) as mock_open:
        res_ok = evaluate_and_notify(
            db_path,
            reference_date="2026-01-25",
            mode=MODE_DAILY,
            dry_run=False,
            config_path=custom_toml,
            notifier=slack_notifier,
        )
        assert mock_open.called
        assert res_ok.delivery is not None
        assert res_ok.delivery.delivery_status == DELIVERY_STATUS_SENT
        assert res_ok.delivery.sent_count == 1
        sent_req = mock_open.call_args[0][0]
        sent_body = json.loads(sent_req.data.decode("utf-8"))
        assert "blocks" in sent_body

    # HTTP 500 失敗時もクラッシュせず failed として安全記録・秘密トークン非露出（別 DB でクールダウン非干渉検証）
    db_fail_http = tmp_path / "cli_and_slack_fail.db"
    _seed_synthetic_db(db_fail_http, master_rows=[m], ga4_rows=g, ads_rows=a, app_rows=p)
    http_err = urllib_error.HTTPError(valid_url, 500, "Server Error", hdrs=None, fp=io.BytesIO(b"err"))
    with mock.patch("urllib.request.urlopen", side_effect=http_err):
        res_fail = evaluate_and_notify(
            db_fail_http,
            reference_date="2026-01-25",
            mode=MODE_DAILY,
            dry_run=False,
            config_path=custom_toml,
            notifier=slack_notifier,
        )
        assert res_fail.delivery is not None
        assert res_fail.delivery.delivery_status == DELIVERY_STATUS_FAILED
        assert res_fail.delivery.error_message is not None
        assert "500" in res_fail.delivery.error_message
        assert "SECRET_TEST_TOKEN" not in res_fail.delivery.error_message

    # 6d. 確認済み更新と未確認カウント
    hist = load_alert_history(db_path)
    first_id = int(hist.iloc[0]["id"])
    counts_before = count_unacknowledged_alerts(db_path)
    assert counts_before["critical"] >= 1
    assert update_alert_acknowledged(first_id, True, db_path=db_path) is True

    # 6e. CLI ドライラン実行（exit code 0）
    exit_code = cli_main(
        [
            "--db-path",
            str(db_path),
            "--config",
            str(custom_toml),
            "--reference-date",
            "2026-01-25",
            "--mode",
            "daily",
            "--dry-run",
        ]
    )
    assert exit_code == 0

    # 6f. Push 層（src/alerts 配下）が streamlit を一切 import していないことを AST で保証
    alerts_dir = Path("src/alerts")
    for py_file in alerts_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("streamlit"), f"{py_file} imports streamlit"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("streamlit"), f"{py_file} imports from streamlit"


def test_default_toml_config_loads_cleanly() -> None:
    cfg = load_alert_config()
    assert cfg.general.active_terms_only is True
    assert cfg.general.cooldown_days_critical_by_rule[RULE_CVR_DROP] == 2
    assert cfg.general.cooldown_days_critical_by_rule[RULE_CPA_SPIKE] == 5
    assert cfg.general.cooldown_days_critical_by_rule[RULE_PACE_DEVIATION] == 7
    assert cfg.general.pace_near_deadline_cooldown_days == 3
    assert cfg.cvr.completion_rate.critical_window_days == 3
    assert cfg.cvr.channel_form_start_rate.enabled is True
    assert cfg.pace.critical_pace_index == pytest.approx(0.80)
    assert cfg.cpa.spike_exclude_initial_days == 7
    assert cfg.cpa.critical_relative_increase == pytest.approx(0.60)
    assert cfg.cpa.critical_baseline_min_submits == 30
    assert DryRunNotifier().delivery_mode == DELIVERY_MODE_DRY_RUN


def test_sustained_cpa_increase_and_invalid_toml_rejected(tmp_path: Path) -> None:
    # 継続的 CPA 悪化（初動7日除外後の募集累計ベースライン比）:
    # Day 1-14 CPA=1000 (初動 Day1-7 除外 → Day8-14 が 1000円), Day 15-28 CPA=1300, Day 29-35 CPA=1520
    # -> 直近7日(1520) vs 直前14日(1300) は +16.9%(通常Warning未満) だが、
    #    初動除外後の募集累計(Day 8-28 平均 1200)比では +26.7% >= +25% で sustained_cpa_increase Warning!
    db_path = tmp_path / "cpa_sust.db"
    m, g, a, p = _make_baseline_term_data(
        term_id="CPA-SUST",
        start_date="2026-01-01",
        total_days=50,
        elapsed_days=35,
        target_apps=500,
        ad_budget_jpy=1_000_000,
        daily_submit=16,  # paid_sub = 8/日
        daily_ad_cost=8_000,  # Day 1-14: 8000 / 8 = 1000円
    )
    mid_dates = set(_date_seq("2026-01-15", 14))
    late_dates = set(_date_seq("2026-01-29", 7))
    for row in a:
        if row["date"] in mid_dates:
            row["cost_jpy"] = 10_400  # 1300円
        elif row["date"] in late_dates:
            row["cost_jpy"] = 12_160  # 1520円
    _seed_synthetic_db(db_path, master_rows=[m], ga4_rows=g, ads_rows=a, app_rows=p)

    _, _, events, _ = evaluate_alerts_for_db(db_path, reference_date="2026-02-04")
    cpa_ev = [e for e in events if e.rule_id == RULE_CPA_SPIKE and e.scope_key == "Paid Search"]
    assert len(cpa_ev) == 1
    assert cpa_ev[0].severity == SEVERITY_WARNING
    assert cpa_ev[0].detail["trigger"] == "sustained_cpa_increase"
    assert cpa_ev[0].detail["baseline_range"] == "2026-01-08〜2026-01-28"

    # 不正な TOML（critical_min_active_days > critical_window_days）は ValueError で弾く
    bad_toml = tmp_path / "bad_rules.toml"
    bad_toml.write_text(
        "[cvr.completion_rate]\ncritical_window_days = 3\ncritical_min_active_days = 5\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_alert_config(bad_toml)


# ---------------------------------------------------------------------------
# Codex レビュー指摘（#1〜#6）の回帰テスト
# ---------------------------------------------------------------------------
def test_codex_regression_atomic_sending_reservation_blocks_concurrent_duplicate(tmp_path: Path) -> None:
    """#1: 送信中（sending 予約状態）に同時実行が重なっても二重送信されないこと。"""
    db_path = tmp_path / "concurrent.db"
    m, g, a, p = _make_baseline_term_data(
        term_id="CONC-01", start_date="2026-01-01", total_days=40, elapsed_days=20,
        target_apps=400, daily_apps=5,  # R = 0.50 -> Critical
    )
    _seed_synthetic_db(db_path, master_rows=[m], ga4_rows=g, ads_rows=a, app_rows=p)

    nested_results = []
    send_calls = 0

    class _ConcurrentTriggerNotifier:
        delivery_mode = DELIVERY_MODE_SLACK

        def send(self, events, *, mode, reference_date, escalated_fingerprints=()):
            from src.alerts.models import DeliveryResult

            nonlocal send_calls
            if events:
                send_calls += 1
            # 1 回目の HTTP 送信の最中に、別ワーカーが同時起動した状況を再現
            if send_calls == 1 and events:
                hist_mid = load_alert_history(db_path)
                assert any(hist_mid["delivery_status"] == DELIVERY_STATUS_SENDING)
                nested_res = evaluate_and_notify(
                    db_path,
                    reference_date=reference_date,
                    mode=mode,
                    dry_run=False,
                    notifier=self,
                )
                nested_results.append(nested_res)
            return DeliveryResult(
                delivery_mode=DELIVERY_MODE_SLACK,
                delivery_status=DELIVERY_STATUS_SENT if events else DELIVERY_STATUS_SKIPPED,
                sent_count=len(events),
                delivered_fingerprints=tuple(e.fingerprint for e in events),
            )

    res1 = evaluate_and_notify(
        db_path,
        reference_date="2026-01-20",
        mode=MODE_DAILY,
        dry_run=False,
        notifier=_ConcurrentTriggerNotifier(),
    )
    assert send_calls == 1
    assert len(res1.notifiable_events) == 1
    assert len(nested_results) == 1
    assert len(nested_results[0].notifiable_events) == 0
    assert len(nested_results[0].suppressed_events) == 1


def test_codex_regression_omitted_events_over_15_not_suppressed_by_cooldown(tmp_path: Path) -> None:
    """#2: Slack 本文上限（15 件）を超えた 16 件目以降は recorded 扱いとなり、次回クールダウンで抑止されないこと。"""
    db_path = tmp_path / "over15.db"
    masters, ga4s, adss, appss = [], [], [], []
    total_terms = MAX_SLACK_DETAIL_EVENTS + 2  # 17 講座それぞれで Pace Critical を 1 件ずつ発生
    for i in range(total_terms):
        tid = f"OV-{i:02d}"
        m, g, a, p = _make_baseline_term_data(
            term_id=tid,
            course_id=f"C-{i:02d}",
            course_name=f"講座{i:02d}",
            lp=f"/lp/ov-{i:02d}",
            start_date="2026-01-01",
            total_days=40,
            elapsed_days=20,
            target_apps=400,
            daily_apps=5,  # R = 0.50 -> Critical
            ad_budget_jpy=500_000,
            daily_ad_cost=5_000,
        )
        masters.append(m)
        ga4s.extend(g)
        adss.extend(a)
        appss.extend(p)
    _seed_synthetic_db(db_path, master_rows=masters, ga4_rows=ga4s, ads_rows=adss, app_rows=appss)

    valid_url = "https://hooks.slack.com/services/T00/B00/TOKEN123"
    notifier = SlackWebhookNotifier(webhook_url=valid_url)

    class _MockResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    with mock.patch("urllib.request.urlopen", return_value=_MockResp()):
        res1 = evaluate_and_notify(
            db_path, reference_date="2026-01-20", mode=MODE_DAILY, dry_run=False, notifier=notifier
        )
        assert len(res1.notifiable_events) == total_terms
        assert res1.delivery is not None
        assert res1.delivery.sent_count == MAX_SLACK_DETAIL_EVENTS
        assert len(res1.delivery.delivered_fingerprints) == MAX_SLACK_DETAIL_EVENTS

        hist1 = load_alert_history(db_path, limit=100)
        sent_rows = hist1[hist1["delivery_status"] == DELIVERY_STATUS_SENT]
        rec_rows = hist1[hist1["delivery_status"] == DELIVERY_STATUS_RECORDED]
        assert len(sent_rows) == MAX_SLACK_DETAIL_EVENTS
        assert len(rec_rows) == 2

        # 同日に再実行すると、先頭 15 件はクールダウン抑止され、前回省略された 2 件のみが送信対象になる
        res2 = evaluate_and_notify(
            db_path, reference_date="2026-01-20", mode=MODE_DAILY, dry_run=False, notifier=notifier
        )
        assert len(res2.suppressed_events) == MAX_SLACK_DETAIL_EVENTS
        assert len(res2.notifiable_events) == 2
        assert res2.delivery is not None
        assert res2.delivery.sent_count == 2


def test_codex_regression_missing_apps_guard_failed_banner_unassigned_only_and_coverage_banner(
    tmp_path: Path,
) -> None:
    """#3/#4/#5/#6: 申込欠損時の予算先行保留・失敗Criticalのバナー集計・Unassigned除外・全スキップ時グレーバナーを検証。"""
    # #3: 申込データに一部欠損日がある場合は予算消化先行 Warning を誤発火させない
    db_miss = tmp_path / "miss_apps.db"
    m, g, a, p = _make_baseline_term_data(
        term_id="MISS-APP",
        start_date="2026-01-01",
        total_days=40,
        elapsed_days=20,
        target_apps=400,
        daily_apps=10,
        ad_budget_jpy=200_000,
        daily_ad_cost=7_500,  # 予算消化 75%
    )
    # 末尾 6 日分の申込データを欠落させる（取得 14 日分=140件=35% だが欠損 6 日あり）
    p_partial = p[:14]
    _seed_synthetic_db(db_miss, master_rows=[m], ga4_rows=g, ads_rows=a, app_rows=p_partial)
    _, _, events_m, _, cov_m = evaluate_alerts_with_coverage(db_miss, reference_date="2026-01-20")
    assert not any(e.rule_id == RULE_CPA_SPIKE and e.scope_key == "budget" for e in events_m)
    assert any("予算消化先行" in r and "欠損" in r for r in cov_m.skipped_reasons)

    # #4: Slack 送信失敗（failed）の Critical が未確認件数（トップ画面誘導バナー用）に含まれること
    db_fail = tmp_path / "fail_banner.db"
    m_f, g_f, a_f, p_f = _make_baseline_term_data(
        term_id="FAIL-CRIT", start_date="2026-01-01", total_days=40, elapsed_days=20,
        target_apps=400, daily_apps=5,  # Critical
    )
    _seed_synthetic_db(db_fail, master_rows=[m_f], ga4_rows=g_f, ads_rows=a_f, app_rows=p_f)
    valid_url = "https://hooks.slack.com/services/T00/B00/FAILTOKEN"
    http_err = urllib_error.HTTPError(valid_url, 500, "Err", hdrs=None, fp=io.BytesIO(b"err"))
    with mock.patch("urllib.request.urlopen", side_effect=http_err):
        res_f = evaluate_and_notify(
            db_fail,
            reference_date="2026-01-20",
            mode=MODE_DAILY,
            dry_run=False,
            notifier=SlackWebhookNotifier(webhook_url=valid_url),
        )
    assert res_f.delivery is not None and res_f.delivery.delivery_status == DELIVERY_STATUS_FAILED
    counts_fail = count_unacknowledged_alerts(db_fail, reference_date="2026-01-20")
    assert counts_fail["critical"] == 1

    # #5: Unassigned 行のみのデータでは Unassigned 除外設定時に判定保留となり誤検知しない
    db_un = tmp_path / "unassigned_only.db"
    m_u, g_u, a_u, p_u = _make_baseline_term_data(
        term_id="UN-ONLY", start_date="2026-01-01", elapsed_days=25, daily_form_start=40, daily_submit=16
    )
    # 全行を Unassigned に置き換え、直近3日を急落させる
    g_unassigned = []
    for row in g_u:
        if row["channel_group"] == "Organic Search":
            r_copy = dict(row)
            r_copy["channel_group"] = "Unassigned"
            r_copy["form_start"] = 40
            r_copy["application_submit"] = 1 if row["date"] >= "2026-01-23" else 16
            g_unassigned.append(r_copy)
    _seed_synthetic_db(db_un, master_rows=[m_u], ga4_rows=g_unassigned, ads_rows=[], app_rows=p_u)
    _, _, events_u, _, cov_u = evaluate_alerts_with_coverage(db_un, reference_date="2026-01-25")
    assert not any(e.rule_id == RULE_CVR_DROP for e in events_u)
    assert any("Unassigned" in r for r in cov_u.skipped_reasons)

    # #6: 経過3日・データ不足で全ルール判定保留時は冒頭バナーが ⬜ info（緑にしない）になること
    db_early = tmp_path / "all_skipped.db"
    m_e, g_e, a_e, p_e = _make_baseline_term_data(
        term_id="EARLY-03",
        start_date="2026-01-01",
        total_days=40,
        elapsed_days=3,
        target_apps=400,
        ad_budget_jpy=0,  # 予算設定なし -> 予算チェックも対象外
        daily_apps=5,
        daily_sessions=20,
        daily_form_start=4,
        daily_submit=1,
    )
    _seed_synthetic_db(db_early, master_rows=[m_e], ga4_rows=g_e, ads_rows=[], app_rows=p_e)
    ref_e, terms_e, events_e, _, cov_e = evaluate_alerts_with_coverage(db_early, reference_date="2026-01-03")
    assert events_e == []
    assert cov_e.judged_checks == 0
    assert cov_e.skipped_checks >= 3
    level, headline, _ = evaluate_alert_banner(ref_e, terms_e, events_e, cov_e)
    assert level == "info"
    assert "判定を保留" in headline


# ---------------------------------------------------------------------------
# チューニング改修（論点 A-2 / B-2 / C-1）の単体・エッジケーステスト
# ---------------------------------------------------------------------------
def _make_fake_live_slack():
    class _FakeSlack:
        delivery_mode = DELIVERY_MODE_SLACK

        def __init__(self) -> None:
            self.sent_batches: list[list[str]] = []

        def send(self, events, *, mode, reference_date, escalated_fingerprints=()):
            from src.alerts.models import DeliveryResult

            fps = [e.fingerprint for e in events]
            if fps:
                self.sent_batches.append(fps)
            return DeliveryResult(
                delivery_mode=DELIVERY_MODE_SLACK,
                delivery_status=DELIVERY_STATUS_SENT if fps else DELIVERY_STATUS_SKIPPED,
                sent_count=len(fps),
                delivered_fingerprints=tuple(fps),
            )

    return _FakeSlack()


def test_tuning_a2_per_rule_critical_cooldown_and_distinct_cpa_events(tmp_path: Path) -> None:
    """A-2: ルール別 Critical クールダウン（CVR 2日 / CPA 5日 / Pace 7日・締切14日以内3日）と
    CPA 別種重大事象（zero_cv / budget）が効率悪化クールダウンで抑止されないことを検証する。"""
    # 1. Pace Critical: 残20日は 7日クールダウン（+6日抑止、+7日再通知）、締切14日以内は 3日クールダウン
    db_pace = tmp_path / "cd_pace.db"
    m, g, a, p = _make_baseline_term_data(
        term_id="CD-PACE", start_date="2026-01-01", total_days=40, elapsed_days=35,
        target_apps=400, daily_apps=4,  # ずっと R = 0.40 -> Critical
    )
    _seed_synthetic_db(db_pace, master_rows=[m], ga4_rows=g, ads_rows=a, app_rows=p)
    fake = _make_fake_live_slack()

    # Day 15 (2026-01-15, 残25日) 初報 -> 通知
    r1 = evaluate_and_notify(db_pace, reference_date="2026-01-15", mode=MODE_DAILY, dry_run=False, notifier=fake)
    assert len(r1.notifiable_events) == 1
    # +6日 (2026-01-21, 残19日) -> 7日未満のため抑止
    r2 = evaluate_and_notify(db_pace, reference_date="2026-01-21", mode=MODE_DAILY, dry_run=False, notifier=fake)
    assert len(r2.notifiable_events) == 0 and len(r2.suppressed_events) == 1
    # +7日 (2026-01-22, 残18日) -> 再通知
    r3 = evaluate_and_notify(db_pace, reference_date="2026-01-22", mode=MODE_DAILY, dry_run=False, notifier=fake)
    assert len(r3.notifiable_events) == 1
    # 締切14日以内に入った 2026-01-27 (残13日) -> 2026-01-22 から 5日経過 >= 3日（短縮）のため再通知！
    r4 = evaluate_and_notify(db_pace, reference_date="2026-01-27", mode=MODE_DAILY, dry_run=False, notifier=fake)
    assert len(r4.notifiable_events) == 1
    # +2日 (2026-01-29, 残11日) -> 3日未満のため抑止
    r5 = evaluate_and_notify(db_pace, reference_date="2026-01-29", mode=MODE_DAILY, dry_run=False, notifier=fake)
    assert len(r5.notifiable_events) == 0 and len(r5.suppressed_events) == 1
    # +3日 (2026-01-30, 残10日) -> 再通知
    r6 = evaluate_and_notify(db_pace, reference_date="2026-01-30", mode=MODE_DAILY, dry_run=False, notifier=fake)
    assert len(r6.notifiable_events) == 1

    # 2. CVR Critical: 2日クールダウン（+1日抑止、+2日再通知）
    db_cvr = tmp_path / "cd_cvr.db"
    mc, gc, ac, pc = _make_baseline_term_data(
        term_id="CD-CVR", start_date="2026-01-01", total_days=40, elapsed_days=28,
        daily_form_start=40, daily_submit=16,
    )
    for row in gc:
        if row["date"] >= "2026-01-23":
            row["application_submit"] = 2  # 継続急落
    _seed_synthetic_db(db_cvr, master_rows=[mc], ga4_rows=gc, ads_rows=ac, app_rows=pc)
    fake_cvr = _make_fake_live_slack()

    rc1 = evaluate_and_notify(db_cvr, reference_date="2026-01-25", mode=MODE_DAILY, dry_run=False, notifier=fake_cvr)
    assert any(e.rule_id == RULE_CVR_DROP for e in rc1.notifiable_events)
    rc2 = evaluate_and_notify(db_cvr, reference_date="2026-01-26", mode=MODE_DAILY, dry_run=False, notifier=fake_cvr)
    assert not any(e.rule_id == RULE_CVR_DROP for e in rc2.notifiable_events)
    assert any(s.event.rule_id == RULE_CVR_DROP for s in rc2.suppressed_events)
    rc3 = evaluate_and_notify(db_cvr, reference_date="2026-01-27", mode=MODE_DAILY, dry_run=False, notifier=fake_cvr)
    assert any(e.rule_id == RULE_CVR_DROP for e in rc3.notifiable_events)

    # 3. CPA 効率悪化通知の翌日に CVゼロ浪費 (zero_cv_spend) が発生しても別 fingerprint のため即時通知されること
    db_cpa = tmp_path / "cd_cpa_distinct.db"
    ma, ga, aa, pa = _make_baseline_term_data(
        term_id="CD-CPA", start_date="2026-01-01", total_days=45, elapsed_days=30,
        target_apps=450, daily_apps=10, daily_submit=16, paid_submit_ratio=0.5,
        daily_ad_cost=10_000, ad_budget_jpy=900_000,
    )
    # 2026-01-19〜2026-01-25 に CPA 急騰 (+70%, 17,000円/日)
    for row in aa:
        if "2026-01-19" <= str(row["date"]) <= "2026-01-25":
            row["cost_jpy"] = 17_000
    _seed_synthetic_db(db_cpa, master_rows=[ma], ga4_rows=ga, ads_rows=aa, app_rows=pa)
    fake_cpa = _make_fake_live_slack()

    ra1 = evaluate_and_notify(db_cpa, reference_date="2026-01-25", mode=MODE_DAILY, dry_run=False, notifier=fake_cpa)
    assert any(e.scope_key == "Paid Search" and e.detail["trigger"] == "short_term_cpa_spike" for e in ra1.notifiable_events)

    # 翌日 (2026-01-26) に直近7日間の Paid Search 申込が 0 件へ悪化 (zero_cv_spend) -> 5日クールダウンに抑止されず即時通知！
    zero_ga4_updates = []
    for d in _date_seq("2026-01-20", 7):
        zero_ga4_updates.append(
            {
                "date": d, "landing_page": "/lp/syn-01", "channel_group": "Paid Search",
                "sessions": 100, "total_users": 100, "new_users": 100, "engaged_sessions": 100,
                "form_start": 20, "application_submit": 0,
            }
        )
    upsert_ga4_daily(pd.DataFrame(zero_ga4_updates), db_path=db_cpa)
    ra2 = evaluate_and_notify(db_cpa, reference_date="2026-01-26", mode=MODE_DAILY, dry_run=False, notifier=fake_cpa)
    assert any(e.scope_key == "Paid Search:zero_cv" and e.detail["trigger"] == "zero_cv_spend" for e in ra2.notifiable_events)


def test_tuning_b2_cpa_initial_exclusion_and_baseline_cv_guard(tmp_path: Path) -> None:
    """B-2: 初動7日ベースライン除外（誤報防止＆初動期の実害即検知）と、
    ベースライン最低CV分離（小規模ノイズ除外＋本物の急落取りこぼし防止）を検証する。"""
    # 1. 初動7日(Day 1-7)だけ CPA が極端に安く(500円)、Day 8-21 は一定(1,250円) -> 初動除外により Day 21 で誤報ゼロ
    db_init = tmp_path / "b2_init.db"
    m, g, a, p = _make_baseline_term_data(
        term_id="B2-INIT", start_date="2026-01-01", total_days=40, elapsed_days=21,
        target_apps=400, daily_apps=10, daily_submit=16, paid_submit_ratio=0.5,
        daily_ad_cost=10_000, ad_budget_jpy=600_000,
    )
    init_7 = set(_date_seq("2026-01-01", 7))
    for row in a:
        if row["date"] in init_7:
            row["cost_jpy"] = 4_000  # 初動だけ安い (CPA 500円)
    _seed_synthetic_db(db_init, master_rows=[m], ga4_rows=g, ads_rows=a, app_rows=p)

    _, _, ev_init, _ = evaluate_alerts_for_db(db_init, reference_date="2026-01-21")
    assert not any(e.rule_id == RULE_CPA_SPIKE for e in ev_init)

    # 2. 初動期 (経過10日) でも CVゼロ浪費 (広告費3万円超) と 予算超過 は即時 Critical 検知されること
    db_early_real = tmp_path / "b2_early_real.db"
    me, ge, ae, pe = _make_baseline_term_data(
        term_id="B2-EARLY", start_date="2026-01-01", total_days=40, elapsed_days=10,
        target_apps=400, daily_apps=10, daily_ad_cost=6_000, ad_budget_jpy=50_000,  # 累積6万 > 予算5万
    )
    for row in ge:
        if row["channel_group"] == "Paid Search" and row["date"] >= "2026-01-04":
            row["application_submit"] = 0
    _seed_synthetic_db(db_early_real, master_rows=[me], ga4_rows=ge, ads_rows=ae, app_rows=pe)
    _, _, ev_early, _ = evaluate_alerts_for_db(db_early_real, reference_date="2026-01-10")
    triggers = {e.detail.get("trigger") for e in ev_early if e.rule_id == RULE_CPA_SPIKE}
    assert "zero_cv_spend" in triggers
    assert "budget_overrun" in triggers

    # 3. 小規模チャネル (比較期間14日合計 CV=14件 < 30) は +100% でも Critical 抑止（ノイズ除外）
    db_small = tmp_path / "b2_small.db"
    ms, gs, as_, ps = _make_baseline_term_data(
        term_id="B2-SMALL", start_date="2026-01-01", total_days=45, elapsed_days=28,
        target_apps=450, daily_apps=10, daily_submit=2, paid_submit_ratio=0.5,  # paid=1/日 -> 14日計14件
        daily_ad_cost=5_000, ad_budget_jpy=800_000,
    )
    for row in as_:
        if row["date"] >= "2026-01-22":
            row["cost_jpy"] = 10_000  # CPA +100%, 7日広告費 70,000円
    _seed_synthetic_db(db_small, master_rows=[ms], ga4_rows=gs, ads_rows=as_, app_rows=ps)
    _, _, ev_small, _ = evaluate_alerts_for_db(db_small, reference_date="2026-01-28")
    assert not any(
        e.rule_id == RULE_CPA_SPIKE and e.severity == SEVERITY_CRITICAL for e in ev_small
    )

    # 4. 平常規模十分 (比較期間14日合計 CV=42件 >= 30) で、直近7日のCVが 21件 -> 7件へ激減 (CPA +200%)
    #    直近CVが 7件 (< 15 だが >= 5) でも取りこぼさず Critical 検知されること！
    db_drop = tmp_path / "b2_real_drop.db"
    md, gd, ad, pd_ = _make_baseline_term_data(
        term_id="B2-DROP", start_date="2026-01-01", total_days=45, elapsed_days=28,
        target_apps=450, daily_apps=10, daily_submit=6, paid_submit_ratio=0.5,  # paid=3/日 -> 14日計42件
        daily_ad_cost=9_000, ad_budget_jpy=900_000,  # 7日広告費 63,000円 >= 50,000円
    )
    for row in gd:
        if row["channel_group"] == "Paid Search" and row["date"] >= "2026-01-22":
            row["application_submit"] = 1  # 7日合計 7件 (平常21件 -> 7件, CPA 3倍 = +200%)
    _seed_synthetic_db(db_drop, master_rows=[md], ga4_rows=gd, ads_rows=ad, app_rows=pd_)
    _, _, ev_drop, _ = evaluate_alerts_for_db(db_drop, reference_date="2026-01-28")
    crit_cpa = [e for e in ev_drop if e.rule_id == RULE_CPA_SPIKE and e.severity == SEVERITY_CRITICAL]
    assert len(crit_cpa) == 1
    assert crit_cpa[0].detail["baseline_submits"] == 42
    assert crit_cpa[0].detail["recent_submits"] == 7


def test_tuning_c1_channel_cvr_drop_small_guard_and_overall_merge(tmp_path: Path) -> None:
    """C-1: 全体では希釈される特定チャネルの短期 CVR 低下を Warning で捕捉し、
    小母数チャネルは抑止、全体アラート同時成立時は 1 件に統合し内訳を保持することを検証する。"""
    # 1. 大規模 Organic Search は正常 (遷移率 20%)、Organic Social のみ直近2日間で低関心流入が急増して 20% -> 4%
    db_ch = tmp_path / "c1_channel.db"
    m, g, a, p = _make_baseline_term_data(
        term_id="C1-CH", start_date="2026-01-01", total_days=40, elapsed_days=25,
        daily_sessions=1000, daily_form_start=200, daily_submit=80,  # 大規模正常ベース
    )
    # Organic Social (平常 25sess/日・form_start 5件/日 = 20%、14日計 350sess >= 200) と
    # 極小 Referral (平常 5sess/日 -> 14日計 70sess < 200) を追加
    for d in _date_seq("2026-01-01", 25):
        is_buzz = d in {"2026-01-24", "2026-01-25"}
        g.append(
            {
                "date": d, "landing_page": "/lp/syn-01", "channel_group": "Organic Social",
                "sessions": 120 if is_buzz else 25,  # 直近3日計 265 >= 150
                "total_users": 120 if is_buzz else 25,
                "new_users": 120 if is_buzz else 25,
                "engaged_sessions": 60 if is_buzz else 20,
                "form_start": 4 if is_buzz else 5,  # 直近3日 13/265 = 4.9% vs 基準 20% (-75.5%, -15.1pt)
                "application_submit": 2,
            }
        )
        g.append(
            {
                "date": d, "landing_page": "/lp/syn-01", "channel_group": "Referral",
                "sessions": 5, "total_users": 5, "new_users": 5, "engaged_sessions": 5,
                "form_start": 0 if is_buzz else 1,  # 小母数のためガード対象
                "application_submit": 0,
            }
        )
    _seed_synthetic_db(db_ch, master_rows=[m], ga4_rows=g, ads_rows=a, app_rows=p)

    _, _, events, _ = evaluate_alerts_for_db(db_ch, reference_date="2026-01-25")
    cvr_events = [e for e in events if e.rule_id == RULE_CVR_DROP]
    # 全体合算は希釈され非検知、Organic Social のみチャネル別 Warning 検知、極小 Referral は非検知
    assert len(cvr_events) == 1
    assert cvr_events[0].severity == SEVERITY_WARNING
    assert cvr_events[0].scope_key == "Organic Social:form_start_rate"
    assert cvr_events[0].detail["trigger"] == "channel_short_term_drop"

    # 2. 全チャネル一斉に ②申込完了率が急落した場合は、全体 Critical の 1 件へ集約し affected_channels に内訳を保持
    db_merge = tmp_path / "c1_merge.db"
    mm, gm, am, pm = _make_baseline_term_data(
        term_id="C1-MERGE", start_date="2026-01-01", total_days=40, elapsed_days=25,
        daily_sessions=400, daily_form_start=80, daily_submit=32,  # 各チャネル form_start=40/日 -> 3日計120, 14日計560
    )
    for row in gm:
        if row["date"] in {"2026-01-23", "2026-01-24", "2026-01-25"}:
            row["application_submit"] = 4  # 完了率 40% -> 10%
    _seed_synthetic_db(db_merge, master_rows=[mm], ga4_rows=gm, ads_rows=am, app_rows=pm)

    _, _, ev_merge, _ = evaluate_alerts_for_db(db_merge, reference_date="2026-01-25")
    comp_events = [e for e in ev_merge if e.rule_id == RULE_CVR_DROP and "completion_rate" in e.scope_key]
    assert len(comp_events) == 1  # 個別チャネル Warning が重複発火していないこと
    assert comp_events[0].severity == SEVERITY_CRITICAL
    assert comp_events[0].scope_key == "completion_rate"
    affected = comp_events[0].detail.get("affected_channels", [])
    affected_names = {item["channel_group"] for item in affected}
    assert affected_names == {"Organic Search", "Paid Search"}
    assert "主な低下チャネル" in comp_events[0].summary_text


def test_codex_tuning_review_regressions(tmp_path: Path) -> None:
    """Codex チューニングレビュー指摘 #1/#2/#3/#5/#6 の回帰テスト。"""
    # #1: 旧形式 TOML (cooldown_days_critical = 1 のみ) で全ルールが 1日を継承すること
    legacy_toml = tmp_path / "legacy_cd.toml"
    legacy_toml.write_text("[general]\ncooldown_days_critical = 1\n", encoding="utf-8")
    legacy_cfg = load_alert_config(legacy_toml)
    assert legacy_cfg.general.resolve_critical_cooldown_days(RULE_CVR_DROP) == 1
    assert legacy_cfg.general.resolve_critical_cooldown_days(RULE_CPA_SPIKE) == 1
    assert legacy_cfg.general.resolve_critical_cooldown_days(RULE_PACE_DEVIATION) == 1
    assert legacy_cfg.general.resolve_critical_cooldown_days(RULE_PACE_DEVIATION, is_near_deadline=True) == 1

    # 全体 4日 + cvr_drop のみ 1日上書き
    partial_toml = tmp_path / "partial_cd.toml"
    partial_toml.write_text(
        "[general]\ncooldown_days_critical = 4\n[general.cooldown_days_critical_by_rule]\ncvr_drop = 1\n",
        encoding="utf-8",
    )
    partial_cfg = load_alert_config(partial_toml)
    assert partial_cfg.general.resolve_critical_cooldown_days(RULE_CVR_DROP) == 1
    assert partial_cfg.general.resolve_critical_cooldown_days(RULE_CPA_SPIKE) == 4
    assert partial_cfg.general.resolve_critical_cooldown_days(RULE_PACE_DEVIATION) == 4

    # 実際に旧形式 TOML では Pace Critical が翌日に再通知されること
    db_leg = tmp_path / "legacy_pace.db"
    m_l, g_l, a_l, p_l = _make_baseline_term_data(
        term_id="LEG-01", start_date="2026-01-01", total_days=40, elapsed_days=22,
        target_apps=400, daily_apps=4,
    )
    _seed_synthetic_db(db_leg, master_rows=[m_l], ga4_rows=g_l, ads_rows=a_l, app_rows=p_l)
    fake = _make_fake_live_slack()
    r1 = evaluate_and_notify(
        db_leg, reference_date="2026-01-20", mode=MODE_DAILY, dry_run=False,
        config_path=legacy_toml, notifier=fake,
    )
    r2 = evaluate_and_notify(
        db_leg, reference_date="2026-01-21", mode=MODE_DAILY, dry_run=False,
        config_path=legacy_toml, notifier=fake,
    )
    assert len(r1.notifiable_events) == 1
    assert len(r2.notifiable_events) == 1

    # #2: 浮動小数点境界 (18.0% -> 11.7%: ちょうど相対 -35%, 絶対 -6.3pt) で漏れず検知し、直下 (11.8%) は非検知
    db_eps = tmp_path / "eps_boundary.db"
    m_b, g_b, a_b, p_b = _make_baseline_term_data(
        term_id="EPS-01", start_date="2026-01-01", total_days=40, elapsed_days=25,
        daily_sessions=2000, daily_form_start=400, daily_submit=160,
    )
    # Organic Social: 基準 18/100 = 18.0%、直近3日合計 form_start=1000, submit=117 -> 11.7% (ちょうど -35%)
    for d in _date_seq("2026-01-01", 25):
        if d == "2026-01-23":
            fs, sub = 400, 47
        elif d == "2026-01-24":
            fs, sub = 300, 35
        elif d == "2026-01-25":
            fs, sub = 300, 35  # 計 117 / 1000 = 0.117
        else:
            fs, sub = 100, 18  # 0.18
        g_b.append(
            {
                "date": d, "landing_page": "/lp/syn-01", "channel_group": "Organic Social",
                "sessions": 1000, "total_users": 1000, "new_users": 1000, "engaged_sessions": 900,
                "form_start": fs, "application_submit": sub,
            }
        )
    _seed_synthetic_db(db_eps, master_rows=[m_b], ga4_rows=g_b, ads_rows=a_b, app_rows=p_b)
    _, _, ev_exact, _ = evaluate_alerts_for_db(db_eps, reference_date="2026-01-25")
    assert any(e.scope_key == "Organic Social:completion_rate" for e in ev_exact)

    # 直下 (submit 118 / 1000 = 11.8% -> 相対 -34.44% < 35%) は非検知
    upsert_ga4_daily(
        pd.DataFrame(
            [
                {
                    "date": "2026-01-25", "landing_page": "/lp/syn-01", "channel_group": "Organic Social",
                    "sessions": 1000, "total_users": 1000, "new_users": 1000, "engaged_sessions": 900,
                    "form_start": 300, "application_submit": 36,  # 計 118 / 1000
                }
            ]
        ),
        db_path=db_eps,
    )
    _, _, ev_below, _ = evaluate_alerts_for_db(db_eps, reference_date="2026-01-25")
    assert not any(e.scope_key == "Organic Social:completion_rate" for e in ev_below)

    # #3: 直近3日窓に2日分のみ（全体3日/7日窓は未達だがチャネル別2日窓は正常評価）で judged_checks >= 1 になること
    db_ch_j = tmp_path / "ch_judged.db"
    m_j, g_j, _, p_j = _make_baseline_term_data(
        term_id="CH-JUDGED", start_date="2026-01-01", total_days=40, elapsed_days=25,
        daily_sessions=400, daily_form_start=100, daily_submit=40, ad_budget_jpy=0,
    )
    # 2026-01-23 の GA4 行だけ欠落させ、直近3日窓 (23,24,25) の有効日数を 2日 にする（全体7日窓は22以前も間引いて4日にする）
    drop_days = {"2026-01-19", "2026-01-20", "2026-01-23"}
    g_j_filt = [row for row in g_j if row["date"] not in drop_days]
    _seed_synthetic_db(db_ch_j, master_rows=[m_j], ga4_rows=g_j_filt, ads_rows=[], app_rows=p_j)
    _, _, ev_j, _, cov_j = evaluate_alerts_with_coverage(db_ch_j, reference_date="2026-01-25")
    assert not any(e.rule_id == RULE_CVR_DROP for e in ev_j)
    assert not any("申込完了率" in r or "フォーム遷移率" in r for r in cov_j.skipped_reasons)
    assert cov_j.judged_checks >= 2

    # #5: TOML 型チェック（文字列 "false" や小数 0.5 を拒否）
    bad_bool_toml = tmp_path / "bad_bool.toml"
    bad_bool_toml.write_text('[cvr.channel_completion_rate]\nenabled = "false"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="enabled"):
        load_alert_config(bad_bool_toml)

    bad_float_cd_toml = tmp_path / "bad_float_cd.toml"
    bad_float_cd_toml.write_text(
        "[general.cooldown_days_critical_by_rule]\ncvr_drop = 0.5\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="cvr_drop"):
        load_alert_config(bad_float_cd_toml)

    # #6: enabled = false 時に UI の適用中ルール一覧に「無効」と表示されること
    disabled_toml = tmp_path / "disabled_ch.toml"
    disabled_toml.write_text("[cvr.channel_completion_rate]\nenabled = false\n", encoding="utf-8")
    disabled_cfg = load_alert_config(disabled_toml)
    rules_df = build_rules_summary_df(disabled_cfg)
    ch_row = rules_df[rules_df["ルール"] == "チャネル別 CVR 急落（GA4）"].iloc[0]
    assert "申込完了率：無効" in str(ch_row["🟡 注意（週次確認）"])
    assert "フォーム遷移率（直近" in str(ch_row["🟡 注意（週次確認）"])


@pytest.mark.ui
def test_ui_alerts_page_dry_run_deep_dive_and_progress_banner(tmp_path: Path) -> None:
    """Pull 画面（🔔 アラート・通知）の描画・ドライラン実行・深掘り遷移・トップ画面バナーを検証する。"""
    from streamlit.testing.v1 import AppTest

    app_file = Path(__file__).resolve().parent.parent / "app.py"
    db_path = tmp_path / "ui_alerts.db"

    # CVR 急落（Critical）を含む合成データを作成
    m, g, a, p = _make_baseline_term_data(
        term_id="UI-ALERT-01",
        start_date="2026-01-01",
        total_days=40,
        elapsed_days=25,
        daily_form_start=40,
        daily_submit=16,
    )
    for row in g:
        if row["date"] in {"2026-01-23", "2026-01-24", "2026-01-25"}:
            row["application_submit"] = 2
    _seed_synthetic_db(db_path, master_rows=[m], ga4_rows=g, ads_rows=a, app_rows=p)

    # 1. アラート画面を開き、Critical 検知が表示されること
    at = AppTest.from_file(app_file, default_timeout=25)
    at.session_state["db_path"] = str(db_path)
    at.session_state["pending_nav_page"] = "🔔 アラート・通知"
    at.run()
    assert not at.exception
    assert any("アラート・通知" in t.value for t in at.title)

    # 2. 「プレビュー点検（ドライラン）」ボタンを押して履歴保存＆プレビュー表示されること
    dry_btn = [b for b in at.button if b.key == "alerts_run_dry_btn"]
    assert len(dry_btn) == 1
    dry_btn[0].click().run()
    assert not at.exception
    hist = load_alert_history(db_path)
    assert len(hist) >= 1
    assert any("日次緊急アラート" in ta.value for ta in at.text_area)
    assert any("緊急 1 件 / 注意" in ta.value for ta in at.text_area)
    assert any("🔴 [緊急]" in ta.value for ta in at.text_area)
    assert not any("Critical" in ta.value or "Warning" in ta.value for ta in at.text_area)

    # 3. CVR 急落イベントの深掘りボタンでファネル分析へ term_id 引き継ぎ遷移できること
    cvr_deep_btns = [
        b for b in at.button if b.key and b.key.startswith("alert_deepdive_") and "cvr_drop:" in b.key
    ]
    assert len(cvr_deep_btns) >= 1
    cvr_deep_btns[0].click().run()
    assert not at.exception
    assert at.session_state["active_page"] == "🔍 ファネル分析"
    assert at.session_state["selected_term_id"] == "UI-ALERT-01"

    # 4. トップ画面（目標進捗一覧）に未確認 Critical の 1 行誘導バナーが出ること
    at_top = AppTest.from_file(app_file, default_timeout=25)
    at_top.session_state["db_path"] = str(db_path)
    at_top.run()
    assert not at_top.exception
    assert any("未確認の緊急アラートが" in e.value for e in at_top.error)


def test_codex_polish_regressions_unack_dedup_and_dynamic_pace_note(tmp_path: Path) -> None:
    """Codex 指摘 #2・#3 の回帰テスト（同一日昇格アラートの二重計上防止、TOML 閾値の動的説明生成）。"""
    from src.alerts.models import AlertRulesConfig, PaceAlertConfig
    from src.db.repository.alerts import insert_alert_history_records
    from src.ui.components import format_pace_alert_threshold_note

    # #3: 同一基準日・同一 fingerprint で warning -> critical 昇格しても最新 1 件のみカウントされること
    db_path = tmp_path / "unack_dedup.db"
    init_db(db_path)
    base_rec = {
        "reference_date": "2026-01-25",
        "fingerprint": "pace:T1",
        "rule_id": "pace_deviation",
        "term_id": "T1",
        "course_name": "講座1",
        "scope_label": "講座全体",
        "metric_name": "pace_index",
        "metric_badge": "【参考基準】",
        "summary_text": "ペース遅れ",
        "delivery_mode": "pull_only",
        "delivery_status": "recorded",
        "acknowledged": False,
    }
    ids = insert_alert_history_records(
        [
            {**base_rec, "severity": "warning"},
            {**base_rec, "severity": "critical"},
        ],
        db_path=db_path,
    )
    counts = count_unacknowledged_alerts(db_path, reference_date="2026-01-25")
    assert counts == {"critical": 1, "warning": 0}

    # 最新行が確認済みになれば、古い warning 行が unack でも 0 件になること
    assert update_alert_acknowledged(ids[1], True, db_path=db_path) is True
    assert count_unacknowledged_alerts(db_path, reference_date="2026-01-25") == {
        "critical": 0,
        "warning": 0,
    }

    # #2: TOML 設定値を変えると補足説明文に反映されること
    custom_cfg = AlertRulesConfig(
        pace=PaceAlertConfig(
            critical_pace_index=0.75,
            critical_near_deadline_days=7,
            critical_near_deadline_pace_index=0.88,
        )
    )
    note = format_pace_alert_threshold_note(custom_cfg)
    assert "R<0.75" in note
    assert "締切7日以内 R<0.88" in note


